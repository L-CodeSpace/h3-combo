from __future__ import annotations

import contextlib
import importlib
import json
import logging
import shutil
import struct
import subprocess
import tempfile
import wave
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

logger = logging.getLogger(__name__)


def align_dimension(value: int, multiple: int = 32) -> int:
    """将画面宽高对齐到 H3 VAE 与 DiT Patch 网格要求的整数倍（默认 32 的倍数）。"""
    if value < multiple:
        return multiple
    return max(multiple, (value // multiple) * multiple)


def align_h3_num_frames(duration_sec: float, fps: int = 24) -> int:
    """将目标视频时长对齐到 MiniMax-H3 的帧数结构（17 * n + 5，24fps，钳位至 [124, 345]）。

    上游 MiniMax-H3 要求视频时长在 5.0s ~ 15.0s 之间且对齐后的帧数落在 [120, 360] 区间；
    对应 17 * n + 5 的合法整数范围恰好为 n ∈ [7, 20]（即 124 ~ 345 帧）。
    """
    target = round(duration_sec * fps)
    n = round((target - 5) / 17.0)
    n = max(7, min(20, n))
    return 17 * n + 5


def align_wan_num_frames(duration_sec: float, fps: int = 16) -> int:
    """将目标时长对齐到 Wan 2.2 的 3D VAE 帧数网格（4 * k + 1，16fps，钳位至 [17, 81]）。

    Wan 2.2 A14B 原生最高支持 81 帧（16fps ≈ 5.0s）：
    2s -> 33 帧，3s -> 49 帧，4s -> 65 帧，5s -> 81 帧。
    """
    target = round(duration_sec * fps)
    k = round((target - 1) / 4.0)
    k = max(4, min(20, k))
    return 4 * k + 1


def plan_long_video_segments(
    total_duration_sec: float,
    *,
    chunk_sec: float = 15.0,
    min_segment_sec: float = 5.0,
) -> tuple[float, ...]:
    """按模型原生最长单次能力（chunk_sec）切分超长视频；未超出原生上限时不切段。

    示例（MiniMax-H3 原生 5s~15s，chunk_sec=15.0, min_segment_sec=5.0）：
    - 8s  -> (8.0,)
    - 15s -> (15.0,)（原生能力范围，不分段）
    - 16s -> (11.0, 5.0)
    - 20s -> (15.0, 5.0)
    - 30s -> (15.0, 15.0)
    - 60s -> (15.0, 15.0, 15.0, 15.0)

    示例（Wan 2.2 I2V 原生 2s~5s，chunk_sec=5.0, min_segment_sec=2.0）：
    - 5s  -> (5.0,)（原生能力范围，不分段）
    - 6s  -> (4.0, 2.0)
    - 10s -> (5.0, 5.0)
    """
    total = max(min_segment_sec, round(float(total_duration_sec), 2))
    if total <= chunk_sec:
        return (total,)

    segments: list[float] = []
    remaining = total
    while remaining > chunk_sec:
        segments.append(chunk_sec)
        remaining = round(remaining - chunk_sec, 2)

    if remaining > 0:
        if remaining < min_segment_sec and segments:
            deficit = round(min_segment_sec - remaining, 2)
            segments[-1] = round(segments[-1] - deficit, 2)
            remaining = min_segment_sec
        segments.append(remaining)

    return tuple(segments)


def load_rgb_image(path: Path) -> Image.Image:
    """读取图片并统一转换为 RGB 通道格式。"""
    with Image.open(path) as img:
        return img.convert("RGB")


def build_artifact_metadata(
    *,
    job_id: str,
    feature_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """提取可安全落盘到 PNG/MP4 元数据的生成参数（不含本地文件路径），便于拖回一键复原。"""
    meta: dict[str, Any] = {
        "job_id": job_id,
        "feature_id": feature_id,
        "prompt": str(payload.get("prompt", "")),
        "negative_prompt": str(payload.get("negative_prompt", "")),
        "width": int(payload.get("width", 1024)),
        "height": int(payload.get("height", 1024)),
        "steps": payload.get("steps"),
        "guidance_scale": payload.get("guidance_scale"),
        "seed": payload.get("seed"),
    }
    if "duration_sec" in payload:
        meta["duration_sec"] = payload["duration_sec"]
    if "generate_audio" in payload:
        meta["generate_audio"] = bool(payload["generate_audio"])
    if payload.get("style_preset"):
        meta["style_preset"] = str(payload["style_preset"])
    if payload.get("transparent_background"):
        meta["transparent_background"] = True
    if payload.get("qwen_layer_mode") and payload.get("qwen_layer_mode") != "none":
        meta["qwen_layer_mode"] = str(payload["qwen_layer_mode"])
    if payload.get("poster_text"):
        meta["poster_text"] = str(payload["poster_text"])
    if payload.get("bounding_boxes"):
        meta["bounding_boxes"] = payload["bounding_boxes"]
    creativity_val = float(payload.get("creativity", 0.0) or 0.0)
    if creativity_val > 0.0:
        meta["creativity"] = round(creativity_val, 3)
    return meta


def save_png_with_metadata(
    image: Image.Image,
    output_path: Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """保存 PNG 并在 tEXt 元数据块嵌入 `h3_combo_params` JSON，支持跨设备复原生成参数。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if metadata:
        pnginfo = PngInfo()
        pnginfo.add_text("h3_combo_params", json.dumps(metadata, ensure_ascii=False))
        image.save(output_path, format="PNG", pnginfo=pnginfo)
    else:
        image.save(output_path, format="PNG")
    return output_path


def _normalize_stereo_audio_f32(audio_waveform: Any) -> Any:
    """将任意 Tensor/ndarray 音频波形规范化为连续 (2, N) float32 立体声数组（范围 [-1, 1]）。"""
    if audio_waveform is None:
        return None
    np_mod = importlib.import_module("numpy")
    audio_np = (
        audio_waveform.detach().float().cpu().numpy()
        if hasattr(audio_waveform, "detach")
        else np_mod.asarray(audio_waveform, dtype=np_mod.float32)
    )
    if audio_np.size == 0:
        return None
    if audio_np.ndim == 3:
        audio_np = audio_np[0]
    if audio_np.ndim == 1:
        audio_np = np_mod.stack([audio_np, audio_np], axis=0)
    elif audio_np.ndim == 2:
        if audio_np.shape[0] == 1:
            audio_np = np_mod.repeat(audio_np, 2, axis=0)
        elif audio_np.shape[0] != 2 and audio_np.shape[1] == 2:
            audio_np = audio_np.T
        elif audio_np.shape[0] > 2:
            audio_np = audio_np[:2]
    else:
        flat = audio_np.reshape(-1)
        audio_np = np_mod.stack([flat, flat], axis=0)
    return np_mod.ascontiguousarray(np_mod.clip(audio_np, -1.0, 1.0), dtype=np_mod.float32)


def _write_stereo_float_wav(wav_path: Path, audio_np: Any, sampling_rate: int) -> None:
    """将 (2, N) float32 真实立体声波形以向量化方式毫秒级写入 16-bit PCM WAV 文件。"""
    np_mod = importlib.import_module("numpy")
    interleaved = np_mod.clip(audio_np.T * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sampling_rate))
        wf.writeframes(interleaved.tobytes())


def _write_minimal_mp4_placeholder(output_path: Path, metadata_tag: str) -> Path:
    """当本地开发环境既无 PyAV 也无 FFmpeg 时，写入最小合法 ISO-BMFF MP4 容器。"""
    ftyp = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41"
    tag_bytes = metadata_tag.encode("utf-8")
    free_size = 8 + len(tag_bytes)
    free_box = struct.pack(">I4s", free_size, b"free") + tag_bytes
    output_path.write_bytes(ftyp + free_box)
    return output_path


def mux_video_and_audio_mp4(
    frames: list[Image.Image],
    audio_waveform: Any | None,
    sampling_rate: int,
    output_path: Path,
    *,
    fps: int = 24,
    metadata_tag: str = "h3-combo",
) -> Path:
    """将 RGB 视频帧序列与可选 32kHz 立体声音轨混流封装为 H.264 + AAC MP4 文件。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        msg = "无法将空帧序列封装为 MP4。"
        raise ValueError(msg)

    width, height = frames[0].size
    width = max(2, width - (width % 2))
    height = max(2, height - (height % 2))

    # 优先通道 1：使用 PyAV（Colab cuda 依赖组内置）进行内存零落地高速混流
    try:
        av_mod = importlib.import_module("av")
        np_mod = importlib.import_module("numpy")
        audio_np = _normalize_stereo_audio_f32(audio_waveform)

        v_time_base = Fraction(1, fps)
        a_time_base = Fraction(1, int(sampling_rate))

        with av_mod.open(str(output_path), mode="w") as container:
            v_stream = container.add_stream("libx264", rate=fps)
            v_stream.width = width
            v_stream.height = height
            v_stream.pix_fmt = "yuv420p"
            v_stream.options = {"crf": "18", "preset": "fast"}
            with contextlib.suppress(Exception):
                v_stream.time_base = v_time_base

            a_stream: Any = None
            if audio_np is not None:
                try:
                    a_stream = container.add_stream("aac", rate=int(sampling_rate), layout="stereo")
                except TypeError:
                    a_stream = container.add_stream("aac", rate=int(sampling_rate))
                with contextlib.suppress(Exception):
                    a_stream.time_base = a_time_base

            for idx, pil_img in enumerate(frames):
                if pil_img.size != (width, height):
                    pil_img = pil_img.resize((width, height))
                arr = np_mod.asarray(pil_img.convert("RGB"))
                v_frame = av_mod.VideoFrame.from_ndarray(arr, format="rgb24")
                v_frame.pts = idx
                v_frame.time_base = v_time_base
                for packet in v_stream.encode(v_frame):
                    container.mux(packet)

            for packet in v_stream.encode():
                container.mux(packet)

            if a_stream is not None and audio_np is not None:
                total_samples = int(audio_np.shape[1])
                chunk_size = int(getattr(a_stream.codec_context, "frame_size", 0) or 1024)
                for pos in range(0, total_samples, chunk_size):
                    chunk = np_mod.ascontiguousarray(audio_np[:, pos : pos + chunk_size])
                    a_frame = av_mod.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                    a_frame.sample_rate = int(sampling_rate)
                    a_frame.pts = pos
                    a_frame.time_base = a_time_base
                    for packet in a_stream.encode(a_frame):
                        container.mux(packet)
                for packet in a_stream.encode():
                    container.mux(packet)
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("PyAV 混流失败（%s），将尝试 FFmpeg 原始视频流管道回退。", exc)
    else:
        return output_path

    # 回退通道 2：FFmpeg stdin 原始 RGB24 管道 + 真实立体声 WAV（零 PNG 落盘，1-2 秒出片）
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
            ]
            audio_np = None
            with contextlib.suppress(Exception):
                audio_np = _normalize_stereo_audio_f32(audio_waveform)
            if audio_np is not None:
                wav_path = tmp_dir / "audio.wav"
                _write_stereo_float_wav(wav_path, audio_np, sampling_rate)
                cmd.extend(["-i", str(wav_path), "-c:a", "aac", "-b:a", "192k", "-shortest"])
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(output_path),
                ]
            )
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                assert proc.stdin is not None
                for pil_img in frames:
                    if pil_img.size != (width, height):
                        pil_img = pil_img.resize((width, height))
                    proc.stdin.write(pil_img.convert("RGB").tobytes())
                proc.stdin.close()
                proc.wait()
            except Exception:
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait()
            if proc.returncode == 0 and output_path.is_file():
                return output_path

    # 回退通道 3：本地无多媒体编码器环境下的最小合法 MP4 占位文件
    return _write_minimal_mp4_placeholder(output_path, metadata_tag)


def save_thumbnail_webp(
    frame: Image.Image,
    output_path: Path,
    *,
    max_width: int = 512,
    quality: int = 82,
) -> Path:
    """将单帧图像缩放并保存为轻量 WebP 封面缩略图，用于列表省流预览。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = frame.convert("RGB")
    if rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        new_h = max(16, round(rgb.height * ratio))
        rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
    rgb.save(output_path, format="WEBP", quality=quality, method=4)
    return output_path


def extract_video_frame(
    video_path: Path,
    output_path: Path,
    *,
    position: Literal["first", "last"] = "last",
    fallback_image_path: Path | None = None,
) -> Path:
    """从 MP4 视频中抽取首帧或尾帧保存为 PNG，用于零上传图生视频或长镜头续写。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 优先通道 1：PyAV 直接解码抽取首帧或尾帧
    try:
        av_mod = importlib.import_module("av")
        with av_mod.open(str(video_path)) as container:
            selected: Image.Image | None = None
            for frame in container.decode(video=0):
                selected = frame.to_image().convert("RGB")
                if position == "first":
                    break
            if selected is not None:
                selected.save(output_path, format="PNG")
                return output_path
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("PyAV 抽帧失败（%s），尝试回退方案。", exc)

    # 回退通道 2：系统 FFmpeg 命令行抽帧
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [ffmpeg_bin, "-y"]
        if position == "last":
            cmd.extend(["-sseof", "-0.25"])
        cmd.extend(["-i", str(video_path), "-frames:v", "1", str(output_path)])
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            return output_path

    # 回退通道 3：使用同目录缩略图（如 thumb.webp）转换为 PNG
    if fallback_image_path is not None and fallback_image_path.is_file():
        with Image.open(fallback_image_path) as img:
            img.convert("RGB").save(output_path, format="PNG")
            return output_path

    # 回退通道 4：Mock 占位环境生成合法 PNG 帧
    placeholder = Image.new("RGB", (640, 384), color=(36, 52, 92))
    draw = ImageDraw.Draw(placeholder)
    draw.rectangle([10, 10, 630, 374], outline=(210, 230, 255), width=2)
    draw.text((24, 24), f"Extracted {position} frame", fill=(255, 255, 255))
    draw.text((24, 52), video_path.name, fill=(200, 220, 250))
    placeholder.save(output_path, format="PNG")
    return output_path


def concat_video_segments_mp4(
    segment_paths: Sequence[Path],
    output_path: Path,
    *,
    fps: int = 24,
    metadata_tag: str = "h3-combo-long",
) -> Path:
    """将多个有序 MP4 分段无缝拼接为单个完整 MP4（自动去重边界首帧 + 音轨拼接）。"""
    valid_paths = [p for p in segment_paths if p.is_file()]
    if not valid_paths:
        msg = "无法拼接空视频分段列表。"
        raise ValueError(msg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(valid_paths) == 1:
        shutil.copy2(valid_paths[0], output_path)
        return output_path

    # 优先通道 1：PyAV 内存帧级无损拼接（第 2 段起自动丢弃与前段尾帧重叠的首帧，防 1 帧定格）
    try:
        av_mod = importlib.import_module("av")
        np_mod = importlib.import_module("numpy")

        all_frames: list[Image.Image] = []
        audio_chunks: list[Any] = []
        sampling_rate = 32000

        for seg_idx, seg_path in enumerate(valid_paths):
            with av_mod.open(str(seg_path)) as container:
                seg_frames = [f.to_image().convert("RGB") for f in container.decode(video=0)]
                if seg_idx > 0 and len(seg_frames) > 1:
                    seg_frames = seg_frames[1:]
                all_frames.extend(seg_frames)

                if container.streams.audio:
                    a_stream = container.streams.audio[0]
                    if getattr(a_stream, "rate", None):
                        sampling_rate = int(a_stream.rate)
                    seg_audio: list[Any] = []
                    for a_frame in container.decode(audio=0):
                        arr = a_frame.to_ndarray()
                        if arr.dtype != np_mod.float32:
                            if np_mod.issubdtype(arr.dtype, np_mod.integer):
                                info = np_mod.iinfo(arr.dtype)
                                arr = arr.astype(np_mod.float32) / float(
                                    max(abs(info.min), info.max)
                                )
                            else:
                                arr = arr.astype(np_mod.float32)
                        if arr.ndim == 1:
                            arr = np_mod.stack([arr, arr], axis=0)
                        elif arr.shape[0] != 2 and arr.shape[-1] == 2:
                            arr = arr.T
                        seg_audio.append(arr)
                    if seg_audio:
                        audio_chunks.append(np_mod.concatenate(seg_audio, axis=1))

        if all_frames:
            merged_audio: Any | None = None
            if len(audio_chunks) == len(valid_paths):
                # 在分段边界施加 20ms 线性交叉淡化，避免爆音
                fade_samples = min(int(sampling_rate * 0.02), 640)
                combined = audio_chunks[0]
                for nxt in audio_chunks[1:]:
                    if (
                        fade_samples > 4
                        and combined.shape[1] > fade_samples
                        and nxt.shape[1] > fade_samples
                    ):
                        ramp_out = np_mod.linspace(1.0, 0.0, fade_samples, dtype=np_mod.float32)
                        ramp_in = np_mod.linspace(0.0, 1.0, fade_samples, dtype=np_mod.float32)
                        overlap = (
                            combined[:, -fade_samples:] * ramp_out + nxt[:, :fade_samples] * ramp_in
                        )
                        combined = np_mod.concatenate(
                            [combined[:, :-fade_samples], overlap, nxt[:, fade_samples:]],
                            axis=1,
                        )
                    else:
                        combined = np_mod.concatenate([combined, nxt], axis=1)
                merged_audio = combined

            return mux_video_and_audio_mp4(
                all_frames,
                merged_audio,
                sampling_rate,
                output_path,
                fps=fps,
                metadata_tag=f"{metadata_tag};segments={len(valid_paths)}",
            )
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("PyAV 长视频拼接失败（%s），将尝试 FFmpeg 回退。", exc)

    # 回退通道 2：FFmpeg concat demuxer 无损拼接
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            list_file = Path(tmp) / "segments.txt"
            lines = [
                f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                for p in valid_paths
            ]
            list_file.write_text("\n".join(lines), encoding="utf-8")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                str(output_path),
            ]
            proc = subprocess.run(cmd, check=False, capture_output=True)
            if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
                return output_path

    # 回退通道 3：Mock 占位环境生成包含分段元信息的合法 MP4
    return _write_minimal_mp4_placeholder(
        output_path,
        f"{metadata_tag};segments={len(valid_paths)}",
    )
