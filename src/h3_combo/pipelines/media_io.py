from __future__ import annotations

import contextlib
import importlib
import io
import json
import logging
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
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
    """将目标视频时长对齐到 MiniMax-H3 的帧数结构（17 * n + 5，24fps，钳位至 [73, 345]）。

    标准 5.0s ~ 15.0s 对应 n ∈ [7, 20]（124 ~ 345 帧）；同时兼容 3.0s ~ 4.0s 短片预览
    （n ∈ [4, 6]，即 73 ~ 107 帧）。
    """
    target = round(duration_sec * fps)
    n = round((target - 5) / 17.0)
    n = max(4, min(20, n))
    return 17 * n + 5


def load_rgb_image(path: Path) -> Image.Image:
    """读取图片并统一转换为 RGB 通道格式。"""
    with Image.open(path) as img:
        return img.convert("RGB")


@dataclass(frozen=True)
class DecodedReferenceVideo:
    """经安全缩放与 24fps 重采样后的参考视频内存缓冲（供 Tela C ABI `tela_video` 直传）。"""

    rgb_bytes: bytes
    frames: int
    width: int
    height: int
    fps: float
    audio_bytes: bytes | None = None
    audio_samples: int = 0
    audio_rate: int = 32000
    audio_channels: int = 2


def decode_reference_video_for_tela(
    video_path: Path,
    *,
    target_fps: int = 24,
    max_duration_sec: float = 15.0,
    max_long_side: int = 1280,
    audio_rate: int = 32000,
) -> DecodedReferenceVideo:
    """安全解码参考视频为 24fps RGB24 帧缓冲与可选 32kHz float32 立体声音轨（≤15s、长边 ≤1280）。"""
    av_mod = importlib.import_module("av")
    np_mod = importlib.import_module("numpy")

    max_frames = max(1, round(max_duration_sec * target_fps))
    rgb_chunks: list[bytes] = []
    out_w = 0
    out_h = 0

    with av_mod.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"参考视频 '{video_path.name}' 不包含有效视频轨。")
        v_stream = container.streams.video[0]
        src_w = int(v_stream.codec_context.width or 0)
        src_h = int(v_stream.codec_context.height or 0)
        if src_w <= 0 or src_h <= 0:
            raise ValueError(f"无法读取参考视频 '{video_path.name}' 分辨率。")
        long_side = max(src_w, src_h)
        scale = min(1.0, max_long_side / float(long_side))
        out_w = align_dimension(max(64, round(src_w * scale)), 32)
        out_h = align_dimension(max(64, round(src_h * scale)), 32)

        avg_rate = float(v_stream.average_rate) if v_stream.average_rate else float(target_fps)
        time_base = float(v_stream.time_base) if v_stream.time_base else (1.0 / max(1.0, avg_rate))

        next_idx = 0
        decoded_idx = 0
        last_bytes: bytes | None = None
        for frame in container.decode(video=0):
            if next_idx >= max_frames:
                break
            ts = float(frame.pts) * time_base if frame.pts is not None else decoded_idx / avg_rate
            decoded_idx += 1
            if ts > max_duration_sec + (1.0 / target_fps):
                break
            target_t = next_idx / float(target_fps)
            if ts + (0.5 / max(avg_rate, float(target_fps))) < target_t:
                continue
            resized = frame.reformat(width=out_w, height=out_h, format="rgb24")
            buf = bytes(resized.to_ndarray().tobytes())
            last_bytes = buf
            while next_idx < max_frames and (next_idx / float(target_fps)) <= ts + (
                0.5 / float(target_fps)
            ):
                rgb_chunks.append(buf)
                next_idx += 1
        if not rgb_chunks and last_bytes is not None:
            rgb_chunks.append(last_bytes)

        if not rgb_chunks:
            raise ValueError(f"参考视频 '{video_path.name}' 未解码出任何有效画面帧。")

        audio_bytes: bytes | None = None
        audio_samples = 0
        if container.streams.audio:
            container.seek(0)
            resampler = av_mod.audio.resampler.AudioResampler(
                format="flt", layout="stereo", rate=audio_rate
            )
            pcm_parts: list[Any] = []
            max_samples = round((len(rgb_chunks) / float(target_fps)) * audio_rate)
            total_samples = 0
            for a_frame in container.decode(audio=0):
                for resampled in resampler.resample(a_frame):
                    arr = resampled.to_ndarray()
                    # packed flt stereo -> shape (1, samples * 2) or (samples, 2)
                    flat = np_mod.asarray(arr, dtype=np_mod.float32).reshape(-1, 2)
                    if flat.shape[0] == 0:
                        continue
                    pcm_parts.append(flat)
                    total_samples += int(flat.shape[0])
                if total_samples >= max_samples:
                    break
            if pcm_parts:
                merged = np_mod.concatenate(pcm_parts, axis=0)
                if merged.shape[0] > max_samples:
                    merged = merged[:max_samples]
                merged = np_mod.ascontiguousarray(
                    np_mod.clip(merged, -1.0, 1.0), dtype=np_mod.float32
                )
                audio_samples = int(merged.shape[0])
                if audio_samples > 0:
                    audio_bytes = merged.tobytes()

    return DecodedReferenceVideo(
        rgb_bytes=b"".join(rgb_chunks),
        frames=len(rgb_chunks),
        width=out_w,
        height=out_h,
        fps=float(target_fps),
        audio_bytes=audio_bytes,
        audio_samples=audio_samples,
        audio_rate=audio_rate,
        audio_channels=2,
    )


@dataclass(frozen=True)
class DecodedReferenceAudio:
    """经安全重采样后的独立参考音频内存缓冲（供 Tela C ABI `tela_audio_ref` 直传）。"""

    pcm_bytes: bytes
    samples: int
    rate: int = 32000
    channels: int = 2


def decode_reference_audio_for_tela(
    audio_path: Path,
    *,
    max_duration_sec: float = 15.0,
    audio_rate: int = 32000,
) -> DecodedReferenceAudio:
    """安全解码参考音频（WAV/MP3/FLAC/OGG/M4A/MP4）为 32kHz float32 立体声 PCM（≤15s）。"""
    av_mod = importlib.import_module("av")
    np_mod = importlib.import_module("numpy")

    max_samples = max(1, round(max_duration_sec * audio_rate))
    pcm_parts: list[Any] = []
    total_samples = 0

    with av_mod.open(str(audio_path)) as container:
        if not container.streams.audio:
            raise ValueError(f"参考音频 '{audio_path.name}' 不包含有效音频轨。")
        resampler = av_mod.audio.resampler.AudioResampler(
            format="flt", layout="stereo", rate=audio_rate
        )
        for a_frame in container.decode(audio=0):
            for resampled in resampler.resample(a_frame):
                arr = resampled.to_ndarray()
                flat = np_mod.asarray(arr, dtype=np_mod.float32).reshape(-1, 2)
                if flat.shape[0] == 0:
                    continue
                pcm_parts.append(flat)
                total_samples += int(flat.shape[0])
            if total_samples >= max_samples:
                break

    if not pcm_parts:
        raise ValueError(f"参考音频 '{audio_path.name}' 未解码出任何有效采样。")
    merged = np_mod.concatenate(pcm_parts, axis=0)
    if merged.shape[0] > max_samples:
        merged = merged[:max_samples]
    merged = np_mod.ascontiguousarray(np_mod.clip(merged, -1.0, 1.0), dtype=np_mod.float32)
    samples = int(merged.shape[0])
    if samples <= 0:
        raise ValueError(f"参考音频 '{audio_path.name}' 有效采样数为 0。")
    return DecodedReferenceAudio(
        pcm_bytes=merged.tobytes(),
        samples=samples,
        rate=audio_rate,
        channels=2,
    )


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
    if payload.get("variation_strength"):
        meta["variation_strength"] = int(payload["variation_strength"])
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
    allow_mock: bool = False,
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
            v_stream.codec_context.width = width
            v_stream.codec_context.height = height
            v_stream.codec_context.pix_fmt = "yuv420p"
            v_stream.codec_context.options = {"crf": "18", "preset": "fast"}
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
                arr = np_mod.asarray(pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB"))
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
            audio_np = _normalize_stereo_audio_f32(audio_waveform)
            if audio_np is not None:
                wav_path = tmp_dir / "audio.wav"
                _write_stereo_float_wav(wav_path, audio_np, sampling_rate)
                cmd.extend(["-i", str(wav_path), "-c:a", "aac", "-b:a", "192k"])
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
                proc.kill()
                proc.wait()
                if not allow_mock:
                    raise
            if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size:
                return output_path

    if allow_mock:
        return _write_minimal_mp4_placeholder(output_path, metadata_tag)
    raise RuntimeError("视频编码失败，请检查 PyAV、FFmpeg 与磁盘空间。")


def mux_source_video_with_audio_mp4(
    source_video: Path,
    audio_waveform: Any,
    sampling_rate: int,
    output_path: Path,
) -> tuple[int, int]:
    """无损封装原视频流（-c:v copy）与新生成的 32kHz 立体声 PCM 音轨（专供 Tela --dub）。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio_np = _normalize_stereo_audio_f32(audio_waveform)
    if audio_np is None or audio_np.shape[0] <= 0:
        raise ValueError("无损配音缺少有效 32kHz 音频采样。")

    width, height = 0, 0
    with contextlib.suppress(Exception):
        av_mod = importlib.import_module("av")
        with av_mod.open(str(source_video)) as src:
            if src.streams.video:
                vs = src.streams.video[0]
                width = int(vs.codec_context.width or 0)
                height = int(vs.codec_context.height or 0)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "dub_audio.wav"
            _write_stereo_float_wav(wav_path, audio_np, sampling_rate)
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(source_video),
                "-i",
                str(wav_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(output_path),
            ]
            proc = subprocess.run(cmd, check=False, capture_output=True)
            if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
                return width, height

    # PyAV 回退：解码原视频帧与新音轨重新封装
    av_mod = importlib.import_module("av")
    frames: list[Image.Image] = []
    src_fps = 24
    with av_mod.open(str(source_video)) as src:
        if src.streams.video:
            rate_val = src.streams.video[0].average_rate
            if rate_val:
                src_fps = max(1, round(float(rate_val)))
        for frame in src.decode(video=0):
            pil = frame.to_image().convert("RGB")
            frames.append(pil)
    if not frames:
        raise RuntimeError(f"无法读取配音源视频帧：{source_video.name}")
    mux_video_and_audio_mp4(frames, audio_np, sampling_rate, output_path, fps=src_fps)
    return frames[0].size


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
    allow_mock: bool = False,
) -> Path:
    """从 MP4 视频中抽取首帧或尾帧保存为 PNG，用于零上传图生视频或长镜头续写。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 优先通道 1：PyAV 直接解码抽取首帧或尾帧
    try:
        av_mod = importlib.import_module("av")
        with av_mod.open(str(video_path)) as container:
            selected = None
            stream = container.streams.video[0]
            if position == "last" and stream.duration:
                container.seek(max(0, stream.duration - 1), stream=stream, backward=True)
            for frame in container.decode(video=0):
                selected = frame
                if position == "first":
                    break
            if selected is not None:
                selected.to_image().save(output_path, format="PNG")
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
        cmd.extend(["-i", str(video_path)])
        if position == "last":
            cmd.extend(["-vf", "reverse"])
        cmd.extend(["-frames:v", "1", str(output_path)])
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            return output_path

    if not allow_mock:
        raise RuntimeError(f"无法提取源视频 {video_path.name} 的指定帧。")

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


def inspect_media(
    data: bytes,
    width: int,
    height: int,
    fps: int,
    *,
    expected_frames: int | None = None,
    expect_audio: bool = True,
) -> dict[str, Any]:
    """校验生成产物（PNG 图像或 24fps MP4 视频及可选 32kHz 立体声音轨）的尺寸、帧数与流完整性。"""
    if not fps:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.format != "PNG" or image.size != (width, height):
                raise ValueError(f"图像格式或尺寸异常 {image.format} {image.size}")
        return {"width": width, "height": height}

    av = importlib.import_module("av")
    frames = samples = rate = channels = 0
    with av.open(io.BytesIO(data)) as container:
        video = container.streams.video[0]
        if video.average_rate != fps:
            raise ValueError(f"视频帧率异常 {video.average_rate}")
        for frame in container.decode():
            if isinstance(frame, av.VideoFrame):
                if (frame.width, frame.height) != (width, height):
                    raise ValueError(f"视频分辨率异常 {frame.width} × {frame.height}")
                frames += 1
            elif isinstance(frame, av.AudioFrame):
                samples += frame.samples
                rate = frame.sample_rate
                channels = len(frame.layout.channels)
    expected = expected_frames if expected_frames is not None else align_h3_num_frames(5)
    if frames != expected:
        raise ValueError(f"解码帧数异常，预期 {expected}，实得 {frames}")
    if expect_audio and (
        rate != 32000 or channels != 2 or not samples or abs(samples / rate - frames / fps) > 0.25
    ):
        raise ValueError(f"音频流异常 {samples} 采样 / {rate} Hz / {channels} 声道")
    return {
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "audio_samples": samples,
        "audio_rate": rate,
        "audio_channels": channels,
    }
