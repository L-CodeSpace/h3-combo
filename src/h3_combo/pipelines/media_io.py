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


def _segment_audio(
    av: Any, path: Path, *, start: int, samples: int, tempo: float, rate: int
) -> Any:
    """独立读取音轨，按视频相同速率调整节奏，裁掉 AAC 尾部填充。"""
    np = importlib.import_module("numpy")
    chunks = []
    with av.open(str(path)) as src:
        for frame in src.decode(audio=0):
            chunks.append(frame.to_ndarray())
    if not chunks:
        raise ValueError(f"{path.name} 音轨为空")
    pcm = np.ascontiguousarray(np.concatenate(chunks, axis=1)[:, start:])
    if abs(tempo - 1.0) > 1e-5:
        graph = av.filter.Graph()
        source = graph.add_abuffer(
            sample_rate=rate, format="fltp", layout="stereo", time_base=Fraction(1, rate)
        )
        speed = graph.add("atempo", str(tempo))
        sink = graph.add("abuffersink")
        source.link_to(speed)
        planar = graph.add("aformat", "sample_fmts=fltp:channel_layouts=stereo")
        speed.link_to(planar)
        planar.link_to(sink)
        graph.configure()
        audio = av.AudioFrame.from_ndarray(pcm, format="fltp", layout="stereo")
        audio.sample_rate = rate
        audio.pts = 0
        audio.time_base = Fraction(1, rate)
        graph.push(audio)
        graph.push(None)
        chunks = []
        while True:
            try:
                chunks.append(graph.pull().to_ndarray())
            except (av.error.EOFError, av.error.BlockingIOError):
                break
        if not chunks:
            raise ValueError(f"{path.name} 音轨变速失败")
        pcm = np.concatenate(chunks, axis=1)
    if pcm.shape[1] < samples:
        pcm = np.pad(pcm, ((0, 0), (0, samples - pcm.shape[1])))
    return pcm[:, :samples]


def _stream_segments(
    paths: Sequence[Path],
    output_path: Path,
    fps: int,
    durations: Sequence[float],
) -> None:
    """逐帧处理 H.264，音频最多缓存一段。按累计目标时间分配帧和音频采样点。"""
    av = importlib.import_module("av")
    np = importlib.import_module("numpy")
    with av.open(str(paths[0])) as first:
        video = first.streams.video[0].codec_context
        width, height = video.width, video.height
        rate = first.streams.audio[0].codec_context.sample_rate if first.streams.audio else 0

    with av.open(str(output_path), "w") as out:
        vs = out.add_stream("libx264", rate=fps)
        vs.codec_context.width = width
        vs.codec_context.height = height
        vs.codec_context.pix_fmt = "yuv420p"
        vs.codec_context.options = {"crf": "18", "preset": "veryfast"}
        audio = out.add_stream("aac", rate=rate, layout="stereo") if rate else None
        written = 0
        for i, path in enumerate(paths):
            skip = int(i > 0)
            with av.open(str(path)) as src:
                stream = src.streams.video[0]
                if (stream.codec_context.width, stream.codec_context.height) != (width, height):
                    raise ValueError(f"{path.name} 与首段分辨率不一致")
                track = src.streams.audio[0].codec_context if src.streams.audio else None
                if (track.sample_rate if track else 0) != rate or (track and track.channels != 2):
                    raise ValueError(f"{path.name} 与首段音轨不一致")
                source_count = stream.frames - skip
                if source_count < 1:
                    raise ValueError(f"{path.name} 缺少有效帧数")
                count = (
                    round(sum(durations[: i + 1]) * fps) - written if durations else source_count
                )
                if count < 1:
                    raise ValueError("分段时长不足一帧")
                emitted = 0
                decoded = 0
                for idx, frame in enumerate(src.decode(video=0)):
                    if idx < skip:
                        continue
                    decoded += 1
                    # 均匀映射到目标时长，保留首尾。直接复用 YUV，避免全片转换为 PIL。
                    while emitted < count and (
                        round(emitted * (source_count - 1) / max(count - 1, 1)) == idx - skip
                    ):
                        frame.pts = written + emitted
                        frame.time_base = Fraction(1, fps)
                        frame.pict_type = 0
                        for packet in vs.encode(frame):
                            out.mux(packet)
                        emitted += 1
                if decoded != source_count or emitted != count:
                    raise ValueError(f"{path.name} 视频解码不完整")
            if audio is not None:
                offset = round(written * rate / fps)
                samples = round((written + count) * rate / fps) - offset
                pcm = _segment_audio(
                    av,
                    path,
                    start=round(skip * rate / fps),
                    samples=samples,
                    tempo=source_count / count,
                    rate=rate,
                )
                for pos in range(0, samples, 1024):
                    chunk = np.ascontiguousarray(pcm[:, pos : pos + 1024])
                    af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                    af.sample_rate = rate
                    af.pts = offset + pos
                    af.time_base = Fraction(1, rate)
                    for packet in audio.encode(af):
                        out.mux(packet)
            written += count
        for encoder in (vs, audio):
            if encoder is not None:
                for packet in encoder.encode():
                    out.mux(packet)

    with av.open(str(output_path)) as check:
        if check.streams.video[0].frames != written or bool(check.streams.audio) != bool(rate):
            raise RuntimeError("拼接后视频帧数或音轨校验失败。")


def concat_video_segments_mp4(
    segment_paths: Sequence[Path],
    output_path: Path,
    *,
    fps: int = 24,
    metadata_tag: str = "h3-combo-long",
    durations: Sequence[float] = (),
    allow_mock: bool = False,
) -> Path:
    """按序流式拼接分段，仅仿真引擎允许占位输出。"""
    if not segment_paths or any(not p.is_file() for p in segment_paths):
        raise ValueError("视频分段为空或文件缺失。")
    if durations and len(durations) != len(segment_paths):
        raise ValueError("分段时长与文件数量不一致。")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(segment_paths) == 1:
        shutil.copy2(segment_paths[0], output_path)
        return output_path
    try:
        _stream_segments(segment_paths, output_path, fps, () if allow_mock else durations)
    except Exception as exc:
        if not allow_mock:
            raise
        logger.info("仿真分段使用占位视频（%s）", exc)
        return _write_minimal_mp4_placeholder(output_path, metadata_tag)
    return output_path
