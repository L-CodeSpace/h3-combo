"""零 PyTorch ONNX Runtime 视频 2× 插帧服务（RIFE 4.25 Lite，24fps → 48fps，支持错峰 GPU 加速）。"""

from __future__ import annotations

import gc
import importlib
import logging
import os
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image

from h3_combo import tela_assets as assets
from h3_combo.pipelines.media_io import mux_video_and_audio_mp4
from h3_combo.pipelines.onnx_matting import preload_onnx_cuda_libs, probe_free_vram_gb

logger = logging.getLogger(__name__)

# RIFE 4.25 Lite ONNX 要求输入高宽为 64 的倍数
_PAD_MULTIPLE = 64
# 启用 ONNX CUDAExecutionProvider 所需的最低空闲显存安全阈值（GiB）
_GPU_MIN_FREE_VRAM_GB = 2.0


@dataclass(frozen=True)
class InterpolationResult:
    """单次 ONNX 视频 2× 插帧的产出路径、帧率与耗时指标。"""

    output_path: Path
    source_fps: int
    output_fps: int
    source_frames: int
    output_frames: int
    elapsed_s: float
    provider: str


def pad_nchw_to_multiple(arr_nchw: Any, multiple: int, np_mod: Any) -> tuple[Any, int, int]:
    """将 [1, 3, H, W] 张量右下边缘填充至 multiple 的倍数，返回 (padded, orig_h, orig_w)。"""
    orig_h = int(arr_nchw.shape[2])
    orig_w = int(arr_nchw.shape[3])
    pad_h = (multiple - (orig_h % multiple)) % multiple
    pad_w = (multiple - (orig_w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return np_mod.ascontiguousarray(arr_nchw, dtype=np_mod.float32), orig_h, orig_w
    padded = np_mod.pad(
        arr_nchw,
        ((0, 0), (0, 0), (0, pad_h), (0, pad_w)),
        mode="edge",
    )
    return np_mod.ascontiguousarray(padded, dtype=np_mod.float32), orig_h, orig_w


def rgb_hwc_to_padded_nchw(rgb_hwc: Any, np_mod: Any) -> tuple[Any, int, int]:
    """将 uint8 RGB [H, W, 3] 转为 float32 [1, 3, H_pad, W_pad] (0..1)。"""
    arr = np_mod.asarray(rgb_hwc, dtype=np_mod.float32) * (1.0 / 255.0)
    nchw = np_mod.transpose(arr, (2, 0, 1))[None, ...]
    return pad_nchw_to_multiple(nchw, _PAD_MULTIPLE, np_mod)


def cropped_nchw_to_rgb_hwc(raw_output: Any, orig_h: int, orig_w: int, np_mod: Any) -> Any:
    """将 RIFE 输出张量 [1, 3, H_pad, W_pad] 裁回 [orig_h, orig_w, 3] uint8 RGB。"""
    arr = np_mod.asarray(raw_output, dtype=np_mod.float32)
    if arr.ndim == 4:
        arr = arr[0]
    cropped = arr[:, :orig_h, :orig_w]
    hwc = np_mod.transpose(cropped, (1, 2, 0))
    return np_mod.ascontiguousarray(
        np_mod.clip(np_mod.rint(hwc * 255.0), 0.0, 255.0).astype(np_mod.uint8)
    )


def _extract_audio_pcm_stereo(
    av_mod: Any,
    np_mod: Any,
    input_path: Path,
) -> tuple[Any | None, int]:
    """安全提取源 MP4 的立体声 float32 PCM 与采样率（无音轨则返回 None, 0）。"""
    with av_mod.open(str(input_path)) as container:
        if not container.streams.audio:
            return None, 0
        a_stream = container.streams.audio[0]
        rate = int(a_stream.codec_context.sample_rate or 32000)
        resampler = av_mod.audio.resampler.AudioResampler(format="fltp", layout="stereo", rate=rate)
        chunks: list[Any] = []
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = np_mod.asarray(resampled.to_ndarray(), dtype=np_mod.float32)
                if arr.ndim == 1:
                    arr = np_mod.stack([arr, arr], axis=0)
                if arr.shape[1] > 0:
                    chunks.append(arr)
        if not chunks:
            return None, 0
        merged = np_mod.ascontiguousarray(np_mod.concatenate(chunks, axis=1), dtype=np_mod.float32)
        return merged, rate


def _write_audio_track(
    av_mod: Any,
    out_container: Any,
    a_out: Any,
    pcm_fltp: Any,
    rate: int,
) -> None:
    """将立体声 planar float32 PCM 写入已预先注册的输出容器 AAC 音轨。"""
    frame_size = 1024
    total_samples = int(pcm_fltp.shape[1])
    for pos in range(0, total_samples, frame_size):
        chunk = pcm_fltp[:, pos : pos + frame_size]
        if chunk.shape[1] == 0:
            continue
        a_frame = av_mod.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
        a_frame.sample_rate = rate
        a_frame.pts = pos
        a_frame.time_base = Fraction(1, rate)
        for pkt in a_out.encode(a_frame):
            out_container.mux(pkt)
    for pkt in a_out.encode():
        out_container.mux(pkt)


class OnnxRifeService:
    """零 PyTorch ONNX Runtime 视频 2× 插帧服务（RIFE 4.25 Lite，支持错峰 CUDA 加速）。"""

    def __init__(
        self,
        *,
        mock: bool = False,
        hf_token: str | None = None,
    ) -> None:
        self._mock = mock
        self._hf_token = hf_token
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._active_provider: str | None = None

    def cuda_available(self) -> bool:
        """探测当前环境是否具备可用的 ONNX Runtime CUDAExecutionProvider。"""
        if self._mock:
            return False
        try:
            ort = importlib.import_module("onnxruntime")
            providers = list(ort.get_available_providers())
        except (ImportError, OSError, RuntimeError) as exc:
            logger.debug("探测 RIFE ONNX Runtime Providers 失败：%s", exc)
            return False
        import sys

        return (
            "CUDAExecutionProvider" in providers
            and probe_free_vram_gb() is not None
            and (not sys.platform.startswith("linux") or preload_onnx_cuda_libs(ort))
        )

    def _can_use_cuda(self, ort: Any) -> bool:
        import sys

        try:
            providers = list(ort.get_available_providers())
        except (ImportError, OSError, RuntimeError) as exc:
            logger.debug("探测 RIFE ONNX Runtime Providers 失败：%s", exc)
            return False
        if "CUDAExecutionProvider" not in providers:
            return False
        if sys.platform.startswith("linux") and not preload_onnx_cuda_libs(ort):
            return False
        free_gb = probe_free_vram_gb()
        return free_gb is not None and free_gb >= _GPU_MIN_FREE_VRAM_GB

    def _build_session(
        self,
        ort: Any,
        model_path: Path,
        *,
        use_cuda: bool,
    ) -> tuple[Any, str]:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(8, max(1, os.cpu_count() or 4))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if use_cuda:
            try:
                cuda_opts: dict[str, Any] = {"arena_extend_strategy": "kSameAsRequested"}
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=sess_opts,
                    providers=[("CUDAExecutionProvider", cuda_opts)],
                )
                active_providers = list(session.get_providers())
                if active_providers and active_providers[0] == "CUDAExecutionProvider":
                    return session, "CUDAExecutionProvider"
                logger.warning(
                    "RIFE ONNX CUDAExecutionProvider 未生效（实际 providers=%s），已降级至 CPU",
                    active_providers,
                )
            except Exception as exc:
                logger.warning("RIFE ONNX CUDAExecutionProvider 初始化失败，自动回退 CPU：%s", exc)

        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        return session, "CPUExecutionProvider"

    def _get_session_locked(
        self,
        *,
        prefer_gpu: bool = False,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> tuple[Any, str, Path, Any]:
        try:
            ort = importlib.import_module("onnxruntime")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "未安装 onnxruntime：请在 CUDA/Colab 环境中安装 "
                "`onnxruntime-gpu` 或 `onnxruntime` 后重试。"
            ) from exc

        want_cuda = prefer_gpu and self._can_use_cuda(ort)
        target_provider = "CUDAExecutionProvider" if want_cuda else "CPUExecutionProvider"

        model_path = assets.resolve_onnx_weight(
            assets.RIFE_V425_ONNX,
            hf_token=self._hf_token,
            progress=progress,
        )

        if self._session is not None and self._active_provider == target_provider:
            return self._session, target_provider, model_path, ort

        prev_was_cuda = self._active_provider == "CUDAExecutionProvider"
        self._session = None
        self._active_provider = None
        if prev_was_cuda:
            gc.collect()

        dev_label = "GPU" if want_cuda else "CPU"
        if progress is not None:
            progress(f"正在装载 RIFE 4.25 Lite 插帧会话（{dev_label}）…", None)

        session, actual_provider = self._build_session(ort, model_path, use_cuda=want_cuda)
        self._session = session
        self._active_provider = actual_provider
        return session, actual_provider, model_path, ort

    def release(self) -> None:
        with self._lock:
            was_cuda = self._active_provider == "CUDAExecutionProvider"
            self._session = None
            self._active_provider = None
            if was_cuda:
                gc.collect()

    def release_gpu(self) -> None:
        """仅当当前驻留的是 CUDA 会话时释放并立即归还显存。"""
        with self._lock:
            if self._active_provider == "CUDAExecutionProvider":
                self._session = None
                self._active_provider = None
                gc.collect()

    def _interpolate_mock(
        self,
        input_path: Path,
        output_path: Path,
        *,
        factor: int,
        prefer_gpu: bool,
        t0: float,
    ) -> InterpolationResult:
        """MOCK 模式：对可解码视频做相邻帧 0.5 线性插值写入 48fps MP4；占位文件直接封装 48fps。"""
        src_fps = 24
        out_fps = src_fps * factor
        try:
            av_mod = importlib.import_module("av")
            np_mod = importlib.import_module("numpy")
            frames_rgb: list[Any] = []
            with av_mod.open(str(input_path)) as src:
                if src.streams.video:
                    avg = src.streams.video[0].average_rate
                    if avg:
                        src_fps = max(1, round(float(avg)))
                        out_fps = src_fps * factor
                    for frame in src.decode(video=0):
                        frames_rgb.append(frame.to_ndarray(format="rgb24"))
            if len(frames_rgb) >= 2:
                pcm_fltp, audio_rate = _extract_audio_pcm_stereo(av_mod, np_mod, input_path)
                out_pil: list[Image.Image] = []
                for idx in range(len(frames_rgb) - 1):
                    f0 = frames_rgb[idx]
                    f1 = frames_rgb[idx + 1]
                    mid = (
                        (f0.astype(np_mod.float32) * 0.5 + f1.astype(np_mod.float32) * 0.5)
                        .clip(0, 255)
                        .astype(np_mod.uint8)
                    )
                    out_pil.append(Image.fromarray(f0, mode="RGB"))
                    out_pil.append(Image.fromarray(mid, mode="RGB"))
                out_pil.append(Image.fromarray(frames_rgb[-1], mode="RGB"))
                pcm_interleaved = pcm_fltp.T if pcm_fltp is not None else None
                mux_video_and_audio_mp4(
                    out_pil,
                    pcm_interleaved,
                    audio_rate or 32000,
                    output_path,
                    fps=out_fps,
                    allow_mock=True,
                )
                return InterpolationResult(
                    output_path=output_path,
                    source_fps=src_fps,
                    output_fps=out_fps,
                    source_frames=len(frames_rgb),
                    output_frames=len(out_pil),
                    elapsed_s=round(max(time.monotonic() - t0, 0.001), 4),
                    provider="mock_cuda" if prefer_gpu else "mock_cpu",
                )
        except Exception as exc:
            logger.debug("Mock RIFE 回退占位封装：%s", exc)

        placeholder = Image.new("RGB", (320, 192), color=(24, 48, 82))
        mux_video_and_audio_mp4(
            [placeholder, placeholder, placeholder],
            None,
            32000,
            output_path,
            fps=out_fps,
            allow_mock=True,
        )
        return InterpolationResult(
            output_path=output_path,
            source_fps=src_fps,
            output_fps=out_fps,
            source_frames=2,
            output_frames=3,
            elapsed_s=round(max(time.monotonic() - t0, 0.001), 4),
            provider="mock_cuda" if prefer_gpu else "mock_cpu",
        )

    def interpolate_video(
        self,
        input_path: Path,
        output_path: Path,
        *,
        factor: int = 2,
        prefer_gpu: bool = True,
        release_gpu_after: bool = True,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> InterpolationResult:
        """将输入 MP4 视频 2× 插帧（默认 24fps → 48fps），无损保留原始音轨。"""
        if factor != 2:
            raise ValueError("当前仅支持 2× 插帧（24fps → 48fps）。")
        t0 = time.monotonic()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if self._mock:
            return self._interpolate_mock(
                input_path,
                output_path,
                factor=factor,
                prefer_gpu=prefer_gpu,
                t0=t0,
            )

        av_mod = importlib.import_module("av")
        np_mod = importlib.import_module("numpy")
        timestep = np_mod.full((1, 1, 1, 1), 0.5, dtype=np_mod.float32)

        provider = "CPUExecutionProvider"
        src_fps = 24
        out_fps = 48
        src_frames = 0
        out_frames = 0
        tmp_out = output_path.with_suffix(".rife.tmp.mp4")

        try:
            with self._lock:
                session, provider, model_path, ort = self._get_session_locked(
                    prefer_gpu=prefer_gpu,
                    progress=progress,
                )
                in_names = [inp.name for inp in session.get_inputs()]
                name_img0 = in_names[0] if len(in_names) > 0 else "img0"
                name_img1 = in_names[1] if len(in_names) > 1 else "img1"
                name_ts = in_names[2] if len(in_names) > 2 else "timestep"

                pcm_fltp, audio_rate = _extract_audio_pcm_stereo(av_mod, np_mod, input_path)

                with av_mod.open(str(input_path)) as src_container:
                    if not src_container.streams.video:
                        raise ValueError(f"输入文件 '{input_path.name}' 不包含有效视频轨。")
                    v_in = src_container.streams.video[0]
                    width = int(v_in.codec_context.width or 0)
                    height = int(v_in.codec_context.height or 0)
                    if width <= 0 or height <= 0:
                        raise ValueError("无法识别源视频分辨率。")
                    avg = v_in.average_rate
                    src_fps = max(1, round(float(avg))) if avg else 24
                    out_fps = src_fps * factor
                    total_est = int(v_in.frames or 0)

                    with av_mod.open(
                        str(tmp_out),
                        mode="w",
                        format="mp4",
                        options={"movflags": "+faststart"},
                    ) as out_container:
                        v_out = out_container.add_stream("libx264", rate=out_fps)
                        v_out.codec_context.width = width
                        v_out.codec_context.height = height
                        v_out.codec_context.pix_fmt = "yuv420p"
                        v_out.codec_context.options = {"crf": "18", "preset": "veryfast"}
                        # 所有流必须在首次 mux() 之前注册，
                        # 否则 FFmpeg MP4 封装器会报 Cannot rebase to zero time
                        a_out = (
                            out_container.add_stream("aac", rate=audio_rate, layout="stereo")
                            if (pcm_fltp is not None and audio_rate > 0)
                            else None
                        )

                        def _emit_rgb(rgb_arr: Any, pts_idx: int) -> None:
                            vf = av_mod.VideoFrame.from_ndarray(rgb_arr, format="rgb24")
                            vf = vf.reformat(format="yuv420p")
                            vf.pts = pts_idx
                            vf.time_base = Fraction(1, out_fps)
                            for pkt in v_out.encode(vf):
                                out_container.mux(pkt)

                        prev_rgb: Any | None = None
                        prev_tensor: Any | None = None
                        orig_h, orig_w = height, width

                        for frame in src_container.decode(video=0):
                            curr_rgb = frame.to_ndarray(format="rgb24")
                            curr_tensor, orig_h, orig_w = rgb_hwc_to_padded_nchw(curr_rgb, np_mod)
                            src_frames += 1

                            if prev_rgb is not None and prev_tensor is not None:
                                _emit_rgb(prev_rgb, out_frames)
                                out_frames += 1

                                feed = {
                                    name_img0: prev_tensor,
                                    name_img1: curr_tensor,
                                    name_ts: timestep,
                                }
                                try:
                                    outs = session.run(None, feed)
                                except Exception as exc:
                                    if provider != "CUDAExecutionProvider":
                                        raise
                                    logger.warning(
                                        "RIFE ONNX GPU 推理异常，自动降级至 CPU 继续：%s", exc
                                    )
                                    self._session = None
                                    self._active_provider = None
                                    gc.collect()
                                    session, provider = self._build_session(
                                        ort, model_path, use_cuda=False
                                    )
                                    self._session = session
                                    self._active_provider = provider
                                    outs = session.run(None, feed)

                                mid_rgb = cropped_nchw_to_rgb_hwc(outs[0], orig_h, orig_w, np_mod)
                                _emit_rgb(mid_rgb, out_frames)
                                out_frames += 1

                                if (
                                    progress is not None
                                    and total_est > 1
                                    and (src_frames % 12 == 0)
                                ):
                                    progress(
                                        f"RIFE 48fps 插帧中（{src_frames}/{total_est} 帧）…",
                                        min(0.95, src_frames / total_est),
                                    )

                            prev_rgb = curr_rgb
                            prev_tensor = curr_tensor

                        if prev_rgb is not None:
                            _emit_rgb(prev_rgb, out_frames)
                            out_frames += 1

                        for pkt in v_out.encode():
                            out_container.mux(pkt)

                        if a_out is not None and pcm_fltp is not None and audio_rate > 0:
                            _write_audio_track(av_mod, out_container, a_out, pcm_fltp, audio_rate)

            if src_frames < 2:
                raise ValueError("源视频有效帧数少于 2 帧，无法执行 2× 插帧。")
            os.replace(tmp_out, output_path)
        finally:
            if tmp_out.exists():
                with suppress(OSError):
                    tmp_out.unlink()
            if release_gpu_after:
                self.release_gpu()

        elapsed_s = round(time.monotonic() - t0, 4)
        logger.info(
            "ONNX RIFE 2× 插帧完成（%d→%d 帧，%d→%dfps，耗时 %.2fs，provider=%s）",
            src_frames,
            out_frames,
            src_fps,
            out_fps,
            elapsed_s,
            provider,
        )
        return InterpolationResult(
            output_path=output_path,
            source_fps=src_fps,
            output_fps=out_fps,
            source_frames=src_frames,
            output_frames=out_frames,
            elapsed_s=elapsed_s,
            provider=provider,
        )
