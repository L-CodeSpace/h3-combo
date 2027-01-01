"""零 PyTorch ONNX Runtime 透明通道 PNG 抠图服务（BEN2 / BiRefNet，支持错峰 GPU 加速）。"""

from __future__ import annotations

import ctypes
import gc
import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFilter, ImageOps
from PIL.PngImagePlugin import PngInfo

from h3_combo import tela_assets as assets

logger = logging.getLogger(__name__)

MattingModelId = Literal["ben2", "birefnet"]

_MODEL_WEIGHTS: dict[MattingModelId, assets.Weight] = {
    "ben2": assets.BEN2_ONNX,
    "birefnet": assets.BIREFNET_MATTING_ONNX,
}

# 启用 ONNX CUDAExecutionProvider 所需的最低空闲显存安全阈值（GiB）
_GPU_MIN_FREE_VRAM_GB: dict[MattingModelId, float] = {
    "ben2": 2.0,
    "birefnet": 3.2,
}

_INPUT_SIZE = (1024, 1024)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_CUDA_PRELOAD_LOCK = threading.Lock()
_CUDA_PRELOAD_DONE = False
_CUDNN_READY = False

# 按依赖顺序预加载宿主机预装的 CUDA 13/12 与 cuDNN 9 共享库，
# 使隔离的 uv venv 内的 onnxruntime-gpu 无需重复下载 1.6GB nvidia-* wheel 即可启用 CUDA EP。
_CUDA_SO_ORDER: tuple[str, ...] = (
    # CUDA 13 (Colab 2026 / onnxruntime-gpu >= 1.30)
    "libnvJitLink.so.13",
    "libcudart.so.13",
    "libcublasLt.so.13",
    "libcublas.so.13",
    "libcufft.so.12",
    "libnvrtc.so.13",
    # CUDA 12 fallback
    "libnvJitLink.so.12",
    "libcudart.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcufft.so.11",
    "libnvrtc.so.12",
    # Shared across CUDA 12 & 13
    "libcurand.so.10",
    "libcudnn.so.9",
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_adv.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_heuristic.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
    "libcudnn_engines_precompiled.so.9",
)


def _discover_cuda_lib_dirs() -> list[Path]:
    """发现 Linux 宿主机（如 Google Colab）及 venv 中预装的 CUDA / cuDNN 共享库目录。"""
    candidates: list[Path] = []
    for raw in (
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-13/lib64",
        "/usr/local/cuda-13.4/lib64",
        "/usr/local/cuda-13.1/lib64",
        "/usr/local/cuda-13.0/lib64",
        "/usr/local/cuda-12/lib64",
        "/usr/local/cuda-12.8/lib64",
        "/usr/local/cuda-12.6/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ):
        p = Path(raw)
        if p.is_dir():
            candidates.append(p)
    for sub in sorted(Path("/usr/local").glob("cuda-*/targets/x86_64-linux/lib")):
        if sub.is_dir():
            candidates.append(sub)
    for base in (Path("/usr/local/lib"), Path("/usr/lib"), Path(sys.prefix) / "lib"):
        if not base.is_dir():
            continue
        for sub in sorted(base.glob("python*/dist-packages/nvidia/*/lib")):
            if sub.is_dir():
                candidates.append(sub)
        for sub in sorted(base.glob("python*/site-packages/nvidia/*/lib")):
            if sub.is_dir():
                candidates.append(sub)
    seen: set[Path] = set()
    ordered: list[Path] = []
    for d in candidates:
        resolved = d.resolve()
        if resolved not in seen:
            seen.add(resolved)
            ordered.append(resolved)
    return ordered


def preload_onnx_cuda_libs(ort: Any | None = None) -> bool:
    """预加载系统/venv 中的 CUDA 12 + cuDNN 9 共享库，返回 cuDNN 9 是否就绪。"""
    global _CUDA_PRELOAD_DONE, _CUDNN_READY
    if not sys.platform.startswith("linux"):
        return False
    if _CUDA_PRELOAD_DONE:
        return _CUDNN_READY

    with _CUDA_PRELOAD_LOCK:
        if _CUDA_PRELOAD_DONE:
            return _CUDNN_READY
        if ort is not None and hasattr(ort, "preload_dlls"):
            with suppress(Exception):
                ort.preload_dlls(cuda=True, cudnn=True)

        lib_dirs = _discover_cuda_lib_dirs()
        loaded: list[str] = []
        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
        for soname in _CUDA_SO_ORDER:
            found = False
            try:
                ctypes.CDLL(soname, mode=rtld_global)
                loaded.append(soname)
                found = True
            except OSError:
                pass
            if found:
                continue
            for d in lib_dirs:
                cand = d / soname
                if cand.is_file():
                    try:
                        ctypes.CDLL(str(cand), mode=rtld_global)
                        loaded.append(f"{soname}@{d}")
                        break
                    except OSError:
                        continue

        loaded_names = [x.split("@")[0] for x in loaded]
        has_cudnn = any(name == "libcudnn.so.9" for name in loaded_names)
        has_cudart = any(name.startswith("libcudart.so.") for name in loaded_names)
        has_cublas = any(name.startswith("libcublas.so.") for name in loaded_names)
        _CUDNN_READY = has_cudnn and has_cudart and has_cublas
        _CUDA_PRELOAD_DONE = True
        logger.info(
            "ONNX CUDA 共享库探测完成（ready=%s，已加载=%s）",
            _CUDNN_READY,
            loaded_names,
        )
        return _CUDNN_READY


@dataclass(frozen=True)
class MattingResult:
    """单次 ONNX 透明通道抠图的产出路径与耗时指标。"""

    output_path: Path
    model: MattingModelId
    elapsed_s: float
    provider: str


def probe_free_vram_gb() -> float | None:
    """零 PyTorch 探测 0 号 GPU 当前剩余空闲显存（GiB），无显卡或失败返回 None。"""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        free_mib = float(first)
        return max(0.0, free_mib / 1024.0)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.debug("探测 GPU 空闲显存失败：%s", exc)
        return None


def _preserve_png_metadata(src_img: Image.Image, *, model: MattingModelId) -> PngInfo | None:
    """继承原 PNG 中的 h3_combo_params JSON 元数据并标注抠图引擎。"""
    raw = src_img.info.get("h3_combo_params")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    parsed["transparent"] = True
    parsed["matting_model"] = model
    info = PngInfo()
    info.add_text("h3_combo_params", json.dumps(parsed, ensure_ascii=False))
    return info


def _mock_alpha_matte(size: tuple[int, int]) -> Image.Image:
    """MOCK 测试环境下的轻量柔边椭圆 Alpha 通道，不依赖 onnxruntime / numpy。"""
    w, h = size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    mx, my = max(4, w // 8), max(4, h // 8)
    draw.ellipse([mx, my, w - mx, h - my], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(radius=max(1.0, min(w, h) * 0.02)))


def _preprocess_rgb_nchw(rgb_img: Image.Image, np_mod: Any) -> Any:
    """将 RGB PIL 图像缩放至 1024×1024 并做 ImageNet float32 NCHW 归一化。"""
    resized = rgb_img.resize(_INPUT_SIZE, Image.Resampling.LANCZOS)
    arr = np_mod.asarray(resized, dtype=np_mod.float32) * (1.0 / 255.0)
    mean = np_mod.asarray(_IMAGENET_MEAN, dtype=np_mod.float32)
    std = np_mod.asarray(_IMAGENET_STD, dtype=np_mod.float32)
    arr = (arr - mean) / std
    # HWC -> NCHW [1, 3, 1024, 1024]
    nchw = np_mod.transpose(arr, (2, 0, 1))[None, ...]
    return np_mod.ascontiguousarray(nchw, dtype=np_mod.float32)


def _postprocess_alpha_mask(
    raw_output: Any,
    *,
    model: MattingModelId,
    target_size: tuple[int, int],
    np_mod: Any,
) -> Image.Image:
    """将模型输出张量规范为 [0, 255] 单通道 Alpha 蒙版并还原至原图尺寸。"""
    arr = np_mod.asarray(raw_output, dtype=np_mod.float32)
    arr = np_mod.squeeze(arr)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"ONNX 抠图输出维度异常：{arr.shape}")

    min_v = float(arr.min())
    max_v = float(arr.max())
    # BiRefNet 输出 logits，必须过 sigmoid；BEN2 已内置 sigmoid，若超出 [0,1] 区间亦自动兜底。
    if model == "birefnet" or min_v < -0.05 or max_v > 1.05:
        clipped = np_mod.clip(arr, -60.0, 60.0)
        prob = 1.0 / (1.0 + np_mod.exp(-clipped))
    else:
        prob = np_mod.clip(arr, 0.0, 1.0)

    alpha_u8 = np_mod.clip(np_mod.rint(prob * 255.0), 0.0, 255.0).astype(np_mod.uint8)
    mask = Image.fromarray(alpha_u8, mode="L")
    if mask.size != target_size:
        mask = mask.resize(target_size, Image.Resampling.BILINEAR)
    return mask


class OnnxMattingService:
    """零 PyTorch ONNX Runtime 抠图服务：默认 CPU 零抢占，显存空闲/热停泊时自动 CUDA 提速 30×。"""

    def __init__(
        self,
        *,
        mock: bool = False,
        hf_token: str | None = None,
    ) -> None:
        self._mock = mock
        self._hf_token = hf_token
        self._lock = threading.Lock()
        self._active_model: MattingModelId | None = None
        self._active_provider: str | None = None
        self._session: Any | None = None

    def cuda_available(self) -> bool:
        """探测当前环境是否具备可用的 ONNX Runtime CUDAExecutionProvider。"""
        if self._mock:
            return False
        try:
            ort = importlib.import_module("onnxruntime")
            providers = list(ort.get_available_providers())
        except (ImportError, OSError, RuntimeError) as exc:
            logger.debug("探测 ONNX Runtime Providers 失败：%s", exc)
            return False
        return (
            "CUDAExecutionProvider" in providers
            and probe_free_vram_gb() is not None
            and (not sys.platform.startswith("linux") or preload_onnx_cuda_libs(ort))
        )

    def _can_use_cuda(self, ort: Any, model: MattingModelId) -> bool:
        try:
            providers = list(ort.get_available_providers())
        except (ImportError, OSError, RuntimeError) as exc:
            logger.debug("探测 ONNX Runtime Providers 失败：%s", exc)
            return False
        if "CUDAExecutionProvider" not in providers:
            return False
        if sys.platform.startswith("linux") and not preload_onnx_cuda_libs(ort):
            return False
        free_gb = probe_free_vram_gb()
        if free_gb is None:
            return False
        min_need = _GPU_MIN_FREE_VRAM_GB[model]
        return free_gb >= min_need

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
                # 仅传 CUDAExecutionProvider 以获取真实的初始化失败原因，再由 except 明确降级 CPU
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=sess_opts,
                    providers=[("CUDAExecutionProvider", cuda_opts)],
                )
                active_providers = list(session.get_providers())
                if active_providers and active_providers[0] == "CUDAExecutionProvider":
                    return session, "CUDAExecutionProvider"
                logger.warning(
                    "ONNX CUDAExecutionProvider 未生效（实际 providers=%s），已降级至 CPU",
                    active_providers,
                )
            except Exception as exc:
                logger.warning("ONNX CUDAExecutionProvider 初始化失败，自动回退 CPU：%s", exc)

        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        return session, "CPUExecutionProvider"

    def _get_session_locked(
        self,
        model: MattingModelId,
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

        want_cuda = prefer_gpu and self._can_use_cuda(ort, model)
        target_provider = "CUDAExecutionProvider" if want_cuda else "CPUExecutionProvider"

        weight = _MODEL_WEIGHTS[model]
        model_path = assets.resolve_onnx_weight(
            weight,
            hf_token=self._hf_token,
            progress=progress,
        )

        if (
            self._session is not None
            and self._active_model == model
            and self._active_provider == target_provider
        ):
            return self._session, target_provider, model_path, ort

        # 切换模型或设备时先释放旧会话，避免同时占两份权重或残留显存
        prev_was_cuda = self._active_provider == "CUDAExecutionProvider"
        self._session = None
        self._active_model = None
        self._active_provider = None
        if prev_was_cuda:
            gc.collect()

        dev_label = "GPU" if want_cuda else "CPU"
        if progress is not None:
            progress(f"正在装载 ONNX 抠图会话（{model.upper()} · {dev_label}）…", None)

        session, actual_provider = self._build_session(ort, model_path, use_cuda=want_cuda)
        self._session = session
        self._active_model = model
        self._active_provider = actual_provider
        return session, actual_provider, model_path, ort

    def release(self) -> None:
        with self._lock:
            was_cuda = self._active_provider == "CUDAExecutionProvider"
            self._session = None
            self._active_model = None
            self._active_provider = None
            if was_cuda:
                gc.collect()

    def release_gpu(self) -> None:
        """仅当当前驻留的是 CUDA 会话时释放并立即归还显存，保留 CPU 会话免重装。"""
        with self._lock:
            if self._active_provider == "CUDAExecutionProvider":
                self._session = None
                self._active_model = None
                self._active_provider = None
                gc.collect()

    def remove_background(
        self,
        input_path: Path,
        output_path: Path,
        *,
        model: MattingModelId = "ben2",
        prefer_gpu: bool = False,
        release_gpu_after: bool = False,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> MattingResult:
        """对单张图片执行透明通道抠图，输出 32-bit RGBA PNG（显存安全时自动 GPU 提速）。"""
        t0 = time.monotonic()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(input_path) as opened:
            pnginfo = _preserve_png_metadata(opened, model=model)
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
            orig_size = rgb.size

        if self._mock:
            mask = _mock_alpha_matte(orig_size)
            rgba = rgb.convert("RGBA")
            rgba.putalpha(mask)
            rgba.save(output_path, format="PNG", pnginfo=pnginfo)
            return MattingResult(
                output_path=output_path,
                model=model,
                elapsed_s=round(max(time.monotonic() - t0, 0.001), 4),
                provider="mock_cuda" if prefer_gpu else "mock_cpu",
            )

        np_mod = importlib.import_module("numpy")
        inp_tensor = _preprocess_rgb_nchw(rgb, np_mod)

        provider = "CPUExecutionProvider"
        outputs: Any = None
        try:
            with self._lock:
                session, provider, model_path, ort = self._get_session_locked(
                    model,
                    prefer_gpu=prefer_gpu,
                    progress=progress,
                )
                dev_label = "GPU" if provider == "CUDAExecutionProvider" else "CPU"
                if progress is not None:
                    progress(f"正在 ONNX 透明抠图（{model.upper()} · {dev_label}）…", None)
                input_name = session.get_inputs()[0].name
                try:
                    outputs = session.run(None, {input_name: inp_tensor})
                except Exception as exc:
                    if provider != "CUDAExecutionProvider":
                        raise
                    logger.warning("ONNX GPU 推理异常，自动降级为 CPU 重试：%s", exc)
                    self._session = None
                    self._active_model = None
                    self._active_provider = None
                    gc.collect()
                    session, provider = self._build_session(ort, model_path, use_cuda=False)
                    self._session = session
                    self._active_model = model
                    self._active_provider = provider
                    if progress is not None:
                        progress(f"GPU 抠图回退至 CPU（{model.upper()}）…", None)
                    outputs = session.run(None, {session.get_inputs()[0].name: inp_tensor})
        finally:
            if release_gpu_after:
                self.release_gpu()

        if not outputs:
            raise RuntimeError(f"ONNX 抠图模型 {model} 未返回有效输出张量。")
        mask = _postprocess_alpha_mask(
            outputs[0],
            model=model,
            target_size=orig_size,
            np_mod=np_mod,
        )
        rgba = rgb.convert("RGBA")
        rgba.putalpha(mask)
        rgba.save(output_path, format="PNG", pnginfo=pnginfo)

        elapsed_s = round(time.monotonic() - t0, 4)
        logger.info(
            "ONNX 透明抠图完成（model=%s，size=%dx%d，耗时 %.2fs，provider=%s）",
            model,
            orig_size[0],
            orig_size[1],
            elapsed_s,
            provider,
        )
        return MattingResult(
            output_path=output_path,
            model=model,
            elapsed_s=elapsed_s,
            provider=provider,
        )
