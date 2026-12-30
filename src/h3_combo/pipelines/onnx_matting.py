"""零 PyTorch ONNX Runtime 透明通道 PNG 抠图服务（BEN2 极速 / BiRefNet Matting 精细）。"""

from __future__ import annotations

import importlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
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

_INPUT_SIZE = (1024, 1024)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class MattingResult:
    """单次 ONNX 透明通道抠图的产出路径与耗时指标。"""

    output_path: Path
    model: MattingModelId
    elapsed_s: float
    provider: str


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
    """纯 ONNX Runtime CPU 抠图服务：惰性单会话驻留、零 PyTorch、零显存占用。"""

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
        self._session: Any | None = None

    def _get_session_locked(
        self,
        model: MattingModelId,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> Any:
        if self._session is not None and self._active_model == model:
            return self._session

        # 切换模型时先释放旧会话，避免在内存中同时保留两份 ONNX 权重
        self._session = None
        self._active_model = None

        weight = _MODEL_WEIGHTS[model]
        model_path = assets.resolve_onnx_weight(
            weight,
            hf_token=self._hf_token,
            progress=progress,
        )
        try:
            ort = importlib.import_module("onnxruntime")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "未安装 onnxruntime：请在 CUDA/Colab 环境中安装 `onnxruntime>=1.22.0` 后重试。"
            ) from exc

        if progress is not None:
            progress(f"正在装载 ONNX 抠图会话（{model.upper()} · CPU）…", None)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(8, max(1, os.cpu_count() or 4))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._session = session
        self._active_model = model
        return session

    def release(self) -> None:
        with self._lock:
            self._session = None
            self._active_model = None

    def remove_background(
        self,
        input_path: Path,
        output_path: Path,
        *,
        model: MattingModelId = "ben2",
        progress: Callable[[str, float | None], None] | None = None,
    ) -> MattingResult:
        """对单张图片执行透明通道抠图，输出 32-bit RGBA PNG（不触碰 GPU 显存）。"""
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
                provider="mock_cpu",
            )

        np_mod = importlib.import_module("numpy")
        inp_tensor = _preprocess_rgb_nchw(rgb, np_mod)

        with self._lock:
            session = self._get_session_locked(model, progress=progress)
            if progress is not None:
                progress(f"正在 ONNX 透明抠图（{model.upper()} · CPU）…", None)
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: inp_tensor})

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
            "ONNX 透明抠图完成（model=%s，size=%dx%d，耗时 %.2fs，provider=CPUExecutionProvider）",
            model,
            orig_size[0],
            orig_size[1],
            elapsed_s,
        )
        return MattingResult(
            output_path=output_path,
            model=model,
            elapsed_s=elapsed_s,
            provider="CPUExecutionProvider",
        )
