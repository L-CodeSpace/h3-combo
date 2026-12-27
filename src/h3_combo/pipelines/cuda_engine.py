from __future__ import annotations

import contextlib
import gc
import importlib
import inspect
import json
import logging
import math
import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from h3_combo.acceleration import (
    AccelerationConfig,
    OffloadEngine,
    apply_attention_backend,
    apply_cache_and_compile,
    apply_offload_engine,
    build_quantization_config,
    configure_cuda_global_flags,
    resolve_acceleration_plan,
)
from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    ComponentKind,
    FeatureId,
    QuantMode,
    ResolvedComponentSource,
    StorageTier,
    resolve_component_source,
)
from h3_combo.config import AppSettings, HardwareProfile
from h3_combo.pipelines.hf_progress import (
    DownloadCancelledError,
    download_hf_component_with_progress,
)
from h3_combo.pipelines.media_io import (
    align_dimension,
    align_h3_num_frames,
    load_rgb_image,
    mux_video_and_audio_mp4,
    save_thumbnail_webp,
)
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker
from h3_combo.scheduler.manager import ModelManager
from h3_combo.scheduler.queue import JobContext, JobStage, ProgressReporter

logger = logging.getLogger(__name__)


def build_rule_enhanced_prompt(prompt: str, mode: str, language: str = "auto") -> str:
    """在 PE 模型未载入或 Mock 模式下，按 H3 最佳实践生成结构化电影级扩写提示词。"""
    cleaned = prompt.strip()
    if not cleaned:
        return ""
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in cleaned)
    use_zh = language == "zh" or (language == "auto" and has_cjk)

    if mode == "image_edit":
        if use_zh:
            return (
                f"{cleaned}。保持原图主体身份、面部结构与关键构图一致，"
                "边缘融合自然无痕迹，全局光影与材质反射协调统一，超清细节。"
            )
        return (
            f"{cleaned}. Preserve subject identity, composition, and natural "
            "edge blending with consistent lighting, realistic textures, ultra-detailed."
        )
    if mode == "video_edit":
        if use_zh:
            return (
                f"{cleaned}。保持参考主体外观与动作连贯，电影级稳定运镜与自然景深过渡，"
                "同步匹配真实环境立体声与清晰声画对齐。"
            )
        return (
            f"{cleaned}. Maintain consistent subject identity and fluid motion, "
            "cinematic camera movement, natural depth of field, synchronized stereo ambience."
        )
    if mode == "video_gen":
        if use_zh:
            return (
                f"{cleaned}。电影级 24fps 实拍质感，缓慢平稳推进运镜，体积光与细腻皮肤/材质细节，"
                "自然物理动态，同步呈现层次丰富的 32kHz 立体声环境音效。"
            )
        return (
            f"{cleaned}. Cinematic 24fps film look, smooth camera tracking, "
            "volumetric lighting, realistic physics and micro-textures, "
            "rich synchronized 32kHz stereo ambient audio."
        )
    if use_zh:
        return (
            f"{cleaned}。电影级商业摄影质感，柔和主光与立体轮廓光，构图平衡，"
            "超高分辨率细腻材质纹理，自然景深与真实色彩层次。"
        )
    return (
        f"{cleaned}. Editorial photography, balanced composition, soft key light "
        "with subtle rim lighting, crisp micro-textures, natural depth of field, rich color."
    )


_PICTURE_TAG_RE = re.compile(r"<Picture\s+(\d+)>", re.IGNORECASE)


def _rewrite_picture_tags_for_flux3(text: str) -> str:
    """将统一工作台的 <Picture N>（1 起始）映射为 FLUX.3 的 <ref_image_{N-1}>（0 起始）。"""

    def _repl(match: re.Match[str]) -> str:
        idx = max(0, int(match.group(1)) - 1)
        return f"<ref_image_{idx}>"

    return _PICTURE_TAG_RE.sub(_repl, text)


def compile_qwen21_prompt(
    prompt: str,
    *,
    transparent_background: bool = False,
    qwen_layer_mode: str = "none",
    poster_text: str = "",
) -> str:
    """按 Qwen-Image 2.1 官方最佳实践拼接原生透明通道 RGBA 与精准文字海报提示词。"""
    parts: list[str] = []
    cleaned = prompt.strip()
    is_rgba = transparent_background or qwen_layer_mode in ("rgba_generate", "extract_subject")
    if is_rgba:
        parts.append("This is an RGBA image with transparency.")
    if qwen_layer_mode == "extract_subject":
        parts.append("Extract the main subject cleanly into an isolated transparent layer.")
    if cleaned:
        parts.append(cleaned)
    if poster_text.strip():
        parts.append(f'Render the exact crisp legible text "{poster_text.strip()}" clearly.')
    if is_rgba:
        parts.append("The image has alpha channel and the background is completely transparent.")
    return " ".join(parts).strip()


def compile_flux3_layout_prompt(
    prompt: str,
    bounding_boxes: Sequence[dict[str, Any]],
) -> str:
    """将 FLUX.3 0~1000 坐标框数组序列化为标准结构化布局与局部编辑指令。"""
    base_prompt = _rewrite_picture_tags_for_flux3(prompt.strip())
    if not bounding_boxes:
        return base_prompt

    blocks: list[dict[str, Any]] = []
    for idx, box in enumerate(bounding_boxes):
        action = str(box.get("action", "place"))
        region_id = str(box.get("id") or f"region_{idx + 1}")
        raw_bbox = [int(v) for v in box.get("bbox", (0, 0, 1000, 1000))]
        raw_src = box.get("source_bbox")
        desc = _rewrite_picture_tags_for_flux3(str(box.get("description", "")).strip())
        ref_idx = box.get("ref_image_index")
        if isinstance(ref_idx, int) and ref_idx >= 1:
            ref_token = f"<ref_image_{ref_idx - 1}>"
            if ref_token not in desc:
                desc = f"{ref_token} {desc}".strip()

        entry: dict[str, Any] = {"id": region_id}
        if action == "remove":
            entry["sourceBox"] = raw_bbox
            entry["targetBox"] = None
            entry["description"] = desc or "remove object cleanly and fill background naturally"
        elif action == "move":
            entry["sourceBox"] = [int(v) for v in raw_src] if raw_src else raw_bbox
            entry["targetBox"] = raw_bbox
            entry["description"] = desc or "move element to targetBox while keeping identity"
        elif action == "edit":
            entry["sourceBox"] = raw_bbox
            entry["targetBox"] = raw_bbox
            entry["description"] = desc or "edit region cleanly"
        else:
            entry["targetBox"] = raw_bbox
            entry["description"] = desc
        blocks.append(entry)

    layout_json = json.dumps(blocks, ensure_ascii=False)
    return f"{base_prompt} {layout_json}".strip()


def _filter_supported_pipe_kwargs(pipe: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """按目标 Diffusers 流水线的实际签名过滤不支持的关键字参数，防止跨版本 TypeError。"""
    # 1. ModularPipeline：优先按 pipe.input_names 过滤（保留 output 控制字段）
    input_names = getattr(pipe, "input_names", None)
    if isinstance(input_names, (set, list, tuple, frozenset)) and input_names:
        allowed = set(input_names) | {"output", "callback_on_step_end"}
        dropped = [k for k in kwargs if k not in allowed]
        if dropped:
            logger.debug(
                "已为 %s 自动过滤不支持的参数：%s",
                type(pipe).__name__,
                ", ".join(dropped),
            )
            return {k: v for k, v in kwargs.items() if k in allowed}
        return kwargs

    # 2. 标准 DiffusionPipeline（如 QwenImage21Pipeline）：按 __call__ 签名过滤
    if not callable(pipe):
        return kwargs
    try:
        params = inspect.signature(pipe).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    allowed_sig = set(params.keys())
    dropped_sig = [k for k in kwargs if k not in allowed_sig]
    if dropped_sig:
        logger.debug(
            "已为 %s 自动过滤不支持的参数：%s",
            type(pipe).__name__,
            ", ".join(dropped_sig),
        )
        return {k: v for k, v in kwargs.items() if k in allowed_sig}
    return kwargs


def _wrap_raw_fp8_modules(model: Any, compute_dtype: Any) -> int:
    """将 Unsloth 预转换的裸 FP8（float8_e4m3fn / float8_e5m2）线性层包装为按层实时转换模块。

    Unsloth 的 `text_encoder-FP8.safetensors` 采用 `diffusers_layerwise` 格式：权重以原生
    `torch.float8_e4m3fn` 存储（无 TorchAO scale 子类元数据），前向时需按层临时转成
    `compute_dtype`（通常为 `bfloat16`）再执行 `F.linear`。本包装器保持权重常驻 FP8
    （显存/内存减半），并完全兼容 `accelerate` 的 `enable_model_cpu_offload` 与 `.to(device)`。
    """
    if compute_dtype is None or not hasattr(model, "named_children"):
        return 0
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    f_mod = torch_mod.nn.functional

    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch_mod, "float8_e4m3fn", None),
            getattr(torch_mod, "float8_e5m2", None),
        )
        if dt is not None
    )
    if not fp8_dtypes:
        return 0

    class _FP8WeightCastLinear(nn_mod.Linear):  # type: ignore[misc, name-defined]
        _h3_fp8_cast_wrapped = True

        def __init__(self, orig: Any, fallback_dtype: Any) -> None:
            nn_mod.Module.__init__(self)
            self.in_features = orig.in_features
            self.out_features = orig.out_features
            self.weight = orig.weight
            self.bias = orig.bias
            self._h3_compute_dtype = fallback_dtype

        def forward(self, x: Any) -> Any:
            target_dtype = (
                x.dtype
                if (hasattr(x, "is_floating_point") and x.is_floating_point())
                else self._h3_compute_dtype
            )
            weight = self.weight
            if weight.dtype != target_dtype:
                weight = weight.to(dtype=target_dtype)
            bias = self.bias
            if bias is not None and bias.dtype != target_dtype:
                bias = bias.to(dtype=target_dtype)
            return f_mod.linear(x, weight, bias)

    wrapped = 0

    def _visit(parent: Any) -> None:
        nonlocal wrapped
        for child_name, child in list(parent.named_children()):
            weight = getattr(child, "weight", None)
            if (
                weight is not None
                and not getattr(child, "_h3_fp8_cast_wrapped", False)
                and type(weight.data) is torch_mod.Tensor
                and weight.dtype in fp8_dtypes
            ):
                if isinstance(child, nn_mod.Linear):
                    setattr(parent, child_name, _FP8WeightCastLinear(child, compute_dtype))
                    wrapped += 1
                    continue
                child.weight = nn_mod.Parameter(
                    weight.data.to(dtype=compute_dtype),
                    requires_grad=False,
                )
                wrapped += 1
            _visit(child)

    _visit(model)
    return wrapped


def _resolve_direct_diffusers_class(
    diffusers_mod: Any,
    hf_hub: Any,
    *,
    repo_id: str,
    subfolder: str | None,
    cache_dir: Path,
    token: str | None,
) -> Any | None:
    """读取子目录 config.json 的 _class_name 直接解析内置 Diffusers 模型类。

    绕过 `diffusers.AutoModel.from_pretrained` 在解析含 3 元组规范的 ModularPipeline
    `model_index.json`（如 `MiniMaxAI/MiniMax-H3` 的 `vae`/`transformer`/`transformer_ref`）时
    触发的 `ValueError: too many values to unpack (expected 2)`。
    若存在 `auto_map` 自定义代码则返回 None，交由 `AutoModel` 走 `trust_remote_code=True`。
    """
    cfg_filename = f"{subfolder.rstrip('/')}/config.json" if subfolder else "config.json"
    try:
        cfg_path = hf_hub.hf_hub_download(
            repo_id=repo_id,
            filename=cfg_filename,
            cache_dir=str(cache_dir),
            token=token,
        )
        cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(cfg_dict, dict) or "auto_map" in cfg_dict:
        return None
    cls_name = str(cfg_dict.get("_class_name", "")).strip()
    if not cls_name:
        return None
    return getattr(diffusers_mod, cls_name, None)


_CONVROT_HADAMARD_CACHE: dict[tuple[int, str, Any], Any] = {}


def _get_convrot_hadamard(torch_mod: Any, size: int, device: Any, dtype: Any) -> Any:
    """构造与 ComfyUI / MiniMax-H3-Pruned 完全一致的正交对称 4 阶幂 Hadamard 矩阵。"""
    key = (size, str(device), dtype)
    cached = _CONVROT_HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or round(math.log(size, 4)) != math.log(size, 4):
        msg = f"ConvRot Hadamard 分组大小必须为 4 的整数次幂，收到 {size}"
        raise ValueError(msg)
    seed = torch_mod.tensor(
        [
            [1, 1, 1, -1],
            [1, 1, -1, 1],
            [1, -1, 1, 1],
            [-1, 1, 1, 1],
        ],
        dtype=dtype,
        device=device,
    )
    matrix = seed
    width = 4
    while width < size:
        matrix = torch_mod.kron(matrix, seed)
        width *= 4
    normalized = matrix / (size**0.5)
    _CONVROT_HADAMARD_CACHE[key] = normalized
    return normalized


def _patch_pruned_curve_adaln(
    model: Any,
    *,
    curve_grid: int,
    curve_dim: int,
    adaln_out_dtype: Any,
) -> int:
    """将 MiniMax-H3-Image 空壳模型原地适配为 Unsloth AdaLN-Pruned（curve 查表）结构。

    Pruned 权重用 `[curve_grid, curve_dim]` 查表替代 `time_proj + time_embedder`，且查表值已包含
    `silu` 变换，因此各 block 的 `adaln_proj` 与 `norm_out` 不再额外施加 `F.silu`。
    """
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn

    class _PrunedCurveTimeEmbedder(nn_mod.Module):  # type: ignore[misc, name-defined]
        def __init__(self, table_size: int, adaln_rank: int) -> None:
            super().__init__()
            self.register_buffer(
                "table",
                torch_mod.zeros(table_size, adaln_rank, dtype=torch_mod.float32),
                persistent=True,
            )

        @property
        def linear_1(self) -> SimpleNamespace:
            return SimpleNamespace(weight=self.table)

        def forward(self, timestep: Any) -> Any:
            table = self.table
            steps = table.shape[0] - 1
            position = timestep.to(table.dtype).flatten().clamp(0.0, 1.0) * steps
            lower = position.long().clamp(max=steps - 1)
            weight = (position - lower.to(table.dtype)).unsqueeze(-1)
            return torch_mod.lerp(
                table.index_select(0, lower),
                table.index_select(0, lower + 1),
                weight,
            )

    class _PrunedAdaLNModulation(nn_mod.Module):  # type: ignore[misc, name-defined]
        def __init__(self, orig: Any, out_dtype: Any) -> None:
            super().__init__()
            self.hidden_size = orig.hidden_size
            self.linear = orig.linear
            self._out_dtype = out_dtype

        def forward(self, temb: Any) -> tuple[Any, ...]:
            proj_dtype = self.linear.weight.dtype
            out = self.linear(temb.to(proj_dtype))
            if self._out_dtype is not None and out.dtype != self._out_dtype:
                out = out.to(self._out_dtype)
            out = out.view(-1, 6 * self.hidden_size)
            return tuple(out.chunk(6, dim=-1))

    class _PrunedAdaLNOut(nn_mod.Module):  # type: ignore[misc, name-defined]
        def __init__(self, orig: Any) -> None:
            super().__init__()
            self.norm = orig.norm
            self.linear = orig.linear

        def forward(self, hidden_states: Any, temb: Any, timestep_indices: Any) -> Any:
            proj_dtype = self.linear.weight.dtype
            proj = self.linear(temb.to(proj_dtype)).to(hidden_states.dtype)
            shift, scale = proj.chunk(2, dim=-1)
            normed = self.norm(hidden_states)
            return normed * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
                0, timestep_indices
            )

    patched = 0
    if hasattr(model, "time_proj"):
        model.time_proj = nn_mod.Identity()
    if hasattr(model, "time_embedder"):
        model.time_embedder = _PrunedCurveTimeEmbedder(curve_grid, curve_dim)
        patched += 1
    blocks = getattr(model, "transformer_blocks", None)
    if blocks is not None:
        for block in blocks:
            orig_mod = getattr(block, "adaln_proj", None)
            if orig_mod is not None and hasattr(orig_mod, "linear"):
                block.adaln_proj = _PrunedAdaLNModulation(orig_mod, adaln_out_dtype)
                patched += 1
    orig_out = getattr(model, "norm_out", None)
    if orig_out is not None and hasattr(orig_out, "linear") and hasattr(orig_out, "norm"):
        model.norm_out = _PrunedAdaLNOut(orig_out)
        patched += 1
    return patched


def _wrap_convrot_hadamard_linears(
    model: Any,
    target_fqns: set[str],
    group_size: int,
) -> int:
    """为 Unsloth INT8-ConvRot 权重中已旋转权重的线性层挂载输入端 Hadamard 旋转包装器。"""
    if not target_fqns or group_size <= 0 or not hasattr(model, "named_children"):
        return 0
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    f_mod = torch_mod.nn.functional

    class _ConvRotHadamardLinear(nn_mod.Linear):  # type: ignore[misc, name-defined]
        _h3_convrot_wrapped = True

        def __init__(self, orig: Any, grp_size: int) -> None:
            nn_mod.Module.__init__(self)
            self.in_features = orig.in_features
            self.out_features = orig.out_features
            self.weight = orig.weight
            self.bias = orig.bias
            self._convrot_group_size = grp_size

        def forward(self, x: Any) -> Any:
            shape = x.shape
            grp = self._convrot_group_size
            mat = _get_convrot_hadamard(torch_mod, grp, x.device, x.dtype)
            rotated = torch_mod.matmul(x.reshape(-1, shape[-1] // grp, grp), mat).reshape(shape)
            return f_mod.linear(rotated, self.weight, self.bias)

    wrapped = 0

    def _visit(parent: Any, prefix: str) -> None:
        nonlocal wrapped
        for child_name, child in list(parent.named_children()):
            fqn = f"{prefix}.{child_name}" if prefix else child_name
            if (
                fqn in target_fqns
                and isinstance(child, nn_mod.Linear)
                and not getattr(child, "_h3_convrot_wrapped", False)
            ):
                setattr(parent, child_name, _ConvRotHadamardLinear(child, group_size))
                wrapped += 1
                continue
            _visit(child, fqn)

    _visit(model, "")
    return wrapped


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """判断异常是否属于 PyTorch CUDA 显存不足（OutOfMemoryError）。"""
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "out of memory" in msg


def _flush_cuda_cache() -> None:
    """安全释放 Python 循环引用并归还 PyTorch CUDA 空闲显存缓存。"""
    gc.collect()
    try:
        torch_mod = importlib.import_module("torch")
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except ImportError:
        pass


class H3CudaEngine:
    """真实 CUDA 推理引擎，覆盖 MiniMax-H3 视频、HyperFlow H3 Flash 与 H3-Image 全家桶。"""

    def __init__(
        self,
        hardware: HardwareProfile,
        settings: AppSettings,
        manager: ModelManager | None = None,
        activity: ServerActivityTracker | None = None,
    ) -> None:
        self.hardware = hardware
        self.settings = settings
        self._manager = manager
        self._activity = activity
        self._compiled_ids: set[ComponentId] = set()
        self._pipe_cache: dict[str, Any] = {}
        self._pipe_lock = threading.RLock()

    def attach_manager(self, manager: ModelManager) -> None:
        self._manager = manager

    def clear_pipeline_cache(self) -> None:
        """清空缓存的 ModularPipeline 轻量骨架（组件全部卸载时可调用）。"""
        with self._pipe_lock:
            self._pipe_cache.clear()

    def _get_or_build_pipeline(
        self,
        *,
        cache_key: str,
        repo_id: str,
        workflow: str | None,
        dtype: Any,
    ) -> Any:
        """按任务类型复用 ModularPipeline 骨架，避免每次推理重复初始化与重复加载权重。"""
        with self._pipe_lock:
            cached = self._pipe_cache.get(cache_key)
            if cached is not None:
                return cached

            diffusers_mod = importlib.import_module("diffusers")
            components_manager = diffusers_mod.ComponentsManager()
            components_manager.enable_auto_cpu_offload(device="cuda")
            from_kwargs: dict[str, Any] = {
                "components_manager": components_manager,
                "cache_dir": str(self.settings.cache_dir),
                "token": self.settings.hf_token,
                "trust_remote_code": True,
            }
            if workflow is not None:
                from_kwargs["workflow"] = workflow

            pipe = diffusers_mod.ModularPipeline.from_pretrained(repo_id, **from_kwargs)
            # 仅拉取轻量骨架组件（如 tokenizer/processor/scheduler/audio_vae），
            # 跳过全部重权重（含 Ref2VA 的 transformer_ref，防止额外偷下 61.7 GB 原版权重）
            heavy_names = {"transformer", "transformer_ref", "text_encoder", "vae"}
            try:
                component_names = getattr(pipe, "component_names", None)
                if isinstance(component_names, (list, tuple, set)):
                    light_names = [n for n in component_names if n not in heavy_names]
                    if light_names:
                        pipe.load_components(names=light_names, dtype=dtype)
                else:
                    pipe.load_components(dtype=dtype)
            except TypeError:
                pipe.load_components(dtype=dtype)

            self._pipe_cache[cache_key] = pipe
            return pipe

    def _ensure_h3_text_encoder_group_offload(self, te_model: Any) -> None:
        """在显存 < 36 GB（如 L4 22 GB）时对 32B 文本编码器启用 leaf_level 分层流式卸载防 OOM。

        使用 `leaf_level` 而非 `block_level`：部分 Diffusers 版本在 `encoders.py` 中直接调用
        `text_encoder.model(...)`（绕过顶层 `Qwen3VLForConditionalGeneration` 钩子），导致
        `block_level` 下 `embed_tokens` 滞留 CPU；`leaf_level` 为每个叶子层（含 `embed_tokens`）
        单独挂钩，无论上层怎么调用都能自动迁入 CUDA 并保持峰值显存 < 2 GB，同时原生被
        `ComponentsManager._is_group_offload_enabled` 识别跳过整块搬运。
        """
        if (
            te_model is None
            or not self.hardware.cuda_available
            or self.hardware.usable_vram_gb >= 36.0
            or getattr(te_model, "_h3_group_offload_applied", False)
        ):
            return
        try:
            torch_mod = importlib.import_module("torch")
            hooks_mod = importlib.import_module("diffusers.hooks")
            apply_fn = getattr(hooks_mod, "apply_group_offloading", None)
            if apply_fn is None:
                return
            # 重要：Diffusers group_offloading 的 use_stream=True 会为整模型参数创建不可换出的
            # pinned 内存副本（33 GB 编码器 + 19 GB DiT 会锁满 Colab 53 GB 容器触发 OOM Killer，
            # 且挂载耗时 2 分钟以上）。仅在物理内存 >= 64 GB 时启用流预取。
            allow_stream = self.hardware.total_ram_gb >= 64.0
            self._log_memory_checkpoint("32B 文本编码器挂载分层卸载前")
            try:
                apply_fn(
                    te_model,
                    onload_device=torch_mod.device("cuda"),
                    offload_device=torch_mod.device("cpu"),
                    offload_type="leaf_level",
                    use_stream=allow_stream,
                )
            except Exception:
                apply_fn(
                    te_model,
                    onload_device=torch_mod.device("cuda"),
                    offload_device=torch_mod.device("cpu"),
                    offload_type="leaf_level",
                    use_stream=False,
                )
            te_model._h3_group_offload_applied = True
            logger.info(
                "已为 32B 共享文本编码器启用 leaf_level 分层卸载"
                "（use_stream=%s，可用显存 %.1f GB）",
                allow_stream,
                self.hardware.usable_vram_gb,
            )
            self._log_memory_checkpoint("32B 文本编码器挂载分层卸载后")
        except Exception as exc:
            logger.warning("32B 文本编码器分层卸载启用失败（%s），将沿用默认卸载。", exc)

    def _pin_module_cpu_memory(self, handle: Any) -> None:
        """按宿主机内存余量条件启用锁页内存（pin_memory），防止小内存容器触发 OOM Killer。

        在 Colab 53 GB 等容器环境中，将多套 5–10 GB 模型全部锁页为不可换出内存容易瞬间触发
        Linux cgroup SIGKILL（退出码 137）。默认仅在物理内存 >= 64 GB 且实时可用内存 >= 16 GB，
        或用户显式设置 H3_ENABLE_PIN_MEMORY=1 时启用；设置 H3_ENABLE_PIN_MEMORY=0 可强制关闭。
        """
        if not self.hardware.cuda_available or handle is None:
            return
        if not hasattr(handle, "parameters"):
            return
        env_flag = os.environ.get("H3_ENABLE_PIN_MEMORY", "").strip().lower()
        if env_flag in ("0", "false", "off", "no"):
            return
        force_enable = env_flag in ("1", "true", "on", "yes")
        if not force_enable:
            if self.hardware.total_ram_gb < 64.0:
                return
            try:
                psutil_mod = importlib.import_module("psutil")
                avail_gb = float(psutil_mod.virtual_memory().available) / (1024**3)
                if avail_gb < 16.0:
                    return
            except Exception:
                return
        try:
            for param in handle.parameters():
                dev = getattr(param, "device", None)
                if dev is not None and dev.type == "cpu" and not param.is_pinned():
                    param.data = param.data.pin_memory()
        except Exception as exc:
            logger.debug("锁页内存（pin_memory）跳过：%s", exc)

    def _log_memory_checkpoint(self, label: str) -> None:
        """在关键推理阶段记录宿主机 RAM 与 CUDA 显存实时水位，便于定位原生崩溃或 OOM。"""
        ram_info = ""
        vram_info = ""
        with contextlib.suppress(Exception):
            psutil_mod = importlib.import_module("psutil")
            vm = psutil_mod.virtual_memory()
            ram_info = (
                f"RAM={vm.used / (1024**3):.1f}/{vm.total / (1024**3):.1f} GB"
                f"（可用 {vm.available / (1024**3):.1f} GB）"
            )
        with contextlib.suppress(Exception):
            torch_mod = importlib.import_module("torch")
            if torch_mod.cuda.is_available():
                alloc = torch_mod.cuda.memory_allocated() / (1024**3)
                resv = torch_mod.cuda.memory_reserved() / (1024**3)
                vram_info = f"VRAM已分配={alloc:.1f} GB / 已保留={resv:.1f} GB"
        detail = "，".join(part for part in (ram_info, vram_info) if part)
        if detail:
            logger.info("[%s] %s", label, detail)

    def _apply_loras(self, pipe: Any, loras: Any) -> list[str]:
        """按任务请求动态挂载 LoRA 权重（支持 HF 仓库或本地 .safetensors），返回已挂适配器名。"""
        if not loras or not hasattr(pipe, "load_lora_weights"):
            return []
        adapter_names: list[str] = []
        adapter_weights: list[float] = []
        for idx, item in enumerate(loras):
            if not isinstance(item, dict):
                continue
            repo_or_path = str(item.get("repo_or_path", "")).strip()
            if not repo_or_path:
                continue
            weight_name = item.get("weight_name")
            scale = float(item.get("scale", 0.8))
            adapter_name = f"h3_lora_{idx}"
            load_kwargs: dict[str, Any] = {
                "adapter_name": adapter_name,
                "cache_dir": str(self.settings.cache_dir),
                "token": self.settings.hf_token,
            }
            if weight_name:
                load_kwargs["weight_name"] = str(weight_name)
            try:
                pipe.load_lora_weights(repo_or_path, **load_kwargs)
                adapter_names.append(adapter_name)
                adapter_weights.append(scale)
            except Exception as exc:
                logger.warning(
                    "LoRA '%s' 加载失败（%s），将跳过该插件继续推理。", repo_or_path, exc
                )
        if adapter_names and hasattr(pipe, "set_adapters"):
            with contextlib.suppress(Exception):
                pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        return adapter_names

    def _unload_loras(self, pipe: Any, adapter_names: list[str]) -> None:
        """推理结束后卸载动态 LoRA，保证后续任务的底座权重干净无污染。"""
        if not adapter_names or pipe is None:
            return
        if hasattr(pipe, "unload_lora_weights"):
            with contextlib.suppress(Exception):
                pipe.unload_lora_weights()

    def _try_enable_light_vae(self, pipe: Any, use_light_vae: bool) -> bool:
        """若用户开启 LightVAE 极速解码，尝试启用轻量解码钩子；不可用时安全回退标准 VAE。"""
        if not use_light_vae or pipe is None or not hasattr(pipe, "vae"):
            return False
        vae = pipe.vae
        if hasattr(vae, "enable_light_decode"):
            with contextlib.suppress(Exception):
                vae.enable_light_decode()
                return True
        if hasattr(vae, "enable_slicing"):
            with contextlib.suppress(Exception):
                vae.enable_slicing()
                return True
        logger.info("当前视频 VAE 未暴露 LightVAE 专用接口，已自动保持标准 VAE 解码。")
        return False

    def _load_torchao_single_file_model(
        self,
        *,
        component_id: ComponentId,
        kind: ComponentKind,
        source: ResolvedComponentSource,
        local_weight_path: Path,
        dtype: Any,
    ) -> Any:
        """直接反序列化 Unsloth 预量化 TorchAO 单文件（Int8Tensor / Float8Tensor）并注入空壳模型。

        全程零 BF16 下载、零运行时二次量化，直接复原原生 Diffusers / Transformers 键名权重。
        """
        accelerate_mod = importlib.import_module("accelerate")
        hf_hub = importlib.import_module("huggingface_hub")
        safetensors_mod = importlib.import_module("safetensors")

        cfg_repo = source.config_repo_id or source.repo_id
        cfg_sub = source.config_subfolder

        # 0. 先读取单文件权重与元数据（需提前获知 adaln_form / curve_dim 才能构建正确骨架）
        raw_sd: dict[str, Any] = {}
        metadata: dict[str, str] = {}
        with safetensors_mod.safe_open(
            str(local_weight_path), framework="pt", device="cpu"
        ) as handle:
            metadata = dict(handle.metadata() or {})
            for key in handle.keys():  # noqa: SIM118
                raw_sd[key] = handle.get_tensor(key)

        unsloth_meta: dict[str, Any] = {}
        raw_umeta = metadata.get("unsloth_metadata")
        if raw_umeta:
            with contextlib.suppress(Exception):
                parsed_umeta = json.loads(raw_umeta)
                if isinstance(parsed_umeta, dict):
                    unsloth_meta = parsed_umeta

        is_pruned_curve = unsloth_meta.get("adaln_form") == "curve"
        curve_dim = int(unsloth_meta.get("curve_dim", 8)) if is_pruned_curve else 0
        curve_grid = int(unsloth_meta.get("curve_grid", 1025)) if is_pruned_curve else 0

        # 1. 在 meta 设备创建零内存占用的模型骨架
        if kind == ComponentKind.TEXT_ENCODER:
            transformers_mod = importlib.import_module("transformers")
            cfg_kwargs: dict[str, Any] = {
                "cache_dir": str(self.settings.cache_dir),
                "token": self.settings.hf_token,
            }
            if cfg_sub:
                cfg_kwargs["subfolder"] = cfg_sub
            config = transformers_mod.AutoConfig.from_pretrained(cfg_repo, **cfg_kwargs)
            archs = getattr(config, "architectures", None) or ()
            model_cls = (
                getattr(transformers_mod, str(archs[0]), None) if archs else None
            ) or getattr(
                transformers_mod,
                "Qwen3VLForConditionalGeneration",
                transformers_mod.AutoModel,
            )
            with accelerate_mod.init_empty_weights():
                model = (
                    model_cls._from_config(config)
                    if hasattr(model_cls, "_from_config")
                    else model_cls(config)
                )
        else:
            diffusers_mod = importlib.import_module("diffusers")
            cfg_filename = f"{cfg_sub.rstrip('/')}/config.json" if cfg_sub else "config.json"
            cfg_path = hf_hub.hf_hub_download(
                repo_id=cfg_repo,
                filename=cfg_filename,
                cache_dir=str(self.settings.cache_dir),
                token=self.settings.hf_token,
            )
            cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            if is_pruned_curve and curve_dim > 0:
                cfg_dict["time_embed_dim"] = curve_dim
            cls_name = str(cfg_dict.get("_class_name", "")).strip()
            model_cls = getattr(diffusers_mod, cls_name, None) if cls_name else None
            if model_cls is None:
                msg = (
                    f"无法在 diffusers 中找到预量化模型类 '{cls_name}'"
                    f"（组件 {component_id.value}）。"
                )
                raise RuntimeError(msg)
            with accelerate_mod.init_empty_weights():
                model = model_cls.from_config(cfg_dict)
                if is_pruned_curve and curve_dim > 0:
                    adaln_out_name = str(unsloth_meta.get("adaln_out_dtype", "")).strip()
                    adaln_out_dt = dtype
                    if adaln_out_name:
                        with contextlib.suppress(Exception):
                            torch_mod_tmp = importlib.import_module("torch")
                            adaln_out_dt = getattr(torch_mod_tmp, adaln_out_name, dtype)
                    patched_adaln = _patch_pruned_curve_adaln(
                        model,
                        curve_grid=curve_grid,
                        curve_dim=curve_dim,
                        adaln_out_dtype=adaln_out_dt,
                    )
                    logger.info(
                        "已为单文件预量化模型 %s 适配 AdaLN-Pruned 查表"
                        "（curve=%d×%d，适配 %d 个子模块）",
                        component_id.value,
                        curve_grid,
                        curve_dim,
                        patched_adaln,
                    )

        # 2. 反序列化 TorchAO 量化子类张量（Int8Tensor / Float8Tensor）
        has_torchao_meta = any(
            ("Float8Tensor" in v or "Int8Tensor" in v or "AffineQuantizedTensor" in v)
            for v in metadata.values()
        )
        state_dict: dict[str, Any] = raw_sd
        if has_torchao_meta:
            unflatten_fn: Any = None
            for mod_name in (
                "torchao.prototype.safetensors.safetensors_support",
                "torchao.safetensors",
            ):
                with contextlib.suppress(ImportError):
                    mod = importlib.import_module(mod_name)
                    unflatten_fn = getattr(mod, "unflatten_tensor_state_dict", None)
                    if unflatten_fn is not None:
                        break
            if unflatten_fn is None:
                msg = (
                    "加载 Unsloth 预量化 TorchAO 权重需要 torchao>=0.18 的 "
                    "unflatten_tensor_state_dict 支持，请升级 torchao。"
                )
                raise RuntimeError(msg)
            unflattened = unflatten_fn(raw_sd, metadata)
            if isinstance(unflattened, tuple):
                reconstructed = unflattened[0]
                leftover = (
                    unflattened[1]
                    if len(unflattened) > 1 and isinstance(unflattened[1], dict)
                    else {}
                )
                state_dict = {**leftover, **reconstructed}
            elif isinstance(unflattened, dict):
                state_dict = unflattened
            else:
                msg = f"TorchAO unflatten_tensor_state_dict 返回了未知类型：{type(unflattened)}"
                raise TypeError(msg)

        # 3. 按 assign=True 原地注入预量化张量，保留 Float8Tensor/Int8Tensor 子类语义
        missing, unexpected = model.load_state_dict(state_dict, assign=True, strict=False)
        if hasattr(model, "tie_weights"):
            with contextlib.suppress(Exception):
                model.tie_weights()
        # Unsloth 预转换 FP8 文本编码器使用原生 float8_e4m3fn 权重（diffusers_layerwise 格式），
        # 需为裸 FP8 线性层挂载按层动态反量化包装器，避免 F.linear 报 BFloat16 != Float8_e4m3fn。
        wrapped_fp8 = _wrap_raw_fp8_modules(model, dtype)
        if wrapped_fp8 > 0:
            logger.info(
                "已为单文件预量化模型 %s 的 %d 个裸 FP8 层启用按层动态转换（计算精度=%s）",
                component_id.value,
                wrapped_fp8,
                dtype,
            )
        # Unsloth INT8-ConvRot 权重已对指定线性层烘焙 Hadamard 旋转（W <- W @ H），
        # 需在输入端挂载对称 Hadamard 旋转包装器以保证数值严格等价。
        if unsloth_meta.get("activation_rotation") == "convrot_hadamard_v1":
            rot_group = int(unsloth_meta.get("activation_rotation_group", 256))
            rot_fqns = {str(x) for x in (unsloth_meta.get("activation_rotation_fqns") or ())}
            wrapped_rot = _wrap_convrot_hadamard_linears(model, rot_fqns, rot_group)
            logger.info(
                "已为单文件预量化模型 %s 的 %d 个 ConvRot 线性层启用 Hadamard 旋转（group=%d）",
                component_id.value,
                wrapped_rot,
                rot_group,
            )
        if missing:
            logger.debug(
                "单文件预量化模型 %s 存在 %d 个未匹配键（首项：%s）",
                component_id.value,
                len(missing),
                missing[0],
            )
        if unexpected:
            logger.debug(
                "单文件预量化模型 %s 存在 %d 个多余键（首项：%s）",
                component_id.value,
                len(unexpected),
                unexpected[0],
            )
        model.requires_grad_(False)
        return model

    def load_component(
        self,
        component_id: ComponentId,
        tier: StorageTier,
        quant_mode: QuantMode,
        *,
        stop_event: threading.Event | None = None,
    ) -> Any:
        """从 Hugging Face Hub 加载单个组件权重（支持预量化单文件与目录）并放置到指定层级。"""
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"组件 {component_id.value} 加载已取消。")

        torch_mod = importlib.import_module("torch")
        diffusers_mod = importlib.import_module("diffusers")
        spec = COMPONENTS[component_id]
        if component_id in (
            ComponentId.H3_CONTROLNET_UNION_VIDEO,
            ComponentId.H3_CONTROLNET_UNION_IMAGE,
        ):
            msg = "上游 Diffusers 尚未原生支持 VideoX-Fun ControlNet-Union 分支，暂不可用。"
            raise RuntimeError(msg)
        source = resolve_component_source(
            spec,
            quant=quant_mode,
            supports_fp8=self.hardware.supports_fp8,
            repo_overrides=self.settings.component_repo_overrides,
        )

        common_kwargs: dict[str, Any] = {
            "cache_dir": str(self.settings.cache_dir),
            "token": self.settings.hf_token,
        }
        q_cfg = (
            None
            if source.is_prequantized
            else build_quantization_config(source.effective_quant, self.hardware)
        )
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16

        logger.info(
            "正在加载组件 %s（仓库=%s，子目录=%s，单文件=%s，层级=%s，量化=%s，预量化=%s）",
            component_id.value,
            source.repo_id,
            source.subfolder,
            source.weight_file,
            tier.value,
            source.effective_quant.value,
            source.is_prequantized,
        )

        # 步骤 1：参考 Wan2GP 逐文件/精确单文件下载 + 禁用 Xet + 断流自动重连 + 实时瞬时网速
        downloaded_single_file: Path | None = None
        if self._activity is not None:
            try:
                downloaded_single_file = download_hf_component_with_progress(
                    repo_id=source.repo_id,
                    subfolder=source.subfolder,
                    weight_file=source.weight_file,
                    cache_dir=self.settings.cache_dir,
                    token=self.settings.hf_token,
                    component_id=component_id,
                    component_name=spec.display_name,
                    target_tier=tier,
                    estimated_total_gb=source.download_gb,
                    activity=self._activity,
                    stop_event=stop_event,
                )
            except DownloadCancelledError:
                raise
            except Exception as exc:
                logger.warning("预下载进度捕获跳过（%s），将由加载器直接拉取。", exc)

            if stop_event is not None and stop_event.is_set():
                raise DownloadCancelledError(f"组件 {component_id.value} 加载已取消。")

            self._activity.update_loader(
                phase=ActivityPhase.LOADING,
                component_id=component_id,
                component_name=spec.display_name,
                target_tier=tier,
                progress=0.85,
                message=f"正在载入权重到 {tier.value}：{spec.display_name}",
            )

        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"组件 {component_id.value} 加载已取消。")

        # 单文件预量化通道（Unsloth TorchAO INT8/FP8 单文件或用户覆写单文件）
        if source.weight_file:
            if downloaded_single_file is None:
                hf_hub = importlib.import_module("huggingface_hub")
                downloaded_single_file = Path(
                    hf_hub.hf_hub_download(
                        repo_id=source.repo_id,
                        filename=source.weight_file.lstrip("/"),
                        cache_dir=str(self.settings.cache_dir),
                        token=self.settings.hf_token,
                    )
                )
            model = self._load_torchao_single_file_model(
                component_id=component_id,
                kind=spec.kind,
                source=source,
                local_weight_path=downloaded_single_file,
                dtype=dtype,
            )
            return self.move_component(component_id, model, tier)

        if component_id in (ComponentId.H3_FLASH_FL2VA_14B, ComponentId.H3_FLASH_REF2VA_14B):
            model = diffusers_mod.AutoModel.from_pretrained(
                source.repo_id,
                subfolder=source.subfolder,
                trust_remote_code=True,
                torch_dtype=dtype,
                **common_kwargs,
            )
        elif component_id in (
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
            ComponentId.FLUX3_KLEIN_TEXT_ENCODER,
        ):
            transformers_mod = importlib.import_module("transformers")
            te_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if source.subfolder:
                te_kwargs["subfolder"] = source.subfolder
            if q_cfg is not None:
                te_kwargs["quantization_config"] = q_cfg
            te_cls = getattr(
                transformers_mod,
                "Qwen3VLForConditionalGeneration",
                transformers_mod.AutoModel,
            )
            model = te_cls.from_pretrained(source.repo_id, **te_kwargs)
        else:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if source.subfolder:
                load_kwargs["subfolder"] = source.subfolder
            if q_cfg is not None and component_id in (
                ComponentId.H3_IMAGE_DIT_33B,
                ComponentId.H3_PRO_FL2VA_33B,
                ComponentId.H3_PRO_REF2VA_33B,
                ComponentId.H3_PRUNED_FL2VA_20B,
                ComponentId.H3_PRUNED_REF2VA_20B,
                ComponentId.H3_VIGGLE_ANIMATE_20B,
                ComponentId.H3_VIGGLE_REMAKE_20B,
                ComponentId.QWEN_IMAGE_21_DIT_7B,
                ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
                ComponentId.FLUX3_KLEIN_DIT_5B,
            ):
                load_kwargs["quantization_config"] = q_cfg
            if component_id in (
                ComponentId.H3_PRUNED_FL2VA_20B,
                ComponentId.H3_PRUNED_REF2VA_20B,
                ComponentId.H3_VIGGLE_REMAKE_20B,
                ComponentId.H3_CONTROLNET_UNION_VIDEO,
                ComponentId.H3_CONTROLNET_UNION_IMAGE,
            ):
                load_kwargs["trust_remote_code"] = True
            # 优先读取子目录 config.json 直接调用内置 Diffusers 模型类，
            # 绕过 AutoModel 解析三元组 model_index.json 时的 unpack 报错。
            hf_hub = importlib.import_module("huggingface_hub")
            direct_cls = _resolve_direct_diffusers_class(
                diffusers_mod,
                hf_hub,
                repo_id=source.repo_id,
                subfolder=source.subfolder,
                cache_dir=self.settings.cache_dir,
                token=self.settings.hf_token,
            )
            if direct_cls is not None:
                direct_kwargs = {k: v for k, v in load_kwargs.items() if k != "trust_remote_code"}
                model = direct_cls.from_pretrained(source.repo_id, **direct_kwargs)
            else:
                model = diffusers_mod.AutoModel.from_pretrained(source.repo_id, **load_kwargs)

        return self.move_component(component_id, model, tier)

    def move_component(
        self,
        component_id: ComponentId,
        handle: Any,
        target_tier: StorageTier,
    ) -> Any:
        """在 CUDA 显存与主机锁页内存之间迁移已加载的模型权重。"""
        del component_id
        if handle is None or not hasattr(handle, "to"):
            return handle
        if target_tier == StorageTier.VRAM:
            return handle.to("cuda")
        if target_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM):
            moved = handle.to("cpu")
            self._pin_module_cpu_memory(moved)
            _flush_cuda_cache()
            return moved
        return handle

    def unload_component(self, component_id: ComponentId, handle: Any) -> None:
        """销毁模型对象引用、清理关联流水线缓存并立即归还 CUDA 显存缓存。"""
        self._compiled_ids.discard(component_id)
        cache_keys_to_evict: set[str] = set()
        if component_id in (
            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
            ComponentId.QWEN_IMAGE_21_VAE,
            ComponentId.QWEN_IMAGE_21_DIT_7B,
            ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
        ):
            cache_keys_to_evict.update({"qwen_image_21", "qwen_image_21_turbo"})
        elif component_id in (
            ComponentId.FLUX3_KLEIN_TEXT_ENCODER,
            ComponentId.FLUX3_KLEIN_VAE,
            ComponentId.FLUX3_KLEIN_DIT_5B,
        ):
            cache_keys_to_evict.add("flux3_klein")
        elif component_id in (
            ComponentId.H3_IMAGE_DIT_33B,
            ComponentId.H3_IMAGE_VAE,
            ComponentId.H3_CONTROLNET_UNION_IMAGE,
        ):
            cache_keys_to_evict.add("image")
        elif component_id == ComponentId.H3_TEXT_ENCODER:
            cache_keys_to_evict.update({"image", "fl2va", "ref2va"})
        else:
            cache_keys_to_evict.update({"fl2va", "ref2va"})

        with self._pipe_lock:
            for key in cache_keys_to_evict:
                self._pipe_cache.pop(key, None)

        del handle
        _flush_cuda_cache()

    def _build_step_callback(
        self,
        ctx: JobContext,
        report: ProgressReporter,
        total_steps: int,
        plan_summary: str,
    ) -> Any:
        def _callback(
            _pipe: Any,
            step_idx: int,
            _timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            if ctx.cancel_event.is_set():
                msg = "任务已被用户取消。"
                raise RuntimeError(msg)
            report(
                JobStage.DENOISE,
                step_idx + 1,
                total_steps,
                f"正在去噪 {step_idx + 1}/{total_steps} 步（{plan_summary}）",
            )
            return callback_kwargs

        return _callback

    def _run_pipe_with_oom_fallback(
        self,
        *,
        pipe: Any,
        transformer: Any,
        call_kwargs: dict[str, Any],
        current_offload: OffloadEngine,
        report: ProgressReporter,
        steps: int,
    ) -> Any:
        """执行推理，自动过滤流水线不支持的多余参数，并在 CUDA OOM 时降级换页重试一次。"""
        safe_kwargs = _filter_supported_pipe_kwargs(pipe, call_kwargs)
        try:
            return pipe(**safe_kwargs)
        except Exception as exc:
            if not _is_cuda_oom_error(exc):
                raise
            if current_offload in (
                OffloadEngine.DIFFUSERS_GROUP_STREAM,
                OffloadEngine.DIFFUSERS_AUTO_CPU,
            ):
                _flush_cuda_cache()
                raise

            logger.warning("检测到 CUDA OOM，正在清理显存碎片并降级异步换页重试一次：%s", exc)
            _flush_cuda_cache()
            report(
                JobStage.ENCODE,
                0,
                steps,
                "检测到显存峰值溢出，已自动切换异步换页（Group Offload）安全重试...",
            )
            apply_offload_engine(
                pipe,
                transformer,
                OffloadEngine.DIFFUSERS_GROUP_STREAM,
                self.hardware,
            )
            return pipe(**safe_kwargs)

    def execute(
        self,
        ctx: JobContext,
        report: ProgressReporter,
        accel_config: AccelerationConfig,
    ) -> list[Path]:
        """通过缓存的 ModularPipeline 与预编译 CUDA 加速核执行 H3 图像或视频任务。"""
        if self._manager is None:
            msg = "H3CudaEngine 尚未绑定 ModelManager。"
            raise RuntimeError(msg)

        torch_mod = importlib.import_module("torch")

        spec = FEATURES[ctx.feature_id]
        if not spec.cuda_supported:
            msg = spec.unsupported_reason or f"功能 '{spec.display_name}' 暂未支持真实 CUDA 推理。"
            raise RuntimeError(msg)
        plan = resolve_acceleration_plan(
            accel_config,
            self.hardware,
            is_distilled_flash=spec.is_distilled_flash,
            execution_tier=ctx.execution_tier,
        )
        configure_cuda_global_flags(plan.enable_tf32)

        primary_entry = self._manager.get_component_entry(spec.primary_component)
        if primary_entry is None or primary_entry.handle is None:
            msg = f"主干组件 '{spec.primary_component.value}' 尚未加载。"
            raise RuntimeError(msg)

        transformer = primary_entry.handle
        attn_active = apply_attention_backend(transformer, plan.attention_backend)
        if spec.primary_component not in self._compiled_ids:
            transformer, _ = apply_cache_and_compile(
                transformer,
                cache_strategy=plan.cache_strategy,
                cache_threshold=plan.cache_threshold,
                compile_mode=plan.compile_mode,
            )
            if plan.compile_mode.value != "off":
                self._compiled_ids.add(spec.primary_component)
                primary_entry.handle = transformer

        steps = int(ctx.payload.get("steps", spec.default_steps))
        guidance_scale = float(ctx.payload.get("guidance_scale", spec.default_guidance_scale))
        seed = int(ctx.payload.get("seed", 42))
        prompt = str(ctx.payload.get("prompt", ""))
        negative_prompt = str(ctx.payload.get("negative_prompt", "")).strip()
        loras_payload = ctx.payload.get("loras", ())
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16
        plan_summary = f"attn={attn_active}, offload={plan.offload_engine.value}"
        active_pipe: Any = None
        mounted_loras: list[str] = []

        try:
            # 图像生成、多图参考编辑与 ControlNet 控图（MiniMax-H3-Image）
            if ctx.feature_id in (
                FeatureId.IMAGE_T2I,
                FeatureId.IMAGE_EDIT,
                FeatureId.IMAGE_CONTROLNET,
            ):
                report(JobStage.ENCODE, 0, steps, "正在复用 MiniMax-H3-Image 模块化流水线...")
                pipe = self._get_or_build_pipeline(
                    cache_key="image",
                    repo_id="MiniMaxAI/MiniMax-H3-Image",
                    workflow=None,
                    dtype=dtype,
                )
                active_pipe = pipe

                te_entry = self._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
                vae_entry = self._manager.get_component_entry(ComponentId.H3_IMAGE_VAE)
                cn_img_entry = (
                    self._manager.get_component_entry(ComponentId.H3_CONTROLNET_UNION_IMAGE)
                    if spec.uses_controlnet
                    else None
                )
                update_map: dict[str, Any] = {"transformer": transformer}
                if te_entry is not None and te_entry.handle is not None:
                    self._ensure_h3_text_encoder_group_offload(te_entry.handle)
                    update_map["text_encoder"] = te_entry.handle
                if vae_entry is not None and vae_entry.handle is not None:
                    update_map["vae"] = vae_entry.handle
                if cn_img_entry is not None and cn_img_entry.handle is not None:
                    update_map["controlnet"] = cn_img_entry.handle
                pipe.update_components(**update_map)
                mounted_loras = self._apply_loras(pipe, loras_payload)

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    try:
                        pipe.vae.enable_tiling(tile_decode_batch_size=8)
                    except TypeError:
                        pipe.vae.enable_tiling()
                apply_offload_engine(pipe, transformer, plan.offload_engine, self.hardware)

                width = align_dimension(int(ctx.payload.get("width", 1024)))
                height = align_dimension(int(ctx.payload.get("height", 1024)))
                call_kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance_scale,
                    "generator": torch_mod.Generator("cuda").manual_seed(seed),
                    "callback_on_step_end": self._build_step_callback(
                        ctx, report, steps, plan_summary
                    ),
                    "output": "images",
                }
                if negative_prompt and guidance_scale > 1.0:
                    call_kwargs["negative_prompt"] = negative_prompt
                ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
                if ref_paths:
                    loaded_refs = [load_rgb_image(p) for p in ref_paths]
                    call_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs
                control_img_path = ctx.payload.get("control_image_path")
                if spec.uses_controlnet and control_img_path:
                    call_kwargs["control_image"] = load_rgb_image(Path(control_img_path))
                    call_kwargs["control_mode"] = str(ctx.payload.get("control_mode", "canny"))
                    call_kwargs["controlnet_conditioning_scale"] = float(
                        ctx.payload.get("control_scale", 0.8)
                    )
                mask_img_path = ctx.payload.get("mask_image_path")
                if mask_img_path:
                    call_kwargs["mask_image"] = load_rgb_image(Path(mask_img_path))

                images = self._run_pipe_with_oom_fallback(
                    pipe=pipe,
                    transformer=transformer,
                    call_kwargs=call_kwargs,
                    current_offload=plan.offload_engine,
                    report=report,
                    steps=steps,
                )
                report(JobStage.DECODE, steps, steps, "正在保存生成的 PNG 图像...")
                out_png = ctx.output_dir / "output.png"
                images[0].save(out_png, format="PNG")
                return [out_png]

            # Qwen-Image 2.1（标准版 & 8 步 Turbo 版，免门禁 Unsloth 骨架 + 预量化组件）
            if ctx.feature_id in (FeatureId.IMAGE_QWEN_21, FeatureId.IMAGE_QWEN_21_TURBO):
                is_turbo = ctx.feature_id == FeatureId.IMAGE_QWEN_21_TURBO
                qwen_repo = (
                    "unsloth/Qwen-Image-2.1-Turbo-FP8" if is_turbo else "unsloth/Qwen-Image-2.1"
                )
                cache_key = "qwen_image_21_turbo" if is_turbo else "qwen_image_21"
                report(JobStage.ENCODE, 0, steps, f"正在准备 {spec.display_name} 推理流水线...")
                with self._pipe_lock:
                    pipe = self._pipe_cache.get(cache_key)
                    if pipe is None:
                        diffusers_mod = importlib.import_module("diffusers")
                        te_entry = self._manager.get_component_entry(
                            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER
                        )
                        vae_entry = self._manager.get_component_entry(ComponentId.QWEN_IMAGE_21_VAE)
                        pipe_kwargs: dict[str, Any] = {
                            "transformer": transformer,
                            "torch_dtype": dtype,
                            "cache_dir": str(self.settings.cache_dir),
                            "token": self.settings.hf_token,
                        }
                        if te_entry is not None and te_entry.handle is not None:
                            pipe_kwargs["text_encoder"] = te_entry.handle
                        if vae_entry is not None and vae_entry.handle is not None:
                            pipe_kwargs["vae"] = vae_entry.handle
                        pipe_cls = getattr(
                            diffusers_mod,
                            "QwenImage21Pipeline",
                            diffusers_mod.DiffusionPipeline,
                        )
                        pipe = pipe_cls.from_pretrained(qwen_repo, **pipe_kwargs)
                        self._pipe_cache[cache_key] = pipe
                active_pipe = pipe
                mounted_loras = self._apply_loras(pipe, loras_payload)

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    try:
                        pipe.vae.enable_tiling(tile_decode_batch_size=8)
                    except TypeError:
                        pipe.vae.enable_tiling()
                # QwenImage21Pipeline 是标准 DiffusionPipeline（无 ComponentsManager）：
                # text_encoder 与 vae 常驻 RAM，若走 NONE_RESIDENT 仅移 transformer 到 cuda，
                # 会在编码/解码阶段触发 CPU vs CUDA 设备不匹配。启用一次 model_cpu_offload
                # 可按阶段自动将 text_encoder / transformer / vae 切入 CUDA 并显著降低显存峰值。
                qwen_offload = plan.offload_engine
                if qwen_offload == OffloadEngine.NONE_RESIDENT and hasattr(
                    pipe, "enable_model_cpu_offload"
                ):
                    if not getattr(pipe, "_h3_model_cpu_offload_applied", False):
                        pipe.enable_model_cpu_offload()
                        pipe._h3_model_cpu_offload_applied = True
                    qwen_offload = OffloadEngine.DIFFUSERS_AUTO_CPU
                else:
                    apply_offload_engine(pipe, transformer, qwen_offload, self.hardware)

                width = align_dimension(int(ctx.payload.get("width", 1024)))
                height = align_dimension(int(ctx.payload.get("height", 1024)))
                qwen_prompt = compile_qwen21_prompt(
                    prompt,
                    transparent_background=bool(ctx.payload.get("transparent_background", False)),
                    qwen_layer_mode=str(ctx.payload.get("qwen_layer_mode", "none")),
                    poster_text=str(ctx.payload.get("poster_text", "")),
                )
                qwen_kwargs: dict[str, Any] = {
                    "prompt": qwen_prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "true_cfg_scale": 1.0 if is_turbo else guidance_scale,
                    "generator": torch_mod.Generator("cuda").manual_seed(seed),
                    "callback_on_step_end": self._build_step_callback(
                        ctx, report, steps, plan_summary
                    ),
                }
                if not is_turbo and guidance_scale > 1.0:
                    # 上游 QwenImage21Pipeline 要求 true_cfg_scale > 1 时提供 negative_prompt
                    # 才激活真正的 CFG，未填时默认传空字符串 "" 以免静默退化为 1.0。
                    qwen_kwargs["negative_prompt"] = negative_prompt or ""
                ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
                if ref_paths:
                    loaded_refs = [load_rgb_image(p) for p in ref_paths]
                    qwen_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs

                qwen_out = self._run_pipe_with_oom_fallback(
                    pipe=pipe,
                    transformer=transformer,
                    call_kwargs=qwen_kwargs,
                    current_offload=qwen_offload,
                    report=report,
                    steps=steps,
                )
                out_images = getattr(qwen_out, "images", qwen_out)
                report(JobStage.DECODE, steps, steps, "正在保存 Qwen-Image 2.1 PNG 图像...")
                out_png = ctx.output_dir / "output.png"
                out_images[0].save(out_png, format="PNG")
                return [out_png]

            # FLUX.3 Image Klein（5.6B · 16 步 · 免门禁 Unsloth 骨架与预量化组件）
            if ctx.feature_id == FeatureId.IMAGE_FLUX3_KLEIN:
                report(
                    JobStage.ENCODE,
                    0,
                    steps,
                    "正在复用 FLUX.3 Image Klein 免门禁模块化流水线...",
                )
                flux_repo = "unsloth/flux-3-image-klein-FP8"
                self._log_memory_checkpoint("FLUX.3 Klein 推理开始")
                with self._pipe_lock:
                    pipe = self._pipe_cache.get("flux3_klein")
                    if pipe is None:
                        diffusers_mod = importlib.import_module("diffusers")
                        transformers_mod = importlib.import_module("transformers")
                        components_manager = diffusers_mod.ComponentsManager()
                        components_manager.enable_auto_cpu_offload(device="cuda")
                        logger.info("FLUX.3 Klein：正在初始化免门禁 ModularPipeline 骨架...")
                        pipe = diffusers_mod.ModularPipeline.from_pretrained(
                            flux_repo,
                            components_manager=components_manager,
                            cache_dir=str(self.settings.cache_dir),
                            token=self.settings.hf_token,
                            trust_remote_code=True,
                        )
                        # 按上游 Flux3AutoPromptUpsampleStep 文档移除 prompt_upsampler 子块，
                        # 避免未加载 18GB 门禁 Qwen3.5-9B 时报 NoneType.apply_chat_template。
                        for blocks_attr in ("blocks", "_blocks"):
                            blocks_obj = getattr(pipe, blocks_attr, None)
                            sub_blocks = getattr(blocks_obj, "sub_blocks", None)
                            if sub_blocks is not None and hasattr(sub_blocks, "pop"):
                                sub_blocks.pop("prompt_upsampler", None)
                        # scheduler 与 image_processor 均为 from_config 本地零下载构造，
                        # 绝不调用全量 load_components（modular_model_index 指向门禁仓 BFL）
                        config_only_names = [
                            name
                            for name in ("scheduler", "image_processor")
                            if name in (getattr(pipe, "component_names", None) or ())
                        ]
                        if config_only_names:
                            logger.info(
                                "FLUX.3 Klein：本地构造轻量配置组件 %s",
                                ", ".join(config_only_names),
                            )
                            pipe.load_components(names=config_only_names)
                        # 从免门禁 Unsloth 仓库加载分词/多模态处理器，不回源 BFL gated 仓库
                        logger.info("FLUX.3 Klein：正在从免门禁仓库加载 AutoProcessor...")
                        proc = transformers_mod.AutoProcessor.from_pretrained(
                            flux_repo,
                            subfolder="text_encoder",
                            cache_dir=str(self.settings.cache_dir),
                            token=self.settings.hf_token,
                        )
                        pipe.update_components(tokenizer=proc)
                        self._pipe_cache["flux3_klein"] = pipe
                active_pipe = pipe

                te_entry = self._manager.get_component_entry(ComponentId.FLUX3_KLEIN_TEXT_ENCODER)
                vae_entry = self._manager.get_component_entry(ComponentId.FLUX3_KLEIN_VAE)
                flux_update: dict[str, Any] = {"transformer": transformer}
                if te_entry is not None and te_entry.handle is not None:
                    flux_update["text_encoder"] = te_entry.handle
                if vae_entry is not None and vae_entry.handle is not None:
                    flux_update["vae"] = vae_entry.handle
                logger.info(
                    "FLUX.3 Klein：正在注入组件 %s",
                    ", ".join(flux_update.keys()),
                )
                pipe.update_components(**flux_update)
                mounted_loras = self._apply_loras(pipe, loras_payload)

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    try:
                        pipe.vae.enable_tiling(tile_decode_batch_size=8)
                    except TypeError:
                        pipe.vae.enable_tiling()
                # FLUX.3 Klein 已由 ComponentsManager.enable_auto_cpu_offload 统一托管：
                # NONE_RESIDENT 时不再强行 transformer.to("cuda") 破坏自动换页钩子与显存峰值控制。
                flux_offload = plan.offload_engine
                if (
                    flux_offload == OffloadEngine.NONE_RESIDENT
                    and getattr(pipe, "components_manager", None) is not None
                ):
                    flux_offload = OffloadEngine.DIFFUSERS_AUTO_CPU
                else:
                    apply_offload_engine(pipe, transformer, flux_offload, self.hardware)

                width = align_dimension(int(ctx.payload.get("width", 1024)))
                height = align_dimension(int(ctx.payload.get("height", 1024)))
                bboxes = ctx.payload.get("bounding_boxes", ())
                flux_prompt = compile_flux3_layout_prompt(prompt, bboxes)
                flux_kwargs: dict[str, Any] = {
                    "prompt": flux_prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "generator": torch_mod.Generator("cuda").manual_seed(seed),
                    "callback_on_step_end": self._build_step_callback(
                        ctx, report, steps, plan_summary
                    ),
                    "output": "images",
                }
                ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
                if ref_paths:
                    loaded_refs = [load_rgb_image(p) for p in ref_paths]
                    flux_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs

                self._log_memory_checkpoint("FLUX.3 Klein 开始前向推理")
                flux_images = self._run_pipe_with_oom_fallback(
                    pipe=pipe,
                    transformer=transformer,
                    call_kwargs=flux_kwargs,
                    current_offload=flux_offload,
                    report=report,
                    steps=steps,
                )
                report(JobStage.DECODE, steps, steps, "正在保存 FLUX.3 Image Klein PNG 图像...")
                out_png = ctx.output_dir / "output.png"
                flux_images[0].save(out_png, format="PNG")
                return [out_png]

            # 视频 + 原生立体声音频生成、ControlNet 控镜头、Ref2VA 与 Viggle 换角/重拍
            is_ref2va = ctx.feature_id in (
                FeatureId.VIDEO_FLASH_REF2VA,
                FeatureId.VIDEO_PRUNED_REF2VA,
                FeatureId.VIDEO_PRO_REF2VA,
                FeatureId.VIDEO_VIGGLE_ANIMATE,
                FeatureId.VIDEO_VIGGLE_REMAKE,
            )
            workflow = "ref2va" if is_ref2va else "fl2va"
            report(JobStage.ENCODE, 0, steps, f"正在复用 MiniMax-H3 ({workflow}) 模块化流水线...")

            pipe = self._get_or_build_pipeline(
                cache_key=workflow,
                repo_id="MiniMaxAI/MiniMax-H3",
                workflow=workflow,
                dtype=dtype,
            )
            active_pipe = pipe

            te_entry = self._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
            vae_entry = self._manager.get_component_entry(ComponentId.H3_VIDEO_VAE)
            cn_vid_entry = (
                self._manager.get_component_entry(ComponentId.H3_CONTROLNET_UNION_VIDEO)
                if spec.uses_controlnet
                else None
            )
            # 上游 MiniMaxH3ModularPipeline 的 fl2va 使用 transformer，ref2va 使用 transformer_ref
            transformer_key = "transformer_ref" if is_ref2va else "transformer"
            update_map = {transformer_key: transformer}
            if te_entry is not None and te_entry.handle is not None:
                self._ensure_h3_text_encoder_group_offload(te_entry.handle)
                update_map["text_encoder"] = te_entry.handle
            if vae_entry is not None and vae_entry.handle is not None:
                update_map["vae"] = vae_entry.handle
            if cn_vid_entry is not None and cn_vid_entry.handle is not None:
                update_map["controlnet"] = cn_vid_entry.handle
            pipe.update_components(**update_map)
            effective_loras = list(loras_payload) if loras_payload else []
            if ctx.feature_id == FeatureId.VIDEO_VIGGLE_REMAKE and not any(
                isinstance(x, dict) and x.get("repo_or_path") == "Viggle/Viggle-Remake"
                for x in effective_loras
            ):
                effective_loras.insert(
                    0,
                    {
                        "repo_or_path": "Viggle/Viggle-Remake",
                        "weight_name": "lora/edit/pytorch_lora_weights.safetensors",
                        "scale": 1.0,
                    },
                )
            mounted_loras = self._apply_loras(pipe, effective_loras)

            if (
                plan.enable_tiled_vae
                and hasattr(pipe, "vae")
                and hasattr(pipe.vae, "enable_tiling")
            ):
                pipe.vae.enable_tiling()
            self._try_enable_light_vae(pipe, plan.use_light_vae)
            apply_offload_engine(pipe, transformer, plan.offload_engine, self.hardware)

            width = align_dimension(int(ctx.payload.get("width", 1280)))
            height = align_dimension(int(ctx.payload.get("height", 768)))
            duration_sec = float(ctx.payload.get("duration_sec", 5.0))
            num_frames = align_h3_num_frames(duration_sec)
            generate_audio = bool(ctx.payload.get("generate_audio", True))

            call_kwargs = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale,
                "generator": torch_mod.Generator("cuda").manual_seed(seed),
                "callback_on_step_end": self._build_step_callback(ctx, report, steps, plan_summary),
                "output": ["videos", "audio", "sampling_rate"],
            }
            if negative_prompt and guidance_scale > 1.0 and not spec.is_distilled_flash:
                call_kwargs["negative_prompt"] = negative_prompt

            if not is_ref2va:
                first_path = ctx.payload.get("first_frame_path")
                last_path = ctx.payload.get("last_frame_path")
                control_vid_path = ctx.payload.get("control_video_path")
                upscale_vid_path = ctx.payload.get("upscale_source_video_path")
                if first_path:
                    call_kwargs["image"] = load_rgb_image(Path(first_path))
                if last_path:
                    call_kwargs["last_image"] = load_rgb_image(Path(last_path))
                if upscale_vid_path:
                    call_kwargs["video"] = str(upscale_vid_path)
                    call_kwargs["strength"] = float(ctx.payload.get("denoise_strength", 0.35))
                if spec.uses_controlnet and control_vid_path:
                    call_kwargs["control_video"] = str(control_vid_path)
                    call_kwargs["control_mode"] = str(ctx.payload.get("control_mode", "canny"))
                    call_kwargs["controlnet_conditioning_scale"] = float(
                        ctx.payload.get("control_scale", 0.8)
                    )
            else:
                ref_mod = importlib.import_module("diffusers.modular_pipelines.minimax_h3")
                references: list[Any] = []
                for img_p in ctx.payload.get("reference_image_paths", ()):
                    references.append(ref_mod.MiniMaxH3ImageReference.from_file(str(img_p)))
                for vid_p in ctx.payload.get("reference_video_paths", ()):
                    references.append(ref_mod.MiniMaxH3VideoReference.from_file(str(vid_p)))
                for aud_p in ctx.payload.get("reference_audio_paths", ()):
                    references.append(ref_mod.MiniMaxH3AudioReference.from_file(str(aud_p)))
                if references:
                    call_kwargs["references"] = references

            result = self._run_pipe_with_oom_fallback(
                pipe=pipe,
                transformer=transformer,
                call_kwargs=call_kwargs,
                current_offload=plan.offload_engine,
                report=report,
                steps=steps,
            )
            report(JobStage.MUX, steps, steps, "正在将 24fps 视频与 32kHz 立体声音频混流为 MP4...")
            frames = (
                result["videos"][0] if isinstance(result["videos"][0], list) else result["videos"]
            )
            audio_tensor = result.get("audio") if generate_audio else None
            sampling_rate = int(result.get("sampling_rate", 32000))

            out_mp4 = ctx.output_dir / "output.mp4"
            mux_video_and_audio_mp4(
                frames,
                audio_tensor,
                sampling_rate,
                out_mp4,
                fps=24,
                metadata_tag=f"job={ctx.job_id}",
            )
            artifacts = [out_mp4]
            if frames:
                out_thumb = ctx.output_dir / "thumb.webp"
                save_thumbnail_webp(frames[0], out_thumb)
                artifacts.append(out_thumb)
            return artifacts
        finally:
            self._unload_loras(active_pipe, mounted_loras)
            if ctx.execution_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM) and hasattr(
                transformer, "to"
            ):
                with contextlib.suppress(Exception):
                    transformer.to("cpu")
            _flush_cuda_cache()
