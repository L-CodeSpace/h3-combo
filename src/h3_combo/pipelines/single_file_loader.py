from __future__ import annotations

import contextlib
import importlib
import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from h3_combo.catalog import (
    ComponentId,
    ComponentKind,
    ResolvedComponentSource,
    StorageTier,
)
from h3_combo.config import AppSettings, HardwareProfile
from h3_combo.pipelines.quant_loaders import (
    _patch_pruned_curve_adaln,
    _promote_torchao_int8_dit_to_sm89_fp8,
    _wrap_convrot_hadamard_linears,
    _wrap_raw_fp8_modules,
    _wrap_scaled_fp8_modules,
)

logger = logging.getLogger(__name__)


def prewarm_file_page_cache(path: Path, *, min_bytes: int = 1024**3) -> None:
    """对 >= 1 GB 的 safetensors 执行多线程顺序预读，吃满 SSD 带宽避免单线程慢缺页。"""
    try:
        file_size = path.stat().st_size
    except OSError:
        return
    if file_size < min_bytes:
        return
    chunk_size = 64 * 1024 * 1024
    offsets = list(range(0, file_size, chunk_size))
    workers = min(8, max(2, len(offsets)))

    def _read_slice(offset: int) -> None:
        with path.open("rb") as f:
            f.seek(offset)
            remaining = min(chunk_size, file_size - offset)
            while remaining > 0:
                buf = f.read(min(8 * 1024 * 1024, remaining))
                if not buf:
                    break
                remaining -= len(buf)

    with contextlib.suppress(Exception), ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_read_slice, offsets))


def load_torchao_single_file_model(
    *,
    hardware: HardwareProfile,
    settings: AppSettings,
    component_id: ComponentId,
    kind: ComponentKind,
    source: ResolvedComponentSource,
    local_weight_path: Path,
    dtype: Any,
    target_tier: StorageTier = StorageTier.RAM,
    flush_cuda_cache: Callable[[], None] | None = None,
) -> Any:
    """直接反序列化 Unsloth 预量化 TorchAO 单文件（Int8Tensor / Float8Tensor）并注入空壳模型。

    借鉴 ComfyUI Direct-to-GPU 策略：当目标层级为 VRAM 且实时空闲显存充裕时，
    直接通过 `safe_open(..., device='cuda')` 流式直载到显存，并在 GPU 上完成 TorchAO
    解包与 SM89 Int8->FP8 原地转写（省去 CPU 拷贝与慢速反量化，6-14 GB 加载压到 5-15 秒）。
    """
    accelerate_mod = importlib.import_module("accelerate")
    hf_hub = importlib.import_module("huggingface_hub")
    safetensors_mod = importlib.import_module("safetensors")

    cfg_repo = source.config_repo_id or source.repo_id
    cfg_sub = source.config_subfolder

    # 0. 先读取单文件权重与元数据；全显存目标且实时空闲显存足够时直载 CUDA。
    # 在 <64 GB 内存容器上对 >=10 GB 超大单文件跳过预读整文件进页缓存，避免推高 cgroup 峰值。
    file_size_bytes = 0
    with contextlib.suppress(OSError):
        file_size_bytes = local_weight_path.stat().st_size
    if hardware.total_ram_gb >= 64.0 or file_size_bytes < 10 * (1024**3):
        prewarm_file_page_cache(local_weight_path)
    load_device = "cpu"
    if (
        target_tier == StorageTier.VRAM
        and hardware.cuda_available
        and component_id not in (ComponentId.WAN22_T2V_HIGH_14B, ComponentId.WAN22_I2V_HIGH_14B)
    ):
        with contextlib.suppress(Exception):
            torch_mod_dl = importlib.import_module("torch")
            if torch_mod_dl.cuda.is_available():
                file_bytes = local_weight_path.stat().st_size
                free_vram, _ = torch_mod_dl.cuda.mem_get_info()
                if free_vram >= int(file_bytes * 1.4):
                    load_device = "cuda:0"

    raw_sd: dict[str, Any] = {}
    metadata: dict[str, str] = {}
    try:
        with safetensors_mod.safe_open(
            str(local_weight_path), framework="pt", device=load_device
        ) as handle:
            metadata = dict(handle.metadata() or {})
            for key in handle.keys():  # noqa: SIM118
                raw_sd[key] = handle.get_tensor(key)
        if load_device.startswith("cuda"):
            logger.info(
                "已启用 ComfyUI 风格 safetensors 直载 GPU（%s -> %s）",
                component_id.value,
                load_device,
            )
    except Exception as exc:
        if load_device != "cpu":
            logger.warning("Direct-to-GPU 直载失败（%s），自动回退 CPU 加载。", exc)
            raw_sd.clear()
            if flush_cuda_cache is not None:
                flush_cuda_cache()
            with safetensors_mod.safe_open(
                str(local_weight_path), framework="pt", device="cpu"
            ) as handle:
                metadata = dict(handle.metadata() or {})
                for key in handle.keys():  # noqa: SIM118
                    raw_sd[key] = handle.get_tensor(key)
        else:
            raise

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
            "cache_dir": str(settings.cache_dir),
            "token": settings.hf_token,
        }
        if cfg_sub:
            cfg_kwargs["subfolder"] = cfg_sub
        config = transformers_mod.AutoConfig.from_pretrained(cfg_repo, **cfg_kwargs)
        archs = getattr(config, "architectures", None) or ()
        model_cls = (getattr(transformers_mod, str(archs[0]), None) if archs else None) or getattr(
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
            cache_dir=str(settings.cache_dir),
            token=settings.hf_token,
        )
        cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        if is_pruned_curve and curve_dim > 0:
            cfg_dict["time_embed_dim"] = curve_dim
        cls_name = str(cfg_dict.get("_class_name", "")).strip()
        model_cls = getattr(diffusers_mod, cls_name, None) if cls_name else None
        if model_cls is None:
            msg = f"无法在 diffusers 中找到预量化模型类 '{cls_name}'（组件 {component_id.value}）。"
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
                unflattened[1] if len(unflattened) > 1 and isinstance(unflattened[1], dict) else {}
            )
            state_dict = {**leftover, **reconstructed}
        elif isinstance(unflattened, dict):
            state_dict = unflattened
        else:
            msg = f"TorchAO unflatten_tensor_state_dict 返回了未知类型：{type(unflattened)}"
            raise TypeError(msg)
        if state_dict is not raw_sd:
            raw_sd.clear()
        del unflattened

    # 2.5 Comfy-Org Wan 2.2 原生键名映射 + FP8-Scaled 缩放因子分离
    fp8_weight_scales: dict[str, Any] = {}
    is_wan_transformer = type(model).__name__ == "WanTransformer3DModel"
    if is_wan_transformer and any(
        k.startswith(("blocks.", "model.diffusion_model.")) for k in state_dict
    ):
        sfu_mod = importlib.import_module("diffusers.loaders.single_file_utils")
        convert_fn = getattr(sfu_mod, "convert_wan_transformer_to_diffusers", None)
        if callable(convert_fn):
            state_dict = convert_fn(state_dict)

    for key in list(state_dict.keys()):
        if key == "scaled_fp8" or key.endswith((".scale_input", ".comfy_quant")):
            state_dict.pop(key)
        elif key.endswith(".scale_weight"):
            fp8_weight_scales[key[: -len(".scale_weight")]] = state_dict.pop(key)

    if is_wan_transformer and fp8_weight_scales:
        # Comfy-Org FP8 权重中的非 FP8 层（patch_embedding / norm / modulation / bias）
        # 默认为 float16，统一转成 compute dtype（BF16）以与 UMT5/VAE 对齐并杜绝 FP16 溢出。
        torch_mod_cast = importlib.import_module("torch")
        for key, tensor in list(state_dict.items()):
            if (
                hasattr(tensor, "dtype")
                and tensor.dtype == torch_mod_cast.float16
                and dtype != torch_mod_cast.float16
            ):
                state_dict[key] = tensor.to(dtype=dtype)

    # 3. 按 assign=True 原地注入预量化张量，保留 Float8Tensor/Int8Tensor 子类语义
    missing, unexpected = model.load_state_dict(state_dict, assign=True, strict=False)
    state_dict.clear()
    raw_sd.clear()
    del state_dict, raw_sd
    if hasattr(model, "tie_weights"):
        with contextlib.suppress(Exception):
            model.tie_weights()
    if fp8_weight_scales:
        wrapped_scaled = _wrap_scaled_fp8_modules(model, fp8_weight_scales, dtype)
        if wrapped_scaled > 0:
            logger.info(
                "已为单文件 FP8-Scaled 模型 %s 的 %d 个线性层启用按层缩放反量化（计算精度=%s）",
                component_id.value,
                wrapped_scaled,
                dtype,
            )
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
    # SM89+（L4 / 4090 / H100）上将 TorchAO Int8WeightOnly DiT 线性层原地转写为
    # 1-byte 普通 float8_e4m3fn + 缩放因子，直连硬件 242 TFLOPS FP8 Tensor Core (_scaled_mm)：
    # - Qwen-Image 2.1 等常规 DiT 提速 3-4 倍；
    # - H3-Image 33B 等 convrot_hadamard_v1 模型同样兼容（旋转后权重分布更平滑，
    #   且去除 TorchAO 子类后 Partial BlockSwap H2D 搬运可由 60s 压降至 ~2-4s）
    if (
        hardware.supports_fp8
        and has_torchao_meta
        and kind in (ComponentKind.DIT_IMAGE, ComponentKind.DIT_VIDEO)
    ):
        promoted_fp8 = _promote_torchao_int8_dit_to_sm89_fp8(model, dtype)
        if promoted_fp8 > 0:
            logger.info(
                "已将 %s 的 %d 个 TorchAO Int8 层转写为 SM89 硬件 FP8-Scaled (_scaled_mm)",
                component_id.value,
                promoted_fp8,
            )
        if load_device.startswith("cuda") and flush_cuda_cache is not None:
            # 直载 GPU + 原地 FP8 转写会产生临时 FP32 显存碎片，立即归还 CachingAllocator，
            # 确保后续 mem_get_info() 读到真实空闲显存（如 Qwen 2.1 全常驻判断）。
            flush_cuda_cache()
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
    if flush_cuda_cache is not None and hardware.cuda_available:
        flush_cuda_cache()
    return model
