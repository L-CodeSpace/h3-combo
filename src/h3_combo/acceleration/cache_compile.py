from __future__ import annotations

import importlib
import logging
from typing import Any, assert_never

from h3_combo.acceleration.attention import (
    probe_available_attention_backends,
    resolve_attention_backend,
)
from h3_combo.acceleration.block_swap import find_transformer_blocks
from h3_combo.acceleration.config import (
    AccelerationConfig,
    AttentionBackend,
    CacheStrategy,
    CompileMode,
    H3TextEncoderMode,
    H3VideoVaeMode,
    OffloadEngine,
    ResolvedAccelerationPlan,
)
from h3_combo.acceleration.offload import resolve_offload_engine
from h3_combo.acceleration.quantization import resolve_quant_mode
from h3_combo.acceleration.taylor_cache import (
    apply_mag_residual_cache,
    apply_taylor_residual_cache,
)
from h3_combo.catalog import StorageTier
from h3_combo.config import HardwareProfile

logger = logging.getLogger(__name__)


def resolve_h3_text_encoder_mode(
    requested: H3TextEncoderMode,
    hardware: HardwareProfile,
) -> tuple[H3TextEncoderMode, str | None]:
    """按硬件内存/显存自动分流 H3 家族编码器（低内存/24G 卡自动走 8B ClipProj 免重载 DiT）。"""
    match requested:
        case H3TextEncoderMode.AUTO:
            if hardware.total_ram_gb < 64.0 or hardware.total_vram_gb < 36.0:
                return (
                    H3TextEncoderMode.CLIPPROJ_8B,
                    (
                        "当前内存/显存受限，H3 家族已自动启用 8B ClipProj"
                        "（复用 8.8 GB Qwen3-VL-8B + 604 MB 投影层，常驻内存免 60s 重载 DiT）。"
                    ),
                )
            return H3TextEncoderMode.FULL_32B, None
        case H3TextEncoderMode.CLIPPROJ_8B:
            return H3TextEncoderMode.CLIPPROJ_8B, None
        case H3TextEncoderMode.CLIPPROJ_4B:
            return H3TextEncoderMode.CLIPPROJ_4B, None
        case H3TextEncoderMode.FULL_32B:
            if hardware.total_ram_gb < 64.0:
                return (
                    H3TextEncoderMode.FULL_32B,
                    "已手动指定 32B 原版编码器（低内存容器需双阶段磁盘重载，新提示词耗时较长）。",
                )
            return H3TextEncoderMode.FULL_32B, None
        case _:
            assert_never(requested)


def resolve_h3_video_vae_mode(
    requested: H3VideoVaeMode,
    *,
    use_light_vae: bool,
) -> tuple[H3VideoVaeMode, bool, str | None]:
    """解析最终生效的 H3 视频 VAE 档位与快速开关状态（保持 use_light_vae 向后兼容）。"""
    match requested:
        case H3VideoVaeMode.AUTO:
            if use_light_vae:
                return (
                    H3VideoVaeMode.LIGHT_12L,
                    True,
                    "已启用快速视频 VAE（默认 LightVAE-Lite 12 层 + SM89 FP8，Apache-2.0）。",
                )
            return H3VideoVaeMode.STOCK_36L, False, None
        case H3VideoVaeMode.STOCK_36L:
            return H3VideoVaeMode.STOCK_36L, False, None
        case H3VideoVaeMode.FAST_8L:
            return (
                H3VideoVaeMode.FAST_8L,
                True,
                (
                    "已启用 FastH3 8 层极速视频解码器"
                    "（1.02 GB + SM89 FP8，较原版 36 层省 4.5× 层数）。"
                ),
            )
        case H3VideoVaeMode.LIGHT_12L:
            return (
                H3VideoVaeMode.LIGHT_12L,
                True,
                "已启用 LightVAE-Lite 12 层均衡视频解码器（Apache-2.0 + SM89 FP8）。",
            )
        case H3VideoVaeMode.SOL_24L:
            return (
                H3VideoVaeMode.SOL_24L,
                True,
                "已启用 Sol-H3-VAE 24 层非因果高清视频解码器（45.4 dB 无损 + SM89 FP8）。",
            )
        case _:
            assert_never(requested)


def resolve_cache_strategy(
    requested: CacheStrategy,
    *,
    is_distilled_flash: bool,
) -> tuple[CacheStrategy, str | None]:
    """安全护栏：对 4-8 步少步蒸馏的 Flash 模型强制禁用跳步缓存，避免画质与动作崩坏。"""
    if is_distilled_flash and requested != CacheStrategy.NONE:
        return (
            CacheStrategy.NONE,
            (
                f"已自动禁用 '{requested.value}' 跳步缓存，"
                "以保证 4-8 步 HyperFlow H3 Flash 的画质与音画同步。"
            ),
        )
    return requested, None


def resolve_compile_mode(
    requested: CompileMode,
    *,
    offload_engine: OffloadEngine,
) -> tuple[CompileMode, str | None]:
    """安全护栏：动态显存卸载时禁止混用 CUDA Graphs 或自动区域编译，防止重编译与钩子冲突。"""
    if requested == CompileMode.REGIONAL_DEFAULT and offload_engine != OffloadEngine.NONE_RESIDENT:
        return (
            CompileMode.OFF,
            "当前已启用动态显存换页，已自动关闭区域编译（regional_default）以避免换页钩子重编译开销。",
        )
    if requested == CompileMode.REDUCE_OVERHEAD and offload_engine != OffloadEngine.NONE_RESIDENT:
        return (
            CompileMode.SAFE_NO_CUDAGRAPHS,
            "当前已启用动态显存卸载，已将 torch.compile 从 'reduce-overhead'（CUDA Graphs）"
            "自动降级为 'max-autotune-no-cudagraphs'。",
        )
    return requested, None


def resolve_acceleration_plan(
    config: AccelerationConfig,
    hardware: HardwareProfile,
    *,
    is_distilled_flash: bool,
    execution_tier: StorageTier,
    available_attention: tuple[AttentionBackend, ...] | None = None,
) -> ResolvedAccelerationPlan:
    """结合硬件能力与安全护栏生成最终可执行的加速方案。"""
    notes: list[str] = []
    avail_attn = (
        probe_available_attention_backends(hardware)
        if available_attention is None
        else available_attention
    )
    eff_attn, attn_note = resolve_attention_backend(config.attention_backend, hardware, avail_attn)
    if attn_note:
        notes.append(attn_note)

    eff_te_quant, te_note = resolve_quant_mode(
        config.text_encoder_quant, hardware, is_distilled_flash=False
    )
    if te_note:
        notes.append(te_note)

    eff_h3_te_mode, h3_te_note = resolve_h3_text_encoder_mode(config.h3_text_encoder_mode, hardware)
    if h3_te_note:
        notes.append(h3_te_note)

    eff_dit_quant, dit_note = resolve_quant_mode(
        config.dit_quant, hardware, is_distilled_flash=is_distilled_flash
    )
    if dit_note:
        notes.append(dit_note)

    eff_offload, off_note = resolve_offload_engine(config.offload_engine, execution_tier)
    if off_note:
        notes.append(off_note)

    eff_cache, cache_note = resolve_cache_strategy(
        config.cache_strategy, is_distilled_flash=is_distilled_flash
    )
    if cache_note:
        notes.append(cache_note)

    eff_compile, compile_note = resolve_compile_mode(
        config.compile_mode, offload_engine=eff_offload
    )
    if compile_note:
        notes.append(compile_note)

    eff_vae_mode, eff_use_light_vae, vae_note = resolve_h3_video_vae_mode(
        config.h3_video_vae_mode,
        use_light_vae=config.use_light_vae,
    )
    if vae_note:
        notes.append(vae_note)

    return ResolvedAccelerationPlan(
        attention_backend=eff_attn,
        text_encoder_quant=eff_te_quant,
        h3_text_encoder_mode=eff_h3_te_mode,
        dit_quant=eff_dit_quant,
        offload_engine=eff_offload,
        cache_strategy=eff_cache,
        cache_threshold=config.cache_threshold,
        compile_mode=eff_compile,
        enable_tf32=config.enable_tf32,
        enable_tiled_vae=config.enable_tiled_vae,
        use_light_vae=eff_use_light_vae,
        h3_video_vae_mode=eff_vae_mode,
        enable_prompt_cache=config.enable_prompt_cache,
        enable_late_cfg_skip=config.enable_late_cfg_skip,
        available_attention_backends=avail_attn,
        guardrail_notes=tuple(notes),
    )


def configure_cuda_global_flags(enable_tf32: bool) -> None:
    """配置全局 CUDA TF32 矩阵加速与 cuDNN 自动调优开关。"""
    try:
        torch_mod = importlib.import_module("torch")
        if not torch_mod.cuda.is_available():
            return
        torch_mod.backends.cuda.matmul.allow_tf32 = enable_tf32
        torch_mod.backends.cudnn.allow_tf32 = enable_tf32
        torch_mod.backends.cudnn.benchmark = enable_tf32
    except ImportError:
        pass


def unwrap_compiled_modules(model: Any) -> int:
    """清除模块及子块上的 torch.compile 区域编译包装，防动态换页触发设备错配。"""
    if model is None:
        return 0
    unwrapped = 0
    modules_iter = model.modules() if hasattr(model, "modules") else (model,)
    for mod in modules_iter:
        if getattr(mod, "_compiled_call_impl", None) is not None:
            mod._compiled_call_impl = None
            unwrapped += 1
    if unwrapped > 0:
        logger.info(
            "已卸载 %s 的 %d 个区域编译子模块包装，确保动态显存换页安全回退。",
            type(model).__name__,
            unwrapped,
        )
    return unwrapped


def _is_regional_compile_unsafe(transformer: Any) -> bool:
    """识别不兼容 torch.compile 区域编译的自定义量化主干（防图断裂与重编译崩溃）。"""
    if transformer is None:
        return True
    if type(transformer).__name__ == "HyperFlowH3FlashTransformer3DModel":
        return True
    return bool(
        getattr(transformer, "is_loaded_in_4bit", False)
        or getattr(transformer, "is_loaded_in_8bit", False)
    )


def apply_cache_and_compile(
    transformer: Any,
    *,
    cache_strategy: CacheStrategy,
    cache_threshold: float,
    compile_mode: CompileMode,
) -> tuple[Any, list[str]]:
    """为 DiT 主干网络注入残差跳步缓存钩子与安全 torch.compile 图编译。"""
    applied: list[str] = []
    if transformer is None:
        return transformer, applied

    match cache_strategy:
        case CacheStrategy.NONE:
            pass
        case CacheStrategy.TAYLOR_SEER:
            try:
                if apply_taylor_residual_cache(transformer, threshold=cache_threshold):
                    applied.append(f"taylor_seer(threshold={cache_threshold})")
            except Exception as exc:
                logger.warning("TaylorSeer 跳步缓存挂载失败（%s），将以无缓存模式运行。", exc)
        case CacheStrategy.FIRST_BLOCK_CACHE:
            try:
                hooks_mod = importlib.import_module("diffusers.hooks")
                cfg = hooks_mod.FirstBlockCacheConfig(threshold=cache_threshold)
                hooks_mod.apply_first_block_cache(transformer, cfg)
                applied.append(f"first_block_cache(threshold={cache_threshold})")
            except Exception as exc:
                logger.warning("FirstBlockCache 不可用（%s），将以无缓存模式运行。", exc)
        case CacheStrategy.MAG_CACHE:
            native_ok = False
            try:
                diffusers_mod = importlib.import_module("diffusers")
                cfg = diffusers_mod.MagCacheConfig(
                    threshold=cache_threshold,
                    max_skip_steps=3,
                    retention_ratio=0.2,
                )
                transformer.enable_cache(cfg)
                applied.append(f"mag_cache_native(threshold={cache_threshold})")
                native_ok = True
            except Exception as exc:
                logger.debug(
                    "Diffusers 原生 MagCacheConfig 不适用当前模型（%s），改用通用 MagCache。",
                    exc,
                )
            if not native_ok:
                try:
                    if apply_mag_residual_cache(transformer, threshold=cache_threshold):
                        applied.append(f"mag_cache(threshold={cache_threshold})")
                except Exception as exc:
                    logger.warning("通用 MagCache 挂载失败（%s），将以无缓存模式运行。", exc)
        case _:
            assert_never(cache_strategy)

    match compile_mode:
        case CompileMode.OFF:
            pass
        case CompileMode.REGIONAL_DEFAULT:
            if _is_regional_compile_unsafe(transformer):
                logger.info(
                    "已为自定义量化/分片主干 %s 跳过区域编译（保持原生高效 Triton/量化内核）。",
                    type(transformer).__name__,
                )
                return transformer, applied
            try:
                if hasattr(transformer, "compile_repeated_blocks"):
                    try:
                        transformer.compile_repeated_blocks(
                            mode="default", fullgraph=False, dynamic=True
                        )
                    except TypeError:
                        try:
                            transformer.compile_repeated_blocks(mode="default", fullgraph=False)
                        except TypeError:
                            transformer.compile_repeated_blocks(fullgraph=False)
                    applied.append("regional_compile(compile_repeated_blocks)")
                    logger.info(
                        "已为 %s 启用 Diffusers 区域编译（compile_repeated_blocks, mode=default）",
                        type(transformer).__name__,
                    )
                else:
                    found = find_transformer_blocks(transformer)
                    if found is not None:
                        _, block_list = found
                        for blk in block_list:
                            if hasattr(blk, "compile"):
                                blk.compile(mode="default", fullgraph=False)
                        applied.append(f"regional_compile(blocks={len(block_list)})")
                        logger.info(
                            "已为 %s 的 %d 个重复 Block 启用区域编译（mode=default）",
                            type(transformer).__name__,
                            len(block_list),
                        )
            except Exception as exc:
                logger.warning("区域编译失败（%s），将回退为即时模式执行。", exc)
        case CompileMode.DEFAULT | CompileMode.SAFE_NO_CUDAGRAPHS | CompileMode.REDUCE_OVERHEAD:
            try:
                torch_mod = importlib.import_module("torch")
                transformer = torch_mod.compile(transformer, mode=compile_mode.value)
                applied.append(f"torch.compile(mode={compile_mode.value})")
            except Exception as exc:
                logger.warning("torch.compile 编译失败（%s），将回退为即时模式执行。", exc)
        case _:
            assert_never(compile_mode)

    return transformer, applied
