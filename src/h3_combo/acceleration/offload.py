from __future__ import annotations

import contextlib
import importlib
import importlib.util
import logging
from typing import Any, assert_never

from h3_combo.acceleration.block_swap import apply_partial_block_swap
from h3_combo.acceleration.config import OffloadEngine
from h3_combo.catalog import StorageTier
from h3_combo.config import HardwareProfile

logger = logging.getLogger(__name__)


def is_mmgp_installed() -> bool:
    return importlib.util.find_spec("mmgp") is not None


def resolve_offload_engine(
    requested: OffloadEngine,
    execution_tier: StorageTier,
    *,
    mmgp_installed: bool | None = None,
) -> tuple[OffloadEngine, str | None]:
    """根据当前执行存储层级选择最优显存换页/常驻引擎。"""
    has_mmgp = is_mmgp_installed() if mmgp_installed is None else mmgp_installed

    if execution_tier == StorageTier.VRAM and requested in (
        OffloadEngine.AUTO,
        OffloadEngine.NONE_RESIDENT,
    ):
        return OffloadEngine.NONE_RESIDENT, None

    if requested == OffloadEngine.AUTO:
        if execution_tier == StorageTier.OFFLOAD_STREAM:
            if has_mmgp:
                return OffloadEngine.MMGP, None
            return (
                OffloadEngine.PARTIAL_BLOCK_SWAP,
                "已自动启用 Partial BlockSwap（前 M 块常驻显存 + 尾部双流异步换页，零 D2H 写回）。",
            )
        return OffloadEngine.NONE_RESIDENT, None

    if requested == OffloadEngine.MMGP and not has_mmgp:
        return (
            OffloadEngine.PARTIAL_BLOCK_SWAP,
            "已指定 offload_engine='mmgp' 但环境未安装，已自动切换为 Partial BlockSwap 异步换页。",
        )

    if requested == OffloadEngine.NONE_RESIDENT and execution_tier == StorageTier.OFFLOAD_STREAM:
        fallback = OffloadEngine.MMGP if has_mmgp else OffloadEngine.PARTIAL_BLOCK_SWAP
        return (
            fallback,
            (
                "当前显卡需启用 OFFLOAD_STREAM 防 OOM，"
                f"已自动将 none_resident 切换为 '{fallback.value}'。"
            ),
        )

    return requested, None


def _is_modular_pipeline(pipe: Any) -> bool:
    """判断流水线是否为 Diffusers ModularPipeline（由 ComponentsManager 托管组件）。"""
    return (
        getattr(pipe, "components_manager", None) is not None
        or getattr(pipe, "_components_manager", None) is not None
        or hasattr(pipe, "update_components")
    )


def apply_offload_engine(
    pipe: Any,
    transformer: Any | None,
    engine: OffloadEngine,
    hardware: HardwareProfile,
    *,
    reserve_vram_gb: float = 4.0,
    coalesce_swapped: bool = True,
) -> str:
    """将选定的显存换页引擎挂载到 Diffusers 推理流水线或 DiT 主干上。"""
    # Diffusers group_offload 的 use_stream=True 会把全部参数 pin_memory() 为不可换出锁页内存，
    # 在 Colab 53 GB 容器中叠加 33B 编码器极易触发 Linux OOM Killer (SIGKILL)。
    allow_stream = hardware.total_ram_gb >= 64.0
    match engine:
        case OffloadEngine.NONE_RESIDENT:
            cm = getattr(pipe, "components_manager", None) or getattr(
                pipe, "_components_manager", None
            )
            if cm is not None and hasattr(cm, "disable_auto_cpu_offload"):
                with contextlib.suppress(Exception):
                    cm.disable_auto_cpu_offload()
            if (
                transformer is not None
                and hasattr(transformer, "to")
                and not (
                    getattr(transformer, "is_loaded_in_4bit", False)
                    or getattr(transformer, "is_loaded_in_8bit", False)
                )
            ):
                transformer.to("cuda")
            return engine.value
        case OffloadEngine.PARTIAL_BLOCK_SWAP:
            target = transformer if transformer is not None else pipe
            try:
                swap_plan = apply_partial_block_swap(
                    target,
                    hardware,
                    reserve_vram_gb=reserve_vram_gb,
                    coalesce_swapped=coalesce_swapped,
                )
                if swap_plan is not None:
                    return (
                        f"partial_block_swap:{swap_plan.resident_blocks}/{swap_plan.total_blocks}"
                    )
            except Exception as exc:
                logger.warning(
                    "Partial BlockSwap 挂载失败（%s），自动回退到 Diffusers 分组异步卸载。",
                    exc,
                )
            return apply_offload_engine(
                pipe,
                transformer,
                OffloadEngine.DIFFUSERS_GROUP_STREAM,
                hardware,
                reserve_vram_gb=reserve_vram_gb,
                coalesce_swapped=coalesce_swapped,
            )
        case OffloadEngine.MMGP:
            # ModularPipeline 由 ComponentsManager 托管，优先走 Partial BlockSwap
            if _is_modular_pipeline(pipe):
                return apply_offload_engine(
                    pipe,
                    transformer,
                    OffloadEngine.PARTIAL_BLOCK_SWAP,
                    hardware,
                    reserve_vram_gb=reserve_vram_gb,
                    coalesce_swapped=coalesce_swapped,
                )
            try:
                offload_mod = importlib.import_module("mmgp.offload")
                profile_type = offload_mod.profile_type
                profile = (
                    getattr(profile_type, "HighRAM_HighVRAM_Fastest", None)
                    or getattr(profile_type, "HighRAM_HighVRAM", 1)
                    if hardware.total_vram_gb >= 38.0
                    else (
                        getattr(profile_type, "HighRAM_LowVRAM_Fast", None)
                        or getattr(profile_type, "HighRAM_LowVRAM", None)
                        or getattr(profile_type, "LowRAM_LowVRAM", 4)
                    )
                )
                offload_mod.profile(pipe, profile, quantizeTransformer=False)
            except Exception as exc:
                logger.warning(
                    "mmgp.offload.profile 挂载失败（%s），自动回退到 Partial BlockSwap 异步换页。",
                    exc,
                )
                return apply_offload_engine(
                    pipe,
                    transformer,
                    OffloadEngine.PARTIAL_BLOCK_SWAP,
                    hardware,
                    reserve_vram_gb=reserve_vram_gb,
                    coalesce_swapped=coalesce_swapped,
                )
            else:
                return f"mmgp:{profile}"
        case OffloadEngine.DIFFUSERS_GROUP_STREAM:
            try:
                torch_mod = importlib.import_module("torch")
                target = transformer if transformer is not None else pipe
                if getattr(target, "_h3_group_offload_applied", False):
                    return engine.value
                if hasattr(target, "enable_group_offload"):
                    try:
                        target.enable_group_offload(
                            onload_device=torch_mod.device("cuda"),
                            offload_device=torch_mod.device("cpu"),
                            offload_type="block_level",
                            num_blocks_per_group=2,
                            use_stream=allow_stream,
                            low_cpu_mem_usage=True,
                        )
                    except TypeError:
                        target.enable_group_offload(
                            onload_device=torch_mod.device("cuda"),
                            offload_device=torch_mod.device("cpu"),
                            offload_type="block_level",
                            num_blocks_per_group=2,
                            use_stream=False,
                        )
                    except Exception:
                        target.enable_group_offload(
                            onload_device=torch_mod.device("cuda"),
                            offload_device=torch_mod.device("cpu"),
                            offload_type="block_level",
                            num_blocks_per_group=2,
                            use_stream=False,
                            low_cpu_mem_usage=True,
                        )
                    target._h3_group_offload_applied = True
                    return engine.value
            except Exception as exc:
                logger.warning("分组异步卸载启用失败（%s），自动回退到自动 CPU 卸载。", exc)
            return apply_offload_engine(
                pipe, transformer, OffloadEngine.DIFFUSERS_AUTO_CPU, hardware
            )
        case OffloadEngine.DIFFUSERS_AUTO_CPU:
            cm = getattr(pipe, "components_manager", None) or getattr(
                pipe, "_components_manager", None
            )
            if cm is not None:
                cm.enable_auto_cpu_offload(device="cuda")
                return "diffusers_components_manager"
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                return engine.value
            return "noop"
        case OffloadEngine.AUTO:
            return engine.value
        case _:
            assert_never(engine)
