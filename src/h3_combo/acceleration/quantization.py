from __future__ import annotations

import importlib
import logging
from typing import Any, assert_never

from h3_combo.acceleration.config import AccelerationConfig
from h3_combo.catalog import COMPONENTS, ComponentId, ComponentKind, QuantMode
from h3_combo.config import HardwareProfile

logger = logging.getLogger(__name__)


def resolve_quant_mode(
    requested: QuantMode,
    hardware: HardwareProfile,
    *,
    is_distilled_flash: bool = False,
) -> tuple[QuantMode, str | None]:
    """根据 GPU 架构校验并修正权重量化精度。"""
    if is_distilled_flash and requested != QuantMode.BF16:
        if requested != QuantMode.INT8_CONVROT:
            return (
                QuantMode.INT8_CONVROT,
                "HyperFlow H3 Flash 原生使用预量化的 W8A8 INT8 ConvRot 权重。",
            )
        return QuantMode.INT8_CONVROT, None

    if requested == QuantMode.FP8_WO and not hardware.supports_fp8:
        return (
            QuantMode.INT8_WO,
            f"GPU {hardware.device_name} (SM{hardware.sm_major}{hardware.sm_minor}) "
            "不支持原生 FP8 Tensor Core，已自动将 fp8_weight_only 调整为 int8_weight_only。",
        )
    return requested, None


def resolve_load_quant(
    component_id: ComponentId, config: AccelerationConfig, hardware: HardwareProfile
) -> QuantMode:
    """全局精度作用于可切换的 H3 权重。固定格式的 Flash、Wan 等仍沿用自身来源。"""
    spec = COMPONENTS[component_id]
    if component_id == ComponentId.H3_TEXT_ENCODER:
        requested = config.text_encoder_quant
    elif (
        component_id.name.startswith("H3_")
        and spec.kind in (ComponentKind.DIT_IMAGE, ComponentKind.DIT_VIDEO)
        and spec.default_quant != QuantMode.INT8_CONVROT
    ):
        requested = config.dit_quant
    else:
        return spec.default_quant
    quant, _ = resolve_quant_mode(requested, hardware)
    return quant if quant in spec.size_gb_by_quant else spec.default_quant


def build_quantization_config(quant_mode: QuantMode, hardware: HardwareProfile) -> Any | None:
    """构造 Diffusers 的 TorchAoConfig，用于加载时动态执行 INT8/FP8 权重量化。

    优先使用 Diffusers MiniMax-H3 官方推荐的 `Int8WeightOnlyConfig(version=2)`，
    使量化后张量支持 `pin_memory` 与流式 Group Offload；旧版 torchao 自动回退字符串模式。
    """
    effective, _ = resolve_quant_mode(quant_mode, hardware)
    match effective:
        case QuantMode.BF16 | QuantMode.INT8_CONVROT:
            return None
        case QuantMode.INT8_WO:
            quant_type: Any = "int8_weight_only"
            try:
                tao_q = importlib.import_module("torchao.quantization")
                int8_cfg_cls = getattr(tao_q, "Int8WeightOnlyConfig", None)
                if int8_cfg_cls is not None:
                    quant_type = int8_cfg_cls(version=2)
            except Exception:
                quant_type = "int8_weight_only"
        case QuantMode.FP8_WO:
            quant_type = "float8_weight_only"
        case _:
            assert_never(effective)

    try:
        diffusers_mod = importlib.import_module("diffusers")
        torchao_cfg_cls = diffusers_mod.TorchAoConfig
        return torchao_cfg_cls(quant_type=quant_type)
    except Exception as exc:
        logger.warning(
            "TorchAoConfig (%s) 不可用（%s），将不启用 TorchAO 动态量化继续加载。",
            quant_type,
            exc,
        )
        return None
