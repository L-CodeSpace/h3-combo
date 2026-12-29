from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import sys
import threading
from typing import Any

from h3_combo.acceleration.config import AttentionBackend
from h3_combo.config import HardwareProfile

logger = logging.getLogger(__name__)

_REMOTE_TRUST_BACKENDS = frozenset(
    {
        AttentionBackend.SAGE_HUB,
        AttentionBackend.SAGE_BLACKWELL_HUB,
    }
)


# 单 GPU 进程内 Torch/CUDA ABI 固定。只有明确无匹配构建的后端才跨模型跳过。
_missing_builds: set[AttentionBackend] = set()
_backend_lock = threading.Lock()


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def probe_available_attention_backends(
    hardware: HardwareProfile,
    *,
    has_kernels: bool | None = None,
) -> tuple[AttentionBackend, ...]:
    """探测当前 GPU 与 Python 环境中支持的全部预编译 Hub Attention 加速后端。"""
    kernels_ok = _has_module("kernels") if has_kernels is None else has_kernels

    available: list[AttentionBackend] = []
    if kernels_ok:
        if hardware.sm_major >= 10:
            available.append(AttentionBackend.SAGE_BLACKWELL_HUB)
        if hardware.sm_major >= 8:
            available.append(AttentionBackend.SAGE_HUB)
        if hardware.sm_major >= 9:
            available.append(AttentionBackend.FLASH4_HUB)
            available.append(AttentionBackend.FLASH3_HUB)
        if hardware.sm_major >= 8:
            available.append(AttentionBackend.FLASH2_HUB)

    available.append(AttentionBackend.NATIVE_SDPA)
    return tuple(item for item in available if item not in _missing_builds)


def resolve_attention_backend(
    requested: AttentionBackend,
    hardware: HardwareProfile,
    available: tuple[AttentionBackend, ...],
) -> tuple[AttentionBackend, str | None]:
    """按 GPU 算力优先选择最快的可用预编译后端，不可用时自动安全回退。"""
    if requested == AttentionBackend.AUTO:
        if hardware.sm_major >= 10:
            preference: tuple[AttentionBackend, ...] = (
                AttentionBackend.SAGE_BLACKWELL_HUB,
                AttentionBackend.FLASH4_HUB,
                AttentionBackend.SAGE_HUB,
                AttentionBackend.FLASH3_HUB,
                AttentionBackend.FLASH2_HUB,
                AttentionBackend.NATIVE_SDPA,
            )
        elif hardware.sm_major >= 9:
            preference = (
                AttentionBackend.SAGE_HUB,
                AttentionBackend.FLASH4_HUB,
                AttentionBackend.FLASH3_HUB,
                AttentionBackend.FLASH2_HUB,
                AttentionBackend.NATIVE_SDPA,
            )
        else:
            preference = (
                AttentionBackend.SAGE_HUB,
                AttentionBackend.FLASH2_HUB,
                AttentionBackend.NATIVE_SDPA,
            )
        for cand in preference:
            if cand in available:
                return cand, None
        return AttentionBackend.NATIVE_SDPA, None

    if requested in available:
        return requested, None

    fallback = available[0] if available else AttentionBackend.NATIVE_SDPA
    note = (
        f"所选注意力后端 '{requested.value}' 在当前设备 "
        f"{hardware.device_name} (SM{hardware.sm_major}{hardware.sm_minor}) 上不可用，"
        f"已自动回退为 '{fallback.value}'。"
    )
    return fallback, note


def _enable_diffusers_remote_kernels() -> None:
    """放行 diffusers 远程预编译 Hub 内核（如 SageAttention），并同步已导入模块常量。"""
    os.environ["DIFFUSERS_TRUST_REMOTE_KERNELS"] = "true"
    for mod_name in (
        "diffusers.utils.constants",
        "diffusers.models.attention_dispatch",
    ):
        mod_obj: Any = sys.modules.get(mod_name)
        if mod_obj is not None and hasattr(mod_obj, "DIFFUSERS_TRUST_REMOTE_KERNELS"):
            with contextlib.suppress(Exception):
                mod_obj.DIFFUSERS_TRUST_REMOTE_KERNELS = True


def _fallback_attention_chain(backend: AttentionBackend) -> list[AttentionBackend]:
    """构建从最快预编译内核逐级安全降级的回退链，避免一步跌回原生 SDPA。"""
    chain: list[AttentionBackend] = [backend]
    if backend == AttentionBackend.SAGE_BLACKWELL_HUB:
        chain.extend((AttentionBackend.SAGE_HUB, AttentionBackend.FLASH2_HUB))
    elif backend in (
        AttentionBackend.SAGE_HUB,
        AttentionBackend.FLASH4_HUB,
        AttentionBackend.FLASH3_HUB,
    ):
        chain.append(AttentionBackend.FLASH2_HUB)
    if AttentionBackend.NATIVE_SDPA not in chain:
        chain.append(AttentionBackend.NATIVE_SDPA)
    return chain


def _processor_backends(transformer: Any) -> dict[str, int]:
    """读取 Diffusers 写入的处理器配置，不把设置调用成功等同于所有层都命中。"""
    counts: dict[str, int] = {}
    if hasattr(transformer, "modules"):
        for module in transformer.modules():
            processor = getattr(module, "processor", None)
            if processor is None or not hasattr(processor, "_attention_backend"):
                continue
            value = processor._attention_backend
            name = str(getattr(value, "value", value) or "default")
            counts[name] = counts.get(name, 0) + 1
    return counts


def apply_attention_backend(
    transformer: Any,
    backend: AttentionBackend,
    *,
    metrics: dict[str, Any] | None = None,
    low_noise: bool = False,
) -> str:
    """按模型设置后端，区分内核构建不兼容、瞬时失败与实际处理器配置。"""
    notes: list[str] = []
    selected = "unknown"
    candidates = _fallback_attention_chain(backend)
    if transformer is None or not hasattr(transformer, "set_attention_backend"):
        notes.append("模型没有后端设置接口")
    else:
        for cand in candidates:
            # 仅串行化设置，状态查询不等待 Hub 下载。
            with _backend_lock:
                if cand in _missing_builds:
                    notes.append(f"{cand.value} 无匹配构建")
                    continue
                if cand in _REMOTE_TRUST_BACKENDS:
                    _enable_diffusers_remote_kernels()
                try:
                    transformer.set_attention_backend(cand.value)
                except Exception as exc:
                    missing = (
                        cand != AttentionBackend.NATIVE_SDPA
                        and "cannot find a build variant for this system" in str(exc).lower()
                    )
                    if missing:
                        _missing_builds.add(cand)
                    reason = "无匹配构建" if missing else type(exc).__name__
                    notes.append(f"{cand.value} {reason}")
                    logger.warning(
                        "注意力后端 %s 设置失败%s：%s",
                        cand.value,
                        "（无匹配构建，本进程跳过）" if missing else "",
                        str(exc).splitlines()[0] if missing else exc,
                    )
                    continue
                selected = cand.value
                break

    counts = _processor_backends(transformer)
    if counts:
        selected = next(iter(counts)) if len(counts) == 1 else "mixed"
    elif selected != "unknown" and hasattr(transformer, "modules"):
        notes.append("未找到可核对的注意力处理器")
        selected = "unknown"
    if metrics is not None:
        prefix = "attention_low_noise" if low_noise else "attention"
        metrics[prefix] = selected
        metrics[f"{prefix}_processors"] = counts
        if notes:
            metrics[f"{prefix}_notes"] = notes
    if (
        transformer is not None
        and getattr(transformer, "_h3_logged_attn_backend", None) != selected
    ):
        with contextlib.suppress(Exception):
            transformer._h3_logged_attn_backend = selected
        logger.info(
            "注意力后端 %s（模型=%s，处理器=%s）", selected, type(transformer).__name__, counts
        )
    return selected
