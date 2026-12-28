from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import sys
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


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def probe_available_attention_backends(
    hardware: HardwareProfile,
    *,
    has_sage: bool | None = None,
    has_flash_attn: bool | None = None,
    has_kernels: bool | None = None,
) -> tuple[AttentionBackend, ...]:
    """探测当前 GPU 与 Python 环境中支持的全部 Attention 加速后端。

    优先列出基于 Hugging Face `kernels` 的零编译预编译 Hub 内核，
    让 Google Colab 无需从源码编译 CUDA C++ 扩展即可秒级启动。
    """
    kernels_ok = _has_module("kernels") if has_kernels is None else has_kernels
    sage_ok = _has_module("sageattention") if has_sage is None else has_sage
    flash_ok = _has_module("flash_attn") if has_flash_attn is None else has_flash_attn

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

    if hardware.sm_major >= 8 and sage_ok:
        available.append(AttentionBackend.SAGE)
    if hardware.sm_major >= 8 and flash_ok:
        available.append(AttentionBackend.FLASH2)

    available.append(AttentionBackend.NATIVE_SDPA)
    return tuple(available)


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
                AttentionBackend.SAGE,
                AttentionBackend.FLASH2,
                AttentionBackend.NATIVE_SDPA,
            )
        elif hardware.sm_major >= 9:
            preference = (
                AttentionBackend.SAGE_HUB,
                AttentionBackend.FLASH4_HUB,
                AttentionBackend.FLASH3_HUB,
                AttentionBackend.FLASH2_HUB,
                AttentionBackend.SAGE,
                AttentionBackend.FLASH2,
                AttentionBackend.NATIVE_SDPA,
            )
        else:
            preference = (
                AttentionBackend.SAGE_HUB,
                AttentionBackend.FLASH2_HUB,
                AttentionBackend.SAGE,
                AttentionBackend.FLASH2,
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


def apply_attention_backend(transformer: Any, backend: AttentionBackend) -> str:
    """将选定的 Attention 后端注入到 Diffusers DiT 主干网络，并支持逐级安全回退与状态日志。"""
    if transformer is None or not hasattr(transformer, "set_attention_backend"):
        return AttentionBackend.NATIVE_SDPA.value

    candidates = _fallback_attention_chain(backend)
    for idx, cand in enumerate(candidates):
        if cand in _REMOTE_TRUST_BACKENDS:
            _enable_diffusers_remote_kernels()
        try:
            transformer.set_attention_backend(cand.value)
        except Exception as exc:
            if idx + 1 < len(candidates):
                logger.warning(
                    "启用注意力后端 '%s' 失败（%s），将尝试回退到 '%s'。",
                    cand.value,
                    exc,
                    candidates[idx + 1].value,
                )
            else:
                logger.warning(
                    "启用注意力后端 '%s' 失败（%s），保持默认注意力实现。",
                    cand.value,
                    exc,
                )
        else:
            if getattr(transformer, "_h3_logged_attn_backend", None) != cand.value:
                with contextlib.suppress(Exception):
                    transformer._h3_logged_attn_backend = cand.value
                logger.info(
                    "注意力计算后端已生效：%s（模型=%s）",
                    cand.value,
                    type(transformer).__name__,
                )
            return cand.value
    return AttentionBackend.NATIVE_SDPA.value
