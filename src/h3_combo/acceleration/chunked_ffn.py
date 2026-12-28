from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
import math
from typing import Any

from h3_combo.acceleration.block_swap import find_transformer_blocks

logger = logging.getLogger(__name__)

_FFN_ATTR_CANDIDATES = ("ff", "ffn", "mlp", "feed_forward")


def _is_single_tensor_forward(mod: Any) -> bool:
    """确认子模块 forward 仅接受单个必填输入张量，避免破坏带 AdaLN/额外参数的前馈层。"""
    fwd = getattr(mod, "forward", None)
    if not callable(fwd):
        return False
    try:
        sig = inspect.signature(fwd)
    except (TypeError, ValueError):
        return False
    required_positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        and p.default is inspect.Parameter.empty
    ]
    return len(required_positional) == 1


def _choose_num_chunks(seq_len: int, *, min_seq_len: int, max_chunks: int) -> int:
    if seq_len < min_seq_len or max_chunks <= 1:
        return 1
    chunks = max(2, math.ceil(seq_len / max(min_seq_len, 1)))
    return min(chunks, max_chunks)


def apply_chunked_feed_forward(
    model: Any,
    *,
    min_seq_len: int = 4096,
    max_chunks: int = 4,
) -> int:
    """为 DiT Transformer Block 挂载分块前馈（Chunked FeedForward）以压低高分/长视频激活显存。

    借鉴 `ComfyUI-MiniMax-H3-Optimization-Suite` 与 Diffusers `FeedForward.set_chunk_feed_forward`：
    - 仅当输入为 3D 张量 `(B, S, D)` 且序列长度 `S >= min_seq_len`（如 2K+ 大图、5-15s 视频）时，
      沿 token 维切分为 2..`max_chunks` 块顺序计算再拼接，可降低 2-3 GB FFN 峰值激活显存；
    - 小图或短序列零额外开销；已挂载时保持幂等不重复包装。
    """
    if model is None:
        return 0
    existing = getattr(model, "_h3_chunked_ffn_modules", None)
    if isinstance(existing, list) and existing:
        return len(existing)

    found = find_transformer_blocks(model)
    if found is None:
        return 0
    _, block_list = found

    torch_mod = importlib.import_module("torch")
    wrapped_modules: list[Any] = []
    seen_ids: set[int] = set()

    for blk in block_list:
        for attr in _FFN_ATTR_CANDIDATES:
            ff_mod = getattr(blk, attr, None)
            if ff_mod is None or id(ff_mod) in seen_ids:
                continue
            if getattr(ff_mod, "_h3_chunked_ffn_orig_forward", None) is not None:
                seen_ids.add(id(ff_mod))
                wrapped_modules.append(ff_mod)
                continue
            if not _is_single_tensor_forward(ff_mod):
                continue

            orig_forward = ff_mod.forward

            def _make_chunked_forward(orig_fn: Any) -> Any:
                def _chunked_forward(*args: Any, **kwargs: Any) -> Any:
                    if kwargs or len(args) != 1:
                        return orig_fn(*args, **kwargs)
                    hidden = args[0]
                    if (
                        not hasattr(hidden, "ndim")
                        or not hasattr(hidden, "shape")
                        or int(hidden.ndim) != 3
                    ):
                        return orig_fn(hidden)
                    seq_len = int(hidden.shape[1])
                    n_chunks = _choose_num_chunks(
                        seq_len, min_seq_len=min_seq_len, max_chunks=max_chunks
                    )
                    if n_chunks <= 1:
                        return orig_fn(hidden)
                    chunk_outputs = [
                        orig_fn(chunk) for chunk in torch_mod.chunk(hidden, n_chunks, dim=1)
                    ]
                    return torch_mod.cat(chunk_outputs, dim=1)

                return _chunked_forward

            ff_mod._h3_chunked_ffn_orig_forward = orig_forward
            ff_mod.forward = _make_chunked_forward(orig_forward)
            seen_ids.add(id(ff_mod))
            wrapped_modules.append(ff_mod)
            break

    if wrapped_modules:
        model._h3_chunked_ffn_modules = wrapped_modules
        logger.info(
            "已为 %s 的 %d 个 Transformer Block 启用 Chunked FeedForward"
            "（min_seq_len=%d，max_chunks=%d）",
            type(model).__name__,
            len(wrapped_modules),
            min_seq_len,
            max_chunks,
        )
    return len(wrapped_modules)


def remove_chunked_feed_forward(model: Any) -> int:
    """卸载 Chunked FeedForward 包装并恢复所有前馈子模块的原始 forward。"""
    if model is None:
        return 0
    wrapped_modules = getattr(model, "_h3_chunked_ffn_modules", None)
    if not isinstance(wrapped_modules, list):
        return 0
    restored = 0
    for ff_mod in wrapped_modules:
        orig = getattr(ff_mod, "_h3_chunked_ffn_orig_forward", None)
        if orig is not None:
            ff_mod.forward = orig
            with contextlib.suppress(Exception):
                delattr(ff_mod, "_h3_chunked_ffn_orig_forward")
            restored += 1
    with contextlib.suppress(Exception):
        delattr(model, "_h3_chunked_ffn_modules")
    return restored
