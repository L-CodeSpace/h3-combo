from __future__ import annotations

import contextlib
import importlib
import logging
from dataclasses import dataclass, field
from typing import Any

from h3_combo.acceleration.block_swap import find_transformer_blocks

logger = logging.getLogger(__name__)


@dataclass
class _BranchCacheState:
    """单分支（如 cond 或 uncond）的 TaylorSeer 残差状态机。"""

    step_calls: int = 0
    consecutive_skips: int = 0
    total_skips: int = 0
    prev_blk0_out: Any = None
    prev_tail_residual: Any = None
    prev2_tail_residual: Any = None
    # MagCache 专用幅值轨迹与累积误差状态
    prev_residual_norm: float | None = None
    ema_mag_ratio: float = 1.0
    accumulated_err: float = 0.0
    # 当前 step 临时状态
    current_skip: bool = False
    current_blk0_out: Any = None
    current_predicted_out: Any = None


@dataclass
class _TaylorSeerController:
    """PyTorch 原生通用 TaylorSeer 自适应残差预测跳步控制器（借鉴 Cache-DiT / TaylorSeer）。

    工作原理（模型无关，兼容 Wan 2.2 / MiniMax-H3 / Qwen 2.1 等任意 `blocks` DiT）：
    - 每一步正常执行第 0 个 Transformer Block（计算开销仅占整网 1/N）。
    - 计算第 0 块输出相对上一步的 L1 相对变化率 `rel_delta`：
      - 若未过预热步（`warmup_steps`）或 `rel_delta >= threshold` 或已连跳达 `max_skip_steps`，
        则完整执行后续 `1..N-1` 块，并记录尾部总残差 `R_t = out_{N-1} - out_0`（保留最近 2 步）。
      - 否则触发 **1 阶泰勒外推跳步**：直接跳过第 `1..N-1` 块的计算，
        在最后一个块返回 `out_0 + R_{t-1} + 0.5 * (R_{t-1} - R_{t-2})`！
    - 自动按输入张量 `(shape, dtype)` 区分不同分支；在 CFG 双分支按固定顺序交替调用时，
      可通过 `num_branches=2` 自动维护 cond/uncond 独立残差轨迹，避免串扰。
    """

    threshold: float
    max_skip_steps: int
    warmup_steps: int
    num_branches: int = 1
    _hooks: list[Any] = field(default_factory=list)
    _branches: dict[int, _BranchCacheState] = field(default_factory=dict)
    _call_counter: int = 0
    _active_branch_id: int = 0

    def reset(self, *, num_branches: int | None = None) -> None:
        """每次新生成任务开始前重置历史残差状态，防止跨任务串影。"""
        if num_branches is not None:
            self.num_branches = max(1, int(num_branches))
        self._branches.clear()
        self._call_counter = 0
        self._active_branch_id = 0

    def stats(self) -> dict[str, int]:
        total_calls = sum(b.step_calls for b in self._branches.values())
        total_skips = sum(b.total_skips for b in self._branches.values())
        return {"calls": total_calls, "skips": total_skips}

    def is_current_step_skipping(self) -> bool:
        """供 Partial BlockSwap 联动查询：当前步若命中泰勒跳步，同时免除尾部块 PCIe 预取。"""
        st = self._branches.get(self._active_branch_id)
        return bool(st is not None and st.current_skip)

    def _get_branch(self, branch_id: int) -> _BranchCacheState:
        st = self._branches.get(branch_id)
        if st is None:
            st = _BranchCacheState()
            self._branches[branch_id] = st
        return st

    def _extract_primary_tensor(self, output: Any) -> Any | None:
        if hasattr(output, "detach") and hasattr(output, "shape"):
            return output
        if isinstance(output, (tuple, list)) and output:
            first = output[0]
            if hasattr(first, "detach") and hasattr(first, "shape"):
                return first
        return None

    def _replace_primary_tensor(self, template: Any, new_tensor: Any) -> Any:
        if hasattr(template, "detach") and hasattr(template, "shape"):
            return new_tensor
        if isinstance(template, tuple):
            return (new_tensor, *template[1:])
        if isinstance(template, list):
            return [new_tensor, *template[1:]]
        return new_tensor

    def on_first_block_post(self, _mod: Any, _inp: Any, output: Any) -> Any:
        """Block 0 前向结束后：判定本步是否可进行 Taylor 1 阶残差外推跳过后续 N-1 块。"""
        branch_id = self._call_counter % max(1, self.num_branches)
        self._call_counter += 1
        self._active_branch_id = branch_id
        st = self._get_branch(branch_id)
        st.step_calls += 1
        st.current_skip = False
        st.current_predicted_out = None

        primary = self._extract_primary_tensor(output)
        if primary is None:
            st.current_blk0_out = None
            return output

        st.current_blk0_out = primary.detach()
        can_try_skip = (
            st.step_calls > self.warmup_steps
            and st.prev_blk0_out is not None
            and st.prev_tail_residual is not None
            and st.consecutive_skips < self.max_skip_steps
            and tuple(st.prev_blk0_out.shape) == tuple(primary.shape)
            and tuple(st.prev_tail_residual.shape) == tuple(primary.shape)
        )
        if can_try_skip:
            torch_mod = importlib.import_module("torch")
            with torch_mod.no_grad():
                diff = (primary.detach().float() - st.prev_blk0_out.float()).abs().mean()
                denom = st.prev_blk0_out.float().abs().mean().clamp_min(1e-6)
                rel_delta = float((diff / denom).item())
            if rel_delta < self.threshold:
                st.current_skip = True
                st.consecutive_skips += 1
                st.total_skips += 1
                # 1 阶泰勒预测：R_hat = R_{t-1} + 0.5 * (R_{t-1} - R_{t-2})
                res = st.prev_tail_residual.to(device=primary.device, dtype=primary.dtype)
                if st.prev2_tail_residual is not None and tuple(
                    st.prev2_tail_residual.shape
                ) == tuple(primary.shape):
                    res_prev = st.prev2_tail_residual.to(device=primary.device, dtype=primary.dtype)
                    res = res + 0.5 * (res - res_prev)
                predicted = primary + res
                st.current_predicted_out = self._replace_primary_tensor(output, predicted)
                return output

        # 完整执行路径：更新 Block 0 基线并清零连续跳步计数
        st.consecutive_skips = 0
        return output

    def wrap_tail_block_forward(self, blk: Any, *, is_last: bool) -> Any:
        """包装尾部块 forward：跳步时短路零算力返回，完整步结束时更新残差历史。"""
        orig_forward = blk.forward
        ctrl = self

        def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            st = ctrl._get_branch(ctrl._active_branch_id)
            if st.current_skip:
                if is_last and st.current_predicted_out is not None:
                    return st.current_predicted_out
                # 中间块直接透传第一个隐状态张量（或原始输出结构），零矩阵计算
                return args[0] if args else next(iter(kwargs.values()), None)

            out = orig_forward(*args, **kwargs)
            if is_last and st.current_blk0_out is not None:
                final_primary = ctrl._extract_primary_tensor(out)
                if final_primary is not None and tuple(final_primary.shape) == tuple(
                    st.current_blk0_out.shape
                ):
                    residual = (final_primary.detach() - st.current_blk0_out).detach()
                    st.prev2_tail_residual = st.prev_tail_residual
                    st.prev_tail_residual = residual
                    st.prev_blk0_out = st.current_blk0_out
            return out

        blk._h3_taylor_orig_forward = orig_forward
        blk.forward = _wrapped_forward
        return orig_forward

    def remove(self, tail_blocks: list[Any]) -> None:
        for h in self._hooks:
            with contextlib.suppress(Exception):
                h.remove()
        self._hooks.clear()
        for blk in tail_blocks:
            orig = getattr(blk, "_h3_taylor_orig_forward", None)
            if orig is not None:
                blk.forward = orig
                with contextlib.suppress(Exception):
                    delattr(blk, "_h3_taylor_orig_forward")
        self.reset()


def apply_taylor_residual_cache(
    transformer: Any,
    *,
    threshold: float = 0.08,
    max_skip_steps: int = 2,
    warmup_steps: int = 3,
) -> bool:
    """为任意包含 `blocks`/`transformer_blocks` 的 DiT 主干挂载 TaylorSeer 残差预测跳步缓存。"""
    if transformer is None:
        return False
    existing = getattr(transformer, "_h3_taylor_cache_ctrl", None)
    if type(existing) is _TaylorSeerController:
        existing.threshold = float(threshold)
        existing.max_skip_steps = max(1, int(max_skip_steps))
        existing.warmup_steps = max(1, int(warmup_steps))
        existing.reset()
        return True
    if existing is not None:
        remove_taylor_cache(transformer)

    found = find_transformer_blocks(transformer)
    if found is None:
        return False
    _, block_list = found
    if len(block_list) < 3:
        return False

    ctrl = _TaylorSeerController(
        threshold=float(threshold),
        max_skip_steps=max(1, int(max_skip_steps)),
        warmup_steps=max(1, int(warmup_steps)),
    )
    ctrl._hooks.append(block_list[0].register_forward_hook(ctrl.on_first_block_post))
    tail_blocks = block_list[1:]
    for idx, blk in enumerate(tail_blocks):
        ctrl.wrap_tail_block_forward(blk, is_last=(idx == len(tail_blocks) - 1))

    transformer._h3_taylor_cache_ctrl = ctrl
    transformer._h3_taylor_tail_blocks = tail_blocks
    # 兼容 Diffusers 的 _reset_stateful_cache 钩子（ModularPipeline 每次执行结束后自动调用）
    orig_reset = getattr(transformer, "_reset_stateful_cache", None)

    def _combined_reset() -> None:
        ctrl.reset()
        if callable(orig_reset):
            orig_reset()

    transformer._h3_taylor_orig_reset = orig_reset
    transformer._reset_stateful_cache = _combined_reset
    logger.info(
        "已挂载 TaylorSeer 自适应残差预测跳步缓存"
        "（共 %d 块，threshold=%.3f，max_skip=%d，warmup=%d）",
        len(block_list),
        threshold,
        max_skip_steps,
        warmup_steps,
    )
    return True


@dataclass
class _MagCacheController(_TaylorSeerController):
    """通用模型无关 MagCache（Magnitude-Aware Cache，借鉴 Zehong-Ma/MagCache）。

    相比简单残差复用，MagCache 额外追踪相邻完整步的残差幅值衰减比 `ema_mag_ratio`
    与跨连续跳步的累积漂移误差 `accumulated_err`，在跳步时按幅值比例缩放缓存残差
    `out_0 + prev_tail_residual * clamp(ema_mag_ratio, 0.85, 1.15)`，显著抑制多步视频
    的亮度/运动漂移，并与 Partial BlockSwap 共享跳过协议以同步免除尾部块 PCIe 预取。
    """

    def on_first_block_post(self, _mod: Any, _inp: Any, output: Any) -> Any:
        branch_id = self._call_counter % max(1, self.num_branches)
        self._call_counter += 1
        self._active_branch_id = branch_id
        st = self._get_branch(branch_id)
        st.step_calls += 1
        st.current_skip = False
        st.current_predicted_out = None

        primary = self._extract_primary_tensor(output)
        if primary is None:
            st.current_blk0_out = None
            return output

        st.current_blk0_out = primary.detach()
        can_try_skip = (
            st.step_calls > self.warmup_steps
            and st.prev_blk0_out is not None
            and st.prev_tail_residual is not None
            and st.consecutive_skips < self.max_skip_steps
            and tuple(st.prev_blk0_out.shape) == tuple(primary.shape)
            and tuple(st.prev_tail_residual.shape) == tuple(primary.shape)
        )
        if can_try_skip:
            torch_mod = importlib.import_module("torch")
            with torch_mod.no_grad():
                curr_f = primary.detach().float()
                prev_f = st.prev_blk0_out.float()
                curr_norm = float(curr_f.abs().mean().clamp_min(1e-6).item())
                prev_norm = float(prev_f.abs().mean().clamp_min(1e-6).item())
                rel_diff = float(((curr_f - prev_f).abs().mean() / prev_norm).item())
                mag_drift = abs(1.0 - curr_norm / prev_norm)
                step_err = rel_diff + 0.5 * mag_drift
            projected_err = st.accumulated_err + step_err
            if projected_err < self.threshold:
                st.current_skip = True
                st.consecutive_skips += 1
                st.total_skips += 1
                st.accumulated_err = projected_err
                scale = max(0.85, min(1.15, float(st.ema_mag_ratio)))
                res = st.prev_tail_residual.to(device=primary.device, dtype=primary.dtype) * scale
                predicted = primary + res
                st.current_predicted_out = self._replace_primary_tensor(output, predicted)
                return output

        st.consecutive_skips = 0
        st.accumulated_err = 0.0
        return output

    def wrap_tail_block_forward(self, blk: Any, *, is_last: bool) -> Any:
        orig_forward = blk.forward
        ctrl = self

        def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            st = ctrl._get_branch(ctrl._active_branch_id)
            if st.current_skip:
                if is_last and st.current_predicted_out is not None:
                    return st.current_predicted_out
                return args[0] if args else next(iter(kwargs.values()), None)

            out = orig_forward(*args, **kwargs)
            if is_last and st.current_blk0_out is not None:
                final_primary = ctrl._extract_primary_tensor(out)
                if final_primary is not None and tuple(final_primary.shape) == tuple(
                    st.current_blk0_out.shape
                ):
                    residual = (final_primary.detach() - st.current_blk0_out).detach()
                    res_norm = float(residual.float().abs().mean().clamp_min(1e-6).item())
                    if st.prev_residual_norm is not None and st.prev_residual_norm > 1e-6:
                        raw_ratio = max(0.7, min(1.3, res_norm / st.prev_residual_norm))
                        st.ema_mag_ratio = 0.6 * st.ema_mag_ratio + 0.4 * raw_ratio
                    st.prev_residual_norm = res_norm
                    st.prev2_tail_residual = st.prev_tail_residual
                    st.prev_tail_residual = residual
                    st.prev_blk0_out = st.current_blk0_out
            return out

        blk._h3_taylor_orig_forward = orig_forward
        blk.forward = _wrapped_forward
        return orig_forward


def apply_mag_residual_cache(
    transformer: Any,
    *,
    threshold: float = 0.12,
    max_skip_steps: int = 2,
    warmup_steps: int = 3,
) -> bool:
    """为任意 DiT 主干挂载通用 MagCache 幅值感知跳步缓存（兼容 H3 / Wan 2.2 / Qwen 2.1）。"""
    if transformer is None:
        return False
    existing = getattr(transformer, "_h3_taylor_cache_ctrl", None)
    if type(existing) is _MagCacheController:
        existing.threshold = float(threshold)
        existing.max_skip_steps = max(1, int(max_skip_steps))
        existing.warmup_steps = max(1, int(warmup_steps))
        existing.reset()
        return True
    if existing is not None:
        remove_taylor_cache(transformer)

    found = find_transformer_blocks(transformer)
    if found is None:
        return False
    _, block_list = found
    if len(block_list) < 3:
        return False

    ctrl = _MagCacheController(
        threshold=float(threshold),
        max_skip_steps=max(1, int(max_skip_steps)),
        warmup_steps=max(1, int(warmup_steps)),
    )
    ctrl._hooks.append(block_list[0].register_forward_hook(ctrl.on_first_block_post))
    tail_blocks = block_list[1:]
    for idx, blk in enumerate(tail_blocks):
        ctrl.wrap_tail_block_forward(blk, is_last=(idx == len(tail_blocks) - 1))

    transformer._h3_taylor_cache_ctrl = ctrl
    transformer._h3_taylor_tail_blocks = tail_blocks
    orig_reset = getattr(transformer, "_reset_stateful_cache", None)

    def _combined_reset() -> None:
        ctrl.reset()
        if callable(orig_reset):
            orig_reset()

    transformer._h3_taylor_orig_reset = orig_reset
    transformer._reset_stateful_cache = _combined_reset
    logger.info(
        "已挂载通用 MagCache 幅值感知跳步缓存（共 %d 块，threshold=%.3f，max_skip=%d，warmup=%d）",
        len(block_list),
        threshold,
        max_skip_steps,
        warmup_steps,
    )
    return True


def reset_taylor_cache(transformer: Any, *, num_branches: int | None = None) -> None:
    """在单次推理开始前重置 TaylorSeer 缓存状态并同步 CFG 分支数（1=无CFG, 2=双分支CFG）。"""
    ctrl = getattr(transformer, "_h3_taylor_cache_ctrl", None)
    if ctrl is not None:
        ctrl.reset(num_branches=num_branches)


def get_taylor_cache_stats(transformer: Any) -> dict[str, int] | None:
    ctrl = getattr(transformer, "_h3_taylor_cache_ctrl", None)
    if ctrl is None:
        return None
    result: dict[str, int] = ctrl.stats()
    return result


def remove_taylor_cache(transformer: Any) -> bool:
    """卸载 TaylorSeer 跳步缓存并恢复原始块 forward 方法。"""
    if transformer is None:
        return False
    ctrl = getattr(transformer, "_h3_taylor_cache_ctrl", None)
    if ctrl is None:
        return False
    tail_blocks = getattr(transformer, "_h3_taylor_tail_blocks", [])
    with contextlib.suppress(Exception):
        ctrl.remove(tail_blocks)
    orig_reset = getattr(transformer, "_h3_taylor_orig_reset", None)
    if orig_reset is not None:
        transformer._reset_stateful_cache = orig_reset
    elif hasattr(transformer, "_reset_stateful_cache"):
        with contextlib.suppress(Exception):
            delattr(transformer, "_reset_stateful_cache")
    for attr in (
        "_h3_taylor_cache_ctrl",
        "_h3_taylor_tail_blocks",
        "_h3_taylor_orig_reset",
    ):
        with contextlib.suppress(Exception):
            delattr(transformer, attr)
    return True
