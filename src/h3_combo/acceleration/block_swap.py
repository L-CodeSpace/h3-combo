from __future__ import annotations

import contextlib
import importlib
import logging
from dataclasses import dataclass
from typing import Any

from h3_combo.config import HardwareProfile

logger = logging.getLogger(__name__)

_BLOCK_ATTR_CANDIDATES = ("blocks", "transformer_blocks")


@dataclass(frozen=True, slots=True)
class PartialBlockSwapPlan:
    """按显存预算计算出的 DiT 块级常驻 + 尾部流式换页分配计划。"""

    block_attr: str
    total_blocks: int
    resident_blocks: int
    swapped_blocks: int
    non_block_gb: float
    resident_blocks_gb: float
    swapped_blocks_gb: float
    vram_budget_gb: float


def _module_bytes(mod: Any) -> int:
    """精确统计模块内所有 Parameter 与 Buffer 的字节大小（兼容模拟对象）。"""
    total = 0
    seen: set[int] = set()
    if hasattr(mod, "parameters"):
        for p in mod.parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if hasattr(p, "numel") and hasattr(p, "element_size"):
                total += int(p.numel()) * int(p.element_size())
    if hasattr(mod, "buffers"):
        for b in mod.buffers():
            bid = id(b)
            if bid in seen:
                continue
            seen.add(bid)
            if hasattr(b, "numel") and hasattr(b, "element_size"):
                total += int(b.numel()) * int(b.element_size())
    return total


def find_transformer_blocks(model: Any) -> tuple[str, list[Any]] | None:
    """定位 DiT 主干的 Transformer Block 序列（支持 blocks / transformer_blocks）。"""
    if model is None:
        return None
    for attr in _BLOCK_ATTR_CANDIDATES:
        blocks = getattr(model, attr, None)
        if blocks is not None and hasattr(blocks, "__len__") and hasattr(blocks, "__getitem__"):
            try:
                count = len(blocks)
            except TypeError:
                continue
            if count >= 2:
                return attr, [blocks[i] for i in range(count)]
    return None


def compute_partial_block_swap_plan(
    model: Any,
    usable_vram_gb: float,
    *,
    reserve_vram_gb: float = 5.0,
) -> PartialBlockSwapPlan | None:
    """根据可用显存与激活保留空间，精确计算应常驻 CUDA 的前 M 层与需流式换页的后 K 层。

    相比整模型 CPU 卸载，只要前 M 层放得进显存，就永久锁在 GPU 上零 PCIe 传输；
    仅把超出预算的尾部 K = N - M 层放 CPU RAM 异步预取。
    """
    found = find_transformer_blocks(model)
    if found is None:
        return None
    attr, block_list = found
    total_blocks = len(block_list)

    total_bytes = _module_bytes(model)
    block_sizes = [_module_bytes(blk) for blk in block_list]
    sum_blocks = sum(block_sizes)
    non_block_bytes = max(0, total_bytes - sum_blocks)

    budget_gb = max(0.0, float(usable_vram_gb) - float(reserve_vram_gb))
    budget_bytes = int(budget_gb * (1024**3))

    # 预留至少 1 个最大块的双缓冲临时显存（当前执行块 + 下一块异步预取）
    max_block_bytes = max(block_sizes, default=0)
    effective_resident_budget = max(0, budget_bytes - non_block_bytes - 2 * max_block_bytes)

    resident_blocks = 0
    resident_bytes = 0
    for b_sz in block_sizes:
        if resident_bytes + b_sz <= effective_resident_budget:
            resident_blocks += 1
            resident_bytes += b_sz
        else:
            break

    # 若全部都能放进显存则无需换页；若连非块层都放不下，resident_blocks=0（全部块按流式换页）
    swapped_blocks = total_blocks - resident_blocks
    swapped_bytes = sum(block_sizes[resident_blocks:])
    return PartialBlockSwapPlan(
        block_attr=attr,
        total_blocks=total_blocks,
        resident_blocks=resident_blocks,
        swapped_blocks=swapped_blocks,
        non_block_gb=round(non_block_bytes / (1024**3), 3),
        resident_blocks_gb=round(resident_bytes / (1024**3), 3),
        swapped_blocks_gb=round(swapped_bytes / (1024**3), 3),
        vram_budget_gb=round(budget_gb, 3),
    )


class _PinnedStagingPool:
    """有界双缓冲锁页内存池（默认上限 512 MB），带逐槽 CUDA Event 同步防竞态与防 SIGKILL。"""

    def __init__(self, torch_mod: Any, *, max_bytes: int) -> None:
        self._torch = torch_mod
        self._max_bytes = max(0, int(max_bytes))
        self._slots: list[Any] = [None, None]
        self._slot_events: list[Any] = [None, None]
        self._slot_idx = 0

    def stage_to_gpu(self, cpu_tensor: Any, device: Any, *, non_blocking: bool) -> Any:
        """借助双缓冲锁页内存把只读 CPU 张量异步 DMA 到 GPU；超预算时直接安全搬运。"""
        if not hasattr(cpu_tensor, "numel") or not hasattr(cpu_tensor, "element_size"):
            return cpu_tensor
        nbytes = int(cpu_tensor.numel()) * int(cpu_tensor.element_size())
        if nbytes == 0 or not cpu_tensor.is_contiguous():
            return cpu_tensor.to(device=device, non_blocking=non_blocking)

        per_slot_limit = self._max_bytes // 2
        if self._max_bytes <= 0 or nbytes > per_slot_limit or not self._torch.cuda.is_available():
            return cpu_tensor.to(device=device, non_blocking=non_blocking)

        slot_i = self._slot_idx
        self._slot_idx = 1 - slot_i
        prev_evt = self._slot_events[slot_i]
        if prev_evt is not None:
            # 必须等该槽位上一次 H2D DMA 结束后才能由 CPU 覆写，杜绝数据竞态
            prev_evt.synchronize()
            self._slot_events[slot_i] = None

        buf = self._slots[slot_i]
        try:
            if buf is None or buf.numel() < nbytes:
                buf = self._torch.empty(nbytes, dtype=self._torch.uint8, pin_memory=True)
                self._slots[slot_i] = buf
            raw_view = buf[:nbytes].view(cpu_tensor.dtype).view(cpu_tensor.shape)
            raw_view.copy_(cpu_tensor, non_blocking=False)
            gpu_t = raw_view.to(device=device, non_blocking=non_blocking)
            if non_blocking:
                evt = self._torch.cuda.Event()
                evt.record(self._torch.cuda.current_stream(device))
                self._slot_events[slot_i] = evt
        except Exception:
            return cpu_tensor.to(device=device, non_blocking=False)
        else:
            return gpu_t

    def clear(self) -> None:
        for evt in self._slot_events:
            if evt is not None:
                with contextlib.suppress(Exception):
                    evt.synchronize()
        self._slot_events = [None, None]
        self._slots = [None, None]


class _PartialBlockSwapController:
    """管理 DiT 尾部块的只读 CPU 镜像、异步 CUDA Copy Stream 预取与零 D2H 卸载。"""

    def __init__(
        self,
        *,
        torch_mod: Any,
        model: Any,
        plan: PartialBlockSwapPlan,
        swapped_blocks: list[Any],
        device: Any,
        staging_pool_mb: int,
    ) -> None:
        self.torch = torch_mod
        self.model = model
        self.plan = plan
        self.swapped_blocks = swapped_blocks
        self.device = device
        self.use_cuda = str(device).startswith("cuda") and torch_mod.cuda.is_available()
        self.copy_stream = torch_mod.cuda.Stream(device=device) if self.use_cuda else None
        self.staging_pool = _PinnedStagingPool(
            torch_mod,
            max_bytes=max(0, staging_pool_mb) * 1024 * 1024,
        )
        # 保存每个换页块中所有子模块 Parameter/Buffer 的原始 CPU 只读引用（零 D2H 写回核心）
        self._cpu_snapshots: list[list[tuple[Any, str, bool, Any]]] = []
        self._ready_events: dict[int, Any] = {}
        self._in_flight: set[int] = set()
        self._hooks: list[Any] = []

        for blk in swapped_blocks:
            entries: list[tuple[Any, str, bool, Any]] = []
            for sub in blk.modules():
                for p_name, param in list(sub._parameters.items()):
                    if param is not None:
                        cpu_p = param.detach().to("cpu")
                        sub._parameters[p_name] = torch_mod.nn.Parameter(cpu_p, requires_grad=False)
                        entries.append((sub, p_name, True, sub._parameters[p_name]))
                for b_name, buf in list(sub._buffers.items()):
                    if buf is not None:
                        cpu_b = buf.detach().to("cpu")
                        sub._buffers[b_name] = cpu_b
                        entries.append((sub, b_name, False, cpu_b))
            self._cpu_snapshots.append(entries)

    def _prefetch_block(self, local_idx: int) -> None:
        """将第 local_idx 个换页块的权重异步 H2D 迁入目标设备。"""
        if local_idx < 0 or local_idx >= len(self._cpu_snapshots):
            return
        if local_idx in self._in_flight:
            return
        self._in_flight.add(local_idx)
        entries = self._cpu_snapshots[local_idx]

        if self.use_cuda and self.copy_stream is not None:
            evt = self.torch.cuda.Event()
            with self.torch.cuda.stream(self.copy_stream):
                for sub, name, is_param, cpu_ref in entries:
                    gpu_t = self.staging_pool.stage_to_gpu(
                        cpu_ref.data if is_param else cpu_ref,
                        self.device,
                        non_blocking=True,
                    )
                    if is_param:
                        sub._parameters[name] = self.torch.nn.Parameter(gpu_t, requires_grad=False)
                    else:
                        sub._buffers[name] = gpu_t
            evt.record(self.copy_stream)
            self._ready_events[local_idx] = evt
        else:
            for sub, name, is_param, cpu_ref in entries:
                dst_t = (cpu_ref.data if is_param else cpu_ref).to(device=self.device)
                if is_param:
                    sub._parameters[name] = self.torch.nn.Parameter(dst_t, requires_grad=False)
                else:
                    sub._buffers[name] = dst_t

    def _wait_block_ready(self, local_idx: int) -> None:
        """若该块尚未预取则立即搬运，并让当前计算流等待拷贝完成并登记 record_stream。"""
        if local_idx not in self._in_flight:
            self._prefetch_block(local_idx)
        evt = self._ready_events.pop(local_idx, None)
        if self.use_cuda:
            compute_stream = self.torch.cuda.current_stream(self.device)
            if evt is not None:
                compute_stream.wait_event(evt)
            # 告知 CachingAllocator 这些由 copy_stream 分配的张量正在 compute_stream 上使用，
            # 防止 post_hook 释放 Python 引用后显存被提前复用。
            for sub, name, is_param, _ in self._cpu_snapshots[local_idx]:
                t = sub._parameters.get(name) if is_param else sub._buffers.get(name)
                if t is not None and getattr(t, "is_cuda", False):
                    t.record_stream(compute_stream)

    def _offload_block_zero_d2h(self, local_idx: int) -> None:
        """零 D2H 写回：直接恢复原始只读 CPU 张量引用，瞬间释放 GPU 副本引用。"""
        if local_idx < 0 or local_idx >= len(self._cpu_snapshots):
            return
        for sub, name, is_param, cpu_ref in self._cpu_snapshots[local_idx]:
            if is_param:
                sub._parameters[name] = cpu_ref
            else:
                sub._buffers[name] = cpu_ref
        self._ready_events.pop(local_idx, None)
        self._in_flight.discard(local_idx)

    def _is_taylor_skipping(self) -> bool:
        ctrl = getattr(self.model, "_h3_taylor_cache_ctrl", None)
        if ctrl is None or not hasattr(ctrl, "is_current_step_skipping"):
            return False
        return bool(ctrl.is_current_step_skipping())

    def install_hooks(self, trigger_block: Any | None) -> None:
        """在最后一个常驻块及全部换页块上注册预取/卸载前向钩子。"""
        if trigger_block is not None and len(self.swapped_blocks) > 0:
            # 最后一个常驻块即将计算时，提前异步预取第 0 个换页块，掩盖 PCIe 延迟
            def _trigger_pre(_mod: Any, _inp: Any) -> None:
                if self._is_taylor_skipping():
                    return
                self._prefetch_block(0)

            self._hooks.append(trigger_block.register_forward_pre_hook(_trigger_pre))

        total_swapped = len(self.swapped_blocks)
        for idx, blk in enumerate(self.swapped_blocks):

            def _make_pre(i: int) -> Any:
                def _pre(_mod: Any, _inp: Any) -> None:
                    if self._is_taylor_skipping():
                        return
                    self._wait_block_ready(i)
                    if i + 1 < total_swapped:
                        self._prefetch_block(i + 1)

                return _pre

            def _make_post(i: int) -> Any:
                def _post(_mod: Any, _inp: Any, _out: Any) -> None:
                    if i in self._in_flight:
                        self._offload_block_zero_d2h(i)

                return _post

            self._hooks.append(blk.register_forward_pre_hook(_make_pre(idx)))
            self._hooks.append(blk.register_forward_hook(_make_post(idx)))

    def remove(self) -> None:
        """卸载全部前向钩子，将全部换页块恢复原始 CPU 引用并释放锁页缓冲池。"""
        for h in self._hooks:
            with contextlib.suppress(Exception):
                h.remove()
        self._hooks.clear()
        for idx in range(len(self._cpu_snapshots)):
            self._offload_block_zero_d2h(idx)
        self.staging_pool.clear()


def apply_partial_block_swap(
    model: Any,
    hardware: HardwareProfile,
    *,
    reserve_vram_gb: float = 5.0,
    staging_pool_mb: int = 512,
    device: str | None = None,
) -> PartialBlockSwapPlan | None:
    """为 DiT 主干启用按显存预算切分的 Partial BlockSwap（前 M 块常驻 + 尾部双流异步换页）。

    - 若模型不具备标准 `blocks`/`transformer_blocks` 列表，返回 None 由调用方安全回退。
    - 若全部块都能装进显存（`swapped_blocks == 0`），直接整体常驻目标设备。
    - 仅分配固定上限（默认 512 MB）双缓冲锁页内存池，在 53 GB Colab 容器上绝不触发 SIGKILL。
    """
    if model is None:
        return None
    if getattr(model, "_h3_partial_block_swap_ctrl", None) is not None:
        return getattr(model, "_h3_partial_block_swap_plan", None)

    torch_mod = importlib.import_module("torch")
    target_device = device or (
        "cuda" if hardware.cuda_available and torch_mod.cuda.is_available() else "cpu"
    )
    dev_obj = torch_mod.device(target_device)

    plan = compute_partial_block_swap_plan(
        model,
        hardware.usable_vram_gb,
        reserve_vram_gb=reserve_vram_gb,
    )
    if plan is None:
        return None

    found = find_transformer_blocks(model)
    if found is None:
        return None
    _, block_list = found

    # 若存在自定义量化 Parameter/Tensor 子类（如 bitsandbytes / torchao 量化张量），
    # 安全返回 None 交由 Diffusers 原生 group_offload 处理，避免丢失量化状态元数据。
    for blk in block_list:
        for param in blk.parameters():
            if (
                type(param) is not torch_mod.nn.Parameter
                or type(param.data) is not torch_mod.Tensor
            ):
                logger.info(
                    "Partial BlockSwap 检测到自定义张量子类 %s/%s，交由 Diffusers 分组卸载处理。",
                    type(param).__name__,
                    type(param.data).__name__,
                )
                return None

    if plan.swapped_blocks == 0:
        if hasattr(model, "to"):
            model.to(dev_obj)
        model._h3_partial_block_swap_plan = plan
        logger.info(
            "Partial BlockSwap：可用显存 %.1f GB 足以容纳全部 %d 个块，已直接全常驻 %s。",
            hardware.usable_vram_gb,
            plan.total_blocks,
            target_device,
        )
        return plan

    resident_blocks = block_list[: plan.resident_blocks]
    swapped_blocks = block_list[plan.resident_blocks :]
    swapped_set = {id(b) for b in swapped_blocks}
    swapped_submodules: set[int] = set()
    for blk in swapped_blocks:
        for sub in blk.modules():
            swapped_submodules.add(id(sub))

    # 1) 非块层与前 M 个常驻块直接常驻目标设备（GPU）
    for sub in model.modules():
        if id(sub) in swapped_submodules or id(sub) in swapped_set:
            continue
        for p_name, param in list(sub._parameters.items()):
            if param is not None and str(param.device) != str(dev_obj):
                sub._parameters[p_name] = torch_mod.nn.Parameter(
                    param.detach().to(dev_obj), requires_grad=False
                )
        for b_name, buf in list(sub._buffers.items()):
            if buf is not None and str(buf.device) != str(dev_obj):
                sub._buffers[b_name] = buf.detach().to(dev_obj)

    # 2) 尾部 K 个块留在 CPU RAM，挂载异步拷贝流 + 零 D2H 写回钩子
    effective_pool_mb = (
        staging_pool_mb if hardware.total_ram_gb >= 32.0 else min(staging_pool_mb, 256)
    )
    ctrl = _PartialBlockSwapController(
        torch_mod=torch_mod,
        model=model,
        plan=plan,
        swapped_blocks=swapped_blocks,
        device=dev_obj,
        staging_pool_mb=effective_pool_mb,
    )
    trigger_blk = resident_blocks[-1] if resident_blocks else None
    ctrl.install_hooks(trigger_blk)

    model._h3_partial_block_swap_ctrl = ctrl
    model._h3_partial_block_swap_plan = plan
    model._h3_group_offload_applied = True
    logger.info(
        "已启用 Partial BlockSwap：前 %d/%d 块常驻 %s（%.2f GB + 非块层 %.2f GB），"
        "后 %d 块异步流式换页（%.2f GB，锁页池上限 %d MB，零 D2H 写回）",
        plan.resident_blocks,
        plan.total_blocks,
        target_device,
        plan.resident_blocks_gb,
        plan.non_block_gb,
        plan.swapped_blocks,
        plan.swapped_blocks_gb,
        effective_pool_mb,
    )
    return plan


def remove_partial_block_swap(model: Any) -> bool:
    """彻底移除模块上的 Partial BlockSwap 钩子与锁页缓冲池，归还全部显存与内存引用。"""
    if model is None:
        return False
    ctrl = getattr(model, "_h3_partial_block_swap_ctrl", None)
    if ctrl is None:
        return False
    with contextlib.suppress(Exception):
        ctrl.remove()
    with contextlib.suppress(Exception):
        delattr(model, "_h3_partial_block_swap_ctrl")
    with contextlib.suppress(Exception):
        delattr(model, "_h3_partial_block_swap_plan")
    with contextlib.suppress(Exception):
        model._h3_group_offload_applied = False
    return True
