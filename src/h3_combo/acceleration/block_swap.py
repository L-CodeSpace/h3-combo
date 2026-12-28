from __future__ import annotations

import contextlib
import importlib
import logging
from dataclasses import dataclass
from typing import Any

from h3_combo.config import HardwareProfile

logger = logging.getLogger(__name__)

_BLOCK_ATTR_CANDIDATES = ("blocks", "transformer_blocks")
_ALIGN_BYTES = 16


@dataclass(frozen=True, slots=True)
class PartialBlockSwapPlan:
    """按显存预算计算出的 DiT 块级常驻 + 尾部 SGLang 连续块双缓冲换页分配计划。"""

    block_attr: str
    total_blocks: int
    resident_blocks: int
    swapped_blocks: int
    non_block_gb: float
    resident_blocks_gb: float
    swapped_blocks_gb: float
    vram_budget_gb: float
    coalesced_slots: bool = False


@dataclass(frozen=True, slots=True)
class _TensorSliceSpec:
    submodule: Any
    attr_name: str
    is_param: bool
    offset: int
    nbytes: int
    dtype: Any
    shape: tuple[int, ...]
    cpu_ref: Any


def _align_up(size: int, alignment: int = _ALIGN_BYTES) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def compute_dynamic_vram_reserve_gb(
    *,
    is_video: bool = False,
    height: int = 1024,
    width: int = 1024,
    duration_sec: float = 5.0,
) -> float:
    """按任务分辨率与时长动态计算激活显存预留水位（生图/480p 预留 4.0 GB，高分/长视频 6.0 GB）。"""
    if is_video and (max(height, width) >= 960 or duration_sec > 10.0):
        return 6.0
    if not is_video and (height * width >= 2_500_000):
        return 6.0
    return 4.0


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


def _module_cuda_bytes(mod: Any) -> int:
    """统计模块当前已驻留在 CUDA 上的字节数，用于结合 mem_get_info 计算真实可用预算。"""
    total = 0
    seen: set[int] = set()
    for getter in ("parameters", "buffers"):
        if not hasattr(mod, getter):
            continue
        for t in getattr(mod, getter)():
            tid = id(t)
            if tid in seen:
                continue
            seen.add(tid)
            if getattr(t, "is_cuda", False) and hasattr(t, "numel") and hasattr(t, "element_size"):
                total += int(t.numel()) * int(t.element_size())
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
    reserve_vram_gb: float = 4.0,
) -> PartialBlockSwapPlan | None:
    """根据可用显存与动态激活保留空间，精确计算应常驻 CUDA 的前 M 层与需流式换页的后 K 层。

    相比整模型 CPU 卸载，只要前 M 层放得进显存，就永久锁在 GPU 上零 PCIe 传输；
    仅把超出预算的尾部 K = N - M 层打包成连续平铺块，通过双缓冲固定显存槽异步预取。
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

    # 预留 2 个固定 GPU 双缓冲显存槽（当前计算块 + 下一块异步预取）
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
        coalesced_slots=swapped_blocks > 0,
    )


class _CoalescedDualSlotBlockSwapController:
    """SGLang 风格合并连续块 + 固定双槽 GPU/Pinned 内存池换页控制器。

    核心优势（对比传统逐张量异步拷贝）：
    1. 每个换页 Block 的权重与 Buffer 按 16 字节对齐打包为 1 块连续平铺 CPU 字节流；
    2. GPU 侧仅预分配 **2 个固定复用显存槽（slot_0 / slot_1）**，CPU 侧仅分配 **2 个固定锁页槽**；
    3. 推理时每块仅发起 **1 次 `cudaMemcpyAsync`**，全部子层参数直接以 `.view(dtype).view(shape)`
       零拷贝绑定到 GPU 槽位切片，彻底实现 **0 `cudaMalloc`、0 显存碎片、0 D2H 写回**；
    4. 与 TaylorSeer 联动：命中泰勒跳步的步数同步跳过整块 PCIe H2D 预取。
    """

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

        # 每个换页块的平铺连续 CPU 字节流与切片元信息
        self._packed_cpu_blobs: list[Any] = []
        self._block_specs: list[list[_TensorSliceSpec]] = []
        self._max_blob_bytes = 0

        for blk in swapped_blocks:
            raw_items: list[tuple[Any, str, bool, Any]] = []
            offset = 0
            specs: list[_TensorSliceSpec] = []
            for sub in blk.modules():
                for p_name, param in list(sub._parameters.items()):
                    if param is not None:
                        cpu_t = param.detach().to("cpu").contiguous()
                        cpu_p = torch_mod.nn.Parameter(cpu_t, requires_grad=False)
                        sub._parameters[p_name] = cpu_p
                        nbytes = int(cpu_t.numel()) * int(cpu_t.element_size())
                        specs.append(
                            _TensorSliceSpec(
                                submodule=sub,
                                attr_name=p_name,
                                is_param=True,
                                offset=offset,
                                nbytes=nbytes,
                                dtype=cpu_t.dtype,
                                shape=tuple(cpu_t.shape),
                                cpu_ref=cpu_p,
                            )
                        )
                        raw_items.append((sub, p_name, True, cpu_t))
                        offset = _align_up(offset + nbytes)
                for b_name, buf in list(sub._buffers.items()):
                    if buf is not None:
                        cpu_b = buf.detach().to("cpu").contiguous()
                        sub._buffers[b_name] = cpu_b
                        nbytes = int(cpu_b.numel()) * int(cpu_b.element_size())
                        specs.append(
                            _TensorSliceSpec(
                                submodule=sub,
                                attr_name=b_name,
                                is_param=False,
                                offset=offset,
                                nbytes=nbytes,
                                dtype=cpu_b.dtype,
                                shape=tuple(cpu_b.shape),
                                cpu_ref=cpu_b,
                            )
                        )
                        raw_items.append((sub, b_name, False, cpu_b))
                        offset = _align_up(offset + nbytes)

            blob = torch_mod.empty(max(offset, _ALIGN_BYTES), dtype=torch_mod.uint8, device="cpu")
            for spec, (_, _, _, cpu_t) in zip(specs, raw_items, strict=True):
                if spec.nbytes > 0:
                    blob[spec.offset : spec.offset + spec.nbytes].copy_(
                        cpu_t.reshape(-1).view(torch_mod.uint8)
                    )
            self._packed_cpu_blobs.append(blob)
            self._block_specs.append(specs)
            self._max_blob_bytes = max(self._max_blob_bytes, int(blob.numel()))

        # 预分配 2 个固定 GPU 槽位（零推理期 cudaMalloc）与可选 2 个固定锁页 CPU 槽位
        self._gpu_slots: list[Any] = [None, None]
        self._pinned_slots: list[Any] = [None, None]
        self._gpu_slot_compute_done: list[Any] = [None, None]
        self._pinned_slot_dma_done: list[Any] = [None, None]
        self._ready_events: dict[int, Any] = {}
        self._block_slot_map: dict[int, int] = {}
        self._in_flight: set[int] = set()
        self._hooks: list[Any] = []

        if self.use_cuda and self._max_blob_bytes > 0:
            self._gpu_slots = [
                torch_mod.empty(self._max_blob_bytes, dtype=torch_mod.uint8, device=device),
                torch_mod.empty(self._max_blob_bytes, dtype=torch_mod.uint8, device=device),
            ]
            max_pinned_per_slot = (max(0, int(staging_pool_mb)) * 1024 * 1024) // 2
            if self._max_blob_bytes <= max_pinned_per_slot:
                with contextlib.suppress(Exception):
                    self._pinned_slots = [
                        torch_mod.empty(
                            self._max_blob_bytes, dtype=torch_mod.uint8, pin_memory=True
                        ),
                        torch_mod.empty(
                            self._max_blob_bytes, dtype=torch_mod.uint8, pin_memory=True
                        ),
                    ]
        elif self._max_blob_bytes > 0:
            self._gpu_slots = [
                torch_mod.empty(self._max_blob_bytes, dtype=torch_mod.uint8, device=device),
                torch_mod.empty(self._max_blob_bytes, dtype=torch_mod.uint8, device=device),
            ]

    def _is_taylor_skipping(self) -> bool:
        ctrl = getattr(self.model, "_h3_taylor_cache_ctrl", None)
        if ctrl is None or not hasattr(ctrl, "is_current_step_skipping"):
            return False
        return bool(ctrl.is_current_step_skipping())

    def _bind_block_to_slot(self, local_idx: int, slot_buf: Any) -> None:
        """零拷贝切片：把块内全部 Parameter/Buffer 绑定到固定 GPU 槽位视图。"""
        for spec in self._block_specs[local_idx]:
            if spec.nbytes == 0:
                continue
            view_t = (
                slot_buf[spec.offset : spec.offset + spec.nbytes]
                .view(spec.dtype)
                .reshape(spec.shape)
            )
            if spec.is_param:
                spec.submodule._parameters[spec.attr_name] = self.torch.nn.Parameter(
                    view_t, requires_grad=False
                )
            else:
                spec.submodule._buffers[spec.attr_name] = view_t

    def _prefetch_block(self, local_idx: int) -> None:
        """单块 1 次合并异步 DMA 拷贝到固定双槽 GPU 缓冲区，零 cudaMalloc。"""
        if local_idx < 0 or local_idx >= len(self._packed_cpu_blobs):
            return
        if local_idx in self._in_flight:
            return
        self._in_flight.add(local_idx)

        slot_i = local_idx & 1
        self._block_slot_map[local_idx] = slot_i
        blob = self._packed_cpu_blobs[local_idx]
        nbytes = int(blob.numel())
        gpu_slot = self._gpu_slots[slot_i]

        if self.use_cuda and self.copy_stream is not None and gpu_slot is not None:
            # 1) 等待计算流释放该 GPU 槽位（仅 GPU 端异步事件等待，不阻塞 CPU）
            prev_compute_evt = self._gpu_slot_compute_done[slot_i]
            if prev_compute_evt is not None:
                self.copy_stream.wait_event(prev_compute_evt)
                self._gpu_slot_compute_done[slot_i] = None

            pinned_slot = self._pinned_slots[slot_i]
            h2d_evt = self.torch.cuda.Event()
            if pinned_slot is not None:
                # 2) 等该锁页 CPU 槽位上一次 DMA 完成后再由 CPU 拷贝新块，防竞态
                prev_dma_evt = self._pinned_slot_dma_done[slot_i]
                if prev_dma_evt is not None:
                    prev_dma_evt.synchronize()
                    self._pinned_slot_dma_done[slot_i] = None
                pinned_view = pinned_slot[:nbytes]
                pinned_view.copy_(blob, non_blocking=False)
                with self.torch.cuda.stream(self.copy_stream):
                    gpu_slot[:nbytes].copy_(pinned_view, non_blocking=True)
                    h2d_evt.record(self.copy_stream)
                self._pinned_slot_dma_done[slot_i] = h2d_evt
            else:
                with self.torch.cuda.stream(self.copy_stream):
                    gpu_slot[:nbytes].copy_(blob, non_blocking=False)
                    h2d_evt.record(self.copy_stream)

            self._bind_block_to_slot(local_idx, gpu_slot)
            self._ready_events[local_idx] = h2d_evt
        elif gpu_slot is not None:
            gpu_slot[:nbytes].copy_(blob)
            self._bind_block_to_slot(local_idx, gpu_slot)

    def _wait_block_ready(self, local_idx: int) -> None:
        """若该块尚未预取则立即拷贝，并令当前计算流等待该块的合并 DMA 完成事件。"""
        if local_idx not in self._in_flight:
            self._prefetch_block(local_idx)
        evt = self._ready_events.pop(local_idx, None)
        if self.use_cuda and evt is not None:
            self.torch.cuda.current_stream(self.device).wait_event(evt)

    def _offload_block_zero_d2h(self, local_idx: int) -> None:
        """零 D2H 写回：记录计算流完成事件并立即恢复原始只读 CPU 张量引用。"""
        if local_idx < 0 or local_idx >= len(self._block_specs):
            return
        slot_i = self._block_slot_map.pop(local_idx, None)
        if self.use_cuda and slot_i is not None:
            done_evt = self.torch.cuda.Event()
            done_evt.record(self.torch.cuda.current_stream(self.device))
            self._gpu_slot_compute_done[slot_i] = done_evt
        for spec in self._block_specs[local_idx]:
            if spec.is_param:
                spec.submodule._parameters[spec.attr_name] = spec.cpu_ref
            else:
                spec.submodule._buffers[spec.attr_name] = spec.cpu_ref
        self._ready_events.pop(local_idx, None)
        self._in_flight.discard(local_idx)

    def install_hooks(self, trigger_block: Any | None) -> None:
        """在最后一个常驻块及全部换页块上注册预取/卸载前向钩子。"""
        if trigger_block is not None and len(self.swapped_blocks) > 0:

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
        """卸载全部钩子、恢复 CPU 张量引用并彻底释放双缓冲 GPU/锁页槽位。"""
        for h in self._hooks:
            with contextlib.suppress(Exception):
                h.remove()
        self._hooks.clear()
        for idx in range(len(self._block_specs)):
            self._offload_block_zero_d2h(idx)
        for evt in (*self._gpu_slot_compute_done, *self._pinned_slot_dma_done):
            if evt is not None:
                with contextlib.suppress(Exception):
                    evt.synchronize()
        self._gpu_slot_compute_done = [None, None]
        self._pinned_slot_dma_done = [None, None]
        self._gpu_slots = [None, None]
        self._pinned_slots = [None, None]
        self._packed_cpu_blobs.clear()
        self._block_specs.clear()


def apply_partial_block_swap(
    model: Any,
    hardware: HardwareProfile,
    *,
    reserve_vram_gb: float = 4.0,
    staging_pool_mb: int = 1024,
    device: str | None = None,
) -> PartialBlockSwapPlan | None:
    """为 DiT 主干启用 SGLang 风格 Partial BlockSwap v2（前 M 块常驻 + 合并双槽零碎片换页）。

    - 结合 `torch.cuda.mem_get_info()` 实时空闲显存与任务动态激活预留（4–6 GB）决定常驻块数；
    - 每个换页块合并为 1 块连续内存，单块 1 次异步 DMA 写入 2 个固定 GPU 显存槽；
    - 自动检测 `bitsandbytes` / `torchao` 自定义张量子类并安全返回 None 交由 Diffusers 卸载处理。
    """
    if model is None:
        return None
    if getattr(model, "_h3_partial_block_swap_ctrl", None) is not None:
        return getattr(model, "_h3_partial_block_swap_plan", None)

    torch_mod = importlib.import_module("torch")
    use_cuda = hardware.cuda_available and torch_mod.cuda.is_available()
    target_device = device or ("cuda" if use_cuda else "cpu")
    dev_obj = torch_mod.device(target_device)

    effective_usable_vram_gb = hardware.usable_vram_gb
    if target_device.startswith("cuda") and torch_mod.cuda.is_available():
        with contextlib.suppress(Exception):
            free_bytes, _total_bytes = torch_mod.cuda.mem_get_info()
            live_avail_gb = (free_bytes + _module_cuda_bytes(model)) / (1024**3)
            # 结合硬件上限与实时可用空闲显存取较小值，防多组件并发时高估预算
            effective_usable_vram_gb = min(hardware.usable_vram_gb, live_avail_gb)

    plan = compute_partial_block_swap_plan(
        model,
        effective_usable_vram_gb,
        reserve_vram_gb=reserve_vram_gb,
    )
    if plan is None:
        return None

    found = find_transformer_blocks(model)
    if found is None:
        return None
    _, block_list = found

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
            "Partial BlockSwap v2：实时可用显存 %.1f GB 足以容纳全部 %d 个块，已直接全常驻 %s。",
            effective_usable_vram_gb,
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
            if param is not None and param.device.type != dev_obj.type:
                sub._parameters[p_name] = torch_mod.nn.Parameter(
                    param.detach().to(dev_obj), requires_grad=False
                )
        for b_name, buf in list(sub._buffers.items()):
            if buf is not None and buf.device.type != dev_obj.type:
                sub._buffers[b_name] = buf.detach().to(dev_obj)

    # 2) 尾部 K 个块打包为 SGLang 连续平铺缓冲 + 双槽固定 GPU/Pinned 内存池
    effective_pool_mb = (
        staging_pool_mb if hardware.total_ram_gb >= 40.0 else min(staging_pool_mb, 512)
    )
    ctrl = _CoalescedDualSlotBlockSwapController(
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
        "已启用 SGLang 连续双槽 Partial BlockSwap v2：前 %d/%d 块常驻 %s"
        "（%.2f GB + 非块 %.2f GB），后 %d 块单次合并 DMA 换页"
        "（单槽 %.1f MB，激活预留 %.1f GB，零 cudaMalloc / 零 D2H）",
        plan.resident_blocks,
        plan.total_blocks,
        target_device,
        plan.resident_blocks_gb,
        plan.non_block_gb,
        plan.swapped_blocks,
        ctrl._max_blob_bytes / (1024**2),
        reserve_vram_gb,
    )
    return plan


def remove_partial_block_swap(model: Any) -> bool:
    """彻底移除模块上的 Partial BlockSwap 钩子与双槽显存/锁页缓冲池，归还全部显存引用。"""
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
