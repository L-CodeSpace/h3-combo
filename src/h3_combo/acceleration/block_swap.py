from __future__ import annotations

import contextlib
import importlib
import logging
from dataclasses import dataclass, replace
from typing import Any

from h3_combo.config import HardwareProfile

logger = logging.getLogger(__name__)

_BLOCK_ATTR_CANDIDATES = ("blocks", "transformer_blocks", "layers")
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
    chunked_ffn: bool = False,
) -> float:
    """按任务分辨率与视频时长（像素·秒 token 体积）动态计算激活显存预留水位。

    - 图像：1K 预留 3.6–4.0 GB，2K 预留 5.0–5.5 GB，4K 预留 6.8–7.5 GB；
    - 视频：按 `pixel_seconds = (W * H / 1e6) * duration_sec` 分档预留，解决 15s 720p
      （361 帧，单 AdaLN 激活张量即达 ~1.0 GB，峰值激活 ~8.5 GB）在 22 GB L4 上
      仅预留 5.2 GB 触发 OOM 的问题。
    """
    pixels = max(height, 64) * max(width, 64)
    if is_video:
        pixel_seconds = (pixels / 1_000_000.0) * max(duration_sec, 1.0)
        if pixel_seconds > 18.0:
            # 1080p 10–15s 等超长高分视频
            return 11.5 if chunked_ffn else 12.5
        if pixel_seconds > 10.5:
            # 720p 12–15s（如 1280×768 · 15s = 14.75M px·s，实测峰值激活 ~8.5–9.0 GB）
            return 9.2 if chunked_ffn else 10.0
        if max(height, width) >= 960 or duration_sec > 10.0:
            # 720p 5–10s / 480p 15s / 1080p 5s
            return 5.2 if chunked_ffn else 6.0
        return 3.6 if chunked_ffn else 4.0

    if pixels >= 9_000_000:
        return 6.8 if chunked_ffn else 7.5
    if pixels >= 2_500_000:
        return 5.2 if chunked_ffn else 6.0
    return 3.6 if chunked_ffn else 4.0


def _tensor_nbytes(tensor: Any) -> int:
    """精确统计普通 Tensor 或 TorchAO 张量子类（Int8Tensor/Float8Tensor）的真实物理字节数。

    TorchAO Int8Tensor 的逻辑 dtype 为 bfloat16（element_size=2），直接乘 numel 会把
    1-byte 量化权重高估 2 倍；通过 __tensor_flatten__() 递归累加底层 qdata + scale
    的真实字节数，才能在 L4 22 GB 上准确常驻 ~80%-100% 的 H3 INT8-ConvRot 块。
    """
    flatten_fn = getattr(tensor, "__tensor_flatten__", None)
    if callable(flatten_fn):
        with contextlib.suppress(Exception):
            inner_names, _meta = flatten_fn()
            if inner_names:
                total = 0
                for name in inner_names:
                    inner = getattr(tensor, name, None)
                    if inner is not None and inner is not tensor:
                        total += _tensor_nbytes(inner)
                if total > 0:
                    return total
    tensor_impl = getattr(tensor, "tensor_impl", None)
    if tensor_impl is not None:
        impl_total = 0
        for attr in ("int_data", "float8_data", "qdata", "scale", "zero_point"):
            inner = getattr(tensor_impl, attr, None)
            if inner is not None and inner is not tensor:
                impl_total += _tensor_nbytes(inner)
        if impl_total > 0:
            return impl_total
    if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
        return int(tensor.numel()) * int(tensor.element_size())
    return 0


def _record_tensor_stream(tensor: Any, stream: Any) -> None:
    """递归为普通张量或 TorchAO 子类的底层存储登记计算流使用权，防止多流内存提前复用。"""
    flatten_fn = getattr(tensor, "__tensor_flatten__", None)
    if callable(flatten_fn):
        with contextlib.suppress(Exception):
            inner_names, _meta = flatten_fn()
            if inner_names:
                for name in inner_names:
                    inner = getattr(tensor, name, None)
                    if inner is not None and inner is not tensor:
                        _record_tensor_stream(inner, stream)
                return
    rec_fn = getattr(tensor, "record_stream", None)
    if callable(rec_fn):
        with contextlib.suppress(Exception):
            rec_fn(stream)


def _move_param_preserve_type(
    torch_mod: Any,
    param: Any,
    device: Any,
    *,
    non_blocking: bool = False,
) -> Any:
    """将普通 Parameter 或直接注入的 TorchAO Int8Tensor 安全迁移到目标设备并保留子类语义。"""
    moved = param.detach().to(device=device, non_blocking=non_blocking)
    if isinstance(param, torch_mod.nn.Parameter) and not isinstance(moved, torch_mod.nn.Parameter):
        return torch_mod.nn.Parameter(moved, requires_grad=False)
    return moved


def _pin_tensor_preserve_type(torch_mod: Any, tensor: Any) -> Any:
    """借鉴 WanGP mmgp：为普通 CPU 张量或 TorchAO Int8Tensor 内部 qdata/scale 锁页以激活 DMA。

    仅对尾部少量换页块调用；若张量不在 CPU 或锁页失败，安全原样返回绝不抛错。
    """
    if tensor is None:
        return tensor
    if getattr(getattr(tensor, "device", None), "type", "cpu") != "cpu":
        return tensor
    is_param = isinstance(tensor, torch_mod.nn.Parameter)
    raw = tensor.data if is_param else tensor
    flatten_fn = getattr(raw, "__tensor_flatten__", None)
    unflatten_fn = getattr(type(raw), "__tensor_unflatten__", None)
    if callable(flatten_fn) and callable(unflatten_fn):
        try:
            inner_names, ctx = flatten_fn()
            if inner_names:
                pinned_inner: dict[str, Any] = {}
                changed = False
                for name in inner_names:
                    inner = getattr(raw, name, None)
                    if (
                        inner is not None
                        and getattr(getattr(inner, "device", None), "type", "cpu") == "cpu"
                        and hasattr(inner, "pin_memory")
                    ):
                        pinned_t = inner.pin_memory()
                        pinned_inner[name] = pinned_t
                        changed = True
                    else:
                        pinned_inner[name] = inner
                if changed:
                    rebuilt = unflatten_fn(pinned_inner, ctx, raw.size(), raw.stride())
                    if is_param and not isinstance(rebuilt, torch_mod.nn.Parameter):
                        return torch_mod.nn.Parameter(rebuilt, requires_grad=False)
                    return rebuilt
        except Exception:
            return tensor
    if hasattr(raw, "pin_memory"):
        with contextlib.suppress(Exception):
            pinned = raw.pin_memory()
            if is_param and not isinstance(pinned, torch_mod.nn.Parameter):
                return torch_mod.nn.Parameter(pinned, requires_grad=False)
            return pinned
    return tensor


def _can_pin_swapped_blocks(
    swapped_blocks_gb: float,
    total_ram_gb: float,
    *,
    max_pin_gb: float = 8.0,
    min_free_ram_gb: float = 16.0,
) -> bool:
    """安全护栏：仅当换页块总量 ≤ 8 GB 且宿主机可用内存充裕时才允许局部锁页，防 OOM。"""
    if swapped_blocks_gb <= 0.0 or swapped_blocks_gb > max_pin_gb:
        return False
    if total_ram_gb < 32.0:
        return False
    try:
        psutil_mod = importlib.import_module("psutil")
        avail_gb = float(psutil_mod.virtual_memory().available) / (1024**3)
    except Exception:
        return total_ram_gb >= 48.0
    else:
        return avail_gb >= max(min_free_ram_gb, swapped_blocks_gb + 12.0)


def _is_bitsandbytes_tensor(tensor: Any) -> bool:
    """bitsandbytes Params4bit/Int8Params 反复 .to() 会破坏 quant_state，交由 Diffusers 处理。"""
    mod_name = str(getattr(type(tensor), "__module__", ""))
    if mod_name.startswith("bitsandbytes"):
        return True
    data_obj = getattr(tensor, "data", None)
    if data_obj is not None and data_obj is not tensor:
        data_mod = str(getattr(type(data_obj), "__module__", ""))
        if data_mod.startswith("bitsandbytes"):
            return True
    return False


def _module_bytes(mod: Any) -> int:
    """精确统计模块内所有 Parameter 与 Buffer 的真实物理字节大小（兼容 TorchAO 子类与模拟对象）。"""
    total = 0
    seen: set[int] = set()
    if hasattr(mod, "parameters"):
        for p in mod.parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            total += _tensor_nbytes(p)
    if hasattr(mod, "buffers"):
        for b in mod.buffers():
            bid = id(b)
            if bid in seen:
                continue
            seen.add(bid)
            total += _tensor_nbytes(b)
    return total


def _module_cuda_bytes(mod: Any) -> int:
    """统计模块当前已驻留在 CUDA 上的真实物理字节数，用于结合 mem_get_info 计算真实可用预算。"""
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
            if getattr(t, "is_cuda", False):
                total += _tensor_nbytes(t)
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


@dataclass(frozen=True, slots=True)
class _SubclassTensorRef:
    submodule: Any
    attr_name: str
    is_param: bool
    cpu_ref: Any


class _SubclassBlockSwapController:
    """面向 TorchAO Int8Tensor / Float8Tensor 自定义张量子类的异步双流零写回换页控制器。

    自定义张量子类无法做 `view(uint8)` 连续字节平铺，但原生支持 `.to(device, non_blocking=True)`：
    1. 前 M 个主干块与全部非块层永久常驻 GPU，彻底吃满 L4 显存消除 80%+ PCIe 流量；
    2. 仅对尾部 K 个超预算块在独立 CUDA `copy_stream` 上异步预取下一块（最多同时在显存留 2 块）；
    3. 计算完成后直接恢复原始 CPU 引用，**0 D2H 写回**，并同步联动 TaylorSeer 跳步。
    """

    def __init__(
        self,
        *,
        torch_mod: Any,
        model: Any,
        plan: PartialBlockSwapPlan,
        swapped_blocks: list[Any],
        device: Any,
        pin_swapped_cpu: bool = False,
    ) -> None:
        self.torch = torch_mod
        self.model = model
        self.plan = plan
        self.swapped_blocks = swapped_blocks
        self.device = device
        self.use_cuda = str(device).startswith("cuda") and torch_mod.cuda.is_available()
        self.copy_stream = torch_mod.cuda.Stream(device=device) if self.use_cuda else None
        self.pinned_swapped_cpu = False

        self._block_items: list[list[_SubclassTensorRef]] = []
        for blk in swapped_blocks:
            items: list[_SubclassTensorRef] = []
            for sub in blk.modules():
                for p_name, param in list(sub._parameters.items()):
                    if param is None:
                        continue
                    cpu_p = (
                        param
                        if getattr(param.device, "type", "cpu") == "cpu"
                        else _move_param_preserve_type(torch_mod, param, "cpu")
                    )
                    if pin_swapped_cpu:
                        pinned_p = _pin_tensor_preserve_type(torch_mod, cpu_p)
                        if pinned_p is not cpu_p:
                            self.pinned_swapped_cpu = True
                        cpu_p = pinned_p
                    sub._parameters[p_name] = cpu_p
                    items.append(
                        _SubclassTensorRef(
                            submodule=sub,
                            attr_name=p_name,
                            is_param=True,
                            cpu_ref=cpu_p,
                        )
                    )
                for b_name, buf in list(sub._buffers.items()):
                    if buf is None:
                        continue
                    cpu_b = (
                        buf
                        if getattr(buf.device, "type", "cpu") == "cpu"
                        else buf.detach().to("cpu")
                    )
                    if pin_swapped_cpu:
                        pinned_b = _pin_tensor_preserve_type(torch_mod, cpu_b)
                        if pinned_b is not cpu_b:
                            self.pinned_swapped_cpu = True
                        cpu_b = pinned_b
                    sub._buffers[b_name] = cpu_b
                    items.append(
                        _SubclassTensorRef(
                            submodule=sub,
                            attr_name=b_name,
                            is_param=False,
                            cpu_ref=cpu_b,
                        )
                    )
            self._block_items.append(items)

        self._gpu_refs: dict[int, list[Any]] = {}
        self._gpu_slot_compute_done: list[Any] = [None, None]
        self._block_slot_map: dict[int, int] = {}
        self._ready_events: dict[int, Any] = {}
        self._in_flight: set[int] = set()
        self._hooks: list[Any] = []

    def _is_taylor_skipping(self) -> bool:
        ctrl = getattr(self.model, "_h3_taylor_cache_ctrl", None)
        if ctrl is None or not hasattr(ctrl, "is_current_step_skipping"):
            return False
        return bool(ctrl.is_current_step_skipping())

    def _prefetch_block(self, local_idx: int) -> None:
        if local_idx < 0 or local_idx >= len(self._block_items):
            return
        if local_idx in self._in_flight:
            return
        self._in_flight.add(local_idx)

        slot_i = local_idx & 1
        self._block_slot_map[local_idx] = slot_i
        refs: list[Any] = []
        if self.use_cuda and self.copy_stream is not None:
            # 等待同一双缓冲槽位上一次计算完成，既严格封顶 2 块显存水位又杜绝跨流覆盖
            prev_compute_evt = self._gpu_slot_compute_done[slot_i]
            if prev_compute_evt is not None:
                self.copy_stream.wait_event(prev_compute_evt)
                self._gpu_slot_compute_done[slot_i] = None

            h2d_evt = self.torch.cuda.Event()
            with self.torch.cuda.stream(self.copy_stream):
                for item in self._block_items[local_idx]:
                    if item.is_param:
                        gpu_t = _move_param_preserve_type(
                            self.torch, item.cpu_ref, self.device, non_blocking=True
                        )
                        item.submodule._parameters[item.attr_name] = gpu_t
                    else:
                        gpu_t = item.cpu_ref.detach().to(device=self.device, non_blocking=True)
                        item.submodule._buffers[item.attr_name] = gpu_t
                    refs.append(gpu_t)
                h2d_evt.record(self.copy_stream)
            self._ready_events[local_idx] = h2d_evt
        else:
            for item in self._block_items[local_idx]:
                if item.is_param:
                    gpu_t = _move_param_preserve_type(self.torch, item.cpu_ref, self.device)
                    item.submodule._parameters[item.attr_name] = gpu_t
                else:
                    gpu_t = item.cpu_ref.detach().to(device=self.device)
                    item.submodule._buffers[item.attr_name] = gpu_t
                refs.append(gpu_t)
        self._gpu_refs[local_idx] = refs

    def _wait_block_ready(self, local_idx: int) -> None:
        if local_idx not in self._in_flight:
            self._prefetch_block(local_idx)
        evt = self._ready_events.pop(local_idx, None)
        if self.use_cuda:
            compute_stream = self.torch.cuda.current_stream(self.device)
            if evt is not None:
                compute_stream.wait_event(evt)
            for gpu_t in self._gpu_refs.get(local_idx, ()):
                _record_tensor_stream(gpu_t, compute_stream)

    def _offload_block_zero_d2h(self, local_idx: int) -> None:
        if local_idx < 0 or local_idx >= len(self._block_items):
            return
        slot_i = self._block_slot_map.pop(local_idx, None)
        if self.use_cuda and slot_i is not None:
            done_evt = self.torch.cuda.Event()
            done_evt.record(self.torch.cuda.current_stream(self.device))
            self._gpu_slot_compute_done[slot_i] = done_evt
        for item in self._block_items[local_idx]:
            if item.is_param:
                item.submodule._parameters[item.attr_name] = item.cpu_ref
            else:
                item.submodule._buffers[item.attr_name] = item.cpu_ref
        self._gpu_refs.pop(local_idx, None)
        self._ready_events.pop(local_idx, None)
        self._in_flight.discard(local_idx)

    def install_hooks(self, trigger_block: Any | None) -> None:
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
        for h in self._hooks:
            with contextlib.suppress(Exception):
                h.remove()
        self._hooks.clear()
        for idx in range(len(self._block_items)):
            self._offload_block_zero_d2h(idx)
        for evt in self._gpu_slot_compute_done:
            if evt is not None:
                with contextlib.suppress(Exception):
                    evt.synchronize()
        self._gpu_slot_compute_done = [None, None]
        self._block_slot_map.clear()
        if self.use_cuda and self.copy_stream is not None:
            with contextlib.suppress(Exception):
                self.copy_stream.synchronize()
        self._gpu_refs.clear()
        self._ready_events.clear()
        self._block_items.clear()


def apply_partial_block_swap(
    model: Any,
    hardware: HardwareProfile,
    *,
    reserve_vram_gb: float = 4.0,
    staging_pool_mb: int = 1024,
    device: str | None = None,
    coalesce_swapped: bool = True,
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

    has_custom_subclass = False
    subclass_sample = ""
    for blk in block_list:
        for param in blk.parameters():
            if _is_bitsandbytes_tensor(param):
                logger.info(
                    "Partial BlockSwap 检测到 bitsandbytes 量化张量 %s/%s，"
                    "交由 Diffusers 分组卸载处理。",
                    type(param).__name__,
                    type(param.data).__name__,
                )
                return None
            if (
                type(param) is not torch_mod.nn.Parameter
                or type(param.data) is not torch_mod.Tensor
            ):
                has_custom_subclass = True
                if not subclass_sample:
                    subclass_sample = f"{type(param).__name__}/{type(param.data).__name__}"

    if plan.swapped_blocks == 0:
        resident_cpu_refs_all: list[_SubclassTensorRef] = []
        for sub in model.modules():
            for p_name, param in list(sub._parameters.items()):
                if param is not None and getattr(param.device, "type", "") != dev_obj.type:
                    if getattr(param.device, "type", "") == "cpu":
                        resident_cpu_refs_all.append(
                            _SubclassTensorRef(
                                submodule=sub,
                                attr_name=p_name,
                                is_param=True,
                                cpu_ref=param,
                            )
                        )
                    sub._parameters[p_name] = _move_param_preserve_type(
                        torch_mod, param, dev_obj, non_blocking=use_cuda
                    )
            for b_name, buf in list(sub._buffers.items()):
                if buf is not None and getattr(buf.device, "type", "") != dev_obj.type:
                    if getattr(buf.device, "type", "") == "cpu":
                        resident_cpu_refs_all.append(
                            _SubclassTensorRef(
                                submodule=sub,
                                attr_name=b_name,
                                is_param=False,
                                cpu_ref=buf,
                            )
                        )
                    sub._buffers[b_name] = buf.detach().to(dev_obj, non_blocking=use_cuda)
        if use_cuda and target_device.startswith("cuda"):
            with contextlib.suppress(Exception):
                torch_mod.cuda.synchronize()
        model._h3_resident_cpu_refs = resident_cpu_refs_all
        model._h3_partial_block_swap_plan = plan
        model._h3_group_offload_applied = True
        logger.info(
            "Partial BlockSwap v2：实时可用显存 %.1f GB 足以容纳全部 %d 个块（%.2f GB），"
            "已直接全常驻 %s。",
            effective_usable_vram_gb,
            plan.total_blocks,
            plan.resident_blocks_gb + plan.non_block_gb,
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

    # 1) 非块层与前 M 个常驻块异步拷入 GPU，并保留只读 CPU 影子引用（迁出显存时 0 D2H 瞬切回 CPU）
    resident_cpu_refs: list[_SubclassTensorRef] = []
    for sub in model.modules():
        if id(sub) in swapped_submodules or id(sub) in swapped_set:
            continue
        for p_name, param in list(sub._parameters.items()):
            if param is not None and getattr(param.device, "type", "") != dev_obj.type:
                if getattr(param.device, "type", "") == "cpu":
                    resident_cpu_refs.append(
                        _SubclassTensorRef(
                            submodule=sub,
                            attr_name=p_name,
                            is_param=True,
                            cpu_ref=param,
                        )
                    )
                sub._parameters[p_name] = _move_param_preserve_type(
                    torch_mod, param, dev_obj, non_blocking=use_cuda
                )
        for b_name, buf in list(sub._buffers.items()):
            if buf is not None and getattr(buf.device, "type", "") != dev_obj.type:
                if getattr(buf.device, "type", "") == "cpu":
                    resident_cpu_refs.append(
                        _SubclassTensorRef(
                            submodule=sub,
                            attr_name=b_name,
                            is_param=False,
                            cpu_ref=buf,
                        )
                    )
                sub._buffers[b_name] = buf.detach().to(dev_obj, non_blocking=use_cuda)
    if use_cuda and target_device.startswith("cuda"):
        with contextlib.suppress(Exception):
            torch_mod.cuda.synchronize()
    model._h3_resident_cpu_refs = resident_cpu_refs

    trigger_blk = resident_blocks[-1] if resident_blocks else None

    if has_custom_subclass or not coalesce_swapped:
        # 1) TorchAO Int8Tensor/Float8Tensor 等自定义张量子类无法平铺打包，且对数百个零散
        #    qdata/scale 张量逐个调用 cudaHostRegister(pin_memory) 会在 Linux 上耗时 ~50s，
        #    故严格禁用逐张量锁页（对标 WanGP mmgp 仅整池单次锁页原则）；
        # 2) 单次前向组件（如 32B 文本编码器，coalesce_swapped=False）无需耗费 ~80s 打包
        #    11+ GB 连续 blob，直接原位零打包双流异步预取，初始化仅需数秒。
        plan = replace(plan, coalesced_slots=False)
        sub_ctrl = _SubclassBlockSwapController(
            torch_mod=torch_mod,
            model=model,
            plan=plan,
            swapped_blocks=swapped_blocks,
            device=dev_obj,
            pin_swapped_cpu=False,
        )
        sub_ctrl.install_hooks(trigger_blk)
        model._h3_partial_block_swap_ctrl = sub_ctrl
        model._h3_partial_block_swap_plan = plan
        model._h3_group_offload_applied = True
        mode_tag = f"TorchAO 子类（{subclass_sample}）" if has_custom_subclass else "零打包单遍流式"
        logger.info(
            "已启用 %s Partial BlockSwap：前 %d/%d 块常驻 %s"
            "（%.2f GB + 非块 %.2f GB），后 %d 块（%.2f GB）双流异步预取"
            "（激活预留 %.1f GB，零打包 / 零 D2H 写回）",
            mode_tag,
            plan.resident_blocks,
            plan.total_blocks,
            target_device,
            plan.resident_blocks_gb,
            plan.non_block_gb,
            plan.swapped_blocks,
            plan.swapped_blocks_gb,
            reserve_vram_gb,
        )
        return plan

    # 2) 普通 Tensor：尾部 K 个块打包为 SGLang 连续平铺缓冲 + 双槽固定 GPU/Pinned 内存池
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
    """彻底移除模块上的 Partial BlockSwap 钩子、恢复只读 CPU 影子引用并释放显存。"""
    if model is None:
        return False
    ctrl = getattr(model, "_h3_partial_block_swap_ctrl", None)
    resident_refs: list[_SubclassTensorRef] | None = getattr(model, "_h3_resident_cpu_refs", None)
    if ctrl is None and not resident_refs:
        return False
    if ctrl is not None:
        with contextlib.suppress(Exception):
            ctrl.remove()
        with contextlib.suppress(Exception):
            delattr(model, "_h3_partial_block_swap_ctrl")
    if resident_refs:
        for item in resident_refs:
            if item.is_param:
                item.submodule._parameters[item.attr_name] = item.cpu_ref
            else:
                item.submodule._buffers[item.attr_name] = item.cpu_ref
        resident_refs.clear()
        with contextlib.suppress(Exception):
            delattr(model, "_h3_resident_cpu_refs")
    if hasattr(model, "_h3_partial_block_swap_plan"):
        with contextlib.suppress(Exception):
            delattr(model, "_h3_partial_block_swap_plan")
    with contextlib.suppress(Exception):
        model._h3_group_offload_applied = False
    return True
