#!/usr/bin/env python3
"""独立隔离的 PyTorch / Diffusers 生图与修图子进程 Worker（NDJSON over stdio）。

本脚本位于 src/h3_combo/ 之外，由主服务按需拉起（默认复用 Colab 系统预装 CUDA PyTorch），
与零 PyTorch 主进程完全隔离。支持两个免 HF_TOKEN 的 SDNQ 动态 4-bit 轻量图像/编辑模型：
- Qwen-Image-2.1-Turbo (SDNQ 4-bit, ~10.7 GiB, 文生图 + 1~8 张参考图无遮罩编辑)
- FLUX 3 Image Klein (SDNQ 4-bit, ~6.2 GiB, 文生图 + 1~8 张参考图无遮罩编辑)

对于轻量量化模型（Qwen-Image 2.1 / FLUX 3 Klein），内置 CPU 内存 LRU 热停泊池：
- 两个小模型可在主机内存中共存，互相切换仅需 pipe.to("cuda")（约 1.5~3.5 秒），无需重读磁盘；
- 切向轻量 Tela W4A8 视频时可通过 `park` 命令移回 CPU RAM 释放绝大部分显存；
- 切向重型 Tela INT8 视频或收到 `shutdown` 时直接退出进程，由操作系统 100% 回收 CUDA Context。
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 将 Python stdout 与底层 fd 1 均定向到 stderr，确保独立协议通道严格只输出单行 JSON 帧，
# 避免 C++/CUDA/HuggingFace 扩展直接写入 fd 1 污染 NDJSON 协议。
try:
    _PROTO_FD = os.dup(1)
    os.dup2(2, 1)
    _PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)
except OSError:
    _PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

_MODEL_LABELS: dict[str, str] = {
    "qwen-image-2.1-turbo": "Qwen-Image 2.1 (4-bit)",
    "flux-3-klein": "FLUX 3 Klein (4-bit)",
}

_RAM_CACHEABLE_MODELS: frozenset[str] = frozenset({"qwen-image-2.1-turbo", "flux-3-klein"})
_MAX_RAM_POOL_MODELS = 2
_MAX_PROMPT_EMBED_CACHE = 16
_MIN_FREE_RAM_FOR_PIN_GIB = 18.0
_CUDA_PERF_CONFIGURED = False


def _configure_cuda_perf() -> None:
    """一次性开启 TF32、cuDNN Benchmark 与 Flash/cuDNN SDPA，降低 L4 推理与解码开销。"""
    global _CUDA_PERF_CONFIGURED
    if _CUDA_PERF_CONFIGURED:
        return
    try:
        import torch

        if not torch.cuda.is_available():
            return
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        with contextlib.suppress(AttributeError, RuntimeError):
            torch.set_float32_matmul_precision("high")
        with contextlib.suppress(AttributeError, RuntimeError):
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_cudnn_sdp(True)
        _CUDA_PERF_CONFIGURED = True
    except Exception as exc:
        sys.stderr.write(f"[diffusers-worker] CUDA perf config skipped: {exc}\n")
        sys.stderr.flush()


def _available_ram_gib() -> float | None:
    """无第三方依赖读取 Linux MemAvailable（GiB），用于安全控制锁页内存上限。"""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kib = int(line.split()[1])
                    return kib / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _emit(payload: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _cuda_gc() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _snap_dim(val: int, *, step: int = 16, lo: int = 512, hi: int = 2048) -> int:
    clamped = max(lo, min(hi, int(val)))
    snapped = (clamped // step) * step
    return max(lo, min(hi, snapped))


def _maybe_apply_sdnq_triton(pipe: Any) -> bool:
    """仅对固定序列长度的 transformer 启用 SDNQ Triton 量化矩阵乘，不对变长 text_encoder 启用。

    实机 L4 验证：对 text_encoder 启用 use_quantized_matmul 会因每次提示词长度变化反复触发
    Triton 重编译（卡顿 40~70s）；仅对 transformer 启用可保持 DiT 满速且彻底消除文本编码重编译。
    """
    if not _env_flag("H3_DIFFUSERS_TRITON_MM", True):
        return False
    try:
        import torch
        from sdnq.common import use_torch_compile as triton_is_available
        from sdnq.loader import apply_sdnq_options_to_model

        if not (triton_is_available and torch.cuda.is_available()):
            return False
        if getattr(pipe, "transformer", None) is not None:
            pipe.transformer = apply_sdnq_options_to_model(
                pipe.transformer, use_quantized_matmul=True
            )
            return True
    except Exception as exc:
        sys.stderr.write(f"[diffusers-worker] SDNQ Triton matmul skipped: {exc}\n")
        sys.stderr.flush()
    return False


def _maybe_enable_attention_backend(pipe: Any) -> str:
    """若环境已安装 SageAttention 2 则自动启用（L4 SM89 注意力提速 25%~40%），否则走 Flash SDPA。"""
    if not _env_flag("H3_DIFFUSERS_SAGEATTN", True):
        return "sdpa"
    transformer = getattr(pipe, "transformer", None)
    if transformer is None or not hasattr(transformer, "set_attention_backend"):
        return "sdpa"
    if importlib.util.find_spec("sageattention") is None:
        return "sdpa"
    try:
        transformer.set_attention_backend("sage")
    except Exception as exc:
        sys.stderr.write(f"[diffusers-worker] SageAttention backend skipped: {exc}\n")
        sys.stderr.flush()
        return "sdpa"
    else:
        return "sage"


def _maybe_enable_fbcache(pipe: Any, model_key: str) -> float | None:
    """为 16 步 FLUX 3 Klein 按需挂载 Diffusers First-Block Cache（跳过高相似去噪步，提速约 35%）。

    8 步 Qwen-Image 2.1 Turbo 步数极少，为保证中英文文字锐度不启用 FBCache。
    """
    if model_key != "flux-3-klein" or not _env_flag("H3_DIFFUSERS_FBCACHE", True):
        return None
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return None
    try:
        raw_thr = os.environ.get("H3_DIFFUSERS_FBCACHE_THRESHOLD", "0.08").strip()
        threshold = max(0.01, min(0.25, float(raw_thr or "0.08")))
    except ValueError:
        threshold = 0.08
    try:
        from diffusers.hooks import FirstBlockCacheConfig, apply_first_block_cache

        apply_first_block_cache(transformer, FirstBlockCacheConfig(threshold=threshold))
    except Exception as exc:
        sys.stderr.write(f"[diffusers-worker] First-Block Cache skipped: {exc}\n")
        sys.stderr.flush()
        return None
    else:
        return threshold


def _pin_plain_cpu_tensors(pipe: Any) -> int:
    """在内存充裕时将热停泊模型中的标准 CPU 参数/缓冲区锁页，加速下次 H2D DMA 传输。"""
    if not _env_flag("H3_DIFFUSERS_PIN_MEMORY", True):
        return 0
    avail = _available_ram_gib()
    if avail is not None and avail < _MIN_FREE_RAM_FOR_PIN_GIB:
        return 0
    try:
        import torch
    except ImportError:
        return 0
    pinned = 0
    visited: set[int] = set()
    for attr in ("transformer", "text_encoder", "vae", "unet"):
        comp = getattr(pipe, attr, None)
        if comp is None or id(comp) in visited:
            continue
        visited.add(id(comp))
        if not hasattr(comp, "parameters"):
            continue
        for param in comp.parameters():
            data = param.data
            if type(data) is torch.Tensor and data.device.type == "cpu" and not data.is_pinned():
                try:
                    param.data = data.pin_memory()
                    pinned += 1
                except (RuntimeError, NotImplementedError, TypeError):
                    break
        if hasattr(comp, "buffers"):
            for buf in comp.buffers():
                if type(buf) is torch.Tensor and buf.device.type == "cpu" and not buf.is_pinned():
                    try:
                        buf.data = buf.data.pin_memory()
                        pinned += 1
                    except (RuntimeError, NotImplementedError, TypeError):
                        break
    return pinned


def _move_pipe_to_cpu(pipe: Any) -> int:
    """异步 DMA 将 Diffusers 权重搬回 CPU 内存并在内存充裕时锁页，以压缩跨模热切耗时。"""
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        torch = None  # type: ignore[assignment]
        has_cuda = False

    try:
        pipe.to("cpu", non_blocking=has_cuda)
    except TypeError:
        try:
            pipe.to("cpu")
        except Exception:
            for attr in ("transformer", "text_encoder", "vae", "unet"):
                comp = getattr(pipe, attr, None)
                if comp is not None and hasattr(comp, "to"):
                    with contextlib.suppress(Exception):
                        comp.to("cpu")
    except Exception:
        for attr in ("transformer", "text_encoder", "vae", "unet"):
            comp = getattr(pipe, attr, None)
            if comp is not None and hasattr(comp, "to"):
                with contextlib.suppress(Exception):
                    comp.to("cpu")

    if has_cuda and torch is not None:
        with contextlib.suppress(RuntimeError):
            torch.cuda.synchronize()
    return _pin_plain_cpu_tensors(pipe) if has_cuda else 0


def _move_pipe_to_cuda(pipe: Any) -> None:
    """使用 non_blocking=True 重叠 PCIe H2D DMA 拷贝并在末尾单次同步，显著加快热恢复速度。"""
    import torch

    try:
        pipe.to("cuda", non_blocking=True)
    except TypeError:
        pipe.to("cuda")
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@dataclass
class _CachedPipe:
    model_key: str
    repo_id: str
    pipe: Any
    offloaded: bool
    on_cuda: bool
    ram_cacheable: bool
    session_run: int = 0
    triton_mm: bool = False
    attn_backend: str = "sdpa"
    fbcache_threshold: float | None = None
    pinned_tensors: int = 0
    prompt_embed_cache: OrderedDict[str, tuple[Any, Any]] = field(default_factory=OrderedDict)


class _WorkerState:
    def __init__(self) -> None:
        self.active_key: tuple[str, str] | None = None
        self.pool: OrderedDict[tuple[str, str], _CachedPipe] = OrderedDict()

    def parked_model_keys(self) -> list[str]:
        return [
            entry.model_key
            for key, entry in self.pool.items()
            if key != self.active_key and not entry.on_cuda
        ]

    def _drop_entry(self, key: tuple[str, str]) -> bool:
        entry = self.pool.pop(key, None)
        if self.active_key == key:
            self.active_key = None
        if entry is None:
            return False
        entry.pipe = None
        _cuda_gc()
        return True

    def unload_all(self) -> None:
        self.active_key = None
        for entry in list(self.pool.values()):
            entry.pipe = None
        self.pool.clear()
        _cuda_gc()

    def park_active_to_cpu(self) -> tuple[bool, float]:
        """将当前活跃在 CUDA 上的小模型移回 CPU RAM 热停泊；重型不可缓存模型直接释放。"""
        t0 = time.perf_counter()
        if self.active_key is None or self.active_key not in self.pool:
            _cuda_gc()
            return bool(self.pool), round(time.perf_counter() - t0, 3)

        key = self.active_key
        entry = self.pool[key]
        self.active_key = None
        if entry.ram_cacheable:
            if entry.on_cuda:
                entry.pinned_tensors = _move_pipe_to_cpu(entry.pipe)
                entry.on_cuda = False
            self.pool.move_to_end(key)
        else:
            self.pool.pop(key, None)
            entry.pipe = None
        _cuda_gc()
        return bool(self.pool), round(time.perf_counter() - t0, 3)

    def evict_model(self, model_key: str) -> tuple[bool, float]:
        t0 = time.perf_counter()
        targets = [k for k in list(self.pool.keys()) if k[0] == model_key]
        if not targets:
            return False, 0.0
        for k in targets:
            self._drop_entry(k)
        return True, round(time.perf_counter() - t0, 3)

    def _build_pipeline(
        self,
        model_key: str,
        repo_id: str,
        *,
        total_steps: int,
        for_cpu_park: bool,
    ) -> tuple[Any, bool, dict[str, Any]]:
        """加载指定模型权重并应用推理加速选项，返回 (pipe, recommend_offload, perf_meta)。"""
        import torch

        _configure_cuda_perf()

        free_gib = 0.0
        total_gib = 0.0
        if torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_gib = free_bytes / (1024**3)
            total_gib = total_bytes / (1024**3)

        label = _MODEL_LABELS.get(model_key, model_key)
        _emit(
            {
                "event": "progress",
                "step": 0,
                "total_steps": total_steps,
                "fraction": 0.08,
                "message": (
                    f"正在载入 {label}（{repo_id} · 可用显存 {free_gib:.1f}/{total_gib:.1f} GiB）…"
                ),
            }
        )

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
        load_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
        if token:
            load_kwargs["token"] = token

        if model_key == "qwen-image-2.1-turbo":
            import sdnq
            from diffusers import QwenImage21Pipeline

            _ = sdnq
            pipe = QwenImage21Pipeline.from_pretrained(repo_id, **load_kwargs)
            triton_mm = _maybe_apply_sdnq_triton(pipe)
            attn_backend = _maybe_enable_attention_backend(pipe)
            use_offload = (not for_cpu_park) and (free_gib < 13.5)
            return (
                pipe,
                use_offload,
                {"triton_mm": triton_mm, "attn_backend": attn_backend, "fbcache": None},
            )

        if model_key == "flux-3-klein":
            import sdnq
            from diffusers import ModularPipeline

            _ = sdnq

            mod_kwargs: dict[str, Any] = {}
            if token:
                mod_kwargs["token"] = token
            blocks = ModularPipeline.from_pretrained(repo_id, **mod_kwargs).blocks
            sub_blocks = getattr(blocks, "sub_blocks", None)
            if isinstance(sub_blocks, dict) and "prompt_upsampler" in sub_blocks:
                sub_blocks.pop("prompt_upsampler", None)
            pipe = blocks.init_pipeline(repo_id)
            pipe.load_components(dtype=torch.bfloat16)
            triton_mm = _maybe_apply_sdnq_triton(pipe)
            attn_backend = _maybe_enable_attention_backend(pipe)
            fbcache_thr = _maybe_enable_fbcache(pipe, model_key)
            use_offload = (not for_cpu_park) and (free_gib < 10.5)
            return (
                pipe,
                use_offload,
                {"triton_mm": triton_mm, "attn_backend": attn_backend, "fbcache": fbcache_thr},
            )

        raise ValueError(f"不支持的 Diffusers 模型: {model_key}")

    def _evict_overflow_pool(self, *, keep_key: tuple[str, str] | None = None) -> None:
        while len(self.pool) > _MAX_RAM_POOL_MODELS:
            evict_candidate = next((k for k in self.pool if k != keep_key), None)
            if evict_candidate is None:
                break
            self._drop_entry(evict_candidate)

    def warm_park(self, model_key: str, repo_id: str) -> dict[str, Any]:
        """空闲时将轻量模型预载入 CPU 内存池（不占用显存），后续约 2~3s 秒切入显存。"""
        t0 = time.perf_counter()
        key = (model_key, repo_id)
        ram_cacheable = model_key in _RAM_CACHEABLE_MODELS
        if not ram_cacheable:
            raise ValueError(f"模型 {model_key} 体积较大，仅轻量 4-bit 小模型支持内存热停泊。")
        if key in self.pool:
            entry = self.pool[key]
            if entry.on_cuda:
                entry.pinned_tensors = _move_pipe_to_cpu(entry.pipe)
                entry.on_cuda = False
                if self.active_key == key:
                    self.active_key = None
                _cuda_gc()
            self.pool.move_to_end(key)
            return {
                "parked": True,
                "model": model_key,
                "parked_models": self.parked_model_keys(),
                "total_s": round(time.perf_counter() - t0, 3),
                "reused": True,
            }

        # 先腾出超出上限的旧槽位
        while len(self.pool) >= _MAX_RAM_POOL_MODELS:
            evict_candidate = next((k for k in self.pool if k != self.active_key), None)
            if evict_candidate is None:
                break
            self._drop_entry(evict_candidate)

        pipe, _, perf_meta = self._build_pipeline(
            model_key, repo_id, total_steps=1, for_cpu_park=True
        )
        pinned = _pin_plain_cpu_tensors(pipe)
        self.pool[key] = _CachedPipe(
            model_key=model_key,
            repo_id=repo_id,
            pipe=pipe,
            offloaded=False,
            on_cuda=False,
            ram_cacheable=True,
            triton_mm=bool(perf_meta.get("triton_mm")),
            attn_backend=str(perf_meta.get("attn_backend") or "sdpa"),
            fbcache_threshold=perf_meta.get("fbcache"),
            pinned_tensors=pinned,
        )
        self.pool.move_to_end(key)
        _cuda_gc()
        return {
            "parked": True,
            "model": model_key,
            "parked_models": self.parked_model_keys(),
            "total_s": round(time.perf_counter() - t0, 3),
            "reused": False,
        }

    def ensure_loaded(
        self,
        model_key: str,
        repo_id: str,
        *,
        total_steps: int,
    ) -> tuple[_CachedPipe, float, bool]:
        """确保目标模型已就绪在 CUDA；命中 CPU RAM 热停泊池时约 1.5~3.5s 秒切。"""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Diffusers 子进程未检测到可用 CUDA GPU。")

        key = (model_key, repo_id)
        label = _MODEL_LABELS.get(model_key, model_key)
        target_cacheable = model_key in _RAM_CACHEABLE_MODELS

        # 1. 已驻留显存：0 秒直出
        existing = self.pool.get(key)
        if existing is not None and (existing.on_cuda or existing.offloaded):
            self.active_key = key
            self.pool.move_to_end(key)
            return existing, 0.0, False

        t0 = time.perf_counter()

        # 2. 先清理当前在 CUDA 上的其他模型（小模型移回 CPU RAM 热停泊，大模型直接释放）
        for other_key, other_entry in list(self.pool.items()):
            if other_key == key:
                continue
            if other_entry.ram_cacheable and target_cacheable:
                if other_entry.on_cuda:
                    other_entry.pinned_tensors = _move_pipe_to_cpu(other_entry.pipe)
                    other_entry.on_cuda = False
            else:
                self._drop_entry(other_key)
        self.active_key = None
        _cuda_gc()

        # 3. 命中 CPU RAM 热停泊池：直接 H2D 搬入显存，跳过磁盘读取！
        if existing is not None:
            free_bytes, _ = torch.cuda.mem_get_info()
            free_gib = free_bytes / (1024**3)
            min_vram = 13.5 if model_key == "qwen-image-2.1-turbo" else 10.5
            use_offload = free_gib < min_vram
            _emit(
                {
                    "event": "progress",
                    "step": 0,
                    "total_steps": total_steps,
                    "fraction": 0.14,
                    "message": (
                        f"从主机内存热恢复 {label}（跳过磁盘重读 · 可用显存 {free_gib:.1f} GiB）…"
                    ),
                }
            )
            if use_offload and hasattr(existing.pipe, "enable_model_cpu_offload"):
                existing.pipe.enable_model_cpu_offload()
                existing.offloaded = True
                existing.on_cuda = False
            else:
                _move_pipe_to_cuda(existing.pipe)
                existing.offloaded = False
                existing.on_cuda = True
            self.active_key = key
            self.pool.move_to_end(key)
            return existing, round(time.perf_counter() - t0, 3), True

        # 4. 未命中：冷加载权重并入池
        pipe, use_offload, perf_meta = self._build_pipeline(
            model_key, repo_id, total_steps=total_steps, for_cpu_park=False
        )
        if use_offload and hasattr(pipe, "enable_model_cpu_offload"):
            _emit(
                {
                    "event": "progress",
                    "step": 0,
                    "total_steps": total_steps,
                    "fraction": 0.16,
                    "message": f"正在启用 CPU Offload 装配 {label}…",
                }
            )
            pipe.enable_model_cpu_offload()
            on_cuda = False
        else:
            _emit(
                {
                    "event": "progress",
                    "step": 0,
                    "total_steps": total_steps,
                    "fraction": 0.16,
                    "message": f"正在将 {label} 移入 CUDA 显存…",
                }
            )
            _move_pipe_to_cuda(pipe)
            use_offload = False
            on_cuda = True

        entry = _CachedPipe(
            model_key=model_key,
            repo_id=repo_id,
            pipe=pipe,
            offloaded=use_offload,
            on_cuda=on_cuda,
            ram_cacheable=target_cacheable,
            triton_mm=bool(perf_meta.get("triton_mm")),
            attn_backend=str(perf_meta.get("attn_backend") or "sdpa"),
            fbcache_threshold=perf_meta.get("fbcache"),
        )
        self.pool[key] = entry
        self.pool.move_to_end(key)
        self.active_key = key
        self._evict_overflow_pool(keep_key=key)
        return entry, round(time.perf_counter() - t0, 3), False

    def generate(self, req: dict[str, Any]) -> dict[str, Any]:
        import torch
        from PIL import Image

        model_key = str(req["model"])
        repo_id = str(req["repo_id"])
        prompt = str(req["prompt"])
        width = int(req.get("width", 1024))
        height = int(req.get("height", 1024))
        default_steps = {
            "qwen-image-2.1-turbo": 8,
            "flux-3-klein": 16,
        }.get(model_key, 8)
        steps = int(req.get("steps", default_steps))
        seed = int(req.get("seed", 42))
        output_path = Path(str(req["output"]))
        ref_paths_raw = req.get("reference_paths") or []
        ref_images: list[Any] = []
        for raw_p in ref_paths_raw:
            p = Path(str(raw_p))
            if p.is_file():
                with Image.open(p) as im:
                    ref_images.append(im.convert("RGB"))

        if (width <= 0 or height <= 0) and ref_images:
            rw, rh = ref_images[0].size
            width = _snap_dim(rw)
            height = _snap_dim(rh)
        else:
            width = _snap_dim(width or 1024)
            height = _snap_dim(height or 1024)

        entry, load_s, resumed_from_park = self.ensure_loaded(model_key, repo_id, total_steps=steps)
        pipe = entry.pipe
        entry.session_run += 1

        # 大图自动开启 VAE tiling 防解码峰值 OOM
        if (width * height) > 1_250_000:
            vae_tiling_fn = getattr(pipe, "enable_vae_tiling", None)
            if callable(vae_tiling_fn):
                vae_tiling_fn()
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()

        label = _MODEL_LABELS.get(model_key, model_key)
        ref_tag = f" · {len(ref_images)} 张参考图编辑" if ref_images else ""
        _emit(
            {
                "event": "progress",
                "step": 0,
                "total_steps": steps,
                "fraction": 0.2,
                "message": f"{label} 开始去噪（{width}×{height} · {steps} 步{ref_tag}）…",
            }
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        gen_device = "cpu" if (entry.offloaded or model_key == "flux-3-klein") else "cuda"
        generator = torch.Generator(device=gen_device).manual_seed(seed & 0xFFFFFFFFFFFFFFFF)

        t_infer = time.perf_counter()

        def _on_step_end(
            _pipeline: Any,
            step_index: int,
            _timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            done_step = min(steps, step_index + 1)
            frac = 0.2 + 0.72 * (done_step / max(steps, 1))
            _emit(
                {
                    "event": "progress",
                    "step": done_step,
                    "total_steps": steps,
                    "fraction": round(frac, 4),
                    "message": f"{label} 去噪第 {done_step}/{steps} 步（{width}×{height}）",
                }
            )
            return callback_kwargs

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "generator": generator,
        }
        if ref_images:
            call_kwargs["image"] = ref_images[0] if len(ref_images) == 1 else ref_images

        prompt_cache_hit = False
        if model_key == "flux-3-klein":
            call_kwargs["num_inference_steps"] = steps
            call_kwargs["output"] = "images"
        else:
            call_kwargs["num_inference_steps"] = steps
            try:
                call_params = inspect.signature(pipe.__call__).parameters
            except (TypeError, ValueError):
                call_params = {}
            if model_key == "qwen-image-2.1-turbo":
                if not call_params or "true_cfg_scale" in call_params:
                    call_kwargs["true_cfg_scale"] = 1.0
                # 纯文生图启用 Prompt Embedding LRU 缓存：同提示词连抽/换种跳过 8B 文本编码
                if (
                    not ref_images
                    and _env_flag("H3_DIFFUSERS_PROMPT_CACHE", True)
                    and hasattr(pipe, "encode_prompt")
                    and "prompt_embeds" in call_params
                    and "prompt_embeds_mask" in call_params
                ):
                    try:
                        cached_emb = entry.prompt_embed_cache.get(prompt)
                        if cached_emb is not None:
                            entry.prompt_embed_cache.move_to_end(prompt)
                            emb_cpu, mask_cpu = cached_emb
                            call_kwargs.pop("prompt", None)
                            call_kwargs["prompt_embeds"] = emb_cpu.to("cuda", non_blocking=True)
                            call_kwargs["prompt_embeds_mask"] = mask_cpu.to(
                                "cuda", non_blocking=True
                            )
                            prompt_cache_hit = True
                        else:
                            with torch.inference_mode():
                                encoded = pipe.encode_prompt(prompt=prompt, device="cuda")
                            if (
                                isinstance(encoded, tuple)
                                and len(encoded) == 2
                                and isinstance(encoded[0], torch.Tensor)
                                and isinstance(encoded[1], torch.Tensor)
                            ):
                                emb_gpu, mask_gpu = encoded
                                emb_cpu = emb_gpu.detach().cpu()
                                mask_cpu = mask_gpu.detach().cpu()
                                entry.prompt_embed_cache[prompt] = (emb_cpu, mask_cpu)
                                entry.prompt_embed_cache.move_to_end(prompt)
                                while len(entry.prompt_embed_cache) > _MAX_PROMPT_EMBED_CACHE:
                                    entry.prompt_embed_cache.popitem(last=False)
                                call_kwargs.pop("prompt", None)
                                call_kwargs["prompt_embeds"] = emb_gpu
                                call_kwargs["prompt_embeds_mask"] = mask_gpu
                    except Exception as exc:
                        sys.stderr.write(f"[diffusers-worker] prompt embed cache skipped: {exc}\n")
                        sys.stderr.flush()
                        call_kwargs["prompt"] = prompt
                        call_kwargs.pop("prompt_embeds", None)
                        call_kwargs.pop("prompt_embeds_mask", None)
            else:
                if not call_params or "guidance_scale" in call_params:
                    call_kwargs["guidance_scale"] = 0.0
            if not call_params or "callback_on_step_end" in call_params:
                call_kwargs["callback_on_step_end"] = _on_step_end
            if not call_params or "callback_on_step_end_tensor_inputs" in call_params:
                call_kwargs["callback_on_step_end_tensor_inputs"] = []

        with torch.inference_mode():
            result = pipe(**call_kwargs)

        images: Any = None
        if isinstance(result, list):
            images = result
        elif isinstance(result, dict):
            images = result.get("images")
        else:
            images = getattr(result, "images", None)
        if not images:
            raise RuntimeError("Diffusers 推理未返回图像结果。")

        _emit(
            {
                "event": "progress",
                "step": steps,
                "total_steps": steps,
                "fraction": 0.95,
                "message": "正在编码并保存 PNG 图像…",
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(output_path, format="PNG")
        elapsed_s = round(time.perf_counter() - t_infer, 3)

        vram_peak_gb = 0.0
        if torch.cuda.is_available():
            vram_peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        diagnostics = [
            f"diffusers_subprocess:{model_key}",
            f"repo={repo_id}",
            f"offload={'on' if entry.offloaded else 'off'}",
            f"vram_peak={vram_peak_gb}GB",
            f"attn={entry.attn_backend}",
        ]
        if entry.triton_mm:
            diagnostics.append("triton_mm=dit_only")
        if entry.fbcache_threshold is not None:
            diagnostics.append(f"fbcache={entry.fbcache_threshold:.2f}")
        if prompt_cache_hit:
            diagnostics.append("prompt_embed_cache=hit")
        if resumed_from_park:
            diagnostics.append(f"resumed_from_ram_park({load_s:.2f}s)")
        if ref_images:
            diagnostics.append(f"ref_edit={len(ref_images)}")

        return {
            "engine": "diffusers_subprocess",
            "model": model_key,
            "repo_id": repo_id,
            "cache_hit": prompt_cache_hit,
            "load_s": load_s,
            "elapsed_s": elapsed_s,
            "total_s": round(load_s + elapsed_s, 3),
            "fetch_s": 0.0,
            "session_run": entry.session_run,
            "steps": steps,
            "offloaded": entry.offloaded,
            "resumed_from_park": resumed_from_park,
            "parked_models": self.parked_model_keys(),
            "vram_peak_gb": vram_peak_gb,
            "stage_wall_s": {"load": load_s, "infer": elapsed_s},
            "diagnostics": diagnostics,
        }


def main() -> None:
    state = _WorkerState()
    _emit({"event": "ready", "pid": os.getpid()})
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _emit({"event": "error", "error": f"InvalidJSON: {exc}"})
            continue
        cmd = msg.get("cmd")
        if cmd == "ping":
            _emit(
                {
                    "event": "pong",
                    "loaded_model": state.active_key[0] if state.active_key else None,
                    "repo_id": state.active_key[1] if state.active_key else None,
                    "parked_models": state.parked_model_keys(),
                }
            )
        elif cmd == "park":
            try:
                parked_ok, unload_s = state.park_active_to_cpu()
                _emit(
                    {
                        "event": "parked",
                        "parked": parked_ok,
                        "unload_s": unload_s,
                        "parked_models": state.parked_model_keys(),
                    }
                )
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                sys.stderr.write(tb + "\n")
                sys.stderr.flush()
                _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        elif cmd == "warm_park":
            try:
                res = state.warm_park(str(msg["model"]), str(msg["repo_id"]))
                _emit({"event": "warm_parked", "result": res})
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                sys.stderr.write(tb + "\n")
                sys.stderr.flush()
                _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        elif cmd == "evict":
            try:
                evicted, unload_s = state.evict_model(str(msg["model"]))
                _emit(
                    {
                        "event": "evicted",
                        "evicted": evicted,
                        "unload_s": unload_s,
                        "parked_models": state.parked_model_keys(),
                    }
                )
            except Exception as exc:
                _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        elif cmd == "shutdown":
            state.unload_all()
            _emit({"event": "bye"})
            break
        elif cmd == "generate":
            try:
                metrics = state.generate(msg)
                _emit({"event": "done", "metrics": metrics})
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                sys.stderr.write(tb + "\n")
                sys.stderr.flush()
                _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        else:
            _emit({"event": "error", "error": f"UnknownCommand: {cmd}"})


if __name__ == "__main__":
    main()
