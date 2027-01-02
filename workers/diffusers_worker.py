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

import base64
import contextlib
import gc
import importlib.util
import inspect
import io
import json
import math
import os
import queue as std_queue
import shutil
import subprocess
import sys
import threading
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
    "krea-2-turbo": "Krea-2-Turbo (4-bit)",
    "wan2.2-t2v-a14b": "Wan 2.2 T2V A14B (4-bit)",
    "wan2.2-i2v-a14b": "Wan 2.2 I2V A14B (4-bit)",
}

_WAN22_LIGHTNING_SUBDIRS: dict[str, str] = {
    "wan2.2-t2v-a14b": "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0",
    "wan2.2-i2v-a14b": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
}

_RAM_CACHEABLE_MODELS: frozenset[str] = frozenset(
    {"qwen-image-2.1-turbo", "flux-3-klein", "krea-2-turbo"}
)
_MAX_RAM_POOL_MODELS = 2
_MAX_PROMPT_EMBED_CACHE = 16
_MIN_FREE_RAM_FOR_PIN_GIB = 18.0
_PREVIEW_MAX_SIDE = 256
_CUDA_PERF_CONFIGURED = False


class _GenerationCancelled(Exception):
    """步边界安全热取消异常：中止本次推理但不销毁显存常驻模型与内存热停泊池。"""


def _save_video_frames_mp4(frames_seq: Any, output_path: Path, *, fps: int = 16) -> None:
    """将 Diffusers 返回的视频帧序列编码为浏览器通用 H.264 yuv420p +faststart MP4。"""
    from PIL import Image

    pil_frames: list[Any] = []
    for frame in frames_seq:
        if isinstance(frame, Image.Image):
            pil_frames.append(frame.convert("RGB"))
        else:
            import numpy as np

            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
            pil_frames.append(Image.fromarray(arr, mode="RGB"))
    if not pil_frames:
        raise RuntimeError("视频帧列表为空。")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = pil_frames[0].size
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        raw_buf = b"".join(im.tobytes() for im in pil_frames)
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{w}x{h}",
                "-pix_fmt",
                "rgb24",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            input=raw_buf,
            capture_output=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and output_path.is_file():
            return
        err_tail = proc.stderr.decode("utf-8", errors="ignore")[-300:]
        sys.stderr.write(f"[diffusers-worker] ffmpeg encode fallback: {err_tail}\n")
        sys.stderr.flush()

    from diffusers.utils import export_to_video

    export_to_video(pil_frames, str(output_path), fps=fps)


# ComfyUI Wan2.1 / 16 通道潜空间默认 Latent2RGB 兜底矩阵（仅在 VAE 标定不可用时启用）
_FALLBACK_16CH_RGB_FACTORS: tuple[tuple[float, float, float], ...] = (
    (-0.1299, -0.1692, 0.2932),
    (0.0671, 0.0406, 0.0442),
    (0.3568, 0.3148, 0.1747),
    (0.0372, -0.0234, -0.1420),
    (0.0313, 0.0150, -0.0323),
    (0.0296, -0.0374, -0.0815),
    (0.0447, 0.0188, -0.0854),
    (0.0502, 0.0308, 0.0285),
    (-0.1727, -0.2104, -0.1426),
    (0.0553, 0.0248, -0.0842),
    (-0.0146, -0.0618, -0.0631),
    (-0.0326, 0.0324, 0.0548),
    (-0.0061, -0.0324, -0.0464),
    (-0.0431, -0.0157, 0.0570),
    (0.1143, 0.1370, 0.1650),
    (0.0110, 0.0285, 0.0103),
)
_FALLBACK_16CH_RGB_BIAS: tuple[float, float, float] = (-0.062, -0.060, -0.055)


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
    """按需对 transformer 启用 SDNQ Triton 量化矩阵乘（默认关闭，免去每换分辨率 2 分钟编译）。

    如需同尺寸大批量连抽追求极限单步速度，可设置环境变量 H3_DIFFUSERS_TRITON_MM=1 开启。
    """
    if not _env_flag("H3_DIFFUSERS_TRITON_MM", False):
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
            if getattr(pipe, "transformer_2", None) is not None:
                pipe.transformer_2 = apply_sdnq_options_to_model(
                    pipe.transformer_2, use_quantized_matmul=True
                )
            return True
    except Exception as exc:
        sys.stderr.write(f"[diffusers-worker] SDNQ Triton matmul skipped: {exc}\n")
        sys.stderr.flush()
    return False


def _kernels_supports_hub_sage() -> bool:
    """检查是否已安装 kernels>=0.12（支持 Diffusers 原生拉取预编译 SageAttention 2 CUDA .so）。"""
    if importlib.util.find_spec("kernels") is None:
        return False
    try:
        from importlib import metadata as importlib_metadata

        raw_ver = importlib_metadata.version("kernels")
        parts = tuple(int(p) for p in raw_ver.split(".")[:2] if p.isdigit())
    except Exception:
        return False
    else:
        return parts >= (0, 12)


def _maybe_enable_attention_backend(pipe: Any, model_key: str = "") -> str:
    """优先启用预编译 SageAttention 2（Hub 预编译 sage_hub -> 本地 sage），否则走 Flash SDPA。"""
    if not _env_flag("H3_DIFFUSERS_SAGEATTN", True):
        return "sdpa"
    # Krea2Pipeline 推理期传递 attn_mask，SageAttention 暂不支持带掩码的注意力
    if model_key == "krea-2-turbo":
        return "sdpa"
    transformer = getattr(pipe, "transformer", None)
    if transformer is None or not hasattr(transformer, "set_attention_backend"):
        return "sdpa"
    candidates: list[str] = []
    if _kernels_supports_hub_sage():
        candidates.append("sage_hub")
    if importlib.util.find_spec("sageattention") is not None:
        candidates.append("sage")
    if not candidates:
        return "sdpa"

    transformer_2 = getattr(pipe, "transformer_2", None)
    for backend in candidates:
        try:
            transformer.set_attention_backend(backend)
            if transformer_2 is not None and hasattr(transformer_2, "set_attention_backend"):
                with contextlib.suppress(Exception):
                    transformer_2.set_attention_backend(backend)
        except Exception as exc:
            sys.stderr.write(f"[diffusers-worker] Attention backend '{backend}' skipped: {exc}\n")
            sys.stderr.flush()
            continue
        else:
            return backend
    return "sdpa"


def _reset_attention_to_sdpa(entry: Any) -> None:
    """当某模型推理期触发 SageAttention 约束（如带 attn_mask）时自动安全退回原生 Flash SDPA。"""
    pipe = entry.pipe
    for attr in ("transformer", "transformer_2"):
        mod = getattr(pipe, attr, None)
        if mod is not None and hasattr(mod, "set_attention_backend"):
            with contextlib.suppress(Exception):
                mod.set_attention_backend("native")
    entry.attn_backend = "sdpa"


def _register_flux3_blocks_for_fbcache() -> None:
    """为 Diffusers 尚未内置注册的 Flux3 块类型注册 First-Block Cache 元数据。"""
    try:
        from diffusers.hooks._helpers import TransformerBlockMetadata, TransformerBlockRegistry
        from diffusers.models.transformers.transformer_flux3 import (
            Flux3ModeTransformerBlock,
            Flux3SingleTransformerBlock,
        )

        registry = getattr(TransformerBlockRegistry, "_registry", {})
        if Flux3SingleTransformerBlock not in registry:
            TransformerBlockRegistry.register(
                model_class=Flux3SingleTransformerBlock,
                metadata=TransformerBlockMetadata(
                    return_hidden_states_index=1,
                    return_encoder_hidden_states_index=0,
                ),
            )
        if Flux3ModeTransformerBlock not in registry:
            TransformerBlockRegistry.register(
                model_class=Flux3ModeTransformerBlock,
                metadata=TransformerBlockMetadata(
                    return_hidden_states_index=0,
                    return_encoder_hidden_states_index=None,
                ),
            )
    except Exception as exc:
        sys.stderr.write(f"[diffusers-worker] Flux3 FBCache block register skipped: {exc}\n")
        sys.stderr.flush()


@contextlib.contextmanager
def _fbcache_context(pipe: Any, *, enabled: bool) -> Any:
    """为 FLUX 3 等未继承 CacheMixin 的模型设置 FBCache 上下文并在每次推理后彻底重置状态。"""
    if not enabled:
        yield
        return
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        yield
        return
    ctx_fn = getattr(transformer, "cache_context", None)
    if callable(ctx_fn):
        try:
            with ctx_fn("cond"):
                yield
        finally:
            try:
                from diffusers.hooks import HookRegistry

                HookRegistry.check_if_exists_or_initialize(transformer).reset_stateful_hooks(
                    recurse=True
                )
            except Exception:
                pass
        return
    try:
        from diffusers.hooks import HookRegistry
        from diffusers.hooks.hooks import CacheContext, _set_cache_context
    except Exception:
        yield
        return
    _set_cache_context(transformer, CacheContext("cond"))
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            _set_cache_context(transformer, None)
        with contextlib.suppress(Exception):
            HookRegistry.check_if_exists_or_initialize(transformer).reset_stateful_hooks(
                recurse=True
            )


def _maybe_enable_fbcache(pipe: Any, model_key: str) -> float | None:
    """为 16 步 FLUX 3 Klein 按需挂载 Diffusers First-Block Cache（跳过高相似去噪步，提速约 30%）。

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

        _register_flux3_blocks_for_fbcache()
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


def _detect_vae_channels(pipe: Any) -> int:
    vae = getattr(pipe, "vae", None)
    cfg = getattr(vae, "config", None) if vae is not None else None
    for attr in ("latent_channels", "z_dim"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return 0


def _detect_vae_5d(vae: Any) -> bool:
    cls_name = type(vae).__name__.lower()
    if "wan" in cls_name or "video" in cls_name:
        return True
    for sub_attr in ("post_quant_conv", "decoder"):
        sub = getattr(vae, sub_attr, None)
        if sub is None:
            continue
        conv = getattr(sub, "conv_in", sub)
        weight = getattr(conv, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 5:
            return True
    return False


def _calibrate_latent_rgb(pipe: Any, *, offloaded: bool) -> tuple[Any, Any, int] | None:
    """用微型 4x4 基向量批次一次标定当前 VAE 的精确 Latent2RGB 线性投影矩阵 (W, bias, C)。

    仅在首次推理前运行一次（约 15~30ms，< 5 MB 显存），自动适配 Qwen-Image 2.1 (16ch 5D Wan VAE)
    与 FLUX 3 Klein (32ch Flux VAE)，自动吸收 latents_mean/std、bn 或 scaling_factor。
    """
    vae = getattr(pipe, "vae", None)
    if vae is None or offloaded or not hasattr(vae, "decode"):
        return None
    channels = _detect_vae_channels(pipe)
    if channels <= 0 or channels > 128:
        return None
    try:
        import torch

        params_iter = vae.parameters() if hasattr(vae, "parameters") else iter(())
        first_param = next(params_iter, None)
        if first_param is None or first_param.device.type != "cuda":
            return None
        device = first_param.device
        dtype = first_param.dtype
        is_5d = _detect_vae_5d(vae)
        cfg = getattr(vae, "config", None)

        mean_c = torch.zeros(channels, device=device, dtype=torch.float32)
        std_c = torch.ones(channels, device=device, dtype=torch.float32)
        lat_mean = getattr(cfg, "latents_mean", None)
        lat_std = getattr(cfg, "latents_std", None)
        bn = getattr(vae, "bn", None)
        if (
            isinstance(lat_mean, (list, tuple))
            and isinstance(lat_std, (list, tuple))
            and len(lat_mean) == channels
            and len(lat_std) == channels
        ):
            mean_c = torch.tensor(lat_mean, device=device, dtype=torch.float32)
            std_c = torch.tensor(lat_std, device=device, dtype=torch.float32)
        elif bn is not None and getattr(bn, "running_mean", None) is not None:
            bn_mean = bn.running_mean.detach().to(device=device, dtype=torch.float32)
            bn_var = bn.running_var.detach().to(device=device, dtype=torch.float32)
            eps = float(getattr(cfg, "batch_norm_eps", 1e-4) or 1e-4)
            bn_std = torch.sqrt(bn_var + eps)
            if bn_mean.numel() == channels:
                mean_c = bn_mean
                std_c = bn_std
            elif bn_mean.numel() == channels * 4:
                mean_c = bn_mean.view(channels, 4).mean(dim=1)
                std_c = bn_std.view(channels, 4).mean(dim=1)
        else:
            scaling = float(getattr(cfg, "scaling_factor", 1.0) or 1.0)
            shift = float(getattr(cfg, "shift_factor", 0.0) or 0.0)
            std_c = torch.full((channels,), 1.0 / scaling, device=device, dtype=torch.float32)
            mean_c = torch.full((channels,), shift, device=device, dtype=torch.float32)

        # 构造 [0, +e_0..+e_{C-1}, -e_0..-e_{C-1}] 共 2C+1 个 4x4 恒定潜空间切片
        n_samples = 2 * channels + 1
        vecs = torch.zeros((n_samples, channels), device=device, dtype=torch.float32)
        eye = torch.eye(channels, device=device, dtype=torch.float32)
        vecs[1 : channels + 1] = eye
        vecs[channels + 1 :] = -eye
        vecs = vecs * std_c.unsqueeze(0) + mean_c.unsqueeze(0)

        rgb_rows: list[Any] = []
        chunk = 16
        with torch.inference_mode():
            for start in range(0, n_samples, chunk):
                sub = vecs[start : start + chunk]
                if is_5d:
                    z = sub[:, :, None, None, None].expand(-1, -1, 1, 4, 4).to(dtype=dtype)
                else:
                    z = sub[:, :, None, None].expand(-1, -1, 4, 4).to(dtype=dtype)
                decoded = vae.decode(z, return_dict=False)
                img = (
                    decoded[0]
                    if isinstance(decoded, tuple)
                    else getattr(decoded, "sample", decoded)
                )
                if img.ndim == 5:
                    img = img[:, :, 0, :, :]
                h_out, w_out = int(img.shape[-2]), int(img.shape[-1])
                y0, y1 = max(0, h_out // 4), max(1, (3 * h_out) // 4)
                x0, x1 = max(0, w_out // 4), max(1, (3 * w_out) // 4)
                rgb_mean = img[:, :3, y0:y1, x0:x1].float().mean(dim=(-2, -1))
                rgb_rows.append(rgb_mean)
        all_rgb = torch.cat(rgb_rows, dim=0)
        bias = all_rgb[0].detach().cpu()
        weight = ((all_rgb[1 : channels + 1] - all_rgb[channels + 1 :]) * 0.5).detach().cpu()
        if float(weight.abs().max().item()) <= 1e-4:
            return None
    except Exception as exc:
        sys.stderr.write(f"[diffusers-worker] Latent2RGB calibration skipped: {exc}\n")
        sys.stderr.flush()
        return None
    else:
        return (weight, bias, channels)


def _factor_hw_for_seq(seq_len: int, width: int, height: int, vae_sf: int) -> tuple[int, int]:
    """根据目标宽高比与 VAE 缩放因子，将 1D token 长度还原为 2D (h_tok, w_tok)。"""
    for div in (vae_sf * 2, vae_sf, 16, 8):
        if div <= 0:
            continue
        hc = max(1, height // div)
        wc = max(1, width // div)
        if hc * wc == seq_len:
            return hc, wc
    aspect = float(width) / max(float(height), 1.0)
    best_h, best_w = 1, seq_len
    best_err = float("inf")
    limit = math.isqrt(seq_len)
    for h_cand in range(1, limit + 1):
        if seq_len % h_cand != 0:
            continue
        w_cand = seq_len // h_cand
        for hc, wc in ((h_cand, w_cand), (w_cand, h_cand)):
            err = abs((wc / hc) - aspect)
            if err < best_err:
                best_err = err
                best_h, best_w = hc, wc
    return best_h, best_w


def _unpack_latent_to_chw(
    pipe: Any,
    latents: Any,
    *,
    width: int,
    height: int,
    vae_channels: int,
) -> Any | None:
    """将 3D token / 4D patched / 5D video 潜变量统一解包为单张 2D (C, H, W) float32 张量。"""
    z = latents.detach()
    vae_sf = int(getattr(pipe, "vae_scale_factor", 8) or 8)
    # 1. 优先尝试管线原生 _unpack_latents（严格遵循模型自身的 patch 排列顺序）
    if z.ndim == 3 and hasattr(pipe, "_unpack_latents"):
        try:
            sig = inspect.signature(pipe._unpack_latents)
            n_params = len(sig.parameters)
            if n_params == 4:
                unpacked = pipe._unpack_latents(z[:1], height, width, vae_sf)
                if unpacked is not None and unpacked.ndim in (4, 5):
                    z = unpacked
        except Exception:
            pass

    if z.ndim == 5:
        return z[0, :, 0, :, :].float()

    if z.ndim == 4:
        c_in, h_in, w_in = int(z.shape[1]), int(z.shape[2]), int(z.shape[3])
        z0 = z[0].float()
        if vae_channels > 0 and c_in == vae_channels * 4:
            return (
                z0.view(vae_channels, 2, 2, h_in, w_in)
                .permute(0, 3, 1, 4, 2)
                .reshape(vae_channels, h_in * 2, w_in * 2)
            )
        return z0

    if z.ndim == 3:
        seq_len, dim = int(z.shape[1]), int(z.shape[2])
        h_tok, w_tok = _factor_hw_for_seq(seq_len, width, height, vae_sf)
        z0 = z[0, : h_tok * w_tok, :].float().reshape(h_tok, w_tok, dim)
        if vae_channels > 0 and dim == vae_channels * 4:
            return (
                z0.view(h_tok, w_tok, vae_channels, 2, 2)
                .permute(2, 0, 3, 1, 4)
                .reshape(vae_channels, h_tok * 2, w_tok * 2)
            )
        return z0.permute(2, 0, 1).contiguous()

    return None


def _encode_latent_preview_url(
    pipe: Any,
    latents: Any,
    *,
    width: int,
    height: int,
    proj: tuple[Any, Any, int] | None,
) -> str | None:
    """方案 A：零额外下载、零 VAE 解码开销的极速 Latent2RGB 实时草图编码（< 2ms/步）。"""
    import torch
    from PIL import Image

    vae_channels = proj[2] if proj is not None else _detect_vae_channels(pipe)
    z_chw = _unpack_latent_to_chw(
        pipe,
        latents,
        width=width,
        height=height,
        vae_channels=vae_channels,
    )
    if z_chw is None or z_chw.ndim != 3 or int(z_chw.shape[1]) < 2 or int(z_chw.shape[2]) < 2:
        return None

    c_dim = int(z_chw.shape[0])
    if proj is not None and int(proj[0].shape[0]) == c_dim:
        weight = proj[0].to(device=z_chw.device, dtype=torch.float32)
        bias = proj[1].to(device=z_chw.device, dtype=torch.float32)
        rgb = torch.einsum("chw,cr->hwr", z_chw, weight) + bias
        rgb_u8 = ((rgb + 1.0) * 127.5).clamp(0.0, 255.0)
    elif c_dim == 16:
        weight = torch.tensor(_FALLBACK_16CH_RGB_FACTORS, device=z_chw.device, dtype=torch.float32)
        bias = torch.tensor(_FALLBACK_16CH_RGB_BIAS, device=z_chw.device, dtype=torch.float32)
        rgb = torch.einsum("chw,cr->hwr", z_chw, weight) + bias
        rgb_u8 = ((rgb + 1.0) * 127.5).clamp(0.0, 255.0)
    else:
        # 通用兜底：按 3 组通道均值投影并做稳健归一化，确保任何未知 VAE 都不报错
        chunks = torch.tensor_split(z_chw, 3, dim=0)
        rgb = torch.stack([ch.mean(dim=0) for ch in chunks], dim=-1)
        mean = rgb.mean(dim=(0, 1), keepdim=True)
        std = rgb.std(dim=(0, 1), keepdim=True).clamp_min(1e-4)
        rgb_u8 = (((rgb - mean) / (2.5 * std)) * 127.5 + 127.5).clamp(0.0, 255.0)

    rgb_arr = rgb_u8.contiguous().to(torch.uint8).cpu().numpy()
    img = Image.frombytes("RGB", (int(rgb_arr.shape[1]), int(rgb_arr.shape[0])), rgb_arr.tobytes())
    target_w, target_h = width, height
    if max(target_w, target_h) > _PREVIEW_MAX_SIDE:
        scale = _PREVIEW_MAX_SIDE / max(target_w, target_h)
        target_w = max(16, round(target_w * scale))
        target_h = max(16, round(target_h * scale))
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    try:
        img.save(buf, format="WEBP", quality=70, method=0)
        mime = "image/webp"
    except Exception:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=72)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


@contextlib.contextmanager
def _scheduler_step_preview_hook(
    pipe: Any,
    *,
    steps: int,
    width: int,
    height: int,
    label: str,
    enable_preview: bool,
    proj: tuple[Any, Any, int] | None,
    cancel_event: threading.Event | None = None,
) -> Any:
    """挂钩 scheduler.step：同时为 Qwen-Image 2.1 与 FLUX 3 Klein 提供逐格进度与 x0 实时草图。"""
    scheduler = getattr(pipe, "scheduler", None)
    orig_step = getattr(scheduler, "step", None)
    state: dict[str, Any] = {"hooked": False, "preview_frames": 0}
    if scheduler is None or not callable(orig_step):
        yield state
        return

    step_counter = 0

    def _wrapped_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal step_counter
        if cancel_event is not None and cancel_event.is_set():
            raise _GenerationCancelled("cancelled at step boundary")
        step_counter += 1
        model_output = args[0] if len(args) >= 1 else kwargs.get("model_output")
        timestep = args[1] if len(args) >= 2 else kwargs.get("timestep")
        sample = args[2] if len(args) >= 3 else kwargs.get("sample")

        sigmas = getattr(scheduler, "sigmas", None)
        sigma: float | None = None
        idx = step_counter - 1
        if sigmas is not None:
            with contextlib.suppress(Exception):
                if 0 <= idx < len(sigmas):
                    sigma = float(
                        sigmas[idx].item() if hasattr(sigmas[idx], "item") else sigmas[idx]
                    )
        if sigma is None and timestep is not None:
            with contextlib.suppress(Exception):
                t_val = float(timestep.item() if hasattr(timestep, "item") else timestep)
                sigma = t_val / 1000.0 if t_val > 1.5 else t_val

        out = orig_step(*args, **kwargs)
        done_step = min(steps, step_counter)
        frac = 0.2 + 0.72 * (done_step / max(steps, 1))
        preview_url: str | None = None
        if enable_preview:
            try:
                x0 = getattr(out, "pred_original_sample", None)
                if (
                    x0 is None
                    and sample is not None
                    and model_output is not None
                    and sigma is not None
                    and getattr(sample, "shape", None) == getattr(model_output, "shape", None)
                ):
                    # Flow Matching 精确预测干净潜变量 x0 = x_t - sigma * v_t（第 1 步即可清晰预览）
                    x0 = sample.detach().float() - sigma * model_output.detach().float()
                if x0 is None:
                    x0 = getattr(out, "prev_sample", None)
                    if x0 is None and isinstance(out, tuple) and out:
                        x0 = out[0]
                if x0 is not None:
                    preview_url = _encode_latent_preview_url(
                        pipe,
                        x0,
                        width=width,
                        height=height,
                        proj=proj,
                    )
                    if preview_url is not None:
                        state["preview_frames"] += 1
            except Exception as exc:
                sys.stderr.write(f"[diffusers-worker] step preview skipped: {exc}\n")
                sys.stderr.flush()

        evt: dict[str, Any] = {
            "event": "progress",
            "step": done_step,
            "total_steps": steps,
            "fraction": round(frac, 4),
            "message": f"{label} 去噪第 {done_step}/{steps} 步（{width}×{height}）",
        }
        if preview_url is not None:
            evt["preview_data_url"] = preview_url
        _emit(evt)
        if cancel_event is not None and cancel_event.is_set():
            raise _GenerationCancelled("cancelled at step boundary")
        return out

    had_instance_step = "step" in getattr(scheduler, "__dict__", {})
    scheduler.step = _wrapped_step
    state["hooked"] = True
    try:
        yield state
    finally:
        if had_instance_step:
            scheduler.step = orig_step
        else:
            with contextlib.suppress(AttributeError):
                delattr(scheduler, "step")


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
    offload_mode: str = "none"
    pinned_tensors: int = 0
    latent_rgb_proj: tuple[Any, Any, int] | None = None
    latent_rgb_calibrated: bool = False
    wan_lora_loaded: bool = False
    wan_lora_active: bool = False
    wan_fbcache_active: bool = False
    prompt_embed_cache: OrderedDict[str, tuple[Any, Any]] = field(default_factory=OrderedDict)


class _WorkerState:
    def __init__(self) -> None:
        self.active_key: tuple[str, str] | None = None
        self.pool: OrderedDict[tuple[str, str], _CachedPipe] = OrderedDict()
        self.cancel_event = threading.Event()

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
            attn_backend = _maybe_enable_attention_backend(pipe, model_key)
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
            attn_backend = _maybe_enable_attention_backend(pipe, model_key)
            fbcache_thr = _maybe_enable_fbcache(pipe, model_key)
            use_offload = (not for_cpu_park) and (free_gib < 10.5)
            return (
                pipe,
                use_offload,
                {"triton_mm": triton_mm, "attn_backend": attn_backend, "fbcache": fbcache_thr},
            )

        if model_key == "krea-2-turbo":
            import sdnq
            from diffusers import Krea2Pipeline

            _ = sdnq
            pipe = Krea2Pipeline.from_pretrained(repo_id, **load_kwargs)
            triton_mm = _maybe_apply_sdnq_triton(pipe)
            attn_backend = _maybe_enable_attention_backend(pipe, model_key)
            use_offload = (not for_cpu_park) and (free_gib < 13.5)
            return (
                pipe,
                use_offload,
                {"triton_mm": triton_mm, "attn_backend": attn_backend, "fbcache": None},
            )

        if model_key in ("wan2.2-t2v-a14b", "wan2.2-i2v-a14b"):
            import sdnq
            from diffusers import WanImageToVideoPipeline, WanPipeline

            _ = sdnq
            pipe_cls = WanImageToVideoPipeline if model_key == "wan2.2-i2v-a14b" else WanPipeline
            pipe = pipe_cls.from_pretrained(repo_id, **load_kwargs)
            triton_mm = _maybe_apply_sdnq_triton(pipe)
            attn_backend = _maybe_enable_attention_backend(pipe, model_key)
            vae_tiling_fn = getattr(pipe, "enable_vae_tiling", None)
            if callable(vae_tiling_fn):
                vae_tiling_fn()
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            # Wan 2.2 A14B 双 14B DiT + UMT5 需组件级 CPU Offload（L4 峰值 ~12-14 GiB 防 OOM）
            return (
                pipe,
                True,
                {"triton_mm": triton_mm, "attn_backend": attn_backend, "fbcache": None},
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
            min_vram = 13.5 if model_key in ("qwen-image-2.1-turbo", "krea-2-turbo") else 10.5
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
        is_wan_video = model_key in ("wan2.2-t2v-a14b", "wan2.2-i2v-a14b")
        offload_mode = "none"
        if use_offload and is_wan_video:
            # Wan 2.2 延迟至 LoRA 同步后再挂载块级异步流式 Group Offload，确保 LoRA 权重同步纳管
            on_cuda = False
            offload_mode = "pending_wan"
        elif use_offload and hasattr(pipe, "enable_model_cpu_offload"):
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
            offload_mode = "model_cpu"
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
            offload_mode=offload_mode,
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
        raw_prompt = str(req["prompt"]).strip()
        native_rgba = bool(req.get("native_rgba")) and model_key == "qwen-image-2.1-turbo"
        prompt = raw_prompt
        if native_rgba:
            low = raw_prompt.lower()
            if "rgba" not in low and "alpha channel" not in low:
                prompt = (
                    f"This is an RGBA image with transparency. {raw_prompt}. "
                    "The image has alpha channel and the background is transparent."
                )
        width = int(req.get("width", 1024))
        height = int(req.get("height", 1024))
        dim_step = 32 if model_key == "qwen-image-2.1-turbo" else 16
        default_steps = {
            "qwen-image-2.1-turbo": 8,
            "flux-3-klein": 16,
            "krea-2-turbo": 8,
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
                    # Qwen-Image 2.1 原生支持 64ch RGBA 透明图层编辑，保留参考图 Alpha 通道
                    has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
                    if model_key == "qwen-image-2.1-turbo" and has_alpha:
                        ref_images.append(im.convert("RGBA"))
                    else:
                        ref_images.append(im.convert("RGB"))

        if (width <= 0 or height <= 0) and ref_images:
            rw, rh = ref_images[0].size
            width = _snap_dim(rw, step=dim_step)
            height = _snap_dim(rh, step=dim_step)
        else:
            width = _snap_dim(width or 1024, step=dim_step)
            height = _snap_dim(height or 1024, step=dim_step)

        entry, load_s, resumed_from_park = self.ensure_loaded(model_key, repo_id, total_steps=steps)
        if self.cancel_event.is_set():
            raise _GenerationCancelled("cancelled before inference")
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
        rgba_tag = " · 原生 RGBA 透明" if native_rgba else ""
        _emit(
            {
                "event": "progress",
                "step": 0,
                "total_steps": steps,
                "fraction": 0.2,
                "message": f"{label} 开始去噪（{width}×{height} · {steps} 步{ref_tag}{rgba_tag}）…",
            }
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        gen_device = "cpu" if (entry.offloaded or model_key == "flux-3-klein") else "cuda"
        generator = torch.Generator(device=gen_device).manual_seed(seed & 0xFFFFFFFFFFFFFFFF)

        enable_preview = _env_flag("H3_DIFFUSERS_PREVIEW", True)
        if enable_preview and not entry.latent_rgb_calibrated:
            entry.latent_rgb_proj = _calibrate_latent_rgb(pipe, offloaded=entry.offloaded)
            entry.latent_rgb_calibrated = True

        t_infer = time.perf_counter()

        def _on_step_end(
            _pipeline: Any,
            step_index: int,
            _timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            if self.cancel_event.is_set():
                raise _GenerationCancelled("cancelled at step callback")
            done_step = min(steps, step_index + 1)
            frac = 0.2 + 0.72 * (done_step / max(steps, 1))
            evt: dict[str, Any] = {
                "event": "progress",
                "step": done_step,
                "total_steps": steps,
                "fraction": round(frac, 4),
                "message": f"{label} 去噪第 {done_step}/{steps} 步（{width}×{height}）",
            }
            if enable_preview and isinstance(callback_kwargs, dict):
                lat = callback_kwargs.get("latents")
                if lat is not None:
                    with contextlib.suppress(Exception):
                        preview_url = _encode_latent_preview_url(
                            pipe,
                            lat,
                            width=width,
                            height=height,
                            proj=entry.latent_rgb_proj,
                        )
                        if preview_url is not None:
                            evt["preview_data_url"] = preview_url
            _emit(evt)
            return callback_kwargs

        has_scheduler_step = callable(getattr(getattr(pipe, "scheduler", None), "step", None))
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
            else:
                if not call_params or "guidance_scale" in call_params:
                    call_kwargs["guidance_scale"] = 0.0

            # 纯文生图启用 Prompt Embedding LRU 缓存（Qwen 2.1 & Krea-2 均用 Qwen3-VL）：
            # 同提示词连抽/换种直接复用缓存张量，跳过 8B 文本编码。
            if (
                model_key in ("qwen-image-2.1-turbo", "krea-2-turbo")
                and not ref_images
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
                        call_kwargs["prompt_embeds_mask"] = mask_cpu.to("cuda", non_blocking=True)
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
            if not has_scheduler_step:
                if not call_params or "callback_on_step_end" in call_params:
                    call_kwargs["callback_on_step_end"] = _on_step_end
                if not call_params or "callback_on_step_end_tensor_inputs" in call_params:
                    call_kwargs["callback_on_step_end_tensor_inputs"] = (
                        ["latents"] if enable_preview else []
                    )

        fbcache_on = entry.fbcache_threshold is not None
        try:
            with (
                _fbcache_context(pipe, enabled=fbcache_on),
                _scheduler_step_preview_hook(
                    pipe,
                    steps=steps,
                    width=width,
                    height=height,
                    label=label,
                    enable_preview=enable_preview,
                    proj=entry.latent_rgb_proj,
                    cancel_event=self.cancel_event,
                ) as hook_state,
                torch.inference_mode(),
            ):
                result = pipe(**call_kwargs)
        except Exception as exc:
            if entry.attn_backend in ("sage_hub", "sage") and not self.cancel_event.is_set():
                sys.stderr.write(
                    f"[diffusers-worker] Attention '{entry.attn_backend}' incompatible for "
                    f"{model_key} ({exc}); falling back to native SDPA and retrying.\n"
                )
                sys.stderr.flush()
                _reset_attention_to_sdpa(entry)
                call_kwargs["generator"] = torch.Generator(device=gen_device).manual_seed(seed)
                with (
                    _fbcache_context(pipe, enabled=fbcache_on),
                    _scheduler_step_preview_hook(
                        pipe,
                        steps=steps,
                        width=width,
                        height=height,
                        label=label,
                        enable_preview=enable_preview,
                        proj=entry.latent_rgb_proj,
                        cancel_event=self.cancel_event,
                    ) as hook_state,
                    torch.inference_mode(),
                ):
                    result = pipe(**call_kwargs)
            else:
                raise
        if self.cancel_event.is_set():
            raise _GenerationCancelled("cancelled before save")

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
        out_img = images[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_img.save(output_path, format="PNG")
        out_mode = str(getattr(out_img, "mode", "RGB"))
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
        diagnostics.append("triton_mm=dit_only" if entry.triton_mm else "triton_mm=off")
        if entry.fbcache_threshold is not None:
            diagnostics.append(f"fbcache={entry.fbcache_threshold:.2f}")
        if native_rgba:
            diagnostics.append(f"native_rgba={out_mode}")
        if prompt_cache_hit:
            diagnostics.append("prompt_embed_cache=hit")
        if hook_state["preview_frames"] > 0:
            cal_tag = "vae_cal" if entry.latent_rgb_proj is not None else "fallback"
            diagnostics.append(f"preview=latent2rgb({cal_tag},{hook_state['preview_frames']})")
        if resumed_from_park:
            diagnostics.append(f"resumed_from_ram_park({load_s:.2f}s)")
        if ref_images:
            diagnostics.append(f"ref_edit={len(ref_images)}")

        return {
            "engine": "diffusers_subprocess",
            "model": model_key,
            "repo_id": repo_id,
            "cache_hit": prompt_cache_hit,
            "native_rgba": native_rgba,
            "image_mode": out_mode,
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

    def _ensure_wan_offload(
        self,
        entry: _CachedPipe,
        *,
        total_steps: int,
        force_reapply: bool = False,
    ) -> None:
        """Wan 2.2 显存自适应 Offload：>=20GiB 走组件级整专家驻留，低显存走块级流式预取。"""
        import torch

        pipe = entry.pipe
        if not entry.offloaded:
            return
        if entry.offload_mode in ("group_stream", "model_cpu") and not force_reapply:
            return

        label = _MODEL_LABELS.get(entry.model_key, entry.model_key)
        raw_group = os.environ.get("H3_DIFFUSERS_WAN_GROUP_OFFLOAD", "").strip().lower()
        if raw_group in ("1", "true", "yes", "on"):
            want_group = True
        elif raw_group in ("0", "false", "no", "off"):
            want_group = False
        else:
            total_vram_gib = 24.0
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    total_vram_gib = torch.cuda.mem_get_info()[1] / (1024**3)
            # L4 (22.5 GiB) 可整块装下单个 14B 4-bit 专家，组件级 offload 零锁页且单步更快
            want_group = total_vram_gib < 20.0

        use_group = want_group and hasattr(pipe, "enable_group_offload")
        if use_group:
            try:
                if (
                    force_reapply
                    and entry.offload_mode == "group_stream"
                    and hasattr(pipe, "remove_all_hooks")
                ):
                    pipe.remove_all_hooks()
                raw_blocks = os.environ.get("H3_DIFFUSERS_WAN_BLOCKS_PER_GROUP", "4").strip()
                try:
                    blocks_per_group = max(1, min(16, int(raw_blocks or "4")))
                except ValueError:
                    blocks_per_group = 4
                _emit(
                    {
                        "event": "progress",
                        "step": 0,
                        "total_steps": total_steps,
                        "fraction": 0.19,
                        "message": f"正在为 {label} 启用块级异步流式预取（group_offload）…",
                    }
                )
                pipe.enable_group_offload(
                    onload_device=torch.device("cuda"),
                    offload_device=torch.device("cpu"),
                    offload_type="block_level",
                    num_blocks_per_group=blocks_per_group,
                    non_blocking=True,
                    use_stream=True,
                    record_stream=True,
                )
                entry.offload_mode = "group_stream"
            except Exception as exc:
                sys.stderr.write(
                    f"[diffusers-worker] Wan group_offload skipped ({exc}); "
                    "falling back to enable_model_cpu_offload.\n"
                )
                sys.stderr.flush()
            else:
                return

        if hasattr(pipe, "enable_model_cpu_offload"):
            if force_reapply and entry.offload_mode == "model_cpu":
                return
            _emit(
                {
                    "event": "progress",
                    "step": 0,
                    "total_steps": total_steps,
                    "fraction": 0.19,
                    "message": f"正在为 {label} 启用组件级 CPU Offload（整专家驻留显存）…",
                }
            )
            pipe.enable_model_cpu_offload()
            entry.offload_mode = "model_cpu"

    def _sync_wan_fbcache(
        self,
        entry: _CachedPipe,
        *,
        use_lightning: bool,
        steps: int,
    ) -> float | None:
        """仅在 Wan 2.2 原生多步 CFG（>=16 步）启用 First-Block Cache；4/8 步蒸馏关闭。"""
        pipe = entry.pipe
        want_enable = (
            (not use_lightning) and steps >= 16 and _env_flag("H3_DIFFUSERS_WAN_FBCACHE", True)
        )
        transformers = [
            mod
            for attr in ("transformer", "transformer_2")
            if (mod := getattr(pipe, attr, None)) is not None
        ]
        if not transformers:
            return None

        if want_enable:
            if entry.wan_fbcache_active:
                return entry.fbcache_threshold
            try:
                raw_thr = os.environ.get("H3_DIFFUSERS_WAN_FBCACHE_THRESHOLD", "0.12").strip()
                threshold = max(0.02, min(0.30, float(raw_thr or "0.12")))
            except ValueError:
                threshold = 0.12
            try:
                from diffusers.hooks import FirstBlockCacheConfig

                enabled_any = False
                for mod in transformers:
                    if hasattr(mod, "enable_cache"):
                        mod.enable_cache(FirstBlockCacheConfig(threshold=threshold))
                        enabled_any = True
                if enabled_any:
                    entry.wan_fbcache_active = True
                    entry.fbcache_threshold = threshold
                    return threshold
            except Exception as exc:
                sys.stderr.write(f"[diffusers-worker] Wan First-Block Cache skipped: {exc}\n")
                sys.stderr.flush()
            return None

        if entry.wan_fbcache_active:
            for mod in transformers:
                if hasattr(mod, "disable_cache"):
                    with contextlib.suppress(Exception):
                        mod.disable_cache()
            entry.wan_fbcache_active = False
            entry.fbcache_threshold = None
        return None

    def _reset_wan_fbcache_state(self, entry: _CachedPipe) -> None:
        if not entry.wan_fbcache_active:
            return
        pipe = entry.pipe
        for attr in ("transformer", "transformer_2"):
            mod = getattr(pipe, attr, None)
            if mod is None:
                continue
            reset_fn = getattr(mod, "_reset_stateful_cache", None)
            if callable(reset_fn):
                with contextlib.suppress(Exception):
                    reset_fn()

    def _sync_wan_lightning_lora(
        self,
        entry: _CachedPipe,
        *,
        use_lightning: bool,
        lightning_repo: str,
        total_steps: int,
    ) -> tuple[str, bool]:
        pipe = entry.pipe
        if not use_lightning:
            if entry.wan_lora_loaded and entry.wan_lora_active:
                if hasattr(pipe, "disable_lora"):
                    pipe.disable_lora()
                elif hasattr(pipe, "set_adapters"):
                    pipe.set_adapters(["high", "low"], adapter_weights=[0.0, 0.0])
                entry.wan_lora_active = False
            return "native_cfg", False

        newly_loaded = False
        if not entry.wan_lora_loaded:
            if entry.offload_mode == "group_stream" and hasattr(pipe, "remove_all_hooks"):
                with contextlib.suppress(Exception):
                    pipe.remove_all_hooks()
                entry.offload_mode = "pending_wan"
            subdir = _WAN22_LIGHTNING_SUBDIRS[entry.model_key]
            _emit(
                {
                    "event": "progress",
                    "step": 0,
                    "total_steps": total_steps,
                    "fraction": 0.18,
                    "message": (f"正在挂载 LightX2V 双阶段蒸馏 LoRA（{lightning_repo}/{subdir}）…"),
                }
            )
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
            lora_kw: dict[str, Any] = {}
            if token:
                lora_kw["token"] = token
            pipe.load_lora_weights(
                lightning_repo,
                weight_name=f"{subdir}/high_noise_model.safetensors",
                adapter_name="high",
                **lora_kw,
            )
            pipe.load_lora_weights(
                lightning_repo,
                weight_name=f"{subdir}/low_noise_model.safetensors",
                adapter_name="low",
                load_into_transformer_2=True,
                **lora_kw,
            )
            entry.wan_lora_loaded = True
            newly_loaded = True

        if not entry.wan_lora_active:
            if hasattr(pipe, "enable_lora"):
                pipe.enable_lora()
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(["high", "low"], adapter_weights=[1.0, 1.0])
            entry.wan_lora_active = True
        return "lightx2v", newly_loaded

    def generate_video(self, req: dict[str, Any]) -> dict[str, Any]:
        import torch
        from PIL import Image, ImageOps

        model_key = str(req["model"])
        repo_id = str(req["repo_id"])
        lightning_repo = str(req.get("lightning_repo") or "lightx2v/Wan2.2-Lightning")
        sampler = str(req.get("sampler") or "wan-lightning4")
        use_lightning = sampler != "wan-native"
        prompt = str(req["prompt"]).strip()
        negative_prompt = str(req.get("negative_prompt") or "").strip()
        width = _snap_dim(int(req.get("width", 832)), step=16, lo=480, hi=1280)
        height = _snap_dim(int(req.get("height", 480)), step=16, lo=480, hi=1280)
        duration_sec = max(2.0, min(6.0, float(req.get("duration_sec", 5.0))))
        # Wan 2.2 原生 16fps，帧数严格满足 4k + 1（3s=49, 4s=65, 5s=81, 6s=97）
        raw_frames = round(duration_sec * 16.0) + 1
        num_frames = max(33, min(97, ((raw_frames - 1 + 2) // 4) * 4 + 1))
        default_steps = (
            4 if sampler == "wan-lightning4" else (8 if sampler == "wan-lightning8" else 28)
        )
        steps = int(req.get("steps", default_steps))
        seed = int(req.get("seed", 42))
        output_path = Path(str(req["output"]))

        first_img: Any = None
        last_img: Any = None
        first_raw = req.get("first_frame_path")
        if first_raw and Path(str(first_raw)).is_file():
            with Image.open(str(first_raw)) as im:
                first_img = ImageOps.fit(
                    im.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
                )
        last_raw = req.get("last_frame_path")
        if last_raw and Path(str(last_raw)).is_file():
            with Image.open(str(last_raw)) as im:
                last_img = ImageOps.fit(
                    im.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
                )

        entry, load_s, resumed_from_park = self.ensure_loaded(model_key, repo_id, total_steps=steps)
        if self.cancel_event.is_set():
            raise _GenerationCancelled("cancelled before video inference")

        t_lora = time.perf_counter()
        lora_mode, lora_newly_loaded = self._sync_wan_lightning_lora(
            entry,
            use_lightning=use_lightning,
            lightning_repo=lightning_repo,
            total_steps=steps,
        )
        self._ensure_wan_offload(entry, total_steps=steps, force_reapply=lora_newly_loaded)
        wan_fbcache_thr = self._sync_wan_fbcache(
            entry,
            use_lightning=use_lightning,
            steps=steps,
        )
        load_s = round(load_s + (time.perf_counter() - t_lora), 3)
        if self.cancel_event.is_set():
            raise _GenerationCancelled("cancelled after lora load")

        pipe = entry.pipe
        entry.session_run += 1
        label = _MODEL_LABELS.get(model_key, model_key)
        mode_tag = "LightX2V 蒸馏" if use_lightning else "原生 CFG"
        _emit(
            {
                "event": "progress",
                "step": 0,
                "total_steps": steps,
                "fraction": 0.2,
                "message": (
                    f"{label} 开始去噪（{width}×{height} · {num_frames} 帧 16fps · "
                    f"{steps} 步 · {mode_tag}）…"
                ),
            }
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        generator = torch.Generator(device="cpu").manual_seed(seed & 0xFFFFFFFFFFFFFFFF)
        enable_preview = _env_flag("H3_DIFFUSERS_PREVIEW", True)

        t_infer = time.perf_counter()
        try:
            call_params = inspect.signature(pipe.__call__).parameters
        except (TypeError, ValueError):
            call_params = {}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in call_params.values())

        def _accepts_kw(name: str) -> bool:
            return (not call_params) or has_var_kw or (name in call_params)

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "generator": generator,
        }
        if first_img is not None:
            call_kwargs["image"] = first_img
        if last_img is not None and _accepts_kw("last_image"):
            call_kwargs["last_image"] = last_img

        if use_lightning:
            call_kwargs["guidance_scale"] = 1.0
            if _accepts_kw("guidance_scale_2"):
                call_kwargs["guidance_scale_2"] = 1.0
        else:
            gs1 = float(req.get("guidance_scale") or 4.0)
            gs2 = float(req.get("guidance_scale_2") or 3.0)
            call_kwargs["guidance_scale"] = gs1
            if _accepts_kw("guidance_scale_2"):
                call_kwargs["guidance_scale_2"] = gs2
            if negative_prompt and _accepts_kw("negative_prompt"):
                call_kwargs["negative_prompt"] = negative_prompt

        # UMT5-XXL Prompt Embedding LRU 缓存：同提示词重抽/换种子跳过 5GB 文本编码器搬运与计算
        prompt_cache_hit = False
        do_cfg = not use_lightning
        if _accepts_kw("prompt_embeds") and hasattr(pipe, "encode_prompt"):
            cache_key = f"wan:{int(do_cfg)}:{prompt}\0{negative_prompt if do_cfg else ''}"
            cached_pair = entry.prompt_embed_cache.get(cache_key)
            if cached_pair is not None:
                entry.prompt_embed_cache.move_to_end(cache_key)
                p_cpu, n_cpu = cached_pair
                call_kwargs.pop("prompt", None)
                call_kwargs.pop("negative_prompt", None)
                call_kwargs["prompt_embeds"] = p_cpu.to("cuda", non_blocking=True)
                if do_cfg and n_cpu is not None and _accepts_kw("negative_prompt_embeds"):
                    call_kwargs["negative_prompt_embeds"] = n_cpu.to("cuda", non_blocking=True)
                prompt_cache_hit = True
            else:
                try:
                    with torch.inference_mode():
                        enc_out = pipe.encode_prompt(
                            prompt=prompt,
                            negative_prompt=(negative_prompt or "") if do_cfg else None,
                            do_classifier_free_guidance=do_cfg,
                            device=torch.device("cuda"),
                            dtype=torch.bfloat16,
                        )
                    if isinstance(enc_out, tuple) and len(enc_out) >= 2:
                        p_emb, n_emb = enc_out[0], enc_out[1]
                        p_cpu = p_emb.detach().cpu() if hasattr(p_emb, "detach") else p_emb
                        n_cpu = (
                            n_emb.detach().cpu()
                            if (n_emb is not None and hasattr(n_emb, "detach"))
                            else n_emb
                        )
                        entry.prompt_embed_cache[cache_key] = (p_cpu, n_cpu)
                        entry.prompt_embed_cache.move_to_end(cache_key)
                        while len(entry.prompt_embed_cache) > _MAX_PROMPT_EMBED_CACHE:
                            entry.prompt_embed_cache.popitem(last=False)
                        call_kwargs.pop("prompt", None)
                        call_kwargs.pop("negative_prompt", None)
                        call_kwargs["prompt_embeds"] = p_emb
                        if do_cfg and n_emb is not None and _accepts_kw("negative_prompt_embeds"):
                            call_kwargs["negative_prompt_embeds"] = n_emb
                except Exception as exc:
                    sys.stderr.write(f"[diffusers-worker] Wan UMT5 prompt cache skipped: {exc}\n")
                    sys.stderr.flush()

        try:
            with (
                _scheduler_step_preview_hook(
                    pipe,
                    steps=steps,
                    width=width,
                    height=height,
                    label=label,
                    enable_preview=enable_preview,
                    proj=entry.latent_rgb_proj,
                    cancel_event=self.cancel_event,
                ) as hook_state,
                torch.inference_mode(),
            ):
                result = pipe(**call_kwargs)
        except Exception as exc:
            if entry.attn_backend in ("sage_hub", "sage") and not self.cancel_event.is_set():
                sys.stderr.write(
                    f"[diffusers-worker] Attention '{entry.attn_backend}' incompatible for "
                    f"{model_key} ({exc}); falling back to native SDPA and retrying.\n"
                )
                sys.stderr.flush()
                _reset_attention_to_sdpa(entry)
                self._reset_wan_fbcache_state(entry)
                call_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(seed)
                with (
                    _scheduler_step_preview_hook(
                        pipe,
                        steps=steps,
                        width=width,
                        height=height,
                        label=label,
                        enable_preview=enable_preview,
                        proj=entry.latent_rgb_proj,
                        cancel_event=self.cancel_event,
                    ) as hook_state,
                    torch.inference_mode(),
                ):
                    result = pipe(**call_kwargs)
            else:
                raise
        finally:
            self._reset_wan_fbcache_state(entry)

        if self.cancel_event.is_set():
            raise _GenerationCancelled("cancelled before video encode")

        frames_seq: Any = None
        if isinstance(result, dict):
            frames_seq = result.get("frames")
        else:
            frames_seq = getattr(result, "frames", None)
        if frames_seq is not None and len(frames_seq) > 0:
            first_item = frames_seq[0]
            if isinstance(first_item, (list, tuple)) or getattr(first_item, "ndim", 0) == 4:
                frames_seq = first_item
        if frames_seq is None or len(frames_seq) == 0:
            raise RuntimeError("Wan 2.2 推理未返回视频帧结果。")

        _emit(
            {
                "event": "progress",
                "step": steps,
                "total_steps": steps,
                "fraction": 0.95,
                "message": f"正在封装 {len(frames_seq)} 帧 16fps H.264 MP4 视频…",
            }
        )
        _save_video_frames_mp4(frames_seq, output_path, fps=16)
        elapsed_s = round(time.perf_counter() - t_infer, 3)

        vram_peak_gb = 0.0
        if torch.cuda.is_available():
            vram_peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        offload_diag = (
            f"offload={entry.offload_mode}"
            if entry.offload_mode != "none"
            else f"offload={'on' if entry.offloaded else 'off'}"
        )
        diagnostics = [
            f"diffusers_subprocess:{model_key}",
            f"repo={repo_id}",
            f"mode={lora_mode}",
            f"frames={len(frames_seq)}@16fps",
            offload_diag,
            f"vram_peak={vram_peak_gb}GB",
            f"attn={entry.attn_backend}",
        ]
        diagnostics.append("triton_mm=dit_only" if entry.triton_mm else "triton_mm=off")
        if wan_fbcache_thr is not None:
            diagnostics.append(f"fbcache={wan_fbcache_thr:.2f}")
        if prompt_cache_hit:
            diagnostics.append("prompt_embed_cache=hit")
        if hook_state["preview_frames"] > 0:
            diagnostics.append(f"preview=latent2rgb(wan16,{hook_state['preview_frames']})")
        if last_img is not None:
            diagnostics.append("fl2v=first+last")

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
            "frames": len(frames_seq),
            "fps": 16,
            "offloaded": entry.offloaded,
            "resumed_from_park": resumed_from_park,
            "parked_models": self.parked_model_keys(),
            "vram_peak_gb": vram_peak_gb,
            "stage_wall_s": {"load": load_s, "infer": elapsed_s},
            "diagnostics": diagnostics,
        }


def main() -> None:
    state = _WorkerState()
    cmd_q: std_queue.Queue[dict[str, Any] | None] = std_queue.Queue()

    def _read_stdin() -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except Exception as exc:
                    cmd_q.put({"_parse_error": str(exc)})
                    continue
                if isinstance(parsed, dict):
                    cmd_name = parsed.get("cmd")
                    if cmd_name == "cancel":
                        # 独立读线程立即置位，确保正在执行的去噪步在当前步边界毫秒级感知取消
                        state.cancel_event.set()
                        continue
                    if cmd_name == "generate":
                        state.cancel_event.clear()
                cmd_q.put(parsed)
        finally:
            cmd_q.put(None)

    threading.Thread(target=_read_stdin, name="diffusers-stdin", daemon=True).start()
    _emit({"event": "ready", "pid": os.getpid()})
    while True:
        msg = cmd_q.get()
        if msg is None:
            break
        if "_parse_error" in msg:
            _emit({"event": "error", "error": f"InvalidJSON: {msg['_parse_error']}"})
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
        elif cmd == "generate_video":
            try:
                metrics = state.generate_video(msg)
                _emit({"event": "done", "metrics": metrics})
            except _GenerationCancelled:
                state.cancel_event.clear()
                _cuda_gc()
                _emit({"event": "cancelled", "parked_models": state.parked_model_keys()})
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                sys.stderr.write(tb + "\n")
                sys.stderr.flush()
                _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        elif cmd == "generate":
            try:
                metrics = state.generate(msg)
                _emit({"event": "done", "metrics": metrics})
            except _GenerationCancelled:
                state.cancel_event.clear()
                _cuda_gc()
                _emit({"event": "cancelled", "parked_models": state.parked_model_keys()})
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                sys.stderr.write(tb + "\n")
                sys.stderr.flush()
                _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        else:
            _emit({"event": "error", "error": f"UnknownCommand: {cmd}"})


if __name__ == "__main__":
    main()
