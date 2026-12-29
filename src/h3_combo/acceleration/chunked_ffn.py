from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
import math
import sys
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

    torch_mod: Any = None
    wrapped_modules: list[Any] = []
    native_chunked_count = 0
    seen_ids: set[int] = set()

    for blk in block_list:
        for attr in _FFN_ATTR_CANDIDATES:
            ff_mod = getattr(blk, attr, None)
            if ff_mod is None or id(ff_mod) in seen_ids:
                continue
            if type(ff_mod).__name__ == "ChunkedFeedForward":
                # HyperFlow H3 Flash 原生已将每个保留块的 ff 封装为 ChunkedFeedForward(16384)，
                # 跳过重复包装避免额外 Python 开销与张量拼接副本。
                seen_ids.add(id(ff_mod))
                native_chunked_count += 1
                break
            if getattr(ff_mod, "_h3_chunked_ffn_orig_forward", None) is not None:
                seen_ids.add(id(ff_mod))
                wrapped_modules.append(ff_mod)
                continue
            if not _is_single_tensor_forward(ff_mod):
                continue

            if torch_mod is None:
                torch_mod = importlib.import_module("torch")
            orig_forward = ff_mod.forward

            def _make_chunked_forward(orig_fn: Any, t_mod: Any) -> Any:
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
                        orig_fn(chunk) for chunk in t_mod.chunk(hidden, n_chunks, dim=1)
                    ]
                    return t_mod.cat(chunk_outputs, dim=1)

                return _chunked_forward

            ff_mod._h3_chunked_ffn_orig_forward = orig_forward
            ff_mod.forward = _make_chunked_forward(orig_forward, torch_mod)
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
    return len(wrapped_modules) + native_chunked_count


_INT8_GEMM_SELECTED: str | None = None


def _select_best_int8_gemm(int8_mods: list[Any]) -> str | None:
    """通过 30ms 实机微基准择优当前 GPU 最快原生 W8A8 INT8 GEMM（cublas vs triton）。"""
    global _INT8_GEMM_SELECTED
    if _INT8_GEMM_SELECTED is not None:
        return _INT8_GEMM_SELECTED

    try:
        torch_mod = importlib.import_module("torch")
    except ImportError:
        return None
    if not torch_mod.cuda.is_available() or not hasattr(torch_mod, "_int_mm"):
        return None

    probe_mod: Any = None
    for im in int8_mods:
        if callable(getattr(im, "_kernels", None)) and callable(
            getattr(im, "set_kernel_options", None)
        ):
            probe_mod = im
            break
    if probe_mod is None:
        return None

    orig_choice = (
        probe_mod.KERNEL_OPTIONS.get("int8_gemm", "auto")
        if isinstance(getattr(probe_mod, "KERNEL_OPTIONS", None), dict)
        else "auto"
    )
    try:
        kernels = probe_mod._kernels()
        if kernels is None or not callable(getattr(kernels, "int8_matmul", None)):
            return None
        dev = torch_mod.device("cuda")
        # 典型 H3 Flash 线性层规模（4096×4096×4096，仅占 ~48 MB 显存，耗时 ~30ms）
        a = torch_mod.randint(-127, 127, (4096, 4096), dtype=torch_mod.int8, device=dev)
        b = torch_mod.randint(-127, 127, (4096, 4096), dtype=torch_mod.int8, device=dev)
        sa = torch_mod.ones(4096, dtype=torch_mod.float32, device=dev)
        sb = torch_mod.ones(4096, dtype=torch_mod.float32, device=dev)

        def _time_backend(
            name: str,
            mat_a: Any,
            mat_b: Any,
            scale_a: Any,
            scale_b: Any,
        ) -> float:
            probe_mod.set_kernel_options(int8_gemm=name)
            with torch_mod.no_grad():
                _ = kernels.int8_matmul(mat_a, mat_b, scale_a, scale_b)
                torch_mod.cuda.synchronize()
                start_evt = torch_mod.cuda.Event(enable_timing=True)
                end_evt = torch_mod.cuda.Event(enable_timing=True)
                start_evt.record()
                for _ in range(3):
                    _ = kernels.int8_matmul(mat_a, mat_b, scale_a, scale_b)
                end_evt.record()
                torch_mod.cuda.synchronize()
            return float(start_evt.elapsed_time(end_evt)) / 3.0

        triton_ms = _time_backend("triton", a, b, sa, sb)
        cublas_ms = _time_backend("cublas", a, b, sa, sb)
        del a, b, sa, sb
        torch_mod.cuda.empty_cache()

        chosen = "cublas" if cublas_ms < triton_ms * 0.98 else "triton"
        _INT8_GEMM_SELECTED = chosen
        logger.info(
            "HyperFlow H3 Flash INT8 GEMM 启动微基准完成（4096³）："
            "cublas=%.2fms vs triton=%.2fms -> 自动选用 %s",
            cublas_ms,
            triton_ms,
            chosen,
        )
    except Exception as exc:
        logger.debug("HyperFlow INT8 GEMM 微基准跳过（%s），保持默认策略。", exc)
        return None
    else:
        return chosen
    finally:
        with contextlib.suppress(Exception):
            probe_mod.set_kernel_options(int8_gemm=orig_choice)


def apply_hyperflow_flash_optimizations(
    model: Any,
    *,
    enable_block_chunk: bool = False,
    block_chunk_tokens: int = 16384,
    lowrank_multiple: int = 8,
    rotate_quant: str = "factored",
) -> dict[str, Any]:
    """启用 HyperFlow H3 Flash 上游官方加速与长视频防 OOM 调优（幂等，须在挂载换页前调用）。

    包含三项官方能力：
    1. `set_kernel_options(rotate_quant="factored")`：H16×X×H16 分解 Hadamard 旋转量化，
       共享内存由 96 KiB 降至 8.5 KiB，官方实测提速 1.6×–2.0×；
    2. `set_lowrank_rank_multiple(model, 8)`：收紧低秩层零填充对齐至 8，额外提速 2%–7%；
    3. `set_block_chunk(model, 16384)`：全块 token 分片（覆盖 norm1/AdaLN/to_qkv/to_out/norm2/ff），
       将 15s 720p 峰值激活显存由 ~10 GB 压低至 ~5.5 GB，且短序列（<=16384 token）仅单次循环零开销。
    """
    result: dict[str, Any] = {
        "is_hyperflow_flash": False,
        "rotate_quant": None,
        "lowrank_repadded": 0,
        "block_chunked": bool(getattr(model, "_h3_block_chunk_applied", False)),
    }
    if model is None:
        return result

    model_mod = sys.modules.get(type(model).__module__)
    if model_mod is None or not (
        hasattr(model_mod, "set_block_chunk") or hasattr(model_mod, "set_lowrank_rank_multiple")
    ):
        return result
    result["is_hyperflow_flash"] = True

    # 1) W8A8 INT8 Hadamard 旋转量化切至 factored（8.5 KiB 共享内存），
    #    并通过实机微基准自动择优 PyTorch 原生 cublas vs triton INT8 GEMM
    int8_mods: list[Any] = []
    int8_cls = getattr(model_mod, "Int8RotLinear", None)
    if int8_cls is not None:
        m = sys.modules.get(getattr(int8_cls, "__module__", ""))
        if m is not None:
            int8_mods.append(m)
    pkg_int8 = sys.modules.get("hyperflow_h3_flash.int8")
    if pkg_int8 is not None and pkg_int8 not in int8_mods:
        int8_mods.append(pkg_int8)
    desired_gemm = _select_best_int8_gemm(int8_mods) if int8_mods else None
    logged_kernel_opt = False
    for im in int8_mods:
        set_ko = getattr(im, "set_kernel_options", None)
        if callable(set_ko):
            with contextlib.suppress(Exception):
                cur_opts = getattr(im, "KERNEL_OPTIONS", {})
                need_rot = (
                    not isinstance(cur_opts, dict) or cur_opts.get("rotate_quant") != rotate_quant
                )
                need_gemm = desired_gemm is not None and (
                    not isinstance(cur_opts, dict) or cur_opts.get("int8_gemm") != desired_gemm
                )
                if need_rot or need_gemm:
                    ko_kwargs: dict[str, Any] = {"rotate_quant": rotate_quant}
                    if desired_gemm is not None:
                        ko_kwargs["int8_gemm"] = desired_gemm
                    set_ko(**ko_kwargs)
                    if not logged_kernel_opt:
                        logged_kernel_opt = True
                        logger.info(
                            "已启用 HyperFlow H3 Flash INT8 官方内核调优"
                            "（rotate_quant=%s，int8_gemm=%s，8.5 KiB 共享内存高占用）",
                            rotate_quant,
                            desired_gemm or "auto",
                        )
                result["rotate_quant"] = rotate_quant
                if desired_gemm is not None:
                    result["int8_gemm"] = desired_gemm

    # 2) 低秩线性层零填充从 64 收紧至 8（无损提速 2%-7%，须在换页前执行）
    set_lr = getattr(model_mod, "set_lowrank_rank_multiple", None)
    if (
        callable(set_lr)
        and lowrank_multiple > 0
        and not getattr(model, "_h3_lowrank_repadded", False)
    ):
        with contextlib.suppress(Exception):
            changed = int(set_lr(model, lowrank_multiple))
            model._h3_lowrank_repadded = True
            result["lowrank_repadded"] = changed
            if changed > 0:
                logger.info(
                    "已收紧 HyperFlow H3 Flash %d 个低秩线性层对齐倍数至 %d。",
                    changed,
                    lowrank_multiple,
                )

    # 3) 官方全块 token 分片 set_block_chunk（覆盖 AdaLN / Norm / QKV / Out / FFN）
    set_bc = getattr(model_mod, "set_block_chunk", None)
    if (
        enable_block_chunk
        and block_chunk_tokens > 0
        and callable(set_bc)
        and not getattr(model, "_h3_block_chunk_applied", False)
    ):
        with contextlib.suppress(Exception):
            set_bc(model, block_chunk_tokens)
            model._h3_block_chunk_applied = True
            result["block_chunked"] = True
            logger.info(
                "已启用 HyperFlow H3 Flash 官方全块分片 set_block_chunk(tokens=%d)，"
                "大幅压低长视频 AdaLN/Norm/投影激活显存峰值。",
                block_chunk_tokens,
            )

    return result


def _vae_requires_mandatory_tiling(target_vae: Any) -> bool:
    """判定 VAE 是否为依赖固定 256×256 分块归一化 RoPE 的 MiniMax-H3 ViT VAE。

    上游 Diffusers `AutoencoderKLMiniMaxH3` / `AutoencoderKLMiniMaxH3Image` 在训练与发布时
    强制启用 `256×256` 空间分块（`use_tiling=True`），其 ViT 解码器按窗口长宽将 3D/2D RoPE
    归一化到 `[-1, 1]`；若在低像素下误调 `disable_tiling()`，会导致整图 token 间距失配，
    相邻 `16×16` 像素块无法融合从而产生明显方格马赛克。
    """
    cls_name = type(target_vae).__name__.lower()
    if "minimaxh3" in cls_name:
        return True
    cfg = getattr(target_vae, "config", None)
    if cfg is not None:
        cfg_cls = (
            cfg.get("_class_name") if isinstance(cfg, dict) else getattr(cfg, "_class_name", None)
        )
        if isinstance(cfg_cls, str) and "minimaxh3" in cfg_cls.lower():
            return True
        latent_ch = (
            cfg.get("latent_channels")
            if isinstance(cfg, dict)
            else getattr(cfg, "latent_channels", None)
        )
        has_vit_rope = (
            ("decoder_rope_theta" in cfg or "decoder_num_register_tokens" in cfg)
            if isinstance(cfg, dict)
            else (hasattr(cfg, "decoder_rope_theta") or hasattr(cfg, "decoder_num_register_tokens"))
        )
        if latent_ch is not None and int(latent_ch) == 24 and has_vit_rope:
            return True
    return getattr(target_vae, "_h3_light_vae_mode", None) is not None


def configure_smart_tiled_vae(
    pipe: Any,
    *,
    is_video: bool,
    width: int,
    height: int,
    enable_tiled_vae: bool = True,
    duration_sec: float = 5.0,
    usable_vram_gb: float = 20.0,
    tile_decode_batch_size: int | None = None,
    vae: Any | None = None,
) -> bool:
    """动态开关 Tiled VAE：常规 CNN VAE 在充裕显存下直通解码，H3 ViT VAE 强制保持分块。"""
    target_vae = vae if vae is not None else getattr(pipe, "vae", None)
    if target_vae is None:
        return False

    mandatory_tiling = _vae_requires_mandatory_tiling(target_vae)
    pixels = max(width, 64) * max(height, 64)
    should_tile = True if mandatory_tiling else enable_tiled_vae
    if enable_tiled_vae and not mandatory_tiling:
        if is_video:
            pixel_seconds = (pixels / 1_000_000.0) * max(duration_sec, 1.0)
            if pixel_seconds <= 3.5 and usable_vram_gb >= 18.0:
                should_tile = False
        elif pixels <= 1_500_000 and usable_vram_gb >= 16.0:
            should_tile = False

    if should_tile:
        if hasattr(target_vae, "enable_tiling"):
            if tile_decode_batch_size is not None:
                try:
                    target_vae.enable_tiling(tile_decode_batch_size=tile_decode_batch_size)
                except TypeError:
                    target_vae.enable_tiling()
            else:
                target_vae.enable_tiling()
            return True
        return False

    if hasattr(target_vae, "disable_tiling"):
        with contextlib.suppress(Exception):
            target_vae.disable_tiling()
    return False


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
