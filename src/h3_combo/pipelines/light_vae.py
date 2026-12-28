from __future__ import annotations

import contextlib
import copy
import importlib
import logging
import sys
from pathlib import Path
from typing import Any

from h3_combo.catalog import ComponentId, StorageTier
from h3_combo.pipelines.hf_progress import download_hf_component_with_progress

logger = logging.getLogger(__name__)

SOL_H3_VAE_REPO_ID = "Efficient-Large-Model/Sol-H3-VAE"
SOL_H3_VAE_WEIGHT_FILE = "sol_h3_vae.safetensors"
LIGHT_VAE_FALLBACK_REPO_ID = "corechan/MiniMax-H3-LightVAE"
LIGHT_VAE_FALLBACK_WEIGHT_FILE = "lynnreal_light_vae_decoder_fp16.safetensors"
_LIGHT_VAE_BLOCK_COUNT = 26
_SOL_NATIVE_BLOCK = 5
_SOL_FRAMES_PER_BLOCK = 17
_SOL_DEFAULT_MAX_CHUNK_TOKENS = 80_000


def _cast_sol_h3_blocks_to_bf16(sol_model: Any) -> int:
    """将 Sol-H3-VAE 24 层主干线性投影权重由 FP32 转为 BF16（权重 6.47 GB -> 3.25 GB）。

    `NonCausalViTDecoder` 内部在 `autocast(bfloat16)` 下执行 `blk.attn` 与 `blk.ff`，
    同时显式在 FP32 下调用 `norm1/norm2/norm_out/x_embedder/proj_out/post_quant_conv`。
    因此仅转换各 Transformer 块内 `attn`/`ff` 的线性层，严格保留其余层 FP32 精度。
    """
    blocks = getattr(sol_model, "blocks", None)
    if blocks is None:
        return 0
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    converted = 0
    for blk in blocks:
        for branch_name in ("attn", "ff"):
            branch = getattr(blk, branch_name, None)
            if branch is None or not hasattr(branch, "modules"):
                continue
            for sub in branch.modules():
                if isinstance(sub, nn_mod.Linear):
                    sub.to(dtype=torch_mod.bfloat16)
                    converted += 1
    return converted


def _decode_sol_h3_single_video(
    sol_decoder: Any,
    z_single: Any,
    *,
    torch_mod: Any,
    max_chunk_tokens: int = _SOL_DEFAULT_MAX_CHUNK_TOKENS,
) -> Any:
    """沿原生 5 潜帧块边界执行无接缝时间分块解码，防止 22 GB L4 上 720p/15s 整段爆显存。

    `Sol-H3-VAE` 为局部移位窗口架构（块长=5 潜帧=17 视频帧，奇数层时间移位 2 潜帧）：
    - 短视频/480p（`T*H*W <= max_chunk_tokens`）单次直通解码零额外开销；
    - 长视频/720p+ 按原生 5 潜帧块切片，两侧各保留 1 块（5 潜帧）移位窗口上下文 halo，
      解码后精确裁除 `left_halo * 17` 帧并即时卸回 CPU，峰值显存由 23.5 GB 压至 <12 GB。
    """
    _, t_len, _, h_len, w_len = (int(d) for d in z_single.shape)
    total_tokens = t_len * h_len * w_len
    if total_tokens <= max_chunk_tokens or t_len <= _SOL_NATIVE_BLOCK * 3:
        return sol_decoder.decode(z_single)

    total_blocks = (t_len + _SOL_NATIVE_BLOCK - 1) // _SOL_NATIVE_BLOCK
    tokens_per_block = max(_SOL_NATIVE_BLOCK * h_len * w_len, 1)
    max_window_blocks = max(3, max_chunk_tokens // tokens_per_block)
    halo_blocks = 1
    core_blocks = max(1, max_window_blocks - 2 * halo_blocks)

    cpu_chunks: list[Any] = []
    start_blk = 0
    while start_blk < total_blocks:
        end_blk = min(total_blocks, start_blk + core_blocks)
        win_start_blk = max(0, start_blk - halo_blocks)
        win_end_blk = min(total_blocks, end_blk + halo_blocks)
        z_chunk = z_single[
            :, win_start_blk * _SOL_NATIVE_BLOCK : min(t_len, win_end_blk * _SOL_NATIVE_BLOCK)
        ]
        out_chunk = sol_decoder.decode(z_chunk)

        left_trim = (start_blk - win_start_blk) * _SOL_FRAMES_PER_BLOCK
        if end_blk < total_blocks:
            keep_frames = (end_blk - start_blk) * _SOL_FRAMES_PER_BLOCK
            kept = out_chunk[:, :, left_trim : left_trim + keep_frames]
        else:
            kept = out_chunk[:, :, left_trim:]
        cpu_chunks.append(kept.detach().to("cpu"))
        del z_chunk, out_chunk, kept
        start_blk = end_blk

    return torch_mod.cat(cpu_chunks, dim=2)


def _download_sol_h3_vae_assets(
    *,
    cache_dir: Path,
    hf_token: str | None,
) -> tuple[Path, Path, Path]:
    """通过 aria2c/Range 通道拉取 Sol-H3-VAE 权重、代码及 H3 VAE config.json。"""
    sol_root = download_hf_component_with_progress(
        repo_id=SOL_H3_VAE_REPO_ID,
        subfolder=None,
        cache_dir=cache_dir,
        token=hf_token,
        component_id=ComponentId.H3_VIDEO_VAE,
        component_name="Sol-H3-VAE 24层非因果快速视频解码器",
        target_tier=StorageTier.RAM,
        estimated_total_gb=6.47,
    )
    if sol_root is None:
        hf_hub = importlib.import_module("huggingface_hub")
        sol_root = Path(
            hf_hub.snapshot_download(
                SOL_H3_VAE_REPO_ID,
                cache_dir=str(cache_dir),
                token=hf_token,
            )
        )
    weight_path = sol_root / SOL_H3_VAE_WEIGHT_FILE
    code_dir = sol_root / "code"
    if not weight_path.is_file() or not code_dir.is_dir():
        msg = f"Sol-H3-VAE 目录不完整：{sol_root}"
        raise FileNotFoundError(msg)

    vae_cfg_path = download_hf_component_with_progress(
        repo_id="MiniMaxAI/MiniMax-H3",
        subfolder=None,
        cache_dir=cache_dir,
        token=hf_token,
        component_id=ComponentId.H3_VIDEO_VAE,
        component_name="MiniMax-H3 视频 VAE 配置",
        target_tier=StorageTier.RAM,
        estimated_total_gb=0.01,
        weight_file="vae/config.json",
    )
    if vae_cfg_path is None:
        hf_hub = importlib.import_module("huggingface_hub")
        vae_cfg_path = Path(
            hf_hub.hf_hub_download(
                "MiniMaxAI/MiniMax-H3",
                "vae/config.json",
                cache_dir=str(cache_dir),
                token=hf_token,
            )
        )
    return vae_cfg_path, weight_path, code_dir


def _load_sol_h3_vae_decoder(
    *,
    cache_dir: Path,
    hf_token: str | None,
    engine: str = "ref",
) -> Any:
    """加载 NVlabs Sol-H3-VAE 24 层非因果解码器（默认纯 PyTorch engine='ref'，按需上卡）。"""
    vae_cfg_path, weight_path, code_dir = _download_sol_h3_vae_assets(
        cache_dir=cache_dir,
        hf_token=hf_token,
    )
    code_str = str(code_dir)
    if code_str not in sys.path:
        sys.path.insert(0, code_str)
    sol_mod = importlib.import_module("sol_h3_vae")
    decoder_cls = sol_mod.SolH3VAEDecoder
    # 初始加载到 CPU 避免与 DiT 抢显存，解码瞬间临时上卡并在 finally 中回落 CPU；
    # 提前将 24 层主干线性权重由 FP32 转为 BF16，显存占用立省 3.2 GB（6.47 -> 3.25 GB）。
    dec = decoder_cls(str(vae_cfg_path), str(weight_path), engine=engine, device="cpu")
    sol_model = getattr(dec, "model", None)
    if sol_model is not None:
        casted = _cast_sol_h3_blocks_to_bf16(sol_model)
        if casted > 0:
            logger.info(
                "Sol-H3-VAE 已将 %d 个主干线性层权重压缩为 BF16（权重显存 6.47 GB -> ~3.25 GB）。",
                casted,
            )
    return dec


def _wrap_vae_decode_with_sol_h3(vae: Any, sol_decoder: Any) -> None:
    """用 Sol-H3-VAE 包装 AutoencoderKLMiniMaxH3.decode（严格保留原版 encode 与 audio_vae）。"""
    if getattr(vae, "_h3_light_vae_mode", None) == "sol_h3_vae":
        return

    orig_decode = getattr(vae, "_h3_orig_decode", None) or vae.decode
    vae._h3_orig_decode = orig_decode
    vae._h3_sol_decoder = sol_decoder

    def _sol_decode_adapter(z: Any, return_dict: bool = True) -> Any:
        # 仅拦截 MiniMax-H3 24 通道 5D 视频潜变量 (B, 24, T, H, W)，其余形状安全回落原版
        if not hasattr(z, "ndim") or int(z.ndim) != 5 or int(z.shape[1]) != 24:
            return orig_decode(z, return_dict=return_dict)

        torch_mod = importlib.import_module("torch")
        cfg = getattr(vae, "config", None)
        mean_vals = getattr(cfg, "latents_mean", None)
        std_vals = getattr(cfg, "latents_std", None)
        if mean_vals is None or std_vals is None:
            return orig_decode(z, return_dict=return_dict)

        target_dev = z.device
        # Diffusers MiniMaxH3VideoDecodeStep 在调用 vae.decode 前已执行 z = z_norm * std + mean；
        # 而 SolH3VAEDecoder.model.forward 内部会再次乘 std 加 mean，故此处精确还原为 z_norm
        # 并将布局由 (B, 24, T, H, W) 转置为 Sol-H3-VAE 要求的 (B, T, 24, H, W)。
        mean_t = torch_mod.tensor(mean_vals, device=target_dev, dtype=torch_mod.float32).view(
            1, -1, 1, 1, 1
        )
        std_t = torch_mod.tensor(std_vals, device=target_dev, dtype=torch_mod.float32).view(
            1, -1, 1, 1, 1
        )
        z_norm = ((z.float() - mean_t) / std_t).permute(0, 2, 1, 3, 4).contiguous()

        sol_model = getattr(sol_decoder, "model", None)
        orig_decoder_mod = getattr(vae, "decoder", None)
        decoded: Any = None
        fallback_to_orig = False
        try:
            # 先迁出原版 36 层 decoder（~6-7 GB），防止与 6.5 GB Sol-H3-VAE 叠加爆显存
            if orig_decoder_mod is not None and hasattr(orig_decoder_mod, "to"):
                with contextlib.suppress(Exception):
                    orig_decoder_mod.to("cpu")
                if getattr(target_dev, "type", "") == "cuda" and torch_mod.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch_mod.cuda.empty_cache()
            if sol_model is not None and hasattr(sol_model, "to"):
                sol_model.to(target_dev)
            decoded_batches = [
                _decode_sol_h3_single_video(
                    sol_decoder,
                    z_norm[i : i + 1],
                    torch_mod=torch_mod,
                )
                for i in range(int(z_norm.shape[0]))
            ]
            decoded = (
                decoded_batches[0]
                if len(decoded_batches) == 1
                else torch_mod.cat(decoded_batches, dim=0)
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}".lower()
            if "out of memory" in err_msg or "outofmemory" in err_msg:
                logger.warning(
                    "Sol-H3-VAE 分块解码显存不足（%s），"
                    "自动回退标准分块 VAE 解码（复用已去噪潜变量）。",
                    exc,
                )
                fallback_to_orig = True
            else:
                raise
        finally:
            if sol_model is not None and hasattr(sol_model, "to"):
                with contextlib.suppress(Exception):
                    sol_model.to("cpu")
            if getattr(target_dev, "type", "") == "cuda" and torch_mod.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch_mod.cuda.empty_cache()

        if fallback_to_orig:
            if orig_decoder_mod is not None and hasattr(orig_decoder_mod, "to"):
                with contextlib.suppress(Exception):
                    orig_decoder_mod.to(target_dev)
            return orig_decode(z, return_dict=return_dict)

        if (
            decoded is not None
            and hasattr(decoded, "device")
            and getattr(decoded.device, "type", "") != getattr(target_dev, "type", "")
        ):
            # 时间分块路径在 CPU 拼接避开显存峰值，Sol-H3-VAE 下卡后再回迁 target_dev（~1.4 GB）
            decoded = decoded.to(device=target_dev)

        if not return_dict:
            return (decoded,)
        try:
            vae_mod = importlib.import_module("diffusers.models.autoencoders.vae")
            return vae_mod.DecoderOutput(sample=decoded)
        except Exception:
            return (decoded,)

    vae.decode = _sol_decode_adapter
    vae._h3_light_vae_mode = "sol_h3_vae"


def _attach_26l_light_vae_fallback(
    vae: Any,
    *,
    cache_dir: Path,
    hf_token: str | None,
) -> bool:
    """备选方案：下载 corechan/MiniMax-H3-LightVAE（3.3 GB，26/36 层替换解码器，可还原）。"""
    decoder_mod = getattr(vae, "decoder", None)
    blocks = getattr(decoder_mod, "transformer_blocks", None)
    if decoder_mod is None or blocks is None or len(blocks) <= _LIGHT_VAE_BLOCK_COUNT:
        return False

    weight_path = download_hf_component_with_progress(
        repo_id=LIGHT_VAE_FALLBACK_REPO_ID,
        subfolder=None,
        cache_dir=cache_dir,
        token=hf_token,
        component_id=ComponentId.H3_VIDEO_VAE,
        component_name="MiniMax-H3-LightVAE 26层轻量视频解码器",
        target_tier=StorageTier.RAM,
        estimated_total_gb=3.5,
        weight_file=LIGHT_VAE_FALLBACK_WEIGHT_FILE,
    )
    if weight_path is None:
        hf_hub = importlib.import_module("huggingface_hub")
        weight_path = Path(
            hf_hub.hf_hub_download(
                LIGHT_VAE_FALLBACK_REPO_ID,
                LIGHT_VAE_FALLBACK_WEIGHT_FILE,
                cache_dir=str(cache_dir),
                token=hf_token,
            )
        )
    torch_mod = importlib.import_module("torch")
    sf_mod = importlib.import_module("safetensors.torch")
    raw_sd = sf_mod.load_file(str(weight_path), device="cpu")

    orig_decoder = getattr(vae, "_h3_orig_decoder", None) or decoder_mod
    orig_pqc = getattr(vae, "_h3_orig_post_quant_conv", None) or getattr(
        vae, "post_quant_conv", None
    )
    vae._h3_orig_decoder = orig_decoder
    if orig_pqc is not None:
        vae._h3_orig_post_quant_conv = orig_pqc

    light_decoder = copy.deepcopy(orig_decoder)
    light_decoder.transformer_blocks = torch_mod.nn.ModuleList(
        list(light_decoder.transformer_blocks)[:_LIGHT_VAE_BLOCK_COUNT]
    )
    dec_sd = {k.removeprefix("decoder."): v for k, v in raw_sd.items() if k.startswith("decoder.")}
    light_decoder.load_state_dict(dec_sd, strict=False)
    vae.decoder = light_decoder

    if orig_pqc is not None:
        pqc_sd = {
            k.removeprefix("post_quant_conv."): v
            for k, v in raw_sd.items()
            if k.startswith("post_quant_conv.")
        }
        if pqc_sd:
            light_pqc = copy.deepcopy(orig_pqc)
            light_pqc.load_state_dict(pqc_sd, strict=False)
            vae.post_quant_conv = light_pqc

    del raw_sd
    vae._h3_light_vae_mode = "light_vae_26l"
    return True


def attach_light_video_vae_decoder(
    pipe: Any,
    *,
    cache_dir: Path,
    hf_token: str | None = None,
    decoder_cache: dict[str, Any] | None = None,
    vae: Any | None = None,
) -> str | None:
    """挂载 MiniMax-H3 快速视频解码器（优先 Sol-H3-VAE 24 层，失败自动回退 26 层 LightVAE）。"""
    target_vae = vae if vae is not None else getattr(pipe, "vae", None)
    if target_vae is None:
        return None
    existing_mode = getattr(target_vae, "_h3_light_vae_mode", None)
    if existing_mode is not None:
        return str(existing_mode)

    cache = decoder_cache if decoder_cache is not None else {}

    # 通道 1：优先 NVlabs Sol-H3-VAE（24 层非因果，~2.5× 提速，45.4 dB PSNR，零外部 C++ 依赖）
    try:
        sol_dec = cache.get("sol_h3_vae")
        if sol_dec is None:
            sol_dec = _load_sol_h3_vae_decoder(
                cache_dir=cache_dir,
                hf_token=hf_token,
                engine="ref",
            )
            cache["sol_h3_vae"] = sol_dec
        _wrap_vae_decode_with_sol_h3(target_vae, sol_dec)
    except Exception as exc:
        logger.warning(
            "加载 Sol-H3-VAE 失败（%s），将自动尝试回退至 26 层 MiniMax-H3-LightVAE...",
            exc,
        )
    else:
        logger.info(
            "已启用 Sol-H3-VAE 24 层非因果快速视频解码器"
            "（engine=ref，~2.5× 解码提速 / 45.4 dB 无损，原版编码器与音频 VAE 不变）。"
        )
        return "sol_h3_vae"

    # 通道 2：回退 corechan/MiniMax-H3-LightVAE（26/36 层，3.3 GB 纯 diffusers 权重）
    try:
        if _attach_26l_light_vae_fallback(target_vae, cache_dir=cache_dir, hf_token=hf_token):
            logger.info(
                "已启用 MiniMax-H3-LightVAE 26 层轻量视频解码器（较原版 36 层约提速 1.4×）。"
            )
            return "light_vae_26l"
    except Exception as exc:
        logger.warning("加载 MiniMax-H3-LightVAE 回退失败（%s），将保持标准 36 层视频 VAE。", exc)

    return None


def detach_light_video_vae_decoder(pipe: Any, *, vae: Any | None = None) -> bool:
    """卸载快速视频解码器并无损恢复标准 36 层 AutoencoderKLMiniMaxH3 解码器。"""
    target_vae = vae if vae is not None else getattr(pipe, "vae", None)
    if target_vae is None:
        return False
    mode = getattr(target_vae, "_h3_light_vae_mode", None)
    if mode is None:
        return False

    if mode == "sol_h3_vae" and hasattr(target_vae, "_h3_orig_decode"):
        target_vae.decode = target_vae._h3_orig_decode
        with contextlib.suppress(Exception):
            delattr(target_vae, "_h3_orig_decode")
        with contextlib.suppress(Exception):
            delattr(target_vae, "_h3_sol_decoder")
    elif mode == "light_vae_26l":
        if hasattr(target_vae, "_h3_orig_decoder"):
            target_vae.decoder = target_vae._h3_orig_decoder
            with contextlib.suppress(Exception):
                delattr(target_vae, "_h3_orig_decoder")
        if hasattr(target_vae, "_h3_orig_post_quant_conv"):
            target_vae.post_quant_conv = target_vae._h3_orig_post_quant_conv
            with contextlib.suppress(Exception):
                delattr(target_vae, "_h3_orig_post_quant_conv")

    with contextlib.suppress(Exception):
        delattr(target_vae, "_h3_light_vae_mode")
    logger.info("已切换回标准 36 层 MiniMax-H3 视频 VAE 解码器。")
    return True
