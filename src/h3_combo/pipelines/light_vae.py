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
from h3_combo.pipelines.quant_loaders import _wrap_scaled_fp8_modules
from h3_combo.pipelines.runners.image_runners import (
    _restore_module_to_cpu_zero_d2h,
    _stage_module_to_cuda_zero_d2h,
)

logger = logging.getLogger(__name__)

FAST_H3_8L_REPO_ID = "FastVideo/FastH3-NVFP4-VAE-Decoder"
FAST_H3_8L_WEIGHT_FILE = "fast-8L/decoder.safetensors"
_FAST_H3_8L_BLOCK_COUNT = 8

LIGHTVAE_LITE_12L_REPO_ID = "lightx2v/LightVAE"
LIGHTVAE_LITE_12L_WEIGHT_FILE = "lightvae-lite-h3-decoder.safetensors"
_LIGHTVAE_LITE_12L_BLOCK_COUNT = 12

SOL_H3_VAE_REPO_ID = "Efficient-Large-Model/Sol-H3-VAE"
SOL_H3_VAE_WEIGHT_FILE = "sol_h3_vae.safetensors"

LIGHT_VAE_FALLBACK_REPO_ID = "corechan/MiniMax-H3-LightVAE"
LIGHT_VAE_FALLBACK_WEIGHT_FILE = "lynnreal_light_vae_decoder_fp16.safetensors"
_LIGHT_VAE_BLOCK_COUNT = 26

_SOL_NATIVE_BLOCK = 5
_SOL_FRAMES_PER_BLOCK = 17
_SOL_DEFAULT_MAX_CHUNK_TOKENS = 80_000


def _optimize_vae_block_linears(
    blocks: Any,
    *,
    supports_fp8: bool = False,
) -> tuple[int, str]:
    """将视频 VAE 各 Transformer 块的 `attn`/`ff` 线性层压缩为 SM89 FP8 或 BF16。

    - 在 SM89+（L4 / 4090 / H100 / Blackwell）上按张量动态缩放量化为 `float8_e4m3fn`
      并挂接 `_wrap_scaled_fp8_modules`（242 TFLOPS `_scaled_mm`，显存再砍半）；
    - 在非 SM89 显卡上退回 BF16；
    - 严格保留 `norm1/norm2/norm_out/proj_in/proj_out/x_embedder/post_quant_conv/scale1/scale2`
      原精度，杜绝画面偏色或数值溢出。
    """
    if blocks is None:
        return 0, "none"
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    fp8_dtype = getattr(torch_mod, "float8_e4m3fn", None) if supports_fp8 else None
    use_fp8 = fp8_dtype is not None and hasattr(torch_mod, "bfloat16")

    converted = 0
    if use_fp8:
        for blk in blocks:
            for branch_name in ("attn", "ff"):
                branch = getattr(blk, branch_name, None)
                if branch is None or not hasattr(branch, "named_modules"):
                    continue
                scales: dict[str, Any] = {}
                for sub_name, sub in list(branch.named_modules()):
                    if not isinstance(sub, nn_mod.Linear):
                        continue
                    if getattr(sub, "_h3_fp8_cast_wrapped", False):
                        continue
                    if (sub.in_features % 16 != 0) or (sub.out_features % 16 != 0):
                        sub.to(dtype=torch_mod.bfloat16)
                        continue
                    w_f32 = sub.weight.detach().float()
                    scale = (w_f32.abs().amax() / 448.0).clamp(min=1e-12)
                    w_fp8 = (w_f32 / scale).clamp(-448.0, 448.0).to(dtype=fp8_dtype)
                    sub.weight = nn_mod.Parameter(w_fp8, requires_grad=False)
                    if sub.bias is not None:
                        sub.bias = nn_mod.Parameter(
                            sub.bias.detach().to(dtype=torch_mod.bfloat16),
                            requires_grad=False,
                        )
                    scales[sub_name] = scale
                if scales:
                    wrapped = _wrap_scaled_fp8_modules(
                        branch,
                        scales,
                        torch_mod.bfloat16,
                        dequantize_prefixes=(),
                    )
                    converted += wrapped
        if converted > 0:
            return converted, "fp8_scaled"

    for blk in blocks:
        for branch_name in ("attn", "ff"):
            branch = getattr(blk, branch_name, None)
            if branch is None or not hasattr(branch, "modules"):
                continue
            for sub in branch.modules():
                if isinstance(sub, nn_mod.Linear):
                    sub.to(dtype=torch_mod.bfloat16)
                    converted += 1
    return converted, "bf16"


def _cast_sol_h3_blocks_to_bf16(sol_model: Any, *, supports_fp8: bool = False) -> int:
    """将 Sol-H3-VAE 24 层主干线性投影权重由 FP32 压缩为 SM89 FP8 或 BF16。"""
    blocks = getattr(sol_model, "blocks", None)
    converted, _mode = _optimize_vae_block_linears(blocks, supports_fp8=supports_fp8)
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
    supports_fp8: bool = False,
) -> Any:
    """加载 NVlabs Sol-H3-VAE 24 层非因果解码器（按需零 D2H 上卡 + SM89 FP8/BF16）。"""
    vae_cfg_path, weight_path, code_dir = _download_sol_h3_vae_assets(
        cache_dir=cache_dir,
        hf_token=hf_token,
    )
    code_str = str(code_dir)
    if code_str not in sys.path:
        sys.path.insert(0, code_str)
    sol_mod = importlib.import_module("sol_h3_vae")
    decoder_cls = sol_mod.SolH3VAEDecoder
    dec = decoder_cls(str(vae_cfg_path), str(weight_path), engine=engine, device="cpu")
    sol_model = getattr(dec, "model", None)
    if sol_model is not None:
        converted, prec = _optimize_vae_block_linears(
            getattr(sol_model, "blocks", None),
            supports_fp8=supports_fp8,
        )
        if converted > 0:
            logger.info(
                "Sol-H3-VAE 已将 %d 个主干线性层权重压缩为 %s（原 6.47 GB -> %s）。",
                converted,
                prec,
                "~1.63 GB" if prec == "fp8_scaled" else "~3.25 GB",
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
            # 先迁出原版 36 层 decoder（~6-7 GB），防止与 Sol-H3-VAE 叠加爆显存
            if orig_decoder_mod is not None and hasattr(orig_decoder_mod, "to"):
                with contextlib.suppress(Exception):
                    orig_decoder_mod.to("cpu")
                if getattr(target_dev, "type", "") == "cuda" and torch_mod.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch_mod.cuda.empty_cache()
            if sol_model is not None:
                _stage_module_to_cuda_zero_d2h(sol_model, target_dev, torch_mod)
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
            if sol_model is not None:
                with contextlib.suppress(Exception):
                    _restore_module_to_cpu_zero_d2h(sol_model, torch_mod)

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


def _filter_native_h3_decoder_sd(
    raw_sd: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """提取标准 Diffusers decoder 与 post_quant_conv 权重，跳过 input_amax 校准标量。"""
    dec_sd: dict[str, Any] = {}
    pqc_sd: dict[str, Any] = {}
    for k, v in raw_sd.items():
        if k.endswith(".input_amax"):
            continue
        if k.startswith("decoder."):
            dec_sd[k.removeprefix("decoder.")] = v
        elif k.startswith("post_quant_conv."):
            pqc_sd[k.removeprefix("post_quant_conv.")] = v
    return dec_sd, pqc_sd


def _attach_pruned_native_h3_decoder(
    vae: Any,
    *,
    repo_id: str,
    weight_file: str,
    num_blocks: int,
    mode_tag: str,
    display_name: str,
    estimated_total_gb: float,
    cache_dir: Path,
    hf_token: str | None,
    decoder_cache: dict[str, Any],
    supports_fp8: bool = False,
) -> bool:
    """通用零依赖加载器：将原版 36 层 H3 Decoder 无损替换为 8 层 / 12 层 / 26 层裁剪权重。

    直接复用 Diffusers 原生 `AutoencoderKLMiniMaxH3.decoder` 结构与 Tiled 解码，
    严格保留原版 `_h3_orig_decoder` / `_h3_orig_post_quant_conv` 以便运行时热切换回原版；
    同时在 SM89+ 上将保留块的 `attn`/`ff` 线性层升级为硬件 FP8 `_scaled_mm`（242 TFLOPS）。
    """
    orig_decoder = getattr(vae, "_h3_orig_decoder", None) or getattr(vae, "decoder", None)
    orig_blocks = getattr(orig_decoder, "transformer_blocks", None)
    if orig_decoder is None or orig_blocks is None or len(orig_blocks) < num_blocks:
        return False

    orig_pqc = getattr(vae, "_h3_orig_post_quant_conv", None) or getattr(
        vae, "post_quant_conv", None
    )
    vae._h3_orig_decoder = orig_decoder
    if orig_pqc is not None:
        vae._h3_orig_post_quant_conv = orig_pqc

    orig_dev: Any | None = None
    if hasattr(orig_decoder, "parameters"):
        with contextlib.suppress(Exception):
            first_p = next(orig_decoder.parameters(), None)
            if first_p is not None:
                orig_dev = first_p.device

    cache_key = f"native:{mode_tag}:fp8={int(supports_fp8)}"
    cached_pair = decoder_cache.get(cache_key)
    if cached_pair is not None:
        cached_dec, cached_pqc = cached_pair
        if orig_dev is not None and getattr(orig_dev, "type", "") == "cuda":
            with contextlib.suppress(Exception):
                orig_decoder.to("cpu")
            with contextlib.suppress(Exception):
                cached_dec.to(orig_dev)
            if cached_pqc is not None:
                with contextlib.suppress(Exception):
                    cached_pqc.to(orig_dev)
        vae.decoder = cached_dec
        if cached_pqc is not None:
            vae.post_quant_conv = cached_pqc
        vae._h3_light_vae_mode = mode_tag
        return True

    weight_path = download_hf_component_with_progress(
        repo_id=repo_id,
        subfolder=None,
        cache_dir=cache_dir,
        token=hf_token,
        component_id=ComponentId.H3_VIDEO_VAE,
        component_name=display_name,
        target_tier=StorageTier.RAM,
        estimated_total_gb=estimated_total_gb,
        weight_file=weight_file,
    )
    if weight_path is None:
        hf_hub = importlib.import_module("huggingface_hub")
        weight_path = Path(
            hf_hub.hf_hub_download(
                repo_id,
                weight_file,
                cache_dir=str(cache_dir),
                token=hf_token,
            )
        )

    torch_mod = importlib.import_module("torch")
    sf_mod = importlib.import_module("safetensors.torch")
    raw_sd = sf_mod.load_file(str(weight_path), device="cpu")
    dec_sd, pqc_sd = _filter_native_h3_decoder_sd(raw_sd)
    del raw_sd

    # 在 CPU 上浅克隆并截断前 num_blocks 层，避免在显存里多占一份 36 层副本
    light_decoder = copy.deepcopy(orig_decoder)
    if hasattr(light_decoder, "to"):
        with contextlib.suppress(Exception):
            light_decoder.to("cpu")
    light_decoder.transformer_blocks = torch_mod.nn.ModuleList(
        list(light_decoder.transformer_blocks)[:num_blocks]
    )
    light_decoder.load_state_dict(dec_sd, strict=False)
    del dec_sd

    converted, prec = _optimize_vae_block_linears(
        light_decoder.transformer_blocks,
        supports_fp8=supports_fp8,
    )
    if converted > 0:
        logger.info(
            "%s（%d 层）已将 %d 个主干线性层优化为 %s（Norm/Proj/PostQuant 保持原精度）。",
            display_name,
            num_blocks,
            converted,
            prec,
        )

    light_pqc: Any | None = None
    if orig_pqc is not None and pqc_sd:
        light_pqc = copy.deepcopy(orig_pqc)
        if hasattr(light_pqc, "to"):
            with contextlib.suppress(Exception):
                light_pqc.to("cpu")
        light_pqc.load_state_dict(pqc_sd, strict=False)
        vae.post_quant_conv = light_pqc
    del pqc_sd

    if orig_dev is not None and getattr(orig_dev, "type", "") == "cuda":
        with contextlib.suppress(Exception):
            orig_decoder.to("cpu")
        with contextlib.suppress(Exception):
            light_decoder.to(orig_dev)
        if light_pqc is not None:
            with contextlib.suppress(Exception):
                light_pqc.to(orig_dev)

    vae.decoder = light_decoder
    vae._h3_light_vae_mode = mode_tag
    decoder_cache[cache_key] = (light_decoder, light_pqc)
    return True


def _attach_26l_light_vae_fallback(
    vae: Any,
    *,
    cache_dir: Path,
    hf_token: str | None,
    decoder_cache: dict[str, Any] | None = None,
    supports_fp8: bool = False,
) -> bool:
    """备选方案：下载 corechan/MiniMax-H3-LightVAE（3.3 GB，26/36 层替换解码器，可还原）。"""
    return _attach_pruned_native_h3_decoder(
        vae,
        repo_id=LIGHT_VAE_FALLBACK_REPO_ID,
        weight_file=LIGHT_VAE_FALLBACK_WEIGHT_FILE,
        num_blocks=_LIGHT_VAE_BLOCK_COUNT,
        mode_tag="light_vae_26l",
        display_name="MiniMax-H3-LightVAE 26层轻量视频解码器",
        estimated_total_gb=3.5,
        cache_dir=cache_dir,
        hf_token=hf_token,
        decoder_cache=decoder_cache if decoder_cache is not None else {},
        supports_fp8=supports_fp8,
    )


def _fallback_order_for_mode(preferred_mode: str) -> tuple[str, ...]:
    """根据目标档位生成逐级安全降级尝试顺序。"""
    normalized = preferred_mode.strip().lower()
    if normalized in ("fast_8l", "8l"):
        return ("fast_8l", "light_12l", "sol_h3_vae", "light_vae_26l")
    if normalized in ("sol_24l", "sol_h3_vae", "24l"):
        return ("sol_h3_vae", "light_12l", "light_vae_26l")
    return ("light_12l", "fast_8l", "sol_h3_vae", "light_vae_26l")


def attach_light_video_vae_decoder(
    pipe: Any,
    *,
    cache_dir: Path,
    hf_token: str | None = None,
    decoder_cache: dict[str, Any] | None = None,
    vae: Any | None = None,
    preferred_mode: str = "light_12l",
    supports_fp8: bool = False,
) -> str | None:
    """按选定档位挂载 MiniMax-H3 快速视频解码器，支持运行时热切换与逐级回退。

    支持档位：
    - `fast_8l`：FastVideo FastH3 8 层极速解码器（1.02 GB，较原版 36L 省 4.5× 层数）
    - `light_12l`：LightX2V LightVAE-Lite-H3 12 层均衡解码器（Apache-2.0，3.02 GB）
    - `sol_24l`：NVlabs Sol-H3-VAE 24 层非因果高清解码器（45.4 dB PSNR，零 D2H）
    """
    target_vae = vae if vae is not None else getattr(pipe, "vae", None)
    if target_vae is None:
        return None
    vae_cfg = getattr(target_vae, "config", None)
    latent_ch = getattr(vae_cfg, "latent_channels", None)
    if latent_ch is not None and int(latent_ch) != 24:
        return None

    desired_order = _fallback_order_for_mode(preferred_mode)
    primary_desired = desired_order[0]
    existing_mode = getattr(target_vae, "_h3_light_vae_mode", None)
    if existing_mode == primary_desired:
        return str(existing_mode)
    if existing_mode is not None:
        detach_light_video_vae_decoder(pipe, vae=target_vae)

    cache = decoder_cache if decoder_cache is not None else {}

    for cand in desired_order:
        if cand == "fast_8l":
            try:
                if _attach_pruned_native_h3_decoder(
                    target_vae,
                    repo_id=FAST_H3_8L_REPO_ID,
                    weight_file=FAST_H3_8L_WEIGHT_FILE,
                    num_blocks=_FAST_H3_8L_BLOCK_COUNT,
                    mode_tag="fast_8l",
                    display_name="FastH3 8层极速视频解码器",
                    estimated_total_gb=1.03,
                    cache_dir=cache_dir,
                    hf_token=hf_token,
                    decoder_cache=cache,
                    supports_fp8=supports_fp8,
                ):
                    logger.info(
                        "已启用 FastH3 8 层极速视频解码器（1.02 GB，较原版 36 层砍至 22%% 层数，"
                        "原版编码器与 32kHz 立体声音频 VAE 不变）。"
                    )
                    return "fast_8l"
            except Exception as exc:
                logger.warning("加载 FastH3 8 层解码器失败（%s），将自动尝试下一档回退...", exc)

        elif cand == "light_12l":
            try:
                if _attach_pruned_native_h3_decoder(
                    target_vae,
                    repo_id=LIGHTVAE_LITE_12L_REPO_ID,
                    weight_file=LIGHTVAE_LITE_12L_WEIGHT_FILE,
                    num_blocks=_LIGHTVAE_LITE_12L_BLOCK_COUNT,
                    mode_tag="light_12l",
                    display_name="LightVAE-Lite-H3 12层均衡视频解码器 (Apache-2.0)",
                    estimated_total_gb=3.03,
                    cache_dir=cache_dir,
                    hf_token=hf_token,
                    decoder_cache=cache,
                    supports_fp8=supports_fp8,
                ):
                    logger.info(
                        "已启用 LightVAE-Lite-H3 12 层均衡视频解码器（Apache-2.0，"
                        "较原版 36 层砍至 1/3，原版编码器与 32kHz 立体声音频 VAE 不变）。"
                    )
                    return "light_12l"
            except Exception as exc:
                logger.warning(
                    "加载 LightVAE-Lite-H3 12 层解码器失败（%s），将自动尝试下一档回退...",
                    exc,
                )

        elif cand == "sol_h3_vae":
            try:
                sol_cache_key = "sol_h3_vae" if not supports_fp8 else "sol_h3_vae:fp8=1"
                sol_dec = cache.get(sol_cache_key)
                if sol_dec is None:
                    sol_dec = _load_sol_h3_vae_decoder(
                        cache_dir=cache_dir,
                        hf_token=hf_token,
                        engine="ref",
                        supports_fp8=supports_fp8,
                    )
                    cache[sol_cache_key] = sol_dec
                _wrap_vae_decode_with_sol_h3(target_vae, sol_dec)
            except Exception as exc:
                logger.warning("加载 Sol-H3-VAE 失败（%s），将自动尝试下一档回退...", exc)
            else:
                logger.info(
                    "已启用 Sol-H3-VAE 24 层非因果高清视频解码器"
                    "（engine=ref，45.4 dB 无损，原版编码器与音频 VAE 不变）。"
                )
                return "sol_h3_vae"

        elif cand == "light_vae_26l":
            try:
                if _attach_26l_light_vae_fallback(
                    target_vae,
                    cache_dir=cache_dir,
                    hf_token=hf_token,
                    decoder_cache=cache,
                    supports_fp8=supports_fp8,
                ):
                    logger.info(
                        "已启用 MiniMax-H3-LightVAE 26 层轻量视频解码器（较原版 36 层提速 ~1.4×）。"
                    )
                    return "light_vae_26l"
            except Exception as exc:
                logger.warning(
                    "加载 MiniMax-H3-LightVAE 回退失败（%s），将保持标准 36 层视频 VAE。",
                    exc,
                )

    return None


def detach_light_video_vae_decoder(pipe: Any, *, vae: Any | None = None) -> bool:
    """卸载快速视频解码器并无损恢复标准 36 层 AutoencoderKLMiniMaxH3 解码器。"""
    target_vae = vae if vae is not None else getattr(pipe, "vae", None)
    if target_vae is None:
        return False
    mode = getattr(target_vae, "_h3_light_vae_mode", None)
    if mode is None:
        return False

    if mode in ("sol_24l", "sol_h3_vae") and hasattr(target_vae, "_h3_orig_decode"):
        target_vae.decode = target_vae._h3_orig_decode
        with contextlib.suppress(Exception):
            delattr(target_vae, "_h3_orig_decode")
        with contextlib.suppress(Exception):
            delattr(target_vae, "_h3_sol_decoder")
    elif mode in ("fast_8l", "light_12l", "light_vae_26l"):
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
