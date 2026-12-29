from __future__ import annotations

import contextlib
import importlib
import logging
from pathlib import Path
from typing import Any

from h3_combo.acceleration import (
    CacheStrategy,
    OffloadEngine,
    apply_attention_backend,
    apply_cache_and_compile,
    remove_taylor_cache,
    reset_taylor_cache,
)
from h3_combo.catalog import ComponentId, FeatureId, StorageTier
from h3_combo.pipelines.hf_progress import download_hf_component_with_progress
from h3_combo.pipelines.media_io import (
    align_dimension,
    align_wan_num_frames,
    load_rgb_image,
    mux_video_and_audio_mp4,
    save_thumbnail_webp,
)
from h3_combo.pipelines.prompt_cache import PromptEmbeddingCache
from h3_combo.pipelines.quant_loaders import attach_wan_lightning_lora, clear_wan_lightning_lora
from h3_combo.pipelines.runners.context import RunnerContext, RunnerResult
from h3_combo.scheduler.queue import JobStage

logger = logging.getLogger(__name__)

_DEFAULT_WAN_NEG = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def _configure_wan_lightning(
    *,
    engine: Any,
    rc: RunnerContext,
    pipe: Any,
    low_transformer: Any,
    low_cid: ComponentId,
    is_wan_i2v: bool,
) -> tuple[bool, float]:
    """配置 Wan 2.2 Lightning 4 步蒸馏 LoRA（或卸载还原 40 步标准调度）。"""
    engine._flush_cache()
    use_wan_lightning = bool(rc.ctx.payload.get("wan_lightning", False))
    lightning_tag = "i2v_v1" if is_wan_i2v else "t2v_v2"
    guidance_scale = rc.guidance_scale

    if use_wan_lightning and rc.transformer is not None:
        if getattr(rc.transformer, "_wan_lightning_tag", None) != lightning_tag:
            lora_repo = "lightx2v/Wan2.2-Lightning"
            lora_dir = (
                "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
                if is_wan_i2v
                else "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0"
            )
            rc.report(
                JobStage.ENCODE,
                0,
                rc.steps,
                "正在准备 Wan 2.2 Lightning 4 步蒸馏加速 LoRA（首次约 2.4 GB）...",
            )
            high_lora_path = download_hf_component_with_progress(
                repo_id=lora_repo,
                subfolder=None,
                weight_file=f"{lora_dir}/high_noise_model.safetensors",
                cache_dir=engine.settings.cache_dir,
                token=engine.settings.hf_token,
                component_id=rc.spec.primary_component,
                component_name="Wan 2.2 Lightning 高噪 4 步 LoRA",
                target_tier=StorageTier.RAM,
                estimated_total_gb=1.2,
                activity=engine._activity,
            )
            low_lora_path = download_hf_component_with_progress(
                repo_id=lora_repo,
                subfolder=None,
                weight_file=f"{lora_dir}/low_noise_model.safetensors",
                cache_dir=engine.settings.cache_dir,
                token=engine.settings.hf_token,
                component_id=low_cid,
                component_name="Wan 2.2 Lightning 低噪 4 步 LoRA",
                target_tier=StorageTier.RAM,
                estimated_total_gb=1.2,
                activity=engine._activity,
            )
            if high_lora_path is not None and low_lora_path is not None:
                n_hi = n_lo = 0
                try:
                    n_hi = attach_wan_lightning_lora(rc.transformer, high_lora_path)
                    n_lo = attach_wan_lightning_lora(low_transformer, low_lora_path)
                finally:
                    if not n_hi or not n_lo:
                        clear_wan_lightning_lora(rc.transformer)
                        clear_wan_lightning_lora(low_transformer)
                if not n_hi or not n_lo:
                    raise RuntimeError("Lightning 权重未匹配两个 Wan 专家，已停止少步推理。")
                rc.transformer._wan_lightning_tag = lightning_tag
                low_transformer._wan_lightning_tag = lightning_tag
                logger.info(
                    "已启用 Wan 2.2 Lightning 4 步蒸馏加速（高噪 %d 层 / 低噪 %d 层）",
                    n_hi,
                    n_lo,
                )
            else:
                raise RuntimeError("未取得完整的 Wan Lightning 双专家权重。")
        guidance_scale = 1.0
        sched = getattr(pipe, "scheduler", None)
        if sched is not None and hasattr(sched, "config"):
            with contextlib.suppress(Exception):
                sched.config["flow_shift"] = 5.0
    else:
        if (
            rc.transformer is not None
            and getattr(rc.transformer, "_wan_lightning_tag", None) is not None
        ):
            clear_wan_lightning_lora(rc.transformer)
            clear_wan_lightning_lora(low_transformer)
            rc.transformer._wan_lightning_tag = None
            low_transformer._wan_lightning_tag = None
        sched = getattr(pipe, "scheduler", None)
        if sched is not None and hasattr(sched, "config"):
            with contextlib.suppress(Exception):
                sched.config["flow_shift"] = 3.0

    return use_wan_lightning, guidance_scale


def _wrap_t2v_tail_anchor_callback(
    *,
    engine: Any,
    pipe: Any,
    tail_path: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    base_cb: Any,
    torch_mod: Any,
) -> Any:
    """利用因果 3D VAE 将上一段尾帧编码为 z0，在去噪前 85% 步锚定 Rectified Flow 轨迹。"""
    try:
        np_mod = importlib.import_module("numpy")
        pil_mod = importlib.import_module("PIL.Image")
        tail_img = load_rgb_image(Path(tail_path)).resize(
            (width, height), pil_mod.Resampling.LANCZOS
        )
        arr = (np_mod.asarray(tail_img, dtype=np_mod.float32) / 127.5) - 1.0
        frame_t = torch_mod.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        vae_mod = pipe.vae
        orig_vae_dev = next(vae_mod.parameters()).device
        vae_dtype = next(vae_mod.parameters()).dtype
        moved_vae = str(orig_vae_dev) != "cuda" and torch_mod.cuda.is_available()
        if moved_vae:
            vae_mod.to("cuda")
        try:
            with torch_mod.no_grad():
                enc_in = frame_t.to(device=next(vae_mod.parameters()).device, dtype=vae_dtype)
                z0 = vae_mod.encode(enc_in).latent_dist.mode()
                l_mean = torch_mod.tensor(
                    vae_mod.config.latents_mean, device=z0.device, dtype=z0.dtype
                ).view(1, vae_mod.config.z_dim, 1, 1, 1)
                l_std = 1.0 / torch_mod.tensor(
                    vae_mod.config.latents_std, device=z0.device, dtype=z0.dtype
                ).view(1, vae_mod.config.z_dim, 1, 1, 1)
                anchor_z0 = ((z0 - l_mean) * l_std).detach().to("cpu")
        finally:
            if moved_vae:
                vae_mod.to(orig_vae_dev)
                engine._flush_cache()
    except Exception as exc:
        logger.warning("Wan 2.2 T2V 尾帧潜空间锚定编码失败（%s），回退无锚点续写。", exc)
        return base_cb

    anchor_gen = torch_mod.Generator("cpu").manual_seed(seed + 7919)
    anchor_eps = torch_mod.randn(anchor_z0.shape, generator=anchor_gen, dtype=torch_mod.float32)
    anchor_cutoff = max(1, int(steps * 0.85))

    def _wan_t2v_continue_cb(
        pipe_obj: Any,
        step_idx: int,
        timestep: Any,
        callback_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        out_kw: dict[str, Any] = base_cb(pipe_obj, step_idx, timestep, callback_kwargs)
        lat = out_kw.get("latents")
        if (
            lat is not None
            and step_idx < anchor_cutoff
            and lat.ndim == 5
            and lat.shape[1] == anchor_z0.shape[1]
            and lat.shape[3:] == anchor_z0.shape[3:]
        ):
            sigmas = getattr(getattr(pipe_obj, "scheduler", None), "sigmas", None)
            if sigmas is not None and step_idx + 1 < len(sigmas):
                next_sigma = float(sigmas[step_idx + 1])
            else:
                next_sigma = max(0.0, 1.0 - (step_idx + 1) / max(steps, 1))
            z_dev = anchor_z0.to(device=lat.device, dtype=lat.dtype)
            e_dev = anchor_eps.to(device=lat.device, dtype=lat.dtype)
            lat = lat.clone()
            lat[:, :, 0:1, :, :] = (1.0 - next_sigma) * z_dev + next_sigma * e_dev
            out_kw["latents"] = lat
        return out_kw

    return _wan_t2v_continue_cb


def run_wan22_video(engine: Any, rc: RunnerContext) -> RunnerResult:
    """执行 Wan 2.2 A14B 双专家 MoE 视频生成（T2V / I2V · 16fps · Lightning 4 步）。"""
    assert engine._manager is not None
    ctx = rc.ctx
    torch_mod = rc.torch_mod
    is_wan_i2v = ctx.feature_id == FeatureId.VIDEO_WAN22_I2V_A14B
    wan_repo = (
        "Wan-AI/Wan2.2-I2V-A14B-Diffusers" if is_wan_i2v else "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    )
    low_cid = ComponentId.WAN22_I2V_LOW_14B if is_wan_i2v else ComponentId.WAN22_T2V_LOW_14B
    cache_key = "wan22_i2v_a14b" if is_wan_i2v else "wan22_t2v_a14b"
    rc.report(
        JobStage.ENCODE,
        0,
        rc.steps,
        f"正在准备 Wan 2.2 {'I2V' if is_wan_i2v else 'T2V'} A14B 双专家 MoE 流水线...",
    )
    low_entry = engine._manager.get_component_entry(low_cid)
    te_entry = engine._manager.get_component_entry(ComponentId.WAN22_TEXT_ENCODER)
    vae_entry = engine._manager.get_component_entry(ComponentId.WAN22_VAE)
    if low_entry is None or low_entry.handle is None:
        msg = f"Wan 2.2 低噪专家组件 '{low_cid.value}' 未加载，无法执行双专家推理。"
        raise RuntimeError(msg)
    low_transformer = low_entry.handle
    low_attn = apply_attention_backend(low_transformer, rc.plan.attention_backend)
    if hasattr(ctx, "metrics"):
        ctx.metrics["attention_low_noise"] = low_attn

    with engine._pipe_lock:
        pipe = engine._pipe_cache.get(cache_key)
        if pipe is None:
            engine._ensure_ftfy()
            diffusers_mod = importlib.import_module("diffusers")
            pipe_cls_name = "WanImageToVideoPipeline" if is_wan_i2v else "WanPipeline"
            pipe_cls = getattr(diffusers_mod, pipe_cls_name, diffusers_mod.DiffusionPipeline)
            wan_pipe_kwargs: dict[str, Any] = {
                "transformer": rc.transformer,
                "transformer_2": low_transformer,
                "torch_dtype": rc.dtype,
                "cache_dir": str(engine.settings.cache_dir),
                "token": engine.settings.hf_token,
            }
            if te_entry is not None and te_entry.handle is not None:
                wan_pipe_kwargs["text_encoder"] = te_entry.handle
            if vae_entry is not None and vae_entry.handle is not None:
                wan_pipe_kwargs["vae"] = vae_entry.handle
            pipe = pipe_cls.from_pretrained(wan_repo, **wan_pipe_kwargs)
            engine._pipe_cache[cache_key] = pipe

    mounted_loras = engine._apply_loras(pipe, rc.loras_payload)
    use_wan_lightning, guidance_scale = _configure_wan_lightning(
        engine=engine,
        rc=rc,
        pipe=pipe,
        low_transformer=low_transformer,
        low_cid=low_cid,
        is_wan_i2v=is_wan_i2v,
    )

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        with contextlib.suppress(Exception):
            pipe.vae.enable_tiling()

    if (
        rc.plan.cache_strategy in (CacheStrategy.TAYLOR_SEER, CacheStrategy.MAG_CACHE)
        and not use_wan_lightning
        and rc.steps > 12
    ):
        wan_branches = 2 if guidance_scale > 1.0 else 1
        apply_cache_and_compile(
            rc.transformer,
            cache_strategy=rc.plan.cache_strategy,
            cache_threshold=rc.plan.cache_threshold,
            compile_mode=rc.plan.compile_mode.OFF,
        )
        apply_cache_and_compile(
            low_transformer,
            cache_strategy=rc.plan.cache_strategy,
            cache_threshold=rc.plan.cache_threshold,
            compile_mode=rc.plan.compile_mode.OFF,
        )
        reset_taylor_cache(rc.transformer, num_branches=wan_branches)
        reset_taylor_cache(low_transformer, num_branches=wan_branches)
    else:
        remove_taylor_cache(rc.transformer)
        remove_taylor_cache(low_transformer)

    wan_offload = rc.plan.offload_engine
    if engine.hardware.usable_vram_gb < 45.0 or wan_offload != OffloadEngine.NONE_RESIDENT:
        if hasattr(pipe, "enable_model_cpu_offload") and not getattr(
            pipe, "_h3_model_cpu_offload_applied", False
        ):
            pipe.enable_model_cpu_offload()
            pipe._h3_model_cpu_offload_applied = True
        wan_offload = OffloadEngine.DIFFUSERS_AUTO_CPU
    else:
        pipe.to("cuda")

    if hasattr(ctx, "metrics"):
        ctx.metrics["offload"] = wan_offload.value
    width = align_dimension(int(ctx.payload.get("width", 832)), multiple=16)
    height = align_dimension(int(ctx.payload.get("height", 480)), multiple=16)
    duration_sec = float(ctx.payload.get("duration_sec", 5.0))
    num_frames = align_wan_num_frames(duration_sec, fps=16)
    base_step_cb = engine._build_step_callback(ctx, rc.report, rc.steps, rc.plan_summary)
    wan_step_cb: Any = base_step_cb

    t2v_tail_path = ctx.payload.get("first_frame_path") if not is_wan_i2v else None
    if t2v_tail_path and hasattr(pipe, "vae") and pipe.vae is not None:
        wan_step_cb = _wrap_t2v_tail_anchor_callback(
            engine=engine,
            pipe=pipe,
            tail_path=str(t2v_tail_path),
            width=width,
            height=height,
            steps=rc.steps,
            seed=rc.seed,
            base_cb=base_step_cb,
            torch_mod=torch_mod,
        )

    late_cfg_cutoff = (
        int(rc.steps * 0.8)
        if (
            rc.plan.enable_late_cfg_skip
            and not use_wan_lightning
            and rc.steps >= 15
            and guidance_scale > 1.0
        )
        else None
    )
    if late_cfg_cutoff is not None:
        prev_cb = wan_step_cb

        def _wan_late_cfg_cb(
            pipe_obj: Any,
            step_idx: int,
            timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            out_kw: dict[str, Any] = prev_cb(pipe_obj, step_idx, timestep, callback_kwargs)
            if step_idx + 1 == late_cfg_cutoff and hasattr(pipe_obj, "_guidance_scale"):
                pipe_obj._guidance_scale = 1.0
                reset_taylor_cache(rc.transformer, num_branches=1)
                reset_taylor_cache(low_transformer, num_branches=1)
                logger.info(
                    "Wan 2.2 末段 CFG 跳过已生效（第 %d/%d 步起单分支加速）",
                    step_idx + 2,
                    rc.steps,
                )
            return out_kw

        wan_step_cb = _wan_late_cfg_cb

    effective_neg = rc.negative_prompt or _DEFAULT_WAN_NEG
    do_wan_cfg = guidance_scale > 1.0
    wan_kwargs: dict[str, Any] = {
        "prompt": rc.prompt,
        "negative_prompt": effective_neg,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "num_inference_steps": rc.steps,
        "guidance_scale": guidance_scale,
        "guidance_scale_2": guidance_scale,
        "generator": torch_mod.Generator("cuda").manual_seed(rc.seed),
        "output_type": "pil",
        "callback_on_step_end": wan_step_cb,
    }

    if rc.plan.enable_prompt_cache and hasattr(pipe, "encode_prompt"):
        wan_prompt_key = PromptEmbeddingCache.make_key(
            f"wan22:{cache_key}",
            prompt=rc.prompt,
            negative_prompt=effective_neg if do_wan_cfg else "",
            extra={"do_cfg": do_wan_cfg, "dtype": str(rc.dtype)},
        )
        cached_wan = engine._prompt_cache.get(wan_prompt_key)
        if cached_wan is not None:
            exec_dev = getattr(pipe, "_execution_device", torch_mod.device("cuda"))
            wan_kwargs["prompt"] = None
            wan_kwargs["negative_prompt"] = None
            wan_kwargs["prompt_embeds"] = cached_wan["prompt_embeds"].to(
                device=exec_dev, dtype=rc.dtype
            )
            if do_wan_cfg and "negative_prompt_embeds" in cached_wan:
                wan_kwargs["negative_prompt_embeds"] = cached_wan["negative_prompt_embeds"].to(
                    device=exec_dev, dtype=rc.dtype
                )
            logger.info("Wan 2.2 命中提示词 Embedding 缓存，已跳过 11.4GB UMT5-XXL 文本编码。")
        else:
            try:
                exec_dev = getattr(pipe, "_execution_device", torch_mod.device("cuda"))
                with torch_mod.no_grad():
                    pe, npe = pipe.encode_prompt(
                        prompt=rc.prompt,
                        negative_prompt=effective_neg if do_wan_cfg else None,
                        do_classifier_free_guidance=do_wan_cfg,
                        device=exec_dev,
                        dtype=rc.dtype,
                    )
                to_store: dict[str, Any] = {"prompt_embeds": pe}
                if do_wan_cfg and npe is not None:
                    to_store["negative_prompt_embeds"] = npe
                engine._prompt_cache.put(wan_prompt_key, to_store)
                wan_kwargs["prompt"] = None
                wan_kwargs["negative_prompt"] = None
                wan_kwargs["prompt_embeds"] = pe
                if do_wan_cfg and npe is not None:
                    wan_kwargs["negative_prompt_embeds"] = npe
            except Exception as exc:
                logger.debug("Wan 2.2 提示词缓存预编码回退常规路径（%s）", exc)

    if is_wan_i2v:
        first_path = ctx.payload.get("first_frame_path")
        if not first_path:
            raise RuntimeError("Wan 2.2 I2V A14B 缺少首帧图片输入。")
        pil_mod = importlib.import_module("PIL.Image")
        wan_kwargs["image"] = load_rgb_image(Path(first_path)).resize(
            (width, height), pil_mod.Resampling.LANCZOS
        )
        last_path = ctx.payload.get("last_frame_path")
        if last_path:
            wan_kwargs["last_image"] = load_rgb_image(Path(last_path)).resize(
                (width, height), pil_mod.Resampling.LANCZOS
            )

    try:
        wan_out = engine._run_pipe_with_oom_fallback(
            pipe=pipe,
            transformer=rc.transformer,
            call_kwargs=wan_kwargs,
            current_offload=wan_offload,
            report=rc.report,
            steps=rc.steps,
            creativity=rc.creativity,
            seed=rc.seed,
        )
    finally:
        if late_cfg_cutoff is not None and hasattr(pipe, "_guidance_scale"):
            pipe._guidance_scale = guidance_scale

    raw_frames = getattr(wan_out, "frames", wan_out)
    frames = raw_frames[0] if isinstance(raw_frames, (list, tuple)) and raw_frames else []
    rc.report(JobStage.MUX, rc.steps, rc.steps, "正在将 Wan 2.2 16fps 视频帧封装为 MP4...")
    out_mp4 = ctx.output_dir / "output.mp4"
    mux_video_and_audio_mp4(
        frames,
        None,
        32000,
        out_mp4,
        fps=16,
        metadata_tag=f"job={ctx.job_id};model={ctx.feature_id.value}",
    )
    artifacts = [out_mp4]
    if frames:
        out_thumb = ctx.output_dir / "thumb.webp"
        save_thumbnail_webp(frames[0], out_thumb)
        artifacts.append(out_thumb)
    return RunnerResult(
        artifacts=artifacts,
        active_pipe=pipe,
        mounted_loras=mounted_loras,
        transformer=rc.transformer,
    )
