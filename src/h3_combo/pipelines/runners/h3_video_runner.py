from __future__ import annotations

import contextlib
import importlib
from pathlib import Path
from typing import Any

from h3_combo.acceleration import (
    apply_offload_engine,
    compute_dynamic_vram_reserve_gb,
    configure_smart_tiled_vae,
)
from h3_combo.catalog import ComponentId, FeatureId
from h3_combo.pipelines.clipproj import is_clipproj_encoder
from h3_combo.pipelines.media_io import (
    align_dimension,
    align_h3_num_frames,
    load_rgb_image,
    mux_video_and_audio_mp4,
    save_thumbnail_webp,
)
from h3_combo.pipelines.prompt_cache import fingerprint_media_paths
from h3_combo.pipelines.runners.context import RunnerContext, RunnerResult
from h3_combo.pipelines.runners.h3_modular import cache_single_phase_encoder
from h3_combo.scheduler.queue import JobStage


def configure_flash_schedulers(pipe: Any) -> None:
    """HyperFlow 已分别偏移音视频 sigma，Diffusers 必须原样采用这两条时间表。"""
    for name in ("scheduler", "audio_scheduler"):
        scheduler = getattr(pipe, name, None)
        if scheduler is None:
            raise RuntimeError(f"HyperFlow Flash 缺少 {name}，请检查 H3 流水线组件。")
        scheduler.register_to_config(shift_provided_sigmas=False)


def run_h3_video(
    engine: Any,
    rc: RunnerContext,
    *,
    snap_flash_steps: Any,
) -> RunnerResult:
    """执行 MiniMax-H3 视频 + 32kHz 立体声音频推理（T2VA / FL2VA / Ref2VA / Viggle）。"""
    assert engine._manager is not None
    ctx = rc.ctx
    is_ref2va = ctx.feature_id in (
        FeatureId.VIDEO_FLASH_REF2VA,
        FeatureId.VIDEO_PRUNED_REF2VA,
        FeatureId.VIDEO_PRO_REF2VA,
        FeatureId.VIDEO_VIGGLE_ANIMATE,
        FeatureId.VIDEO_VIGGLE_REMAKE,
    )
    is_flash_video = ctx.feature_id in (
        FeatureId.VIDEO_FLASH_FL2VA,
        FeatureId.VIDEO_FLASH_REF2VA,
    )
    has_keyframes = bool(ctx.payload.get("first_frame_path") or ctx.payload.get("last_frame_path"))
    workflow = "ref2va" if is_ref2va else ("fl2va" if has_keyframes else "t2va")

    steps = snap_flash_steps(rc.steps) if is_flash_video else rc.steps
    cache_key = f"flash_{workflow}" if is_flash_video else workflow
    rc.report(JobStage.ENCODE, 0, steps, f"正在复用 MiniMax-H3 ({cache_key}) 模块化流水线...")

    pipe = engine._get_or_build_pipeline(
        cache_key=cache_key,
        repo_id="MiniMaxAI/MiniMax-H3",
        workflow=workflow,
        dtype=rc.dtype,
        use_hyperflow_flash_blocks=is_flash_video,
    )

    if ctx.payload.get("upscale_source_video_path"):
        supported = getattr(pipe, "input_names", None) or ()
        if not {"video", "strength"}.issubset(supported):
            raise RuntimeError(
                "当前 H3 流水线不支持源视频和重绘强度，无法精修，已停止以免重新生成。"
            )
    te_entry = engine._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
    vae_entry = engine._manager.get_component_entry(ComponentId.H3_VIDEO_VAE)
    transformer_key = "transformer_ref" if is_ref2va else "transformer"
    effective_loras = list(rc.loras_payload) if rc.loras_payload else []
    if ctx.feature_id == FeatureId.VIDEO_VIGGLE_REMAKE and not any(
        isinstance(x, dict) and x.get("repo_or_path") == "Viggle/Viggle-Remake"
        for x in effective_loras
    ):
        effective_loras.insert(
            0,
            {
                "repo_or_path": "Viggle/Viggle-Remake",
                "weight_name": "lora/edit/pytorch_lora_weights.safetensors",
                "scale": 1.0,
            },
        )

    transformer = rc.transformer
    mounted_loras: list[str] = []
    if not rc.isolate_h3_phases:
        update_map = {transformer_key: transformer}
        if te_entry is not None:
            if hasattr(engine, "_ensure_h3_text_encoder_for_mode"):
                engine._ensure_h3_text_encoder_for_mode(
                    pipe=pipe,
                    te_entry=te_entry,
                    desired_mode=rc.plan.h3_text_encoder_mode,
                    needs_visual_encoder=bool(has_keyframes or is_ref2va),
                    report=rc.report,
                    steps=steps,
                )
            if te_entry.handle is not None:
                if not is_clipproj_encoder(te_entry.handle):
                    engine._ensure_h3_text_encoder_group_offload(te_entry.handle)
                update_map["text_encoder"] = te_entry.handle
        if vae_entry is not None and vae_entry.handle is not None:
            update_map["vae"] = vae_entry.handle
        pipe.update_components(**update_map)
        mounted_loras = engine._apply_loras(pipe, effective_loras)

    width = align_dimension(int(ctx.payload.get("width", 1280)))
    height = align_dimension(int(ctx.payload.get("height", 768)))
    duration_sec = float(ctx.payload.get("duration_sec", 5.0))
    num_frames = align_h3_num_frames(duration_sec)
    generate_audio = bool(ctx.payload.get("generate_audio", True))

    vae_handle = vae_entry.handle if vae_entry is not None else None
    configure_smart_tiled_vae(
        pipe,
        is_video=True,
        width=width,
        height=height,
        duration_sec=duration_sec,
        usable_vram_gb=engine.hardware.usable_vram_gb,
        vae=vae_handle,
    )
    engine._try_enable_light_vae(
        pipe,
        rc.plan.h3_video_vae_mode.value,
        vae=vae_handle,
    )
    if hasattr(ctx, "metrics"):
        ctx.metrics["steps"] = steps
        ctx.metrics["vae"] = getattr(vae_handle, "_h3_light_vae_mode", "stock_36l")
    if not rc.isolate_h3_phases:
        audio_vae = getattr(pipe, "audio_vae", None)
        if audio_vae is not None and hasattr(audio_vae, "set_attention_backend"):
            with contextlib.suppress(Exception):
                audio_vae.set_attention_backend("native")
        vid_reserve_gb = compute_dynamic_vram_reserve_gb(
            is_video=True,
            height=height,
            width=width,
            duration_sec=duration_sec,
            block_chunked=bool(getattr(transformer, "_h3_block_chunk_applied", False)),
        )
        actual_offload = apply_offload_engine(
            pipe,
            transformer,
            rc.plan.offload_engine,
            engine.hardware,
            reserve_vram_gb=vid_reserve_gb,
        )

        if hasattr(ctx, "metrics"):
            ctx.metrics["offload"] = actual_offload

    call_kwargs: dict[str, Any] = {
        "prompt": rc.prompt,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        # MiniMaxH3Scheduler 的终点不执行模型，Turbo 的 4/8 次评估需要 5/9 个网格点。
        "num_inference_steps": steps + int(bool(ctx.payload.get("h3_turbo"))),
        "guidance_scale": rc.guidance_scale,
        "generator": rc.torch_mod.Generator("cuda").manual_seed(rc.seed),
        "callback_on_step_end": engine._build_step_callback(ctx, rc.report, steps, rc.plan_summary),
        "output": ["videos", "audio", "sampling_rate"],
    }
    if rc.negative_prompt and rc.guidance_scale > 1.0 and not rc.spec.is_distilled_flash:
        call_kwargs["negative_prompt"] = rc.negative_prompt

    media_fp_items: list[tuple[str, Path]] = []
    if not is_ref2va:
        first_path = ctx.payload.get("first_frame_path")
        last_path = ctx.payload.get("last_frame_path")
        upscale_vid_path = ctx.payload.get("upscale_source_video_path")
        if first_path:
            fp = Path(first_path)
            call_kwargs["image"] = load_rgb_image(fp)
            media_fp_items.append(("first_frame", fp))
        if last_path:
            lp = Path(last_path)
            call_kwargs["last_image"] = load_rgb_image(lp)
            media_fp_items.append(("last_frame", lp))
        if upscale_vid_path:
            up = Path(upscale_vid_path)
            call_kwargs["video"] = str(upscale_vid_path)
            call_kwargs["strength"] = float(ctx.payload.get("denoise_strength", 0.35))
            media_fp_items.append(("upscale_video", up))
    else:
        ref_mod = importlib.import_module("diffusers.modular_pipelines.minimax_h3")
        references: list[Any] = []
        for idx, img_p in enumerate(ctx.payload.get("reference_image_paths", ())):
            references.append(ref_mod.MiniMaxH3ImageReference.from_file(str(img_p)))
            media_fp_items.append((f"ref_img_{idx}", Path(img_p)))
        for idx, vid_p in enumerate(ctx.payload.get("reference_video_paths", ())):
            references.append(ref_mod.MiniMaxH3VideoReference.from_file(str(vid_p)))
            media_fp_items.append((f"ref_vid_{idx}", Path(vid_p)))
        for idx, aud_p in enumerate(ctx.payload.get("reference_audio_paths", ())):
            references.append(ref_mod.MiniMaxH3AudioReference.from_file(str(aud_p)))
            media_fp_items.append((f"ref_aud_{idx}", Path(aud_p)))
        if references:
            call_kwargs["references"] = references
    visual_fp = (
        fingerprint_media_paths(media_fp_items)
        if media_fp_items and getattr(rc.plan, "enable_prompt_cache", True) and not rc.loras_payload
        else None
    )

    if rc.isolate_h3_phases:
        result, transformer, mounted_loras = engine._run_h3_modular_two_phase(
            pipe=pipe,
            primary_component_id=rc.spec.primary_component,
            primary_entry=rc.primary_entry,
            te_entry=te_entry,
            vae_entry=vae_entry,
            transformer_key=transformer_key,
            call_kwargs=call_kwargs,
            plan=rc.plan,
            effective_loras=effective_loras,
            report=rc.report,
            steps=steps,
            visual_fingerprint=visual_fp,
            creativity=rc.creativity,
            seed=rc.seed,
        )
    else:
        with cache_single_phase_encoder(engine, pipe, rc, call_kwargs, visual_fp):
            result = engine._run_pipe_with_oom_fallback(
                pipe=pipe,
                transformer=transformer,
                call_kwargs=call_kwargs,
                current_offload=rc.plan.offload_engine,
                report=rc.report,
                steps=steps,
                creativity=rc.creativity,
                seed=rc.seed,
            )

    rc.report(JobStage.MUX, steps, steps, "正在将 24fps 视频与 32kHz 立体声音频混流为 MP4...")
    frames = result["videos"][0] if isinstance(result["videos"][0], list) else result["videos"]
    audio_tensor = result.get("audio") if generate_audio else None
    sampling_rate = int(result.get("sampling_rate", 32000))

    out_mp4 = ctx.output_dir / "output.mp4"
    mux_video_and_audio_mp4(
        frames,
        audio_tensor,
        sampling_rate,
        out_mp4,
        fps=24,
        metadata_tag=f"job={ctx.job_id}",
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
        transformer=transformer,
    )
