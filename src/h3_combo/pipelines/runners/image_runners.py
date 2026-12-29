from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
from pathlib import Path
from typing import Any

from h3_combo.acceleration import (
    OffloadEngine,
    apply_offload_engine,
    configure_smart_tiled_vae,
)
from h3_combo.catalog import ComponentId, FeatureId
from h3_combo.pipelines.clipproj import is_clipproj_encoder
from h3_combo.pipelines.media_io import align_dimension, load_rgb_image, save_png_with_metadata
from h3_combo.pipelines.prompt_cache import PromptEmbeddingCache, fingerprint_media_paths
from h3_combo.pipelines.prompt_compilers import compile_flux3_layout_prompt, compile_qwen21_prompt
from h3_combo.pipelines.runners.context import RunnerContext, RunnerResult
from h3_combo.scheduler.queue import JobStage

logger = logging.getLogger(__name__)

_QWEN_PROMPT_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024)


def _pad_prompt_embeds_to_bucket(
    embeds: Any,
    mask: Any | None,
    torch_mod: Any,
    *,
    buckets: tuple[int, ...] = _QWEN_PROMPT_BUCKETS,
) -> tuple[Any, Any | None]:
    """将 Qwen-Image 2.1 文本条件右侧零填充到固定分桶长度并同步补零 mask。

    上游 `QwenImage21Transformer2DModel` 原生依据 `encoder_hidden_states_mask` 将右侧
    padding 位置从注意力 key 中屏蔽，因此数学结果与未填充完全等价；同时令不同长度的
    提示词复用同一张 `torch.compile` 计算图，彻底消除新提示词 ~12.5s 二次编译开销。
    """
    if embeds is None or not hasattr(embeds, "ndim") or embeds.ndim != 3:
        return embeds, mask
    batch_size, seq_len, hidden_dim = embeds.shape
    if seq_len <= 0:
        return embeds, mask

    target_len = next((b for b in buckets if b >= seq_len), ((seq_len + 127) // 128) * 128)
    if target_len <= seq_len:
        return embeds, mask

    pad_len = target_len - seq_len
    if mask is not None and (
        not hasattr(mask, "ndim")
        or mask.ndim != 2
        or mask.shape[0] != batch_size
        or mask.shape[1] != seq_len
    ):
        return embeds, mask

    pad_embeds = torch_mod.zeros(
        (batch_size, pad_len, hidden_dim),
        dtype=embeds.dtype,
        device=embeds.device,
    )
    padded_embeds = torch_mod.cat([embeds, pad_embeds], dim=1)

    if mask is None:
        base_mask = torch_mod.ones(
            (batch_size, seq_len),
            dtype=torch_mod.int64,
            device=embeds.device,
        )
    else:
        base_mask = mask
    pad_mask = torch_mod.zeros(
        (batch_size, pad_len),
        dtype=base_mask.dtype,
        device=base_mask.device,
    )
    padded_mask = torch_mod.cat([base_mask, pad_mask], dim=1)
    return padded_embeds, padded_mask


def _stage_module_to_cuda_zero_d2h(mod: Any, target_dev: Any, torch_mod: Any) -> None:
    """将常驻 CPU RAM 的只读模型异步上卡并记录 CPU 影子引用，卸载时免 D2H 拷贝。"""
    if mod is None:
        return
    dev_type = getattr(target_dev, "type", str(target_dev))
    if (
        dev_type != "cuda"
        or not hasattr(mod, "modules")
        or getattr(mod, "_hf_hook", None) is not None
    ):
        if hasattr(mod, "to"):
            mod.to(target_dev)
        return

    shadow_refs: list[tuple[Any, str, bool, Any]] = list(
        getattr(mod, "_h3_zero_d2h_cpu_refs", ()) or ()
    )
    moved_cache: dict[int, Any] = {}
    moved_any = False

    for sub in mod.modules():
        params = getattr(sub, "_parameters", None)
        if isinstance(params, dict):
            for p_name, param in list(params.items()):
                if param is None or getattr(getattr(param, "device", None), "type", "") != "cpu":
                    continue
                shadow_refs.append((sub, p_name, True, param))
                pid = id(param)
                moved = moved_cache.get(pid)
                if moved is None:
                    raw = param.detach().to(device=target_dev, non_blocking=True)
                    moved = (
                        torch_mod.nn.Parameter(raw, requires_grad=False)
                        if isinstance(param, torch_mod.nn.Parameter)
                        and not isinstance(raw, torch_mod.nn.Parameter)
                        else raw
                    )
                    moved_cache[pid] = moved
                params[p_name] = moved
                moved_any = True
        buffers = getattr(sub, "_buffers", None)
        if isinstance(buffers, dict):
            for b_name, buf in list(buffers.items()):
                if buf is None or getattr(getattr(buf, "device", None), "type", "") != "cpu":
                    continue
                shadow_refs.append((sub, b_name, False, buf))
                bid = id(buf)
                moved = moved_cache.get(bid)
                if moved is None:
                    moved = buf.detach().to(device=target_dev, non_blocking=True)
                    moved_cache[bid] = moved
                buffers[b_name] = moved
                moved_any = True

    if moved_any:
        with contextlib.suppress(Exception):
            torch_mod.cuda.synchronize()
    if shadow_refs:
        mod._h3_zero_d2h_cpu_refs = shadow_refs


def _restore_module_to_cpu_zero_d2h(mod: Any, torch_mod: Any) -> None:
    """优先通过只读 CPU 影子引用零写回迁出显存（~0.05s），再清理零星动态 CUDA 缓冲区。"""
    if mod is None:
        return
    shadow_refs: list[tuple[Any, str, bool, Any]] | None = getattr(
        mod, "_h3_zero_d2h_cpu_refs", None
    )
    if shadow_refs:
        for sub, attr_name, is_param, cpu_ref in shadow_refs:
            if is_param:
                sub._parameters[attr_name] = cpu_ref
            else:
                sub._buffers[attr_name] = cpu_ref
        shadow_refs.clear()
        with contextlib.suppress(Exception):
            delattr(mod, "_h3_zero_d2h_cpu_refs")

    # 若前向推理期间动态生成了零星 CUDA 缓冲区（如 RoPE 缓存），仅将它们迁回 CPU
    if hasattr(mod, "modules") and getattr(mod, "_hf_hook", None) is None:
        for sub in mod.modules():
            params = getattr(sub, "_parameters", None)
            if isinstance(params, dict):
                for p_name, param in list(params.items()):
                    if (
                        param is not None
                        and getattr(getattr(param, "device", None), "type", "") == "cuda"
                    ):
                        raw = param.detach().to("cpu")
                        params[p_name] = (
                            torch_mod.nn.Parameter(raw, requires_grad=False)
                            if isinstance(param, torch_mod.nn.Parameter)
                            and not isinstance(raw, torch_mod.nn.Parameter)
                            else raw
                        )
            buffers = getattr(sub, "_buffers", None)
            if isinstance(buffers, dict):
                for b_name, buf in list(buffers.items()):
                    if (
                        buf is not None
                        and getattr(getattr(buf, "device", None), "type", "") == "cuda"
                    ):
                        buffers[b_name] = buf.detach().to("cpu")
    elif hasattr(mod, "to"):
        with contextlib.suppress(Exception):
            mod.to("cpu")

    if torch_mod.cuda.is_available():
        with contextlib.suppress(Exception):
            torch_mod.cuda.empty_cache()


def run_h3_image(engine: Any, rc: RunnerContext) -> RunnerResult:
    """执行 MiniMax-H3-Image 33B 文生图与多图参考编辑。"""
    assert engine._manager is not None
    ctx = rc.ctx
    rc.report(JobStage.ENCODE, 0, rc.steps, "正在复用 MiniMax-H3-Image 模块化流水线...")
    pipe = engine._get_or_build_pipeline(
        cache_key="image",
        repo_id="MiniMaxAI/MiniMax-H3-Image",
        workflow=None,
        dtype=rc.dtype,
    )
    te_entry = engine._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
    vae_entry = engine._manager.get_component_entry(ComponentId.H3_IMAGE_VAE)
    mounted_loras: list[str] = []
    transformer = rc.transformer

    if not rc.isolate_h3_phases:
        update_map: dict[str, Any] = {"transformer": transformer}
        if te_entry is not None:
            if hasattr(engine, "_ensure_h3_text_encoder_for_mode"):
                engine._ensure_h3_text_encoder_for_mode(
                    pipe=pipe,
                    te_entry=te_entry,
                    desired_mode=rc.plan.h3_text_encoder_mode,
                    needs_visual_encoder=bool(
                        ctx.payload.get("reference_image_paths")
                        or ctx.payload.get("mask_image_path")
                    ),
                    report=rc.report,
                    steps=rc.steps,
                )
            if te_entry.handle is not None:
                if not is_clipproj_encoder(te_entry.handle):
                    engine._ensure_h3_text_encoder_group_offload(te_entry.handle)
                update_map["text_encoder"] = te_entry.handle
        if vae_entry is not None and vae_entry.handle is not None:
            update_map["vae"] = vae_entry.handle
        pipe.update_components(**update_map)
        mounted_loras = engine._apply_loras(pipe, rc.loras_payload)

    width = align_dimension(int(ctx.payload.get("width", 1024)))
    height = align_dimension(int(ctx.payload.get("height", 1024)))
    configure_smart_tiled_vae(
        pipe,
        enable_tiled_vae=rc.plan.enable_tiled_vae,
        is_video=False,
        width=width,
        height=height,
        usable_vram_gb=engine.hardware.usable_vram_gb,
        tile_decode_batch_size=8,
        vae=vae_entry.handle if vae_entry is not None else None,
    )
    if not rc.isolate_h3_phases:
        apply_offload_engine(pipe, transformer, rc.plan.offload_engine, engine.hardware)
    call_kwargs: dict[str, Any] = {
        "prompt": rc.prompt,
        "width": width,
        "height": height,
        "min_generation_area": width * height,
        "num_inference_steps": rc.steps,
        "guidance_scale": rc.guidance_scale,
        "generator": rc.torch_mod.Generator("cuda").manual_seed(rc.seed),
        "callback_on_step_end": engine._build_step_callback(
            ctx, rc.report, rc.steps, rc.plan_summary
        ),
        "output": "images",
    }
    if rc.negative_prompt and rc.guidance_scale > 1.0:
        call_kwargs["negative_prompt"] = rc.negative_prompt
    ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
    media_fp_items: list[tuple[str, Path]] = []
    if ref_paths:
        loaded_refs = [load_rgb_image(p) for p in ref_paths]
        call_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs
        for idx, rp in enumerate(ref_paths):
            media_fp_items.append((f"ref_img_{idx}", rp))
    mask_img_path = ctx.payload.get("mask_image_path")
    if mask_img_path:
        mask_p = Path(mask_img_path)
        call_kwargs["mask_image"] = load_rgb_image(mask_p)
        media_fp_items.append(("mask_img", mask_p))
    visual_fp = fingerprint_media_paths(media_fp_items) if media_fp_items else None

    if rc.isolate_h3_phases:
        images, transformer, mounted_loras = engine._run_h3_modular_two_phase(
            pipe=pipe,
            primary_component_id=rc.spec.primary_component,
            primary_entry=rc.primary_entry,
            te_entry=te_entry,
            vae_entry=vae_entry,
            transformer_key="transformer",
            call_kwargs=call_kwargs,
            plan=rc.plan,
            effective_loras=list(rc.loras_payload) if rc.loras_payload else [],
            report=rc.report,
            steps=rc.steps,
            visual_fingerprint=visual_fp,
            creativity=rc.creativity,
            seed=rc.seed,
        )
    else:
        images = engine._run_pipe_with_oom_fallback(
            pipe=pipe,
            transformer=transformer,
            call_kwargs=call_kwargs,
            current_offload=rc.plan.offload_engine,
            report=rc.report,
            steps=rc.steps,
            creativity=rc.creativity,
            seed=rc.seed,
        )
    rc.report(JobStage.DECODE, rc.steps, rc.steps, "正在保存生成的 PNG 图像...")
    out_png = ctx.output_dir / "output.png"
    save_png_with_metadata(images[0], out_png, rc.png_meta)
    return RunnerResult(
        artifacts=[out_png],
        active_pipe=pipe,
        mounted_loras=mounted_loras,
        transformer=transformer,
    )


def run_qwen_image_21(engine: Any, rc: RunnerContext) -> RunnerResult:
    """执行 Qwen-Image 2.1 标准版与 8 步 Turbo 版图像生成与多图修图。"""
    assert engine._manager is not None
    ctx = rc.ctx
    torch_mod = rc.torch_mod
    is_turbo = ctx.feature_id == FeatureId.IMAGE_QWEN_21_TURBO
    qwen_repo = "unsloth/Qwen-Image-2.1-Turbo-FP8" if is_turbo else "unsloth/Qwen-Image-2.1"
    cache_key = "qwen_image_21_turbo" if is_turbo else "qwen_image_21"
    rc.report(JobStage.ENCODE, 0, rc.steps, f"正在准备 {rc.spec.display_name} 推理流水线...")

    with engine._pipe_lock:
        pipe = engine._pipe_cache.get(cache_key)
        if pipe is None:
            engine._ensure_ftfy()
            diffusers_mod = importlib.import_module("diffusers")
            te_entry = engine._manager.get_component_entry(ComponentId.QWEN_IMAGE_21_TEXT_ENCODER)
            vae_entry = engine._manager.get_component_entry(ComponentId.QWEN_IMAGE_21_VAE)
            pipe_kwargs: dict[str, Any] = {
                "transformer": rc.transformer,
                "torch_dtype": rc.dtype,
                "cache_dir": str(engine.settings.cache_dir),
                "token": engine.settings.hf_token,
            }
            if te_entry is not None and te_entry.handle is not None:
                pipe_kwargs["text_encoder"] = te_entry.handle
            if vae_entry is not None and vae_entry.handle is not None:
                pipe_kwargs["vae"] = vae_entry.handle
            pipe_cls = getattr(
                diffusers_mod,
                "QwenImage21Pipeline",
                diffusers_mod.DiffusionPipeline,
            )
            pipe = pipe_cls.from_pretrained(qwen_repo, **pipe_kwargs)
            engine._pipe_cache[cache_key] = pipe

    mounted_loras = engine._apply_loras(pipe, rc.loras_payload)

    width = align_dimension(int(ctx.payload.get("width", 1024)))
    height = align_dimension(int(ctx.payload.get("height", 1024)))
    configure_smart_tiled_vae(
        pipe,
        enable_tiled_vae=rc.plan.enable_tiled_vae,
        is_video=False,
        width=width,
        height=height,
        usable_vram_gb=engine.hardware.usable_vram_gb,
        tile_decode_batch_size=8,
    )

    qwen_offload = rc.plan.offload_engine
    te_staged_to_cpu = False
    if qwen_offload == OffloadEngine.NONE_RESIDENT:
        te_mod = getattr(pipe, "text_encoder", None)
        tr_mod = getattr(pipe, "transformer", None)
        vae_mod = getattr(pipe, "vae", None)
        can_all_resident = engine.hardware.usable_vram_gb >= 32.0
        if can_all_resident and not getattr(pipe, "_h3_model_cpu_offload_applied", False):
            pipe.to("cuda")
            logger.info("Qwen-Image 2.1 全组件已常驻 CUDA 显存（>=32 GB 大显存零换页模式）")
        elif (
            engine.hardware.usable_vram_gb >= 14.0
            and hasattr(pipe, "encode_prompt")
            and not getattr(pipe, "_h3_model_cpu_offload_applied", False)
        ):
            # 22-24 GB 卡（L4 / 4090）：仅让当前 6.8 GB DiT + 0.63 GB VAE 永久常驻 CUDA
            # （保留区域编译 0.8s/步 + 免分块 VAE 解码 14 GB 充裕余量），
            # 将显存里所有其他闲置模型（另一款 Qwen DiT、FLUX.3 Klein、H3 等）迁回 CPU RAM，
            # 杜绝并存模型挤占导致 VAE 解码或 8.8 GB text_encoder 临时上卡触发 OOM。
            keep_cids = {
                rc.spec.primary_component,
                ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
                ComponentId.QWEN_IMAGE_21_VAE,
            }
            for cid in ComponentId:
                if cid in keep_cids:
                    continue
                other_entry = engine._manager.get_component_entry(cid)
                if (
                    other_entry is not None
                    and other_entry.handle is not None
                    and hasattr(other_entry.handle, "to")
                ):
                    with contextlib.suppress(Exception):
                        has_cuda = any(
                            getattr(getattr(p, "device", None), "type", "") == "cuda"
                            for p in other_entry.handle.parameters()
                        )
                        if has_cuda:
                            other_entry.handle.to("cpu")
            if te_mod is not None:
                with contextlib.suppress(Exception):
                    _restore_module_to_cpu_zero_d2h(te_mod, torch_mod)
            if torch_mod.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch_mod.cuda.empty_cache()
            if tr_mod is not None and hasattr(tr_mod, "to"):
                tr_mod.to("cuda")
            if vae_mod is not None and hasattr(vae_mod, "to"):
                vae_mod.to("cuda")
            te_staged_to_cpu = True
            logger.info(
                "Qwen-Image 2.1 已启用 DiT+VAE 常驻显存 / 文本编码器零写回按需上卡模式"
                "（保留区域编译极速去噪并为 VAE 解码预留 ~14 GB 余量）"
            )
        elif hasattr(pipe, "enable_model_cpu_offload"):
            if not getattr(pipe, "_h3_model_cpu_offload_applied", False):
                pipe.enable_model_cpu_offload()
                pipe._h3_model_cpu_offload_applied = True
            qwen_offload = OffloadEngine.DIFFUSERS_AUTO_CPU
    else:
        apply_offload_engine(pipe, rc.transformer, qwen_offload, engine.hardware)

    qwen_prompt = compile_qwen21_prompt(
        rc.prompt,
        transparent_background=bool(ctx.payload.get("transparent_background", False)),
        qwen_layer_mode=str(ctx.payload.get("qwen_layer_mode", "none")),
        poster_text=str(ctx.payload.get("poster_text", "")),
    )
    qwen_kwargs: dict[str, Any] = {
        "prompt": qwen_prompt,
        "width": width,
        "height": height,
        "num_inference_steps": rc.steps,
        "true_cfg_scale": 1.0 if is_turbo else rc.guidance_scale,
        "generator": torch_mod.Generator("cuda").manual_seed(rc.seed),
        "callback_on_step_end": engine._build_step_callback(
            ctx, rc.report, rc.steps, rc.plan_summary
        ),
    }
    if not is_turbo and rc.guidance_scale > 1.0:
        qwen_kwargs["negative_prompt"] = rc.negative_prompt or ""
    ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
    qwen_media_fp_items: list[tuple[str, Path]] = []
    if ref_paths:
        loaded_refs = [load_rgb_image(p) for p in ref_paths]
        qwen_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs
        for idx, rp in enumerate(ref_paths):
            qwen_media_fp_items.append((f"qwen_ref_{idx}", rp))
    mask_img_path = ctx.payload.get("mask_image_path")
    if mask_img_path:
        qwen_kwargs["mask_image"] = load_rgb_image(Path(mask_img_path))

    qwen_visual_fp = fingerprint_media_paths(qwen_media_fp_items) if qwen_media_fp_items else None
    encode_accepts_image = False
    if hasattr(pipe, "encode_prompt"):
        with contextlib.suppress(TypeError, ValueError):
            enc_params = inspect.signature(pipe.encode_prompt).parameters
            encode_accepts_image = "image" in enc_params

    can_preencode_qwen = (
        not mask_img_path
        and hasattr(pipe, "encode_prompt")
        and (not ref_paths or encode_accepts_image)
    )
    if can_preencode_qwen and (rc.plan.enable_prompt_cache or te_staged_to_cpu):
        preencoded = _apply_qwen_prompt_cache(
            engine=engine,
            pipe=pipe,
            cache_key=cache_key,
            qwen_prompt=qwen_prompt,
            qwen_kwargs=qwen_kwargs,
            dtype=rc.dtype,
            torch_mod=torch_mod,
            visual_fingerprint=qwen_visual_fp,
            use_prompt_cache=bool(
                rc.plan.enable_prompt_cache and (not ref_paths or qwen_visual_fp)
            ),
            stage_text_encoder_on_cuda=te_staged_to_cpu,
        )
        if te_staged_to_cpu and not preencoded:
            # 极少数带不支持参数回退常规路径时，临时上卡 text_encoder 并在推理后零写回迁回 CPU
            te_mod_fb = getattr(pipe, "text_encoder", None)
            if te_mod_fb is not None:
                _stage_module_to_cuda_zero_d2h(te_mod_fb, torch_mod.device("cuda"), torch_mod)
            vae_mod_fb = getattr(pipe, "vae", None)
            if vae_mod_fb is not None and hasattr(vae_mod_fb, "enable_tiling"):
                with contextlib.suppress(Exception):
                    vae_mod_fb.enable_tiling()
    elif te_staged_to_cpu:
        te_mod_fb = getattr(pipe, "text_encoder", None)
        if te_mod_fb is not None:
            _stage_module_to_cuda_zero_d2h(te_mod_fb, torch_mod.device("cuda"), torch_mod)
        vae_mod_fb = getattr(pipe, "vae", None)
        if vae_mod_fb is not None and hasattr(vae_mod_fb, "enable_tiling"):
            with contextlib.suppress(Exception):
                vae_mod_fb.enable_tiling()

    try:
        qwen_out = engine._run_pipe_with_oom_fallback(
            pipe=pipe,
            transformer=rc.transformer,
            call_kwargs=qwen_kwargs,
            current_offload=qwen_offload,
            report=rc.report,
            steps=rc.steps,
            creativity=rc.creativity,
            seed=rc.seed,
        )
    finally:
        if te_staged_to_cpu:
            te_mod_end = getattr(pipe, "text_encoder", None)
            if te_mod_end is not None:
                with contextlib.suppress(Exception):
                    _restore_module_to_cpu_zero_d2h(te_mod_end, torch_mod)
    out_images = getattr(qwen_out, "images", qwen_out)
    rc.report(JobStage.DECODE, rc.steps, rc.steps, "正在保存 Qwen-Image 2.1 PNG 图像...")
    out_png = ctx.output_dir / "output.png"
    save_png_with_metadata(out_images[0], out_png, rc.png_meta)
    return RunnerResult(
        artifacts=[out_png],
        active_pipe=pipe,
        mounted_loras=mounted_loras,
        transformer=rc.transformer,
    )


def _apply_qwen_prompt_cache(
    *,
    engine: Any,
    pipe: Any,
    cache_key: str,
    qwen_prompt: str,
    qwen_kwargs: dict[str, Any],
    dtype: Any,
    torch_mod: Any,
    visual_fingerprint: str | None = None,
    use_prompt_cache: bool = True,
    stage_text_encoder_on_cuda: bool = False,
) -> bool:
    cache_extra: dict[str, Any] = {"cfg": qwen_kwargs["true_cfg_scale"], "dtype": str(dtype)}
    if visual_fingerprint:
        cache_extra["visual_fp"] = visual_fingerprint
    qwen_p_key = PromptEmbeddingCache.make_key(
        f"qwen21:{cache_key}",
        prompt=qwen_prompt,
        negative_prompt=str(qwen_kwargs.get("negative_prompt", "")),
        extra=cache_extra,
    )
    cached_q = engine._prompt_cache.get(qwen_p_key) if use_prompt_cache else None
    if cached_q is not None:
        exec_dev = (
            torch_mod.device("cuda")
            if torch_mod.cuda.is_available()
            else getattr(pipe, "_execution_device", torch_mod.device("cpu"))
        )
        qwen_kwargs.pop("prompt", None)
        qwen_kwargs["prompt_embeds"] = cached_q["prompt_embeds"].to(device=exec_dev, dtype=dtype)
        if cached_q.get("prompt_embeds_mask") is not None:
            qwen_kwargs["prompt_embeds_mask"] = cached_q["prompt_embeds_mask"].to(device=exec_dev)
        if "negative_prompt_embeds" in cached_q:
            qwen_kwargs.pop("negative_prompt", None)
            qwen_kwargs["negative_prompt_embeds"] = cached_q["negative_prompt_embeds"].to(
                device=exec_dev, dtype=dtype
            )
            if cached_q.get("negative_prompt_embeds_mask") is not None:
                qwen_kwargs["negative_prompt_embeds_mask"] = cached_q[
                    "negative_prompt_embeds_mask"
                ].to(device=exec_dev)
        logger.info(
            "Qwen-Image 2.1 命中多模态提示词缓存（含参考图=%s），跳过 8.8 GB 文本编码。",
            bool(visual_fingerprint),
        )
        return True

    te_mod = getattr(pipe, "text_encoder", None)
    tr_mod = getattr(pipe, "transformer", None)
    tr_temporarily_offloaded = False
    try:
        exec_dev = (
            torch_mod.device("cuda")
            if torch_mod.cuda.is_available()
            else getattr(pipe, "_execution_device", torch_mod.device("cpu"))
        )
        if stage_text_encoder_on_cuda and te_mod is not None:
            if torch_mod.cuda.is_available():
                with contextlib.suppress(Exception):
                    free_gb = torch_mod.cuda.mem_get_info()[0] / (1024**3)
                    if free_gb < 10.5 and tr_mod is not None and hasattr(tr_mod, "to"):
                        tr_mod.to("cpu")
                        torch_mod.cuda.empty_cache()
                        tr_temporarily_offloaded = True
            _stage_module_to_cuda_zero_d2h(te_mod, exec_dev, torch_mod)
        enc_extra: dict[str, Any] = {}
        if "image" in qwen_kwargs:
            enc_extra["image"] = qwen_kwargs["image"]
        with torch_mod.no_grad():
            enc_pos = pipe.encode_prompt(prompt=qwen_prompt, device=exec_dev, **enc_extra)
        pe, pe_mask = (
            (enc_pos[0], enc_pos[1])
            if isinstance(enc_pos, tuple) and len(enc_pos) >= 2
            else (enc_pos, None)
        )
        if not enc_extra:
            orig_len = int(pe.shape[1]) if hasattr(pe, "shape") and len(pe.shape) >= 2 else 0
            pe, pe_mask = _pad_prompt_embeds_to_bucket(pe, pe_mask, torch_mod)
            new_len = int(pe.shape[1]) if hasattr(pe, "shape") and len(pe.shape) >= 2 else 0
            if new_len > orig_len > 0:
                logger.info(
                    "Qwen-Image 2.1 提示词已固定分桶对齐（tokens %d -> bucket %d，"
                    "避免 torch.compile 变长重编译）",
                    orig_len,
                    new_len,
                )
        store_q: dict[str, Any] = {"prompt_embeds": pe}
        if pe_mask is not None:
            store_q["prompt_embeds_mask"] = pe_mask
        if "negative_prompt" in qwen_kwargs:
            with torch_mod.no_grad():
                enc_neg = pipe.encode_prompt(
                    prompt=str(qwen_kwargs["negative_prompt"]), device=exec_dev, **enc_extra
                )
            npe, npe_mask = (
                (enc_neg[0], enc_neg[1])
                if isinstance(enc_neg, tuple) and len(enc_neg) >= 2
                else (enc_neg, None)
            )
            if not enc_extra:
                npe, npe_mask = _pad_prompt_embeds_to_bucket(npe, npe_mask, torch_mod)
            store_q["negative_prompt_embeds"] = npe
            if npe_mask is not None:
                store_q["negative_prompt_embeds_mask"] = npe_mask
            qwen_kwargs.pop("negative_prompt", None)
            qwen_kwargs["negative_prompt_embeds"] = npe
            if npe_mask is not None:
                qwen_kwargs["negative_prompt_embeds_mask"] = npe_mask
        if use_prompt_cache:
            engine._prompt_cache.put(qwen_p_key, store_q)
        qwen_kwargs.pop("prompt", None)
        qwen_kwargs["prompt_embeds"] = pe
        if pe_mask is not None:
            qwen_kwargs["prompt_embeds_mask"] = pe_mask
    except Exception as exc:
        logger.debug("Qwen-Image 2.1 提示词缓存预编码回退常规路径（%s）", exc)
        return False
    else:
        return True
    finally:
        if stage_text_encoder_on_cuda and te_mod is not None:
            with contextlib.suppress(Exception):
                _restore_module_to_cpu_zero_d2h(te_mod, torch_mod)
        if tr_temporarily_offloaded and tr_mod is not None and hasattr(tr_mod, "to"):
            with contextlib.suppress(Exception):
                tr_mod.to("cuda")


def run_flux3_klein(engine: Any, rc: RunnerContext) -> RunnerResult:
    """执行 FLUX.3 Image Klein（5.6B · 16 步）免门禁模块化图像生成与坐标框编辑。"""
    assert engine._manager is not None
    ctx = rc.ctx
    rc.report(JobStage.ENCODE, 0, rc.steps, "正在复用 FLUX.3 Image Klein 免门禁模块化流水线...")
    flux_repo = "unsloth/flux-3-image-klein-FP8"
    engine._log_memory_checkpoint("FLUX.3 Klein 推理开始")

    with engine._pipe_lock:
        pipe = engine._pipe_cache.get("flux3_klein")
        if pipe is None:
            diffusers_mod = importlib.import_module("diffusers")
            transformers_mod = importlib.import_module("transformers")
            components_manager = diffusers_mod.ComponentsManager()
            if engine.hardware.usable_vram_gb < 16.0:
                components_manager.enable_auto_cpu_offload(device="cuda")
            logger.info("FLUX.3 Klein：正在初始化免门禁 ModularPipeline 骨架...")
            pipe = diffusers_mod.ModularPipeline.from_pretrained(
                flux_repo,
                components_manager=components_manager,
                cache_dir=str(engine.settings.cache_dir),
                token=engine.settings.hf_token,
                trust_remote_code=True,
            )
            for blocks_attr in ("blocks", "_blocks"):
                blocks_obj = getattr(pipe, blocks_attr, None)
                sub_blocks = getattr(blocks_obj, "sub_blocks", None)
                if sub_blocks is not None and hasattr(sub_blocks, "pop"):
                    sub_blocks.pop("prompt_upsampler", None)
            config_only_names = [
                name
                for name in ("scheduler", "image_processor")
                if name in (getattr(pipe, "component_names", None) or ())
            ]
            if config_only_names:
                logger.info(
                    "FLUX.3 Klein：本地构造轻量配置组件 %s",
                    ", ".join(config_only_names),
                )
                pipe.load_components(names=config_only_names)
            logger.info("FLUX.3 Klein：正在从免门禁仓库加载 AutoProcessor...")
            proc = transformers_mod.AutoProcessor.from_pretrained(
                flux_repo,
                subfolder="text_encoder",
                cache_dir=str(engine.settings.cache_dir),
                token=engine.settings.hf_token,
            )
            pipe.update_components(tokenizer=proc)
            engine._pipe_cache["flux3_klein"] = pipe

    te_entry = engine._manager.get_component_entry(ComponentId.FLUX3_KLEIN_TEXT_ENCODER)
    vae_entry = engine._manager.get_component_entry(ComponentId.FLUX3_KLEIN_VAE)
    flux_update: dict[str, Any] = {"transformer": rc.transformer}
    if te_entry is not None and te_entry.handle is not None:
        flux_update["text_encoder"] = te_entry.handle
    if vae_entry is not None and vae_entry.handle is not None:
        flux_update["vae"] = vae_entry.handle
    logger.info("FLUX.3 Klein：正在注入组件 %s", ", ".join(flux_update.keys()))
    pipe.update_components(**flux_update)
    mounted_loras = engine._apply_loras(pipe, rc.loras_payload)

    width = align_dimension(int(ctx.payload.get("width", 1024)))
    height = align_dimension(int(ctx.payload.get("height", 1024)))
    configure_smart_tiled_vae(
        pipe,
        enable_tiled_vae=rc.plan.enable_tiled_vae,
        is_video=False,
        width=width,
        height=height,
        usable_vram_gb=engine.hardware.usable_vram_gb,
        tile_decode_batch_size=8,
        vae=vae_entry.handle if vae_entry is not None else None,
    )

    flux_offload = rc.plan.offload_engine
    if flux_offload == OffloadEngine.NONE_RESIDENT and engine.hardware.usable_vram_gb >= 16.0:
        for comp_name in ("text_encoder", "transformer", "vae"):
            comp_obj = getattr(pipe, comp_name, None)
            if comp_obj is not None and hasattr(comp_obj, "to"):
                comp_obj.to("cuda")
    elif (
        flux_offload == OffloadEngine.NONE_RESIDENT
        and getattr(pipe, "components_manager", None) is not None
    ):
        flux_offload = OffloadEngine.DIFFUSERS_AUTO_CPU
    else:
        apply_offload_engine(pipe, rc.transformer, flux_offload, engine.hardware)

    bboxes = ctx.payload.get("bounding_boxes", ())
    flux_prompt = compile_flux3_layout_prompt(rc.prompt, bboxes)
    flux_kwargs: dict[str, Any] = {
        "prompt": flux_prompt,
        "width": width,
        "height": height,
        "num_inference_steps": rc.steps,
        "generator": rc.torch_mod.Generator("cuda").manual_seed(rc.seed),
        "callback_on_step_end": engine._build_step_callback(
            ctx, rc.report, rc.steps, rc.plan_summary
        ),
        "output": "images",
    }
    ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
    if ref_paths:
        loaded_refs = [load_rgb_image(p) for p in ref_paths]
        flux_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs

    engine._log_memory_checkpoint("FLUX.3 Klein 开始前向推理")
    flux_images = engine._run_pipe_with_oom_fallback(
        pipe=pipe,
        transformer=rc.transformer,
        call_kwargs=flux_kwargs,
        current_offload=flux_offload,
        report=rc.report,
        steps=rc.steps,
        creativity=rc.creativity,
        seed=rc.seed,
    )
    rc.report(JobStage.DECODE, rc.steps, rc.steps, "正在保存 FLUX.3 Image Klein PNG 图像...")
    out_png = ctx.output_dir / "output.png"
    save_png_with_metadata(flux_images[0], out_png, rc.png_meta)
    return RunnerResult(
        artifacts=[out_png],
        active_pipe=pipe,
        mounted_loras=mounted_loras,
        transformer=rc.transformer,
    )
