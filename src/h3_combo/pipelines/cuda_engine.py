from __future__ import annotations

import contextlib
import gc
import importlib
import logging
import threading
from pathlib import Path
from typing import Any

from h3_combo.acceleration import (
    AccelerationConfig,
    OffloadEngine,
    apply_attention_backend,
    apply_cache_and_compile,
    apply_offload_engine,
    build_quantization_config,
    configure_cuda_global_flags,
    resolve_acceleration_plan,
)
from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    FeatureId,
    QuantMode,
    StorageTier,
)
from h3_combo.config import AppSettings, HardwareProfile
from h3_combo.pipelines.hf_progress import make_hf_tqdm_class
from h3_combo.pipelines.media_io import (
    align_dimension,
    align_h3_num_frames,
    load_rgb_image,
    mux_video_and_audio_mp4,
    save_thumbnail_webp,
)
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker
from h3_combo.scheduler.manager import ModelManager
from h3_combo.scheduler.queue import JobContext, JobStage, ProgressReporter

logger = logging.getLogger(__name__)


def build_rule_enhanced_prompt(prompt: str, mode: str, language: str = "auto") -> str:
    """在 PE 模型未载入或 Mock 模式下，按 H3 最佳实践生成结构化电影级扩写提示词。"""
    cleaned = prompt.strip()
    if not cleaned:
        return ""
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in cleaned)
    use_zh = language == "zh" or (language == "auto" and has_cjk)

    if mode == "image_edit":
        if use_zh:
            return (
                f"{cleaned}。保持原图主体身份、面部结构与关键构图一致，"
                "边缘融合自然无痕迹，全局光影与材质反射协调统一，超清细节。"
            )
        return (
            f"{cleaned}. Preserve subject identity, composition, and natural "
            "edge blending with consistent lighting, realistic textures, ultra-detailed."
        )
    if mode == "video_edit":
        if use_zh:
            return (
                f"{cleaned}。保持参考主体外观与动作连贯，电影级稳定运镜与自然景深过渡，"
                "同步匹配真实环境立体声与清晰声画对齐。"
            )
        return (
            f"{cleaned}. Maintain consistent subject identity and fluid motion, "
            "cinematic camera movement, natural depth of field, synchronized stereo ambience."
        )
    if mode == "video_gen":
        if use_zh:
            return (
                f"{cleaned}。电影级 24fps 实拍质感，缓慢平稳推进运镜，体积光与细腻皮肤/材质细节，"
                "自然物理动态，同步呈现层次丰富的 32kHz 立体声环境音效。"
            )
        return (
            f"{cleaned}. Cinematic 24fps film look, smooth camera tracking, "
            "volumetric lighting, realistic physics and micro-textures, "
            "rich synchronized 32kHz stereo ambient audio."
        )
    if use_zh:
        return (
            f"{cleaned}。电影级商业摄影质感，柔和主光与立体轮廓光，构图平衡，"
            "超高分辨率细腻材质纹理，自然景深与真实色彩层次。"
        )
    return (
        f"{cleaned}. Editorial photography, balanced composition, soft key light "
        "with subtle rim lighting, crisp micro-textures, natural depth of field, rich color."
    )


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """判断异常是否属于 PyTorch CUDA 显存不足（OutOfMemoryError）。"""
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "out of memory" in msg


def _flush_cuda_cache() -> None:
    """安全释放 Python 循环引用并归还 PyTorch CUDA 空闲显存缓存。"""
    gc.collect()
    try:
        torch_mod = importlib.import_module("torch")
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except ImportError:
        pass


class H3CudaEngine:
    """真实 CUDA 推理引擎，覆盖 MiniMax-H3 视频、HyperFlow H3 Flash 与 H3-Image 全家桶。"""

    def __init__(
        self,
        hardware: HardwareProfile,
        settings: AppSettings,
        manager: ModelManager | None = None,
        activity: ServerActivityTracker | None = None,
    ) -> None:
        self.hardware = hardware
        self.settings = settings
        self._manager = manager
        self._activity = activity
        self._compiled_ids: set[ComponentId] = set()
        self._pipe_cache: dict[str, Any] = {}
        self._pipe_lock = threading.RLock()

    def attach_manager(self, manager: ModelManager) -> None:
        self._manager = manager

    def clear_pipeline_cache(self) -> None:
        """清空缓存的 ModularPipeline 轻量骨架（组件全部卸载时可调用）。"""
        with self._pipe_lock:
            self._pipe_cache.clear()

    def _get_or_build_pipeline(
        self,
        *,
        cache_key: str,
        repo_id: str,
        workflow: str | None,
        dtype: Any,
    ) -> Any:
        """按任务类型复用 ModularPipeline 骨架，避免每次推理重复初始化与重复加载权重。"""
        with self._pipe_lock:
            cached = self._pipe_cache.get(cache_key)
            if cached is not None:
                return cached

            diffusers_mod = importlib.import_module("diffusers")
            components_manager = diffusers_mod.ComponentsManager()
            components_manager.enable_auto_cpu_offload(device="cuda")
            from_kwargs: dict[str, Any] = {
                "components_manager": components_manager,
                "cache_dir": str(self.settings.cache_dir),
                "token": self.settings.hf_token,
                "trust_remote_code": True,
            }
            if workflow is not None:
                from_kwargs["workflow"] = workflow

            pipe = diffusers_mod.ModularPipeline.from_pretrained(repo_id, **from_kwargs)
            # 仅拉取轻量骨架组件（如 tokenizer/scheduler），重权重由 ModelManager 注入
            try:
                component_names = getattr(pipe, "component_names", None)
                heavy_names = {"transformer", "text_encoder", "vae"}
                if isinstance(component_names, (list, tuple, set)):
                    light_names = [n for n in component_names if n not in heavy_names]
                    if light_names:
                        pipe.load_components(names=light_names, dtype=dtype)
                    else:
                        pipe.load_components(dtype=dtype)
                else:
                    pipe.load_components(dtype=dtype)
            except TypeError:
                pipe.load_components(dtype=dtype)

            self._pipe_cache[cache_key] = pipe
            return pipe

    def _pin_module_cpu_memory(self, handle: Any) -> None:
        """尝试将处于 RAM 热待命的权重张量锁页（pin_memory），加速 PCIe 传输。"""
        if not self.hardware.cuda_available or handle is None:
            return
        if not hasattr(handle, "parameters"):
            return
        try:
            for param in handle.parameters():
                dev = getattr(param, "device", None)
                if dev is not None and dev.type == "cpu" and not param.is_pinned():
                    param.data = param.data.pin_memory()
        except Exception as exc:
            logger.debug("锁页内存（pin_memory）跳过：%s", exc)

    def _apply_loras(self, pipe: Any, loras: Any) -> list[str]:
        """按任务请求动态挂载 LoRA 权重（支持 HF 仓库或本地 .safetensors），返回已挂适配器名。"""
        if not loras or not hasattr(pipe, "load_lora_weights"):
            return []
        adapter_names: list[str] = []
        adapter_weights: list[float] = []
        for idx, item in enumerate(loras):
            if not isinstance(item, dict):
                continue
            repo_or_path = str(item.get("repo_or_path", "")).strip()
            if not repo_or_path:
                continue
            weight_name = item.get("weight_name")
            scale = float(item.get("scale", 0.8))
            adapter_name = f"h3_lora_{idx}"
            load_kwargs: dict[str, Any] = {
                "adapter_name": adapter_name,
                "cache_dir": str(self.settings.cache_dir),
                "token": self.settings.hf_token,
            }
            if weight_name:
                load_kwargs["weight_name"] = str(weight_name)
            try:
                pipe.load_lora_weights(repo_or_path, **load_kwargs)
                adapter_names.append(adapter_name)
                adapter_weights.append(scale)
            except Exception as exc:
                logger.warning(
                    "LoRA '%s' 加载失败（%s），将跳过该插件继续推理。", repo_or_path, exc
                )
        if adapter_names and hasattr(pipe, "set_adapters"):
            with contextlib.suppress(Exception):
                pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        return adapter_names

    def _unload_loras(self, pipe: Any, adapter_names: list[str]) -> None:
        """推理结束后卸载动态 LoRA，保证后续任务的底座权重干净无污染。"""
        if not adapter_names or pipe is None:
            return
        if hasattr(pipe, "unload_lora_weights"):
            with contextlib.suppress(Exception):
                pipe.unload_lora_weights()

    def _try_enable_light_vae(self, pipe: Any, use_light_vae: bool) -> bool:
        """若用户开启 LightVAE 极速解码，尝试启用轻量解码钩子；不可用时安全回退标准 VAE。"""
        if not use_light_vae or pipe is None or not hasattr(pipe, "vae"):
            return False
        vae = pipe.vae
        if hasattr(vae, "enable_light_decode"):
            with contextlib.suppress(Exception):
                vae.enable_light_decode()
                return True
        if hasattr(vae, "enable_slicing"):
            with contextlib.suppress(Exception):
                vae.enable_slicing()
                return True
        logger.info("当前视频 VAE 未暴露 LightVAE 专用接口，已自动保持标准 VAE 解码。")
        return False

    def load_component(
        self,
        component_id: ComponentId,
        tier: StorageTier,
        quant_mode: QuantMode,
    ) -> Any:
        """从 Hugging Face Hub 加载单个 H3 组件权重并放置到指定存储层级。"""
        torch_mod = importlib.import_module("torch")
        diffusers_mod = importlib.import_module("diffusers")
        spec = COMPONENTS[component_id]

        common_kwargs: dict[str, Any] = {
            "cache_dir": str(self.settings.cache_dir),
            "token": self.settings.hf_token,
        }
        q_cfg = build_quantization_config(quant_mode, self.hardware)
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16

        logger.info(
            "正在加载组件 %s（仓库=%s，子目录=%s，层级=%s，量化=%s）",
            component_id.value,
            spec.repo_id,
            spec.subfolder,
            tier.value,
            quant_mode.value,
        )

        # 步骤 1：预拉取对应组件子目录并实时汇报 Hugging Face 下载进度（GB / % / MB/s）
        if self._activity is not None:
            try:
                hf_hub = importlib.import_module("huggingface_hub")
                tqdm_cls = make_hf_tqdm_class(
                    activity=self._activity,
                    component_id=component_id,
                    component_name=spec.display_name,
                    target_tier=tier,
                )
                allow_patterns = [f"{spec.subfolder}/*"] if spec.subfolder else None
                hf_hub.snapshot_download(
                    repo_id=spec.repo_id,
                    allow_patterns=allow_patterns,
                    cache_dir=str(self.settings.cache_dir),
                    token=self.settings.hf_token,
                    tqdm_class=tqdm_cls,
                )
            except Exception as exc:
                logger.warning("预下载进度捕获跳过（%s），将由 Diffusers 直接加载。", exc)

            self._activity.update_loader(
                phase=ActivityPhase.LOADING,
                component_id=component_id,
                component_name=spec.display_name,
                target_tier=tier,
                progress=0.85,
                message=f"正在量化并载入权重到 {tier.value}：{spec.display_name}",
            )

        if component_id in (ComponentId.H3_FLASH_FL2VA_14B, ComponentId.H3_FLASH_REF2VA_14B):
            model = diffusers_mod.AutoModel.from_pretrained(
                spec.repo_id,
                subfolder=spec.subfolder,
                trust_remote_code=True,
                torch_dtype=dtype,
                **common_kwargs,
            )
        elif component_id == ComponentId.H3_TEXT_ENCODER:
            transformers_mod = importlib.import_module("transformers")
            te_kwargs: dict[str, Any] = {
                "subfolder": spec.subfolder,
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if q_cfg is not None:
                te_kwargs["quantization_config"] = q_cfg
            model = transformers_mod.AutoModel.from_pretrained(spec.repo_id, **te_kwargs)
        else:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if spec.subfolder:
                load_kwargs["subfolder"] = spec.subfolder
            if q_cfg is not None and component_id in (
                ComponentId.H3_IMAGE_DIT_33B,
                ComponentId.H3_PRO_FL2VA_33B,
                ComponentId.H3_PRO_REF2VA_33B,
                ComponentId.H3_PRUNED_FL2VA_20B,
                ComponentId.H3_PRUNED_REF2VA_20B,
                ComponentId.H3_VIGGLE_ANIMATE_20B,
                ComponentId.H3_VIGGLE_REMAKE_20B,
            ):
                load_kwargs["quantization_config"] = q_cfg
            if component_id in (
                ComponentId.H3_CONTROLNET_UNION_VIDEO,
                ComponentId.H3_CONTROLNET_UNION_IMAGE,
            ):
                load_kwargs["trust_remote_code"] = True
            model = diffusers_mod.AutoModel.from_pretrained(spec.repo_id, **load_kwargs)

        return self.move_component(component_id, model, tier)

    def move_component(
        self,
        component_id: ComponentId,
        handle: Any,
        target_tier: StorageTier,
    ) -> Any:
        """在 CUDA 显存与主机锁页内存之间迁移已加载的模型权重。"""
        del component_id
        if handle is None or not hasattr(handle, "to"):
            return handle
        if target_tier == StorageTier.VRAM:
            return handle.to("cuda")
        if target_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM):
            moved = handle.to("cpu")
            self._pin_module_cpu_memory(moved)
            _flush_cuda_cache()
            return moved
        return handle

    def unload_component(self, component_id: ComponentId, handle: Any) -> None:
        """销毁模型对象引用并立即归还 CUDA 显存缓存。"""
        self._compiled_ids.discard(component_id)
        del handle
        _flush_cuda_cache()

    def _build_step_callback(
        self,
        ctx: JobContext,
        report: ProgressReporter,
        total_steps: int,
        plan_summary: str,
    ) -> Any:
        def _callback(
            _pipe: Any,
            step_idx: int,
            _timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            if ctx.cancel_event.is_set():
                msg = "任务已被用户取消。"
                raise RuntimeError(msg)
            report(
                JobStage.DENOISE,
                step_idx + 1,
                total_steps,
                f"正在去噪 {step_idx + 1}/{total_steps} 步（{plan_summary}）",
            )
            return callback_kwargs

        return _callback

    def _run_pipe_with_oom_fallback(
        self,
        *,
        pipe: Any,
        transformer: Any,
        call_kwargs: dict[str, Any],
        current_offload: OffloadEngine,
        report: ProgressReporter,
        steps: int,
    ) -> Any:
        """执行推理，若常驻 VRAM 模式发生 CUDA OOM，自动清理碎片并降级异步换页重试一次。"""
        try:
            return pipe(**call_kwargs)
        except Exception as exc:
            if not _is_cuda_oom_error(exc):
                raise
            if current_offload in (
                OffloadEngine.DIFFUSERS_GROUP_STREAM,
                OffloadEngine.DIFFUSERS_AUTO_CPU,
            ):
                _flush_cuda_cache()
                raise

            logger.warning("检测到 CUDA OOM，正在清理显存碎片并降级异步换页重试一次：%s", exc)
            _flush_cuda_cache()
            report(
                JobStage.ENCODE,
                0,
                steps,
                "检测到显存峰值溢出，已自动切换异步换页（Group Offload）安全重试...",
            )
            apply_offload_engine(
                pipe,
                transformer,
                OffloadEngine.DIFFUSERS_GROUP_STREAM,
                self.hardware,
            )
            return pipe(**call_kwargs)

    def execute(
        self,
        ctx: JobContext,
        report: ProgressReporter,
        accel_config: AccelerationConfig,
    ) -> list[Path]:
        """通过缓存的 ModularPipeline 与预编译 CUDA 加速核执行 H3 图像或视频任务。"""
        if self._manager is None:
            msg = "H3CudaEngine 尚未绑定 ModelManager。"
            raise RuntimeError(msg)

        torch_mod = importlib.import_module("torch")

        spec = FEATURES[ctx.feature_id]
        plan = resolve_acceleration_plan(
            accel_config,
            self.hardware,
            is_distilled_flash=spec.is_distilled_flash,
            execution_tier=ctx.execution_tier,
        )
        configure_cuda_global_flags(plan.enable_tf32)

        primary_entry = self._manager.get_component_entry(spec.primary_component)
        if primary_entry is None or primary_entry.handle is None:
            msg = f"主干组件 '{spec.primary_component.value}' 尚未加载。"
            raise RuntimeError(msg)

        transformer = primary_entry.handle
        attn_active = apply_attention_backend(transformer, plan.attention_backend)
        if spec.primary_component not in self._compiled_ids:
            transformer, _ = apply_cache_and_compile(
                transformer,
                cache_strategy=plan.cache_strategy,
                cache_threshold=plan.cache_threshold,
                compile_mode=plan.compile_mode,
            )
            if plan.compile_mode.value != "off":
                self._compiled_ids.add(spec.primary_component)
                primary_entry.handle = transformer

        steps = int(ctx.payload.get("steps", spec.default_steps))
        guidance_scale = float(ctx.payload.get("guidance_scale", spec.default_guidance_scale))
        seed = int(ctx.payload.get("seed", 42))
        prompt = str(ctx.payload.get("prompt", ""))
        negative_prompt = str(ctx.payload.get("negative_prompt", "")).strip()
        loras_payload = ctx.payload.get("loras", ())
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16
        plan_summary = f"attn={attn_active}, offload={plan.offload_engine.value}"
        active_pipe: Any = None
        mounted_loras: list[str] = []

        try:
            # 图像生成、多图参考编辑与 ControlNet 控图（MiniMax-H3-Image）
            if ctx.feature_id in (
                FeatureId.IMAGE_T2I,
                FeatureId.IMAGE_EDIT,
                FeatureId.IMAGE_CONTROLNET,
            ):
                report(JobStage.ENCODE, 0, steps, "正在复用 MiniMax-H3-Image 模块化流水线...")
                pipe = self._get_or_build_pipeline(
                    cache_key="image",
                    repo_id="MiniMaxAI/MiniMax-H3-Image",
                    workflow=None,
                    dtype=dtype,
                )
                active_pipe = pipe

                te_entry = self._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
                vae_entry = self._manager.get_component_entry(ComponentId.H3_IMAGE_VAE)
                cn_img_entry = (
                    self._manager.get_component_entry(ComponentId.H3_CONTROLNET_UNION_IMAGE)
                    if spec.uses_controlnet
                    else None
                )
                update_map: dict[str, Any] = {"transformer": transformer}
                if te_entry is not None and te_entry.handle is not None:
                    update_map["text_encoder"] = te_entry.handle
                if vae_entry is not None and vae_entry.handle is not None:
                    update_map["vae"] = vae_entry.handle
                if cn_img_entry is not None and cn_img_entry.handle is not None:
                    update_map["controlnet"] = cn_img_entry.handle
                pipe.update_components(**update_map)
                mounted_loras = self._apply_loras(pipe, loras_payload)

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    pipe.vae.enable_tiling()
                apply_offload_engine(pipe, transformer, plan.offload_engine, self.hardware)

                width = align_dimension(int(ctx.payload.get("width", 1024)))
                height = align_dimension(int(ctx.payload.get("height", 1024)))
                call_kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance_scale,
                    "generator": torch_mod.Generator("cuda").manual_seed(seed),
                    "callback_on_step_end": self._build_step_callback(
                        ctx, report, steps, plan_summary
                    ),
                    "output": "images",
                }
                if negative_prompt and guidance_scale > 1.0:
                    call_kwargs["negative_prompt"] = negative_prompt
                ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
                if ref_paths:
                    loaded_refs = [load_rgb_image(p) for p in ref_paths]
                    call_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs
                control_img_path = ctx.payload.get("control_image_path")
                if spec.uses_controlnet and control_img_path:
                    call_kwargs["control_image"] = load_rgb_image(Path(control_img_path))
                    call_kwargs["control_mode"] = str(ctx.payload.get("control_mode", "canny"))
                    call_kwargs["controlnet_conditioning_scale"] = float(
                        ctx.payload.get("control_scale", 0.8)
                    )
                mask_img_path = ctx.payload.get("mask_image_path")
                if mask_img_path:
                    call_kwargs["mask_image"] = load_rgb_image(Path(mask_img_path))

                images = self._run_pipe_with_oom_fallback(
                    pipe=pipe,
                    transformer=transformer,
                    call_kwargs=call_kwargs,
                    current_offload=plan.offload_engine,
                    report=report,
                    steps=steps,
                )
                report(JobStage.DECODE, steps, steps, "正在保存生成的 PNG 图像...")
                out_png = ctx.output_dir / "output.png"
                images[0].save(out_png, format="PNG")
                return [out_png]

            # 视频 + 原生立体声音频生成、ControlNet 控镜头、Ref2VA 与 Viggle 换角/重拍
            is_ref2va = ctx.feature_id in (
                FeatureId.VIDEO_FLASH_REF2VA,
                FeatureId.VIDEO_PRUNED_REF2VA,
                FeatureId.VIDEO_PRO_REF2VA,
                FeatureId.VIDEO_VIGGLE_ANIMATE,
                FeatureId.VIDEO_VIGGLE_REMAKE,
            )
            workflow = "ref2va" if is_ref2va else "fl2va"
            report(JobStage.ENCODE, 0, steps, f"正在复用 MiniMax-H3 ({workflow}) 模块化流水线...")

            pipe = self._get_or_build_pipeline(
                cache_key=workflow,
                repo_id="MiniMaxAI/MiniMax-H3",
                workflow=workflow,
                dtype=dtype,
            )
            active_pipe = pipe

            te_entry = self._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
            vae_entry = self._manager.get_component_entry(ComponentId.H3_VIDEO_VAE)
            cn_vid_entry = (
                self._manager.get_component_entry(ComponentId.H3_CONTROLNET_UNION_VIDEO)
                if spec.uses_controlnet
                else None
            )
            update_map = {"transformer": transformer}
            if te_entry is not None and te_entry.handle is not None:
                update_map["text_encoder"] = te_entry.handle
            if vae_entry is not None and vae_entry.handle is not None:
                update_map["vae"] = vae_entry.handle
            if cn_vid_entry is not None and cn_vid_entry.handle is not None:
                update_map["controlnet"] = cn_vid_entry.handle
            pipe.update_components(**update_map)
            mounted_loras = self._apply_loras(pipe, loras_payload)

            if (
                plan.enable_tiled_vae
                and hasattr(pipe, "vae")
                and hasattr(pipe.vae, "enable_tiling")
            ):
                pipe.vae.enable_tiling()
            self._try_enable_light_vae(pipe, plan.use_light_vae)
            apply_offload_engine(pipe, transformer, plan.offload_engine, self.hardware)

            width = align_dimension(int(ctx.payload.get("width", 1280)))
            height = align_dimension(int(ctx.payload.get("height", 768)))
            duration_sec = float(ctx.payload.get("duration_sec", 5.0))
            num_frames = align_h3_num_frames(duration_sec)
            generate_audio = bool(ctx.payload.get("generate_audio", True))

            call_kwargs = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale,
                "generator": torch_mod.Generator("cuda").manual_seed(seed),
                "callback_on_step_end": self._build_step_callback(ctx, report, steps, plan_summary),
                "output": ["videos", "audio", "sampling_rate"],
            }
            if negative_prompt and guidance_scale > 1.0 and not spec.is_distilled_flash:
                call_kwargs["negative_prompt"] = negative_prompt

            if not is_ref2va:
                first_path = ctx.payload.get("first_frame_path")
                last_path = ctx.payload.get("last_frame_path")
                control_vid_path = ctx.payload.get("control_video_path")
                upscale_vid_path = ctx.payload.get("upscale_source_video_path")
                if first_path:
                    call_kwargs["image"] = load_rgb_image(Path(first_path))
                if last_path:
                    call_kwargs["last_image"] = load_rgb_image(Path(last_path))
                if upscale_vid_path:
                    call_kwargs["video"] = str(upscale_vid_path)
                    call_kwargs["strength"] = float(ctx.payload.get("denoise_strength", 0.35))
                if spec.uses_controlnet and control_vid_path:
                    call_kwargs["control_video"] = str(control_vid_path)
                    call_kwargs["control_mode"] = str(ctx.payload.get("control_mode", "canny"))
                    call_kwargs["controlnet_conditioning_scale"] = float(
                        ctx.payload.get("control_scale", 0.8)
                    )
            else:
                ref_mod = importlib.import_module("diffusers.modular_pipelines.minimax_h3")
                references: list[Any] = []
                for img_p in ctx.payload.get("reference_image_paths", ()):
                    references.append(ref_mod.MiniMaxH3ImageReference.from_file(str(img_p)))
                for vid_p in ctx.payload.get("reference_video_paths", ()):
                    references.append(ref_mod.MiniMaxH3VideoReference.from_file(str(vid_p)))
                for aud_p in ctx.payload.get("reference_audio_paths", ()):
                    references.append(ref_mod.MiniMaxH3AudioReference.from_file(str(aud_p)))
                if references:
                    call_kwargs["references"] = references

            result = self._run_pipe_with_oom_fallback(
                pipe=pipe,
                transformer=transformer,
                call_kwargs=call_kwargs,
                current_offload=plan.offload_engine,
                report=report,
                steps=steps,
            )
            report(JobStage.MUX, steps, steps, "正在将 24fps 视频与 32kHz 立体声音频混流为 MP4...")
            frames = (
                result["videos"][0] if isinstance(result["videos"][0], list) else result["videos"]
            )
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
            return artifacts
        finally:
            self._unload_loras(active_pipe, mounted_loras)
            if ctx.execution_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM):
                if hasattr(transformer, "to"):
                    with contextlib.suppress(Exception):
                        transformer.to("cpu")
                _flush_cuda_cache()
