from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import importlib.util
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import psutil

from h3_combo.acceleration import (
    AccelerationConfig,
    CacheStrategy,
    H3TextEncoderMode,
    OffloadEngine,
    apply_attention_backend,
    apply_cache_and_compile,
    apply_chunked_feed_forward,
    apply_hyperflow_flash_optimizations,
    apply_offload_engine,
    apply_partial_block_swap,
    build_quantization_config,
    configure_cuda_global_flags,
    remove_partial_block_swap,
    remove_taylor_cache,
    reset_taylor_cache,
    resolve_acceleration_plan,
    resolve_h3_text_encoder_mode,
    unwrap_compiled_modules,
)
from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    ComponentKind,
    FeatureId,
    QuantMode,
    ResolvedComponentSource,
    StorageTier,
    resolve_component_source,
)
from h3_combo.config import AppSettings, HardwareProfile
from h3_combo.pipelines.clipproj import (
    CLIPPROJ_REPO_ID,
    QWEN3_VL_4B_FALLBACK_REPO_ID,
    QWEN3_VL_4B_REPO_ID,
    QWEN3_VL_4B_SIZE_GB,
    clipproj_weight_file_for_mode,
    create_clipproj_h3_text_encoder,
    is_clipproj_encoder,
)
from h3_combo.pipelines.hf_progress import (
    DownloadCancelledError,
    download_hf_component_with_progress,
)
from h3_combo.pipelines.light_vae import (
    attach_light_video_vae_decoder,
    detach_light_video_vae_decoder,
)
from h3_combo.pipelines.media_io import build_artifact_metadata
from h3_combo.pipelines.prompt_cache import PromptEmbeddingCache
from h3_combo.pipelines.quant_loaders import (
    _filter_supported_pipe_kwargs,
    _patch_finegrained_fp8_fallback,
    _prune_h3_text_encoder_unused_tail,
    _resolve_direct_diffusers_class,
)
from h3_combo.pipelines.runners import (
    RunnerContext,
    run_flux3_klein,
    run_h3_image,
    run_h3_video,
    run_qwen_image_21,
    run_wan22_video,
)
from h3_combo.pipelines.runners.h3_modular import (
    detach_and_purge_component,
    is_bnb_quantized_model,
    is_cuda_oom_error,
    run_h3_modular_two_phase,
    should_isolate_h3_phases,
    strip_offload_hooks,
    track_scheduler_step_progress,
)
from h3_combo.pipelines.runners.h3_video_runner import configure_flash_schedulers
from h3_combo.pipelines.single_file_loader import load_torchao_single_file_model
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker
from h3_combo.scheduler.manager import ModelManager
from h3_combo.scheduler.queue import JobCancelledError, JobContext, JobStage, ProgressReporter

logger = logging.getLogger(__name__)

__all__ = ["H3CudaEngine"]


def _has_bitsandbytes() -> bool:
    return importlib.util.find_spec("bitsandbytes") is not None


def _is_bnb_4bit_source(source: ResolvedComponentSource) -> bool:
    repo_lower = source.repo_id.lower()
    return "bnb-4bit" in repo_lower or "bnb_4bit" in repo_lower


def _trim_host_malloc() -> None:
    """在 Linux 容器中触发 glibc malloc_trim(0)，将已释放的堆内存立即归还操作系统。"""
    if sys.platform != "linux":
        return
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _flush_cuda_cache() -> None:
    """安全释放 Python 循环引用并归还 PyTorch CUDA 空闲显存缓存。"""
    gc.collect()
    gc.collect()
    _trim_host_malloc()
    try:
        torch_mod = importlib.import_module("torch")
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
            if hasattr(torch_mod.cuda, "ipc_collect"):
                torch_mod.cuda.ipc_collect()
    except ImportError:
        pass


def _snap_hyperflow_flash_steps(steps: int) -> int:
    """HyperFlow H3 Flash 两时间步调度器仅接受 4 / 6 / 8 步，自动吸附到最近合法档位。"""
    if steps <= 4:
        return 4
    if steps <= 7:
        return 6
    return 8


def _ensure_wan_ftfy_available() -> None:
    """兜底修复 diffusers WanImageToVideoPipeline 未装 ftfy 时触发 NameError 的上游缺陷。"""
    import importlib.util

    if importlib.util.find_spec("ftfy") is not None:
        return
    import html
    from types import SimpleNamespace

    shim = SimpleNamespace(fix_text=lambda text: html.unescape(str(text)))
    for mod_name in (
        "diffusers.pipelines.wan.pipeline_wan_i2v",
        "diffusers.pipelines.wan.pipeline_wan",
    ):
        with contextlib.suppress(Exception):
            mod: Any = importlib.import_module(mod_name)
            if getattr(mod, "ftfy", None) is None:
                mod.ftfy = shim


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
        self._lora_pipe: Any = None
        self._job_metrics: dict[str, Any] = {}
        self._pipe_lock = threading.RLock()
        self._h3_text_encoder_mode: H3TextEncoderMode = H3TextEncoderMode.AUTO
        self._prompt_cache = PromptEmbeddingCache(max_entries=32, max_bytes=512 * 1024 * 1024)
        # 持久化 torch.compile / Triton 编译缓存到 cache_dir，重启后直接秒复用
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        inductor_dir = self.settings.cache_dir / "inductor_cache"
        triton_dir = self.settings.cache_dir / "triton_cache"
        with contextlib.suppress(OSError):
            inductor_dir.mkdir(parents=True, exist_ok=True)
            triton_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
            os.environ.setdefault("TRITON_CACHE_DIR", str(triton_dir))

    def attach_manager(self, manager: ModelManager) -> None:
        self._manager = manager

    def set_h3_text_encoder_mode(self, mode: H3TextEncoderMode) -> None:
        """热更新 H3 家族文本编码器偏好（auto / 8b_clipproj / 4b_clipproj / 32b_full）。"""
        self._h3_text_encoder_mode = mode

    def get_effective_h3_text_encoder_mode(
        self,
        requested: H3TextEncoderMode | None = None,
    ) -> H3TextEncoderMode:
        """结合当前硬件解析实际生效的 H3 文本编码器模式。"""
        req = self._h3_text_encoder_mode if requested is None else requested
        resolved, _ = resolve_h3_text_encoder_mode(req, self.hardware)
        return resolved

    @staticmethod
    def _ensure_ftfy() -> None:
        _ensure_wan_ftfy_available()

    @staticmethod
    def _flush_cache() -> None:
        _flush_cuda_cache()

    @staticmethod
    def _flush_cuda_cache_fast() -> None:
        """热轮换专用轻量显存归还：跳过耗时的双遍全堆 GC 与 malloc_trim，仅清空 CUDA 缓存。"""
        try:
            torch_mod = importlib.import_module("torch")
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except ImportError:
            pass

    def _get_or_build_pipeline(
        self,
        *,
        cache_key: str,
        repo_id: str,
        workflow: str | None,
        dtype: Any,
        use_hyperflow_flash_blocks: bool = False,
    ) -> Any:
        """按任务类型复用 ModularPipeline 骨架，避免每次推理重复初始化与重复加载权重。"""
        with self._pipe_lock:
            cached = self._pipe_cache.get(cache_key)
            if cached is not None:
                return cached

            diffusers_mod = importlib.import_module("diffusers")
            components_manager = diffusers_mod.ComponentsManager()
            components_manager.enable_auto_cpu_offload(device="cuda")
            if use_hyperflow_flash_blocks:
                try:
                    flash_mod = importlib.import_module("hyperflow_h3_flash")
                except ImportError as exc:
                    msg = (
                        "HyperFlow H3 Flash 14B 需要安装 hyperflow-h3-flash 包"
                        "以提供两时间步 (t, r) flash_blocks 调度器。"
                    )
                    raise RuntimeError(msg) from exc
                blocks = flash_mod.flash_blocks(workflow or "t2va")
                try:
                    pipe = blocks.init_pipeline(
                        repo_id,
                        components_manager=components_manager,
                    )
                except TypeError:
                    pipe = blocks.init_pipeline(repo_id)
            else:
                from_kwargs: dict[str, Any] = {
                    "components_manager": components_manager,
                    "cache_dir": str(self.settings.cache_dir),
                    "token": self.settings.hf_token,
                    "trust_remote_code": True,
                }
                if workflow is not None:
                    from_kwargs["workflow"] = workflow
                pipe = diffusers_mod.ModularPipeline.from_pretrained(repo_id, **from_kwargs)

            # 仅拉取轻量骨架组件（如 tokenizer/processor/scheduler/audio_vae），
            # 跳过全部重权重（含 Ref2VA 的 transformer_ref，防止额外偷下 61.7 GB 原版权重）
            heavy_names = {"transformer", "transformer_ref", "text_encoder", "vae"}
            try:
                component_names = getattr(pipe, "component_names", None)
                if isinstance(component_names, (list, tuple, set)):
                    light_names = [n for n in component_names if n not in heavy_names]
                    if light_names:
                        try:
                            pipe.load_components(
                                names=light_names,
                                dtype=dtype,
                                cache_dir=str(self.settings.cache_dir),
                                token=self.settings.hf_token,
                            )
                        except TypeError:
                            pipe.load_components(names=light_names, dtype=dtype)
                else:
                    pipe.load_components(dtype=dtype)
            except TypeError:
                pipe.load_components(dtype=dtype)

            if use_hyperflow_flash_blocks:
                configure_flash_schedulers(pipe)

            # audio_vae 为 fp32 音频解码器，始终固定使用原生 SDPA 防止全局 attention 切换破坏音轨
            audio_vae = getattr(pipe, "audio_vae", None)
            if audio_vae is not None and hasattr(audio_vae, "set_attention_backend"):
                with contextlib.suppress(Exception):
                    audio_vae.set_attention_backend("native")

            self._pipe_cache[cache_key] = pipe
            return pipe

    def _ensure_h3_text_encoder_group_offload(
        self, te_model: Any, *, needs_visual_encoder: bool = True
    ) -> None:
        """在显存 < 36 GB（如 L4 22 GB）时为 32B FP8 文本编码器启用最优显存常驻加速。

        1. 优先对 `te_model.model.language_model`（51 层 `layers`）启用 Partial BlockSwap：
           前 ~30/51 层 + `embed_tokens` + `visual` 常驻 CUDA，仅尾部 ~21 层双槽合并 DMA 换页，
           告别 `leaf_level` 360 层同步搬运导致 L4 20 GB 显存空转 133 秒的瓶颈；
        2. 仅在 Partial BlockSwap 不适用或小显存卡（< 18 GB）时回退 `leaf_level` 卸载。
        """
        if (
            te_model is None
            or not self.hardware.cuda_available
            or self.hardware.usable_vram_gb >= 36.0
            or getattr(te_model, "_h3_group_offload_applied", False)
            or is_bnb_quantized_model(te_model)
        ):
            return

        # 优先路径：22–24 GB 卡上对 FP8 编码器 language_model 启用 Partial BlockSwap
        if self.hardware.usable_vram_gb >= 18.0:
            inner_model = getattr(te_model, "model", None)
            lm = getattr(inner_model, "language_model", None) if inner_model is not None else None
            visual = getattr(inner_model, "visual", None) if inner_model is not None else None
            if lm is not None:
                try:
                    # Qwen3VLForConditionalGeneration 首个子模块为 model.visual，
                    # 若留在 CPU 会让 text_encoder.device 返回 cpu 与 embed_tokens 冲突；
                    # 将 visual（约 1.2 GB）一并放 cuda 并配合 5.5 GB 预留，保证设备一致。
                    if visual is not None and hasattr(visual, "to"):
                        visual.to("cuda")
                    te_reserve = 5.5
                    # 文本编码器单次请求仅跑 1 遍前向，使用 coalesce_swapped=False 零打包模式，
                    # 省去 ~84 秒的连续 blob 复制打包开销，直接双流异步预取尾部层。
                    swap_plan = apply_partial_block_swap(
                        lm,
                        self.hardware,
                        reserve_vram_gb=te_reserve,
                        coalesce_swapped=False,
                    )
                    if swap_plan is not None:
                        te_model._h3_group_offload_applied = True
                        te_model._h3_te_partial_block_swap = True
                        logger.info(
                            "已为 32B FP8 共享文本编码器启用 Partial BlockSwap："
                            "前 %d/%d 层常驻 cuda（%.2f GB），尾部 %d 层（%.2f GB）合并 DMA 换页"
                            "（visual=cuda，预留 %.1f GB）",
                            swap_plan.resident_blocks,
                            swap_plan.total_blocks,
                            swap_plan.resident_blocks_gb + swap_plan.non_block_gb,
                            swap_plan.swapped_blocks,
                            swap_plan.swapped_blocks_gb,
                            te_reserve,
                        )
                        return
                except Exception as pbs_exc:
                    logger.warning(
                        "32B 编码器 Partial BlockSwap 挂载失败（%s），回退 leaf_level 分层卸载。",
                        pbs_exc,
                    )
                    with contextlib.suppress(Exception):
                        remove_partial_block_swap(lm)
                    _flush_cuda_cache()

        try:
            torch_mod = importlib.import_module("torch")
            hooks_mod = importlib.import_module("diffusers.hooks")
            apply_fn = getattr(hooks_mod, "apply_group_offloading", None)
            if apply_fn is None:
                return
            # 重要：
            # 1) use_stream=True 在 low_cpu_mem_usage=False 时会锁页全部参数，53 GB 容器易 OOM；
            # 2) low_cpu_mem_usage=True 使 ModuleGroup.keep_cpu_copies=True 且不 pin_memory，
            #    offload 时直接回指原始只读 file-backed mmap 张量而非执行 GPU->CPU 拷贝，
            #    避免 33 GB FP8 编码器在前向卸载时膨胀成 33 GB 匿名脏内存把 Colab 53 GB 撑爆。
            allow_stream = self.hardware.total_ram_gb >= 64.0
            self._log_memory_checkpoint("32B 文本编码器挂载分层卸载前")
            try:
                apply_fn(
                    te_model,
                    onload_device=torch_mod.device("cuda"),
                    offload_device=torch_mod.device("cpu"),
                    offload_type="leaf_level",
                    use_stream=allow_stream,
                    low_cpu_mem_usage=True,
                )
            except TypeError:
                apply_fn(
                    te_model,
                    onload_device=torch_mod.device("cuda"),
                    offload_device=torch_mod.device("cpu"),
                    offload_type="leaf_level",
                    use_stream=False,
                )
            except Exception:
                apply_fn(
                    te_model,
                    onload_device=torch_mod.device("cuda"),
                    offload_device=torch_mod.device("cpu"),
                    offload_type="leaf_level",
                    use_stream=False,
                    low_cpu_mem_usage=True,
                )
            te_model._h3_group_offload_applied = True
            logger.info(
                "已为 32B 共享文本编码器启用 leaf_level 分层卸载"
                "（use_stream=%s，low_cpu_mem_usage=True，可用显存 %.1f GB）",
                allow_stream,
                self.hardware.usable_vram_gb,
            )
            self._log_memory_checkpoint("32B 文本编码器挂载分层卸载后")
        except Exception as exc:
            logger.warning("32B 文本编码器分层卸载启用失败（%s），将沿用默认卸载。", exc)

    def _pin_module_cpu_memory(self, handle: Any) -> None:
        """按宿主机内存余量条件启用锁页内存（pin_memory），防止小内存容器触发 OOM Killer。

        在 Colab 53 GB 等容器环境中，将多套 5–10 GB 模型全部锁页为不可换出内存容易瞬间触发
        Linux cgroup SIGKILL（退出码 137）。默认仅在物理内存 >= 64 GB 且实时可用内存 >= 16 GB，
        或用户显式设置 H3_ENABLE_PIN_MEMORY=1 时启用；设置 H3_ENABLE_PIN_MEMORY=0 可强制关闭。
        """
        if not self.hardware.cuda_available or handle is None:
            return
        if not hasattr(handle, "parameters"):
            return
        env_flag = os.environ.get("H3_ENABLE_PIN_MEMORY", "").strip().lower()
        if env_flag in ("0", "false", "off", "no"):
            return
        force_enable = env_flag in ("1", "true", "on", "yes")
        if not force_enable:
            if self.hardware.total_ram_gb < 64.0:
                return
            try:
                psutil_mod = importlib.import_module("psutil")
                avail_gb = float(psutil_mod.virtual_memory().available) / (1024**3)
                if avail_gb < 16.0:
                    return
            except Exception:
                return
        try:
            for param in handle.parameters():
                dev = getattr(param, "device", None)
                if dev is None or dev.type != "cpu" or param.is_pinned():
                    continue
                if (
                    hasattr(param, "numel")
                    and hasattr(param, "element_size")
                    and param.numel() * param.element_size() < 1_048_576
                ):
                    continue
                param.data = param.data.pin_memory()
        except Exception as exc:
            logger.debug("锁页内存（pin_memory）跳过：%s", exc)

    def _log_memory_checkpoint(self, label: str) -> None:
        """在关键推理阶段记录宿主机 RAM 与 CUDA 显存实时水位，便于定位原生崩溃或 OOM。"""
        ram_info = ""
        vram_info = ""
        with contextlib.suppress(Exception):
            psutil_mod = importlib.import_module("psutil")
            vm = psutil_mod.virtual_memory()
            ram_info = (
                f"RAM={vm.used / (1024**3):.1f}/{vm.total / (1024**3):.1f} GB"
                f"（可用 {vm.available / (1024**3):.1f} GB）"
            )
        with contextlib.suppress(Exception):
            torch_mod = importlib.import_module("torch")
            if torch_mod.cuda.is_available():
                alloc = torch_mod.cuda.memory_allocated() / (1024**3)
                resv = torch_mod.cuda.memory_reserved() / (1024**3)
                vram_info = f"VRAM已分配={alloc:.1f} GB / 已保留={resv:.1f} GB"
        detail = "，".join(part for part in (ram_info, vram_info) if part)
        if detail:
            logger.info("[%s] %s", label, detail)

    def _apply_loras(self, pipe: Any, loras: Any) -> list[str]:
        """按任务请求动态挂载 LoRA 权重（支持 HF 仓库或本地 .safetensors），返回已挂适配器名。"""
        if not loras:
            return []
        if not hasattr(pipe, "load_lora_weights") or not hasattr(pipe, "unload_lora_weights"):
            raise RuntimeError("该流水线不支持动态 LoRA，无法按所选预设执行。")
        # 先登记，再逐个加载。即使部分成功或 Runner 尚未返回，finally 也能清理。
        self._lora_pipe = pipe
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
            if getattr(pipe, "transformer_ref", None) is not None:
                load_kwargs["load_into_transformer_ref"] = True
            pipe.load_lora_weights(repo_or_path, **load_kwargs)
            adapter_names.append(adapter_name)
            adapter_weights.append(scale)
        if adapter_names:
            pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
            self._job_metrics["loras"] = len(adapter_names)
        return adapter_names

    def _unload_loras(self) -> None:
        if self._lora_pipe is None:
            return
        self._lora_pipe.unload_lora_weights()
        self._lora_pipe = None

    def _try_enable_light_vae(
        self,
        pipe: Any,
        vae_mode: str = "light_12l",
        *,
        vae: Any | None = None,
    ) -> bool:
        """按档位挂载或还原真实快速视频解码器（LightVAE-12L / FastH3-8L / Sol-24L）。"""
        target_vae = vae if vae is not None else getattr(pipe, "vae", None)
        if target_vae is None:
            return False
        if vae_mode == "stock_36l":
            detach_light_video_vae_decoder(pipe, vae=target_vae)
            return False

        if hasattr(target_vae, "enable_light_decode"):
            with contextlib.suppress(Exception):
                target_vae.enable_light_decode()
                return True

        decoder_cache: dict[str, Any] = getattr(self, "_light_vae_cache", {})
        if not hasattr(self, "_light_vae_cache"):
            self._light_vae_cache = decoder_cache
        active_mode = attach_light_video_vae_decoder(
            pipe,
            cache_dir=self.settings.cache_dir,
            hf_token=self.settings.hf_token,
            decoder_cache=decoder_cache,
            vae=target_vae,
            preferred_mode=vae_mode,
            supports_fp8=self.hardware.supports_fp8,
        )
        if active_mode is not None:
            return True
        if hasattr(target_vae, "enable_slicing"):
            with contextlib.suppress(Exception):
                target_vae.enable_slicing()
                return True
        logger.info("当前视频 VAE 未能加载快速解码器，已自动保持标准 36 层 VAE 解码。")
        return False

    def _load_torchao_single_file_model(
        self,
        *,
        component_id: ComponentId,
        kind: ComponentKind,
        source: ResolvedComponentSource,
        local_weight_path: Path,
        dtype: Any,
        target_tier: StorageTier = StorageTier.RAM,
    ) -> Any:
        """委托 single_file_loader 直接加载 Unsloth / Comfy-Org 单文件量化模型。"""
        return load_torchao_single_file_model(
            hardware=self.hardware,
            settings=self.settings,
            component_id=component_id,
            kind=kind,
            source=source,
            local_weight_path=local_weight_path,
            dtype=dtype,
            target_tier=target_tier,
            flush_cuda_cache=_flush_cuda_cache,
        )

    def _load_h3_clipproj_text_encoder(
        self,
        *,
        mode: H3TextEncoderMode,
        tier: StorageTier,
        stop_event: threading.Event | None = None,
        report_loader_activity: bool = True,
    ) -> Any:
        """加载 8B/4B Qwen3-VL + ClipProj v3.1-mlp 投影编码器，替代 33 GB 32B 编码器。

        - 8b_clipproj：优先零拷贝复用已加载的 Qwen-Image 2.1 编码器（8.8 GB FP8），
          未加载时直接复用磁盘上的 Qwen-Image-2.1-text_encoder-FP8.safetensors + 604 MB MLP；
        - 4b_clipproj：加载 4.6 GB Qwen3-VL-4B-Instruct-FP8 + 503 MB MLP。
        """
        torch_mod = importlib.import_module("torch")
        hf_hub = importlib.import_module("huggingface_hub")
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16
        proj_filename, proj_gb = clipproj_weight_file_for_mode(mode)
        mode_label = "8B ClipProj" if mode == H3TextEncoderMode.CLIPPROJ_8B else "4B ClipProj"

        # 1. 下载（或命中本地缓存）604 MB / 503 MB ClipProj v3.1-mlp 投影层
        proj_path: Path | None = None
        try:
            proj_path = download_hf_component_with_progress(
                repo_id=CLIPPROJ_REPO_ID,
                subfolder=None,
                weight_file=proj_filename,
                cache_dir=self.settings.cache_dir,
                token=self.settings.hf_token,
                component_id=ComponentId.H3_TEXT_ENCODER,
                component_name=f"H3 {mode_label} 投影层",
                target_tier=StorageTier.RAM,
                estimated_total_gb=proj_gb,
                activity=self._activity if report_loader_activity else None,
                stop_event=stop_event,
            )
        except DownloadCancelledError:
            raise
        except Exception as exc:
            logger.warning("ClipProj 进度下载器跳过（%s），改由 hf_hub_download 直拉。", exc)

        if proj_path is None:
            proj_path = Path(
                hf_hub.hf_hub_download(
                    repo_id=CLIPPROJ_REPO_ID,
                    filename=proj_filename,
                    cache_dir=str(self.settings.cache_dir),
                    token=self.settings.hf_token,
                )
            )

        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError("H3 ClipProj 文本编码器加载已取消。")

        # 在 <64 GB 内存容器的初始 load_feature 期，先确保投影层与底座权重完成落盘，
        # 推迟到首个任务阶段 1 再载入内存（~4.8s）并常驻复用，避免与 18.9 GB DiT 反序列化叠峰。
        defer_clipproj_ram = (
            self.hardware.cuda_available
            and report_loader_activity
            and tier != StorageTier.VRAM
            and self.hardware.total_ram_gb < 64.0
        )
        if defer_clipproj_ram:
            if mode == H3TextEncoderMode.CLIPPROJ_8B:
                q_spec = COMPONENTS[ComponentId.QWEN_IMAGE_21_TEXT_ENCODER]
                q_src = resolve_component_source(
                    q_spec,
                    quant=QuantMode.FP8_WO,
                    supports_fp8=self.hardware.supports_fp8,
                    total_vram_gb=self.hardware.total_vram_gb,
                    supports_bnb_4bit=_has_bitsandbytes(),
                    repo_overrides=self.settings.component_repo_overrides,
                )
                download_hf_component_with_progress(
                    repo_id=q_src.repo_id,
                    subfolder=q_src.subfolder,
                    weight_file=q_src.weight_file,
                    cache_dir=self.settings.cache_dir,
                    token=self.settings.hf_token,
                    component_id=ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
                    component_name=q_spec.display_name,
                    target_tier=StorageTier.DISK,
                    estimated_total_gb=q_src.download_gb,
                    activity=self._activity,
                    stop_event=stop_event,
                )
            else:
                download_hf_component_with_progress(
                    repo_id=QWEN3_VL_4B_REPO_ID,
                    subfolder=None,
                    weight_file=None,
                    cache_dir=self.settings.cache_dir,
                    token=self.settings.hf_token,
                    component_id=ComponentId.H3_TEXT_ENCODER,
                    component_name="Qwen3-VL-4B FP8（H3 4B ClipProj 底座）",
                    target_tier=StorageTier.DISK,
                    estimated_total_gb=QWEN3_VL_4B_SIZE_GB,
                    activity=self._activity,
                    stop_event=stop_event,
                )
            logger.info(
                "H3 %s 权重已完成本地落盘，将在首个任务阶段 1 载入内存并常驻复用"
                "（避开 DiT 载入峰值）。",
                mode_label,
            )
            return None

        # 2. 复用或加载底层 Qwen3-VL-8B / 4B 编码器（常驻 CPU RAM，编码时快速上卡）
        shared_with_qwen = False
        base_encoder: Any = None
        if mode == H3TextEncoderMode.CLIPPROJ_8B:
            if self._manager is not None:
                qwen_entry = self._manager.get_component_entry(
                    ComponentId.QWEN_IMAGE_21_TEXT_ENCODER
                )
                if qwen_entry is not None and qwen_entry.handle is not None:
                    base_encoder = qwen_entry.handle
                    shared_with_qwen = True
                    logger.info(
                        "H3 8B ClipProj 已零拷贝复用内存中驻留的 Qwen-Image 2.1 8B 编码器！"
                    )
            if base_encoder is None:
                base_encoder = self.load_component(
                    ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
                    StorageTier.RAM,
                    QuantMode.FP8_WO,
                    stop_event=stop_event,
                    report_loader_activity=report_loader_activity,
                )
        else:
            transformers_mod = importlib.import_module("transformers")
            te_cls = getattr(
                transformers_mod,
                "Qwen3VLForConditionalGeneration",
                transformers_mod.AutoModel,
            )
            repo_4b = QWEN3_VL_4B_REPO_ID
            try:
                download_hf_component_with_progress(
                    repo_id=repo_4b,
                    subfolder=None,
                    weight_file=None,
                    cache_dir=self.settings.cache_dir,
                    token=self.settings.hf_token,
                    component_id=ComponentId.H3_TEXT_ENCODER,
                    component_name="Qwen3-VL-4B FP8（H3 4B ClipProj 底座）",
                    target_tier=StorageTier.RAM,
                    estimated_total_gb=QWEN3_VL_4B_SIZE_GB,
                    activity=self._activity if report_loader_activity else None,
                    stop_event=stop_event,
                )
            except DownloadCancelledError:
                raise
            except Exception as dl_exc:
                logger.warning(
                    "Qwen3-VL-4B-Instruct-FP8 预下载失败（%s），将尝试加载或回退 BF16。",
                    dl_exc,
                )

            if stop_event is not None and stop_event.is_set():
                raise DownloadCancelledError("H3 4B ClipProj 文本编码器加载已取消。")

            load_kw: dict[str, Any] = {
                "torch_dtype": dtype,
                "cache_dir": str(self.settings.cache_dir),
                "token": self.settings.hf_token,
            }
            try:
                base_encoder = te_cls.from_pretrained(repo_4b, **load_kw)
            except Exception as fp8_exc:
                logger.warning(
                    "Qwen3-VL-4B-Instruct-FP8 加载失败（%s），回退标准 %s。",
                    fp8_exc,
                    QWEN3_VL_4B_FALLBACK_REPO_ID,
                )
                base_encoder = te_cls.from_pretrained(QWEN3_VL_4B_FALLBACK_REPO_ID, **load_kw)
            base_encoder.requires_grad_(False)
            patched = _patch_finegrained_fp8_fallback(base_encoder)
            if patched > 0:
                logger.info(
                    "已为 Qwen3-VL-4B 的 %d 个 FP8Linear 线性层启用纯 PyTorch 反量化回退",
                    patched,
                )

        wrapper = create_clipproj_h3_text_encoder(
            base_encoder,
            proj_path,
            mode=mode,
            output_dtype=dtype,
            shared_with_qwen=shared_with_qwen,
        )
        if tier == StorageTier.VRAM and self.hardware.usable_vram_gb >= 36.0:
            wrapper.move_to_device("cuda")
        else:
            wrapper.move_to_device("cpu")
            _flush_cuda_cache()
        return wrapper

    def _ensure_h3_text_encoder_for_mode(
        self,
        *,
        pipe: Any,
        te_entry: Any,
        desired_mode: H3TextEncoderMode,
        needs_visual_encoder: bool = True,
        report: ProgressReporter | None = None,
        steps: int = 1,
    ) -> Any:
        """确保 H3 文本编码器句柄与当前生效的编码器模式一致（支持热切换 8B/4B/32B）。"""
        cur = te_entry.handle
        cur_mode: H3TextEncoderMode | None = None
        if cur is not None:
            if is_clipproj_encoder(cur):
                cur_mode = getattr(cur, "clipproj_mode", H3TextEncoderMode.CLIPPROJ_8B)
            else:
                cur_mode = H3TextEncoderMode.FULL_32B

        if cur is not None and cur_mode == desired_mode:
            return cur

        if cur is not None and cur_mode != desired_mode:
            logger.info(
                "检测到 H3 文本编码器模式热切换（%s -> %s），正在安全替换编码器句柄...",
                cur_mode.value if cur_mode is not None else "none",
                desired_mode.value,
            )
            if is_clipproj_encoder(cur) and self._is_clipproj_base_still_shared_with_qwen(cur):
                cur.detach_shared_base()
            self._detach_and_purge_component(pipe, te_entry, "text_encoder")

        is_clipproj = desired_mode in (
            H3TextEncoderMode.CLIPPROJ_8B,
            H3TextEncoderMode.CLIPPROJ_4B,
        )
        te_uses_bnb_4bit = (not is_clipproj) and self._h3_text_encoder_uses_bnb_4bit()
        load_tier = StorageTier.VRAM if te_uses_bnb_4bit else te_entry.tier
        if report is not None:
            mode_msg = (
                "正在准备 8B ClipProj 共享编码器（双阶段 1/2）..."
                if desired_mode == H3TextEncoderMode.CLIPPROJ_8B
                else (
                    "正在准备 4B ClipProj 极速编码器（双阶段 1/2）..."
                    if desired_mode == H3TextEncoderMode.CLIPPROJ_4B
                    else (
                        "正在直载 32B 4-bit 编码器到显存（双阶段 1/2）..."
                        if te_uses_bnb_4bit
                        else "正在从本地高速盘载入 32B 编码器（低内存双阶段 1/2）..."
                    )
                )
            )
            report(JobStage.ENCODE, 0, steps, mode_msg)

        te_entry.handle = self.load_component(
            ComponentId.H3_TEXT_ENCODER,
            load_tier,
            te_entry.quant_mode,
            report_loader_activity=False,
            needs_visual_encoder=needs_visual_encoder,
            h3_text_encoder_mode=desired_mode,
        )
        return te_entry.handle

    def _is_clipproj_base_still_shared_with_qwen(self, handle: Any) -> bool:
        """检查 ClipProj 包装器内部底座是否仍被 Qwen-Image 2.1 组件句柄持有。"""
        if not is_clipproj_encoder(handle) or self._manager is None:
            return False
        base = getattr(handle, "_modules", {}).get("base_encoder")
        if base is None:
            return False
        qwen_entry = self._manager.get_component_entry(ComponentId.QWEN_IMAGE_21_TEXT_ENCODER)
        return qwen_entry is not None and qwen_entry.handle is base

    def load_component(
        self,
        component_id: ComponentId,
        tier: StorageTier,
        quant_mode: QuantMode,
        *,
        stop_event: threading.Event | None = None,
        report_loader_activity: bool = True,
        needs_visual_encoder: bool = True,
        h3_text_encoder_mode: H3TextEncoderMode | None = None,
    ) -> Any:
        """从 Hugging Face Hub 加载单个组件权重（支持预量化单文件与目录）并放置到指定层级。"""
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"组件 {component_id.value} 加载已取消。")

        if component_id == ComponentId.H3_TEXT_ENCODER:
            eff_te_mode = self.get_effective_h3_text_encoder_mode(h3_text_encoder_mode)
            if eff_te_mode in (H3TextEncoderMode.CLIPPROJ_8B, H3TextEncoderMode.CLIPPROJ_4B):
                return self._load_h3_clipproj_text_encoder(
                    mode=eff_te_mode,
                    tier=tier,
                    stop_event=stop_event,
                    report_loader_activity=report_loader_activity,
                )

        torch_mod = importlib.import_module("torch")
        diffusers_mod = importlib.import_module("diffusers")
        spec = COMPONENTS[component_id]
        source = resolve_component_source(
            spec,
            quant=quant_mode,
            supports_fp8=self.hardware.supports_fp8,
            total_vram_gb=self.hardware.total_vram_gb,
            supports_bnb_4bit=_has_bitsandbytes(),
            repo_overrides=self.settings.component_repo_overrides,
        )

        common_kwargs: dict[str, Any] = {
            "cache_dir": str(self.settings.cache_dir),
            "token": self.settings.hf_token,
        }
        q_cfg = (
            None
            if source.is_prequantized
            else build_quantization_config(source.effective_quant, self.hardware)
        )
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16

        logger.info(
            "正在加载组件 %s（仓库=%s，子目录=%s，单文件=%s，层级=%s，量化=%s，预量化=%s）",
            component_id.value,
            source.repo_id,
            source.subfolder,
            source.weight_file,
            tier.value,
            source.effective_quant.value,
            source.is_prequantized,
        )

        # 步骤 1：参考 Wan2GP 逐文件/精确单文件下载 + 禁用 Xet + 断流自动重连 + 实时瞬时网速
        downloaded_single_file: Path | None = None
        if self._activity is not None or source.weight_file is not None:
            try:
                downloaded_single_file = download_hf_component_with_progress(
                    repo_id=source.repo_id,
                    subfolder=source.subfolder,
                    weight_file=source.weight_file,
                    cache_dir=self.settings.cache_dir,
                    token=self.settings.hf_token,
                    component_id=component_id,
                    component_name=spec.display_name,
                    target_tier=tier,
                    estimated_total_gb=source.download_gb,
                    activity=self._activity if report_loader_activity else None,
                    stop_event=stop_event,
                )
            except DownloadCancelledError:
                raise
            except Exception as exc:
                logger.warning("预下载进度捕获跳过（%s），将由加载器直接拉取。", exc)

            if stop_event is not None and stop_event.is_set():
                raise DownloadCancelledError(f"组件 {component_id.value} 加载已取消。")

            if self._activity is not None and report_loader_activity:
                self._activity.update_loader(
                    phase=ActivityPhase.LOADING,
                    component_id=component_id,
                    component_name=spec.display_name,
                    target_tier=tier,
                    progress=0.85,
                    message=f"正在载入权重到 {tier.value}：{spec.display_name}",
                )

        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"组件 {component_id.value} 加载已取消。")

        # 单文件预量化通道（Unsloth TorchAO INT8/FP8 单文件或用户覆写单文件）
        if source.weight_file:
            if downloaded_single_file is None:
                hf_hub = importlib.import_module("huggingface_hub")
                downloaded_single_file = Path(
                    hf_hub.hf_hub_download(
                        repo_id=source.repo_id,
                        filename=source.weight_file.lstrip("/"),
                        cache_dir=str(self.settings.cache_dir),
                        token=self.settings.hf_token,
                    )
                )
            # Wan 2.2 双专家在可用显存 < 45 GB（如 L4 / A100 40G）上推理阶段必走 model_cpu_offload，
            # 加载期保留在 CPU 内存可避免先拷 14.3 GB 上卡再被 offload 踢回 CPU 的冗余往返。
            effective_load_tier = tier
            if (
                component_id in (ComponentId.WAN22_T2V_HIGH_14B, ComponentId.WAN22_I2V_HIGH_14B)
                and tier == StorageTier.VRAM
                and self.hardware.usable_vram_gb < 45.0
            ):
                effective_load_tier = StorageTier.RAM
            model = self._load_torchao_single_file_model(
                component_id=component_id,
                kind=spec.kind,
                source=source,
                local_weight_path=downloaded_single_file,
                dtype=dtype,
                target_tier=effective_load_tier,
            )
            return self.move_component(component_id, model, effective_load_tier)

        if component_id in (ComponentId.H3_FLASH_FL2VA_14B, ComponentId.H3_FLASH_REF2VA_14B):
            # 换提示词会把 DiT 移回 CPU 后再上卡。预算已计入整份 CPU 权重，
            # 对内存充足的流式加载使用 pread，避免再次访问文件映射时反复缺页。
            # 保留一份同等大小的加载余量，不在低内存机器或自定义权重上强制常驻。
            size_gib = spec.download_gb_by_quant[QuantMode.INT8_CONVROT]
            if (
                tier == StorageTier.OFFLOAD_STREAM
                and source.repo_id == spec.repo_id
                and source.effective_quant == QuantMode.INT8_CONVROT
                and self.hardware.usable_ram_gb >= 3 * size_gib
                and psutil.virtual_memory().available >= 2 * size_gib * 2**30
            ):
                common_kwargs["disable_mmap"] = True
                logger.info("HyperFlow INT8 采用 pread 载入 CPU 权重，供多次换入显存复用。")
            model = diffusers_mod.AutoModel.from_pretrained(
                source.repo_id,
                subfolder=source.subfolder,
                trust_remote_code=True,
                torch_dtype=dtype,
                **common_kwargs,
            )
        elif component_id == ComponentId.WAN22_TEXT_ENCODER:
            transformers_mod = importlib.import_module("transformers")
            umt5_cls = getattr(transformers_mod, "UMT5EncoderModel", transformers_mod.AutoModel)
            te_kwargs_wan: dict[str, Any] = {
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if source.subfolder:
                te_kwargs_wan["subfolder"] = source.subfolder
            model = umt5_cls.from_pretrained(source.repo_id, **te_kwargs_wan)
        elif component_id in (
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
            ComponentId.FLUX3_KLEIN_TEXT_ENCODER,
        ):
            is_bnb_4bit_te = component_id == ComponentId.H3_TEXT_ENCODER and _is_bnb_4bit_source(
                source
            )
            # 在低内存容器（< 64 GB RAM）或 4-bit < 48 GB 显存卡的初始载入期，
            # 32B 编码器仅需确认落盘，不在初始 load_feature 阶段抢占 25 GB RAM 或 15 GB 显存，
            # 待阶段 1/2 编码时按需加载并在编码后即时释放（初始切模型可立省 30–40 秒）。
            defer_te_load = (
                component_id == ComponentId.H3_TEXT_ENCODER
                and self.hardware.cuda_available
                and report_loader_activity
                and tier != StorageTier.VRAM
                and (
                    self.hardware.total_ram_gb < 64.0
                    or (is_bnb_4bit_te and self.hardware.total_vram_gb < 48.0)
                )
            )
            if defer_te_load:
                logger.info(
                    "32B 文本编码器已完成本地磁盘就绪（%s，VRAM=%.1f GB / RAM=%.1f GB），"
                    "将在阶段 1/2 编码时按需载入并在编码后即时释放。",
                    source.repo_id,
                    self.hardware.total_vram_gb,
                    self.hardware.total_ram_gb,
                )
                return None

            transformers_mod = importlib.import_module("transformers")
            te_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if source.subfolder:
                te_kwargs["subfolder"] = source.subfolder
            if q_cfg is not None:
                te_kwargs["quantization_config"] = q_cfg
            if is_bnb_4bit_te and self.hardware.cuda_available:
                # 仅在 >=38 GB 无原生 FP8 卡（A100 40G/80G）启用：
                # 禁用异步并发物化并将未使用的 BF16 lm_head 放 CPU 省 1.45 GiB 显存。
                os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
                te_kwargs["device_map"] = {"model": 0, "lm_head": "cpu"}
                te_kwargs["low_cpu_mem_usage"] = True
            te_cls = getattr(
                transformers_mod,
                "Qwen3VLForConditionalGeneration",
                transformers_mod.AutoModel,
            )
            if component_id == ComponentId.H3_TEXT_ENCODER:
                # 在加载前直接把 config.text_config.num_hidden_layers 裁为 51，
                # 让 from_pretrained 根本不从磁盘读取第 51..63 层（节省 ~6.5 GB 磁盘读与显存）。
                try:
                    cfg_kw = {
                        "cache_dir": str(self.settings.cache_dir),
                        "token": self.settings.hf_token,
                    }
                    if source.subfolder:
                        cfg_kw["subfolder"] = source.subfolder
                    te_cfg = transformers_mod.AutoConfig.from_pretrained(source.repo_id, **cfg_kw)
                    text_cfg = getattr(te_cfg, "text_config", None)
                    orig_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
                    if text_cfg is not None and orig_layers > 51:
                        text_cfg.num_hidden_layers = 51
                        if getattr(text_cfg, "layer_types", None):
                            text_cfg.layer_types = text_cfg.layer_types[:51]
                        te_kwargs["config"] = te_cfg
                        logger.info(
                            "已预裁剪 %s 配置层数：%d -> 51（跳过未使用的尾部 13 层）",
                            component_id.value,
                            orig_layers,
                        )
                    # Unsloth 4-bit config.json 默认 llm_int8_enable_fp32_cpu_offload=False，
                    # 若 device_map 将 lm_head / model.visual 放 CPU 必须显式打开该开关。
                    if is_bnb_4bit_te:
                        q_cfg_obj = getattr(te_cfg, "quantization_config", None)
                        if isinstance(q_cfg_obj, dict):
                            q_cfg_obj["llm_int8_enable_fp32_cpu_offload"] = True
                            te_kwargs["config"] = te_cfg
                        elif q_cfg_obj is not None and hasattr(
                            q_cfg_obj, "llm_int8_enable_fp32_cpu_offload"
                        ):
                            q_cfg_obj.llm_int8_enable_fp32_cpu_offload = True
                            te_kwargs["config"] = te_cfg
                except Exception as cfg_exc:
                    logger.warning(
                        "预裁剪 %s 层数配置失败（%s），将继续按默认配置加载。",
                        component_id.value,
                        cfg_exc,
                    )

            def _load_te_from_pretrained(kwargs_in: dict[str, Any]) -> Any:
                # 预下载器已完成落盘校验时优先走 local_files_only=True，跳过 HF 404 HEAD 探测
                local_kw = {**kwargs_in, "local_files_only": True}
                try:
                    return te_cls.from_pretrained(source.repo_id, **local_kw)
                except Exception as local_exc:
                    if is_cuda_oom_error(local_exc):
                        raise
                    local_msg = str(local_exc).lower()
                    if (
                        "dispatched on the cpu" in local_msg
                        or "llm_int8_enable_fp32_cpu_offload" in local_msg
                    ):
                        raise
                    return te_cls.from_pretrained(source.repo_id, **kwargs_in)

            try:
                model = _load_te_from_pretrained(te_kwargs)
            except Exception as load_exc:
                is_oom = is_cuda_oom_error(load_exc)
                err_summary = f"{type(load_exc).__name__}: {load_exc}"
                if load_exc.__traceback__ is not None:
                    traceback.clear_frames(load_exc.__traceback__)
                del load_exc
                _flush_cuda_cache()
                if is_oom:
                    msg = f"32B 文本编码器载入显存不足（已彻底释放残留显存）：{err_summary}"
                    raise RuntimeError(msg) from None
                msg = f"文本编码器 {source.repo_id} 加载失败：{err_summary}"
                raise RuntimeError(msg) from None

            if component_id == ComponentId.H3_TEXT_ENCODER:
                dropped_layers, dropped_lm_head = _prune_h3_text_encoder_unused_tail(
                    model, keep_layers=51
                )
                if dropped_layers > 0 or dropped_lm_head:
                    logger.info(
                        "已裁剪 %s 未使用尾部结构（移除 %d 层尾部解码层，lm_head=%s）",
                        component_id.value,
                        dropped_layers,
                        "已移除" if dropped_lm_head else "保留",
                    )
                if is_bnb_4bit_te:
                    _flush_cuda_cache()
                    self._log_memory_checkpoint("32B 4-bit 编码器直载完成")
                    return model
            patched_fp8 = _patch_finegrained_fp8_fallback(model)
            if patched_fp8 > 0:
                logger.info(
                    "已为 %s 的 %d 个 FP8Linear 线性层启用纯 PyTorch 逐层反量化回退",
                    component_id.value,
                    patched_fp8,
                )
        else:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if source.subfolder:
                load_kwargs["subfolder"] = source.subfolder
            if q_cfg is not None and component_id in (
                ComponentId.H3_IMAGE_DIT_33B,
                ComponentId.H3_PRO_FL2VA_33B,
                ComponentId.H3_PRO_REF2VA_33B,
                ComponentId.H3_PRUNED_FL2VA_20B,
                ComponentId.H3_PRUNED_REF2VA_20B,
                ComponentId.H3_VIGGLE_ANIMATE_20B,
                ComponentId.H3_VIGGLE_REMAKE_20B,
                ComponentId.QWEN_IMAGE_21_DIT_7B,
                ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
                ComponentId.FLUX3_KLEIN_DIT_5B,
            ):
                load_kwargs["quantization_config"] = q_cfg
            if component_id in (
                ComponentId.H3_PRUNED_FL2VA_20B,
                ComponentId.H3_PRUNED_REF2VA_20B,
                ComponentId.H3_VIGGLE_REMAKE_20B,
            ):
                load_kwargs["trust_remote_code"] = True
            # 优先读取子目录 config.json 直接调用内置 Diffusers 模型类，
            # 绕过 AutoModel 解析三元组 model_index.json 时的 unpack 报错。
            hf_hub = importlib.import_module("huggingface_hub")
            direct_cls = _resolve_direct_diffusers_class(
                diffusers_mod,
                hf_hub,
                repo_id=source.repo_id,
                subfolder=source.subfolder,
                cache_dir=self.settings.cache_dir,
                token=self.settings.hf_token,
            )
            if direct_cls is not None:
                direct_kwargs = {k: v for k, v in load_kwargs.items() if k != "trust_remote_code"}
                model = direct_cls.from_pretrained(source.repo_id, **direct_kwargs)
            else:
                model = diffusers_mod.AutoModel.from_pretrained(source.repo_id, **load_kwargs)

        return self.move_component(component_id, model, tier)

    def move_component(
        self,
        component_id: ComponentId,
        handle: Any,
        target_tier: StorageTier,
    ) -> Any:
        """在 CUDA 显存与主机锁页内存之间迁移已加载的模型权重。"""
        del component_id
        if handle is None or is_bnb_quantized_model(handle):
            return handle
        if is_clipproj_encoder(handle):
            if target_tier == StorageTier.VRAM:
                handle.move_to_device("cuda")
            elif target_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM):
                handle.move_to_device("cpu")
                _flush_cuda_cache()
            return handle
        if not hasattr(handle, "to"):
            return handle
        if target_tier == StorageTier.VRAM:
            return handle.to("cuda")
        if target_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM):
            moved = handle.to("cpu")
            self._pin_module_cpu_memory(moved)
            _flush_cuda_cache()
            return moved
        return handle

    @staticmethod
    def _release_module_hooks_and_cuda(mod: Any) -> None:
        """解除 BlockSwap / Chunked FFN / TaylorSeer / Accelerate / Diffusers 钩子并迁出 CUDA。"""
        if mod is None:
            return
        strip_offload_hooks(mod, include_taylor_cache=True)
        if hasattr(mod, "to") and not is_bnb_quantized_model(mod):
            with contextlib.suppress(Exception):
                mod.to("cpu")

    def _release_pipeline_resources(self, pipe: Any) -> None:
        """彻底清理被淘汰 ModularPipeline / DiffusionPipeline 持有的组件与 CUDA 钩子引用。"""
        if pipe is None:
            return
        cm = getattr(pipe, "components_manager", None) or getattr(pipe, "_components_manager", None)
        if cm is not None:
            if hasattr(cm, "disable_auto_cpu_offload"):
                with contextlib.suppress(Exception):
                    cm.disable_auto_cpu_offload()
            if hasattr(cm, "get_ids") and hasattr(cm, "remove"):
                with contextlib.suppress(Exception):
                    for cid in list(cm.get_ids() or ()):
                        with contextlib.suppress(Exception):
                            cm.remove(cid)
        for attr in (
            "transformer",
            "transformer_2",
            "transformer_ref",
            "text_encoder",
            "vae",
            "audio_vae",
        ):
            comp = getattr(pipe, attr, None)
            if comp is not None:
                self._release_module_hooks_and_cuda(comp)
                with contextlib.suppress(Exception):
                    setattr(pipe, attr, None)
        if hasattr(pipe, "components") and isinstance(pipe.components, dict):
            with contextlib.suppress(Exception):
                pipe.components.clear()

    def unload_component(self, component_id: ComponentId, handle: Any) -> None:
        """销毁模型对象引用、清理关联流水线缓存并立即归还 CUDA 显存缓存。"""
        self._compiled_ids.discard(component_id)
        if component_id == ComponentId.H3_TEXT_ENCODER:
            self._prompt_cache.clear()
        cache_keys_to_evict: set[str] = set()
        if component_id in (
            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
            ComponentId.QWEN_IMAGE_21_VAE,
            ComponentId.QWEN_IMAGE_21_DIT_7B,
            ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
        ):
            cache_keys_to_evict.update({"qwen_image_21", "qwen_image_21_turbo"})
        elif component_id in (
            ComponentId.FLUX3_KLEIN_TEXT_ENCODER,
            ComponentId.FLUX3_KLEIN_VAE,
            ComponentId.FLUX3_KLEIN_DIT_5B,
        ):
            cache_keys_to_evict.add("flux3_klein")
        elif component_id in (
            ComponentId.WAN22_TEXT_ENCODER,
            ComponentId.WAN22_VAE,
            ComponentId.WAN22_T2V_HIGH_14B,
            ComponentId.WAN22_T2V_LOW_14B,
            ComponentId.WAN22_I2V_HIGH_14B,
            ComponentId.WAN22_I2V_LOW_14B,
        ):
            cache_keys_to_evict.update({"wan22_t2v_a14b", "wan22_i2v_a14b"})
        elif component_id in (
            ComponentId.H3_IMAGE_DIT_33B,
            ComponentId.H3_IMAGE_VAE,
        ):
            cache_keys_to_evict.add("image")
        elif component_id == ComponentId.H3_TEXT_ENCODER:
            cache_keys_to_evict.update(
                {"image", "t2va", "fl2va", "ref2va", "flash_t2va", "flash_fl2va", "flash_ref2va"}
            )
        else:
            cache_keys_to_evict.update(
                {"t2va", "fl2va", "ref2va", "flash_t2va", "flash_fl2va", "flash_ref2va"}
            )

        evicted_pipes: list[Any] = []
        with self._pipe_lock:
            for key in cache_keys_to_evict:
                evicted = self._pipe_cache.pop(key, None)
                if evicted is not None:
                    evicted_pipes.append(evicted)

        for evicted in evicted_pipes:
            self._release_pipeline_resources(evicted)
        evicted_pipes.clear()

        if (
            component_id == ComponentId.H3_TEXT_ENCODER
            and self._is_clipproj_base_still_shared_with_qwen(handle)
        ):
            handle.detach_shared_base()
        self._release_module_hooks_and_cuda(handle)
        del handle
        _flush_cuda_cache()

    def _build_step_callback(
        self,
        ctx: JobContext,
        report: ProgressReporter,
        total_steps: int,
        plan_summary: str,
    ) -> Any:
        last_reported_idx = [-1]
        started_at = [time.monotonic()]
        last_step_at = [started_at[0]]

        def _reset_timer() -> None:
            now = time.monotonic()
            started_at[0] = now
            last_step_at[0] = now

        def _callback(
            _pipe: Any,
            step_idx: int,
            _timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            if ctx.cancel_event.is_set():
                raise JobCancelledError("任务已被用户取消。")
            if step_idx <= last_reported_idx[0]:
                return callback_kwargs
            last_reported_idx[0] = step_idx
            now = time.monotonic()
            step_sec = max(0.0, now - last_step_at[0])
            if hasattr(ctx, "metrics"):
                ctx.metrics["denoise_steps"] = step_idx + 1
                ctx.metrics.setdefault("step_s", []).append(round(step_sec, 5))
            elapsed_sec = max(0.0, now - started_at[0])
            last_step_at[0] = now
            clamped = min(step_idx + 1, max(total_steps, 1))
            remaining_steps = max(0, total_steps - clamped)
            eta_sec = (elapsed_sec / clamped) * remaining_steps if clamped > 0 else 0.0
            logger.info(
                "[去噪进度] 任务 %s 第 %d/%d 步完成（本步 %.1fs，累计 %.1fs，预计剩余 %.1fs）",
                getattr(ctx, "job_id", "-"),
                clamped,
                total_steps,
                step_sec,
                elapsed_sec,
                eta_sec,
            )
            report(
                JobStage.DENOISE,
                clamped,
                total_steps,
                f"正在去噪 {clamped}/{total_steps} 步（{plan_summary}）",
            )
            return callback_kwargs

        cb_obj: Any = _callback
        cb_obj.reset_timer = _reset_timer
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
        creativity: float = 0.0,
        seed: int = 42,
    ) -> Any:
        """执行推理，自动过滤流水线不支持的多余参数，并在 CUDA OOM 时降级换页重试一次。"""
        step_callback = call_kwargs.get("callback_on_step_end")
        safe_kwargs = _filter_supported_pipe_kwargs(pipe, call_kwargs)
        try:
            with track_scheduler_step_progress(
                pipe,
                step_callback,
                creativity=creativity,
                total_steps=steps,
                seed=seed,
            ):
                return pipe(**safe_kwargs)
        except Exception as exc:
            if not is_cuda_oom_error(exc):
                raise
            if current_offload in (
                OffloadEngine.DIFFUSERS_GROUP_STREAM,
                OffloadEngine.DIFFUSERS_AUTO_CPU,
            ):
                _flush_cuda_cache()
                raise

            logger.warning("检测到 CUDA OOM，正在清理显存碎片并降级异步换页重试一次：%s", exc)
            # 先卸除区域编译包装再挂 Group Offload，避免 torch._dynamo 触发 cuda/cpu 设备错配崩溃
            if unwrap_compiled_modules(transformer) > 0 and self._manager is not None:
                for cid in list(self._compiled_ids):
                    entry = self._manager.get_component_entry(cid)
                    if entry is not None and entry.handle is transformer:
                        self._compiled_ids.discard(cid)
            vae_mod = getattr(pipe, "vae", None)
            if vae_mod is not None and hasattr(vae_mod, "enable_tiling"):
                with contextlib.suppress(Exception):
                    vae_mod.enable_tiling()
            _flush_cuda_cache()
            report(
                JobStage.ENCODE,
                0,
                steps,
                "检测到显存峰值溢出，已自动切换异步换页（Group Offload）安全重试...",
            )
            self._job_metrics["oom_retry"] = True
            self._job_metrics["offload"] = apply_offload_engine(
                pipe,
                transformer,
                OffloadEngine.DIFFUSERS_GROUP_STREAM,
                self.hardware,
            )
            with track_scheduler_step_progress(
                pipe,
                step_callback,
                creativity=creativity,
                total_steps=steps,
                seed=seed,
            ):
                return pipe(**safe_kwargs)

    def _h3_text_encoder_uses_bnb_4bit(self) -> bool:
        """判断当前硬件与配置下共享 32B 文本编码器是否分流至 bitsandbytes 4-bit 仓库。"""
        spec = COMPONENTS[ComponentId.H3_TEXT_ENCODER]
        entry = self._manager.get_component_entry(spec.id) if self._manager else None
        source = resolve_component_source(
            spec,
            quant=entry.quant_mode if entry else spec.default_quant,
            supports_fp8=self.hardware.supports_fp8,
            total_vram_gb=self.hardware.total_vram_gb,
            supports_bnb_4bit=_has_bitsandbytes(),
            repo_overrides=self.settings.component_repo_overrides,
        )
        return _is_bnb_4bit_source(source)

    def _should_isolate_h3_phases(
        self,
        component_id: ComponentId,
        *,
        h3_text_encoder_mode: H3TextEncoderMode | None = None,
    ) -> bool:
        """委托 runners.h3_modular 判断当前硬件与组件是否需要双阶段显存/内存隔离。"""
        eff_mode = self.get_effective_h3_text_encoder_mode(h3_text_encoder_mode)
        te_uses_clipproj = eff_mode in (
            H3TextEncoderMode.CLIPPROJ_8B,
            H3TextEncoderMode.CLIPPROJ_4B,
        )
        return should_isolate_h3_phases(
            self.hardware,
            component_id,
            te_uses_bnb_4bit=(not te_uses_clipproj) and self._h3_text_encoder_uses_bnb_4bit(),
            te_uses_clipproj=te_uses_clipproj,
        )

    @staticmethod
    def _detach_and_purge_component(
        pipe: Any,
        manager_entry: Any | None,
        pipe_attr_name: str,
    ) -> None:
        """委托 runners.h3_modular 解绑重组件并归还宿主机内存。"""
        detach_and_purge_component(
            pipe,
            manager_entry,
            pipe_attr_name,
            flush_cuda_cache=_flush_cuda_cache,
        )

    def _run_h3_modular_two_phase(
        self,
        *,
        pipe: Any,
        primary_component_id: ComponentId,
        primary_entry: Any,
        te_entry: Any | None,
        vae_entry: Any | None,
        transformer_key: str,
        call_kwargs: dict[str, Any],
        plan: Any,
        effective_loras: list[dict[str, Any]],
        report: ProgressReporter,
        steps: int,
        visual_fingerprint: str | None = None,
        creativity: float = 0.0,
        seed: int = 42,
    ) -> tuple[Any, Any, list[str]]:
        """委托 runners.h3_modular 执行 H3 双阶段内存隔离推理。"""
        return run_h3_modular_two_phase(
            self,
            pipe=pipe,
            primary_component_id=primary_component_id,
            primary_entry=primary_entry,
            te_entry=te_entry,
            vae_entry=vae_entry,
            transformer_key=transformer_key,
            call_kwargs=call_kwargs,
            plan=plan,
            effective_loras=effective_loras,
            report=report,
            steps=steps,
            visual_fingerprint=visual_fingerprint,
            creativity=creativity,
            seed=seed,
        )

    def execute(
        self,
        ctx: JobContext,
        report: ProgressReporter,
        accel_config: AccelerationConfig,
    ) -> list[Path]:
        """记录单 GPU 串行任务的阶段墙钟时间与峰值，避免逐步同步 CUDA。"""
        torch = importlib.import_module("torch")
        cuda = torch.cuda
        metrics = ctx.metrics
        self._job_metrics = metrics
        initial = self._prompt_cache.stats()
        started = last = time.perf_counter()
        stage = "prepare"
        seconds: dict[str, float] = {}

        def change_stage(name: str) -> None:
            nonlocal stage, last
            if name != stage:
                now = time.perf_counter()
                seconds[stage] = seconds.get(stage, 0.0) + now - last
                last = now
                stage = name

        def timed_report(current: JobStage, step: int, total: int, message: str) -> None:
            change_stage(current.value)
            report(current, step, total, message)

        cuda.reset_peak_memory_stats()
        try:
            return self._execute_cuda(ctx, timed_report, accel_config)
        finally:
            change_stage("finished")
            final = self._prompt_cache.stats()
            metrics.update(
                engine="cuda",
                elapsed_s=round(last - started, 4),
                stage_wall_s={name: round(value, 4) for name, value in seconds.items()},
                peak_allocated_gib=round(cuda.max_memory_allocated() / 1024**3, 3),
                peak_reserved_gib=round(cuda.max_memory_reserved() / 1024**3, 3),
                prompt_cache_hits=final["hits"] - initial["hits"],
                prompt_cache_misses=final["misses"] - initial["misses"],
            )
            self._job_metrics = {}

    def _execute_cuda(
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
        if not spec.cuda_supported:
            msg = spec.unsupported_reason or f"功能 '{spec.display_name}' 暂未支持真实 CUDA 推理。"
            raise RuntimeError(msg)
        steps = int(ctx.payload.get("steps", spec.default_steps))
        plan = resolve_acceleration_plan(
            accel_config,
            self.hardware,
            is_distilled_flash=spec.is_distilled_flash,
            execution_tier=ctx.execution_tier,
            num_steps=steps,
        )
        self._requested_compile_mode = accel_config.compile_mode
        configure_cuda_global_flags()

        primary_entry = self._manager.get_component_entry(spec.primary_component)
        isolate_h3_phases = self._should_isolate_h3_phases(
            spec.primary_component,
            h3_text_encoder_mode=plan.h3_text_encoder_mode,
        )
        if primary_entry is None or (primary_entry.handle is None and not isolate_h3_phases):
            msg = f"主干组件 '{spec.primary_component.value}' 尚未加载。"
            raise RuntimeError(msg)

        # 双阶段内存隔离模式下不在 execute/RunnerContext 栈帧中持有 DiT 主干强引用，
        # 确保阶段 1 开始前能将 14-33 GB DiT 主干彻底释放出宿主机 RAM。
        transformer = None if isolate_h3_phases else primary_entry.handle
        ctx.metrics.update(
            attention_requested=accel_config.attention_backend.value,
            attention_planned=plan.attention_backend.value,
        )
        attn_active = plan.attention_backend.value
        guidance_scale = float(ctx.payload.get("guidance_scale", spec.default_guidance_scale))
        if transformer is not None and not isolate_h3_phases:
            req_h = int(ctx.payload.get("height", 1024))
            req_w = int(ctx.payload.get("width", 1024))
            req_dur = float(ctx.payload.get("duration_sec", 5.0))
            px_sec = (max(req_h, 64) * max(req_w, 64) / 1_000_000.0) * max(req_dur, 1.0)
            apply_hyperflow_flash_optimizations(
                transformer,
                enable_block_chunk=bool(
                    spec.modality == "video"
                    and (self.hardware.total_vram_gb < 36.0 or px_sec > 18.0)
                ),
            )
            attn_active = apply_attention_backend(
                transformer, plan.attention_backend, metrics=ctx.metrics
            )
            if plan.cache_strategy not in (CacheStrategy.TAYLOR_SEER, CacheStrategy.MAG_CACHE):
                remove_taylor_cache(transformer)
            if plan.compile_mode.value == "off" and spec.primary_component in self._compiled_ids:
                unwrap_compiled_modules(transformer)
                self._compiled_ids.discard(spec.primary_component)
            if spec.primary_component not in self._compiled_ids:
                eff_compile_mode = plan.compile_mode
                if (
                    ctx.feature_id == FeatureId.IMAGE_QWEN_21_TURBO
                    and eff_compile_mode.value != "off"
                ):
                    eff_compile_mode = eff_compile_mode.OFF
                    logger.info(
                        "Qwen-Image 2.1 Turbo（8步）跳过区域编译以消除每次换新提示词的"
                        " ~12s 重编译开销（保留 SageAttention + FP8 Tensor Core）。"
                    )
                transformer, applied = apply_cache_and_compile(
                    transformer,
                    cache_strategy=plan.cache_strategy,
                    cache_threshold=plan.cache_threshold,
                    compile_mode=eff_compile_mode,
                )
                if any(tag.startswith("regional_compile(") for tag in applied):
                    self._compiled_ids.add(spec.primary_component)
                    primary_entry.handle = transformer
            else:
                transformer, _ = apply_cache_and_compile(
                    transformer,
                    cache_strategy=plan.cache_strategy,
                    cache_threshold=plan.cache_threshold,
                    compile_mode=plan.compile_mode.OFF,
                )
            has_cfg = guidance_scale > 1.0 and ComponentId.H3_TEXT_ENCODER not in spec.dependencies
            reset_taylor_cache(transformer, num_branches=2 if has_cfg else 1)
            apply_chunked_feed_forward(transformer)

        seed = int(ctx.payload.get("seed", 42))
        creativity = max(0.0, min(1.0, float(ctx.payload.get("creativity", 0.0))))
        prompt = str(ctx.payload.get("prompt", ""))
        negative_prompt = str(ctx.payload.get("negative_prompt", "")).strip()
        loras_payload = ctx.payload.get("loras", ())
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16
        ctx.metrics.update(
            steps=steps,
            dit_quant=primary_entry.quant_mode.value,
            execution_tier=ctx.execution_tier.value,
            offload_requested=plan.offload_engine.value,
            cache_strategy=plan.cache_strategy.value,
            attention=None if isolate_h3_phases else attn_active,
            phase_isolation=isolate_h3_phases,
        )
        if ComponentId.H3_TEXT_ENCODER in spec.dependencies:
            ctx.metrics["encoder"] = plan.h3_text_encoder_mode.value
            te_entry = self._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
            if te_entry is not None:
                ctx.metrics["encoder_load_quant"] = te_entry.quant_mode.value
        plan_summary = f"attn={attn_active}, offload={plan.offload_engine.value}"
        self._unload_loras()

        try:
            png_meta = build_artifact_metadata(
                job_id=ctx.job_id,
                feature_id=ctx.feature_id.value,
                payload=ctx.payload,
            )
            rc = RunnerContext(
                ctx=ctx,
                spec=spec,
                plan=plan,
                primary_entry=primary_entry,
                transformer=transformer,
                isolate_h3_phases=isolate_h3_phases,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                prompt=prompt,
                negative_prompt=negative_prompt,
                loras_payload=loras_payload,
                dtype=dtype,
                plan_summary=plan_summary,
                png_meta=png_meta,
                report=report,
                torch_mod=torch_mod,
                creativity=creativity,
            )
            if ctx.feature_id in (FeatureId.IMAGE_T2I, FeatureId.IMAGE_EDIT):
                res = run_h3_image(self, rc)
            elif ctx.feature_id in (FeatureId.IMAGE_QWEN_21, FeatureId.IMAGE_QWEN_21_TURBO):
                res = run_qwen_image_21(self, rc)
            elif ctx.feature_id == FeatureId.IMAGE_FLUX3_KLEIN:
                res = run_flux3_klein(self, rc)
            elif ctx.feature_id in (
                FeatureId.VIDEO_WAN22_T2V_A14B,
                FeatureId.VIDEO_WAN22_I2V_A14B,
            ):
                res = run_wan22_video(self, rc)
            else:
                res = run_h3_video(self, rc, snap_flash_steps=_snap_hyperflow_flash_steps)

            if res.transformer is not None:
                transformer = res.transformer
            ctx.metrics["compiled"] = spec.primary_component in self._compiled_ids
            return res.artifacts
        finally:
            self._unload_loras()
            if (
                transformer is not None
                and ctx.execution_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM)
                and not getattr(transformer, "_h3_group_offload_applied", False)
                and hasattr(transformer, "to")
            ):
                with contextlib.suppress(Exception):
                    transformer.to("cpu")
            _flush_cuda_cache()
