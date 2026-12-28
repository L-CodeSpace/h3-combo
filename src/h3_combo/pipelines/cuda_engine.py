from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from h3_combo.acceleration import (
    AccelerationConfig,
    CacheStrategy,
    OffloadEngine,
    apply_attention_backend,
    apply_cache_and_compile,
    apply_offload_engine,
    build_quantization_config,
    compute_dynamic_vram_reserve_gb,
    configure_cuda_global_flags,
    remove_partial_block_swap,
    remove_taylor_cache,
    reset_taylor_cache,
    resolve_acceleration_plan,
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
from h3_combo.pipelines.hf_progress import (
    DownloadCancelledError,
    download_hf_component_with_progress,
)
from h3_combo.pipelines.media_io import (
    align_dimension,
    align_h3_num_frames,
    align_wan_num_frames,
    build_artifact_metadata,
    load_rgb_image,
    mux_video_and_audio_mp4,
    save_png_with_metadata,
    save_thumbnail_webp,
)
from h3_combo.pipelines.prompt_cache import PromptEmbeddingCache
from h3_combo.pipelines.prompt_compilers import (
    build_rule_enhanced_prompt,
    compile_flux3_layout_prompt,
    compile_qwen21_prompt,
)
from h3_combo.pipelines.quant_loaders import (
    _filter_supported_pipe_kwargs,
    _patch_finegrained_fp8_fallback,
    _patch_pruned_curve_adaln,
    _promote_torchao_int8_dit_to_sm89_fp8,
    _prune_h3_text_encoder_unused_tail,
    _resolve_direct_diffusers_class,
    _wrap_convrot_hadamard_linears,
    _wrap_raw_fp8_modules,
    _wrap_scaled_fp8_modules,
    attach_wan_lightning_lora,
    clear_wan_lightning_lora,
)
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker
from h3_combo.scheduler.manager import ModelManager
from h3_combo.scheduler.queue import JobContext, JobStage, ProgressReporter

logger = logging.getLogger(__name__)

# 显式保留兼容重导出，避免外部调用方或单元测试直接导入中断
__all__ = [
    "H3CudaEngine",
    "_filter_supported_pipe_kwargs",
    "_patch_finegrained_fp8_fallback",
    "_patch_pruned_curve_adaln",
    "_prune_h3_text_encoder_unused_tail",
    "_resolve_direct_diffusers_class",
    "_wrap_convrot_hadamard_linears",
    "_wrap_raw_fp8_modules",
    "build_rule_enhanced_prompt",
    "compile_flux3_layout_prompt",
    "compile_qwen21_prompt",
]


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """判断异常是否属于 PyTorch CUDA 显存不足（OutOfMemoryError）。"""
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "out of memory" in msg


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


def _prewarm_file_page_cache(path: Path, *, min_bytes: int = 1024**3) -> None:
    """对 >= 1 GB 的 safetensors 执行多线程顺序预读，吃满 SSD 带宽避免单线程慢缺页。"""
    try:
        file_size = path.stat().st_size
    except OSError:
        return
    if file_size < min_bytes:
        return
    chunk_size = 64 * 1024 * 1024
    offsets = list(range(0, file_size, chunk_size))
    workers = min(8, max(2, len(offsets)))

    def _read_slice(offset: int) -> None:
        with path.open("rb") as f:
            f.seek(offset)
            remaining = min(chunk_size, file_size - offset)
            while remaining > 0:
                buf = f.read(min(8 * 1024 * 1024, remaining))
                if not buf:
                    break
                remaining -= len(buf)

    with contextlib.suppress(Exception), ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_read_slice, offsets))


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
        self._prompt_cache = PromptEmbeddingCache(max_entries=32, max_bytes=512 * 1024 * 1024)
        # 持久化 torch.compile / Triton 编译缓存到 cache_dir，重启后直接秒复用
        inductor_dir = self.settings.cache_dir / "inductor_cache"
        triton_dir = self.settings.cache_dir / "triton_cache"
        with contextlib.suppress(OSError):
            inductor_dir.mkdir(parents=True, exist_ok=True)
            triton_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
            os.environ.setdefault("TRITON_CACHE_DIR", str(triton_dir))

    def attach_manager(self, manager: ModelManager) -> None:
        self._manager = manager

    def clear_pipeline_cache(self) -> None:
        """清空缓存的 ModularPipeline 轻量骨架与跨请求提示词 Embedding 缓存。"""
        with self._pipe_lock:
            self._pipe_cache.clear()
        self._prompt_cache.clear()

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

            # audio_vae 为 fp32 音频解码器，始终固定使用原生 SDPA 防止全局 attention 切换破坏音轨
            audio_vae = getattr(pipe, "audio_vae", None)
            if audio_vae is not None and hasattr(audio_vae, "set_attention_backend"):
                with contextlib.suppress(Exception):
                    audio_vae.set_attention_backend("native")

            self._pipe_cache[cache_key] = pipe
            return pipe

    def _ensure_h3_text_encoder_group_offload(self, te_model: Any) -> None:
        """在显存 < 36 GB（如 L4 22 GB）时对 32B 文本编码器启用 leaf_level 分层流式卸载防 OOM。

        使用 `leaf_level` 而非 `block_level`：部分 Diffusers 版本在 `encoders.py` 中直接调用
        `text_encoder.model(...)`（绕过顶层 `Qwen3VLForConditionalGeneration` 钩子），导致
        `block_level` 下 `embed_tokens` 滞留 CPU；`leaf_level` 为每个叶子层（含 `embed_tokens`）
        单独挂钩，无论上层怎么调用都能自动迁入 CUDA 并保持峰值显存 < 2 GB，同时原生被
        `ComponentsManager._is_group_offload_enabled` 识别跳过整块搬运。
        """
        if (
            te_model is None
            or not self.hardware.cuda_available
            or self.hardware.usable_vram_gb >= 36.0
            or getattr(te_model, "_h3_group_offload_applied", False)
        ):
            return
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
        """直接反序列化 Unsloth 预量化 TorchAO 单文件（Int8Tensor / Float8Tensor）并注入空壳模型。

        借鉴 ComfyUI Direct-to-GPU 策略：当目标层级为 VRAM 且实时空闲显存充裕时，
        直接通过 `safe_open(..., device='cuda')` 流式直载到显存，并在 GPU 上完成 TorchAO
        解包与 SM89 Int8->FP8 原地转写（省去 CPU 拷贝与慢速反量化，6-14 GB 加载压到 5-15 秒）。
        """
        accelerate_mod = importlib.import_module("accelerate")
        hf_hub = importlib.import_module("huggingface_hub")
        safetensors_mod = importlib.import_module("safetensors")

        cfg_repo = source.config_repo_id or source.repo_id
        cfg_sub = source.config_subfolder

        # 0. 先读取单文件权重与元数据；全显存目标且实时空闲显存足够时直载 CUDA
        _prewarm_file_page_cache(local_weight_path)
        load_device = "cpu"
        if (
            target_tier == StorageTier.VRAM
            and self.hardware.cuda_available
            and component_id not in (ComponentId.WAN22_T2V_HIGH_14B, ComponentId.WAN22_I2V_HIGH_14B)
        ):
            with contextlib.suppress(Exception):
                torch_mod_dl = importlib.import_module("torch")
                if torch_mod_dl.cuda.is_available():
                    file_bytes = local_weight_path.stat().st_size
                    free_vram, _ = torch_mod_dl.cuda.mem_get_info()
                    if free_vram >= int(file_bytes * 1.25):
                        load_device = "cuda:0"

        raw_sd: dict[str, Any] = {}
        metadata: dict[str, str] = {}
        try:
            with safetensors_mod.safe_open(
                str(local_weight_path), framework="pt", device=load_device
            ) as handle:
                metadata = dict(handle.metadata() or {})
                for key in handle.keys():  # noqa: SIM118
                    raw_sd[key] = handle.get_tensor(key)
            if load_device.startswith("cuda"):
                logger.info(
                    "已启用 ComfyUI 风格 safetensors 直载 GPU（%s -> %s）",
                    component_id.value,
                    load_device,
                )
        except Exception as exc:
            if load_device != "cpu":
                logger.warning("Direct-to-GPU 直载失败（%s），自动回退 CPU 加载。", exc)
                raw_sd.clear()
                _flush_cuda_cache()
                with safetensors_mod.safe_open(
                    str(local_weight_path), framework="pt", device="cpu"
                ) as handle:
                    metadata = dict(handle.metadata() or {})
                    for key in handle.keys():  # noqa: SIM118
                        raw_sd[key] = handle.get_tensor(key)
            else:
                raise

        unsloth_meta: dict[str, Any] = {}
        raw_umeta = metadata.get("unsloth_metadata")
        if raw_umeta:
            with contextlib.suppress(Exception):
                parsed_umeta = json.loads(raw_umeta)
                if isinstance(parsed_umeta, dict):
                    unsloth_meta = parsed_umeta

        is_pruned_curve = unsloth_meta.get("adaln_form") == "curve"
        curve_dim = int(unsloth_meta.get("curve_dim", 8)) if is_pruned_curve else 0
        curve_grid = int(unsloth_meta.get("curve_grid", 1025)) if is_pruned_curve else 0

        # 1. 在 meta 设备创建零内存占用的模型骨架
        if kind == ComponentKind.TEXT_ENCODER:
            transformers_mod = importlib.import_module("transformers")
            cfg_kwargs: dict[str, Any] = {
                "cache_dir": str(self.settings.cache_dir),
                "token": self.settings.hf_token,
            }
            if cfg_sub:
                cfg_kwargs["subfolder"] = cfg_sub
            config = transformers_mod.AutoConfig.from_pretrained(cfg_repo, **cfg_kwargs)
            archs = getattr(config, "architectures", None) or ()
            model_cls = (
                getattr(transformers_mod, str(archs[0]), None) if archs else None
            ) or getattr(
                transformers_mod,
                "Qwen3VLForConditionalGeneration",
                transformers_mod.AutoModel,
            )
            with accelerate_mod.init_empty_weights():
                model = (
                    model_cls._from_config(config)
                    if hasattr(model_cls, "_from_config")
                    else model_cls(config)
                )
        else:
            diffusers_mod = importlib.import_module("diffusers")
            cfg_filename = f"{cfg_sub.rstrip('/')}/config.json" if cfg_sub else "config.json"
            cfg_path = hf_hub.hf_hub_download(
                repo_id=cfg_repo,
                filename=cfg_filename,
                cache_dir=str(self.settings.cache_dir),
                token=self.settings.hf_token,
            )
            cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            if is_pruned_curve and curve_dim > 0:
                cfg_dict["time_embed_dim"] = curve_dim
            cls_name = str(cfg_dict.get("_class_name", "")).strip()
            model_cls = getattr(diffusers_mod, cls_name, None) if cls_name else None
            if model_cls is None:
                msg = (
                    f"无法在 diffusers 中找到预量化模型类 '{cls_name}'"
                    f"（组件 {component_id.value}）。"
                )
                raise RuntimeError(msg)
            with accelerate_mod.init_empty_weights():
                model = model_cls.from_config(cfg_dict)
                if is_pruned_curve and curve_dim > 0:
                    adaln_out_name = str(unsloth_meta.get("adaln_out_dtype", "")).strip()
                    adaln_out_dt = dtype
                    if adaln_out_name:
                        with contextlib.suppress(Exception):
                            torch_mod_tmp = importlib.import_module("torch")
                            adaln_out_dt = getattr(torch_mod_tmp, adaln_out_name, dtype)
                    patched_adaln = _patch_pruned_curve_adaln(
                        model,
                        curve_grid=curve_grid,
                        curve_dim=curve_dim,
                        adaln_out_dtype=adaln_out_dt,
                    )
                    logger.info(
                        "已为单文件预量化模型 %s 适配 AdaLN-Pruned 查表"
                        "（curve=%d×%d，适配 %d 个子模块）",
                        component_id.value,
                        curve_grid,
                        curve_dim,
                        patched_adaln,
                    )

        # 2. 反序列化 TorchAO 量化子类张量（Int8Tensor / Float8Tensor）
        has_torchao_meta = any(
            ("Float8Tensor" in v or "Int8Tensor" in v or "AffineQuantizedTensor" in v)
            for v in metadata.values()
        )
        state_dict: dict[str, Any] = raw_sd
        if has_torchao_meta:
            unflatten_fn: Any = None
            for mod_name in (
                "torchao.prototype.safetensors.safetensors_support",
                "torchao.safetensors",
            ):
                with contextlib.suppress(ImportError):
                    mod = importlib.import_module(mod_name)
                    unflatten_fn = getattr(mod, "unflatten_tensor_state_dict", None)
                    if unflatten_fn is not None:
                        break
            if unflatten_fn is None:
                msg = (
                    "加载 Unsloth 预量化 TorchAO 权重需要 torchao>=0.18 的 "
                    "unflatten_tensor_state_dict 支持，请升级 torchao。"
                )
                raise RuntimeError(msg)
            unflattened = unflatten_fn(raw_sd, metadata)
            if isinstance(unflattened, tuple):
                reconstructed = unflattened[0]
                leftover = (
                    unflattened[1]
                    if len(unflattened) > 1 and isinstance(unflattened[1], dict)
                    else {}
                )
                state_dict = {**leftover, **reconstructed}
            elif isinstance(unflattened, dict):
                state_dict = unflattened
            else:
                msg = f"TorchAO unflatten_tensor_state_dict 返回了未知类型：{type(unflattened)}"
                raise TypeError(msg)

        # 2.5 Comfy-Org Wan 2.2 原生键名映射 + FP8-Scaled 缩放因子分离
        fp8_weight_scales: dict[str, Any] = {}
        is_wan_transformer = type(model).__name__ == "WanTransformer3DModel"
        if is_wan_transformer and any(
            k.startswith(("blocks.", "model.diffusion_model.")) for k in state_dict
        ):
            sfu_mod = importlib.import_module("diffusers.loaders.single_file_utils")
            convert_fn = getattr(sfu_mod, "convert_wan_transformer_to_diffusers", None)
            if callable(convert_fn):
                state_dict = convert_fn(state_dict)

        for key in list(state_dict.keys()):
            if key == "scaled_fp8" or key.endswith((".scale_input", ".comfy_quant")):
                state_dict.pop(key)
            elif key.endswith(".scale_weight"):
                fp8_weight_scales[key[: -len(".scale_weight")]] = state_dict.pop(key)

        if is_wan_transformer and fp8_weight_scales:
            # Comfy-Org FP8 权重中的非 FP8 层（patch_embedding / norm / modulation / bias）
            # 默认为 float16，统一转成 compute dtype（BF16）以与 UMT5/VAE 对齐并杜绝 FP16 溢出。
            torch_mod_cast = importlib.import_module("torch")
            for key, tensor in list(state_dict.items()):
                if (
                    hasattr(tensor, "dtype")
                    and tensor.dtype == torch_mod_cast.float16
                    and dtype != torch_mod_cast.float16
                ):
                    state_dict[key] = tensor.to(dtype=dtype)

        # 3. 按 assign=True 原地注入预量化张量，保留 Float8Tensor/Int8Tensor 子类语义
        missing, unexpected = model.load_state_dict(state_dict, assign=True, strict=False)
        if hasattr(model, "tie_weights"):
            with contextlib.suppress(Exception):
                model.tie_weights()
        if fp8_weight_scales:
            wrapped_scaled = _wrap_scaled_fp8_modules(model, fp8_weight_scales, dtype)
            if wrapped_scaled > 0:
                logger.info(
                    "已为单文件 FP8-Scaled 模型 %s 的 %d 个线性层启用按层缩放反量化（计算精度=%s）",
                    component_id.value,
                    wrapped_scaled,
                    dtype,
                )
        # Unsloth 预转换 FP8 文本编码器使用原生 float8_e4m3fn 权重（diffusers_layerwise 格式），
        # 需为裸 FP8 线性层挂载按层动态反量化包装器，避免 F.linear 报 BFloat16 != Float8_e4m3fn。
        wrapped_fp8 = _wrap_raw_fp8_modules(model, dtype)
        if wrapped_fp8 > 0:
            logger.info(
                "已为单文件预量化模型 %s 的 %d 个裸 FP8 层启用按层动态转换（计算精度=%s）",
                component_id.value,
                wrapped_fp8,
                dtype,
            )
        # SM89+（L4 / 4090 / H100）上将 TorchAO Int8WeightOnly DiT 线性层原地转写为
        # 1-byte FP8-Scaled，直连硬件 242 TFLOPS FP8 Tensor Core (_scaled_mm)，提速 3-4 倍
        if (
            self.hardware.supports_fp8
            and has_torchao_meta
            and kind in (ComponentKind.DIT_IMAGE, ComponentKind.DIT_VIDEO)
            and unsloth_meta.get("activation_rotation") != "convrot_hadamard_v1"
        ):
            promoted_fp8 = _promote_torchao_int8_dit_to_sm89_fp8(model, dtype)
            if promoted_fp8 > 0:
                logger.info(
                    "已将 %s 的 %d 个 TorchAO Int8 层转写为 SM89 硬件 FP8-Scaled (_scaled_mm)",
                    component_id.value,
                    promoted_fp8,
                )
            if load_device.startswith("cuda"):
                # 直载 GPU + 原地 FP8 转写会产生临时 FP32 显存碎片，立即归还 CachingAllocator，
                # 确保后续 mem_get_info() 读到真实空闲显存（如 Qwen 2.1 全常驻判断）。
                _flush_cuda_cache()
        # Unsloth INT8-ConvRot 权重已对指定线性层烘焙 Hadamard 旋转（W <- W @ H），
        # 需在输入端挂载对称 Hadamard 旋转包装器以保证数值严格等价。
        if unsloth_meta.get("activation_rotation") == "convrot_hadamard_v1":
            rot_group = int(unsloth_meta.get("activation_rotation_group", 256))
            rot_fqns = {str(x) for x in (unsloth_meta.get("activation_rotation_fqns") or ())}
            wrapped_rot = _wrap_convrot_hadamard_linears(model, rot_fqns, rot_group)
            logger.info(
                "已为单文件预量化模型 %s 的 %d 个 ConvRot 线性层启用 Hadamard 旋转（group=%d）",
                component_id.value,
                wrapped_rot,
                rot_group,
            )
        if missing:
            logger.debug(
                "单文件预量化模型 %s 存在 %d 个未匹配键（首项：%s）",
                component_id.value,
                len(missing),
                missing[0],
            )
        if unexpected:
            logger.debug(
                "单文件预量化模型 %s 存在 %d 个多余键（首项：%s）",
                component_id.value,
                len(unexpected),
                unexpected[0],
            )
        model.requires_grad_(False)
        return model

    def load_component(
        self,
        component_id: ComponentId,
        tier: StorageTier,
        quant_mode: QuantMode,
        *,
        stop_event: threading.Event | None = None,
        report_loader_activity: bool = True,
    ) -> Any:
        """从 Hugging Face Hub 加载单个组件权重（支持预量化单文件与目录）并放置到指定层级。"""
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"组件 {component_id.value} 加载已取消。")

        torch_mod = importlib.import_module("torch")
        diffusers_mod = importlib.import_module("diffusers")
        spec = COMPONENTS[component_id]
        source = resolve_component_source(
            spec,
            quant=quant_mode,
            supports_fp8=self.hardware.supports_fp8,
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
            transformers_mod = importlib.import_module("transformers")
            te_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                **common_kwargs,
            }
            if source.subfolder:
                te_kwargs["subfolder"] = source.subfolder
            if q_cfg is not None:
                te_kwargs["quantization_config"] = q_cfg
            te_cls = getattr(
                transformers_mod,
                "Qwen3VLForConditionalGeneration",
                transformers_mod.AutoModel,
            )
            if component_id == ComponentId.H3_TEXT_ENCODER:
                # 在加载前直接把 config.text_config.num_hidden_layers 裁为 51，
                # 让 from_pretrained 根本不从磁盘读取第 51..63 层（节省 ~6.5 GB 磁盘读与内存）。
                with contextlib.suppress(Exception):
                    cfg_kw = {
                        "cache_dir": str(self.settings.cache_dir),
                        "token": self.settings.hf_token,
                    }
                    if source.subfolder:
                        cfg_kw["subfolder"] = source.subfolder
                    te_cfg = transformers_mod.AutoConfig.from_pretrained(source.repo_id, **cfg_kw)
                    text_cfg = getattr(te_cfg, "text_config", None)
                    if text_cfg is not None and getattr(text_cfg, "num_hidden_layers", 0) > 51:
                        text_cfg.num_hidden_layers = 51
                        if getattr(text_cfg, "layer_types", None):
                            text_cfg.layer_types = text_cfg.layer_types[:51]
                        te_kwargs["config"] = te_cfg
            model = te_cls.from_pretrained(source.repo_id, **te_kwargs)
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

    @staticmethod
    def _release_module_hooks_and_cuda(mod: Any) -> None:
        """解除 Partial BlockSwap / TaylorSeer / Accelerate / Diffusers 钩子并将模块迁出 CUDA。"""
        if mod is None:
            return
        with contextlib.suppress(Exception):
            remove_partial_block_swap(mod)
        with contextlib.suppress(Exception):
            remove_taylor_cache(mod)
        with contextlib.suppress(Exception):
            acc_hooks = importlib.import_module("accelerate.hooks")
            if hasattr(acc_hooks, "remove_hook_from_module"):
                acc_hooks.remove_hook_from_module(mod, recurse=True)
        with contextlib.suppress(Exception):
            diff_hooks = importlib.import_module("diffusers.hooks")
            if hasattr(diff_hooks, "HookRegistry"):
                for sub in mod.modules() if hasattr(mod, "modules") else (mod,):
                    reg = getattr(sub, "_diffusers_hook", None)
                    if reg is not None and hasattr(reg, "hooks"):
                        for hook_name in list(reg.hooks.keys()):
                            with contextlib.suppress(Exception):
                                reg.remove_hook(hook_name, recurse=False)
        if hasattr(mod, "to"):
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
        """执行推理，自动过滤流水线不支持的多余参数，并在 CUDA OOM 时降级换页重试一次。"""
        safe_kwargs = _filter_supported_pipe_kwargs(pipe, call_kwargs)
        try:
            return pipe(**safe_kwargs)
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
            return pipe(**safe_kwargs)

    def _should_isolate_h3_phases(self, component_id: ComponentId) -> bool:
        """在 53 GB 等小内存容器上，为共享 32B 编码器的 H3 家族启用双阶段内存隔离。

        Colab L4 物理内存仅 53 GB，同时常驻 25 GB（裁剪后）32B 文本编码器与 15~19 GB DiT 主干
        会在两者页面全部换入后逼近/触发容器 OOM Killer。双阶段模式在编码后立即释放 32B 编码器
        再载入 DiT 主干，使全程内存峰值严格压低在 28 GB 以内。
        """
        h3_dit_ids = (
            ComponentId.H3_IMAGE_DIT_33B,
            ComponentId.H3_FLASH_FL2VA_14B,
            ComponentId.H3_FLASH_REF2VA_14B,
            ComponentId.H3_PRUNED_FL2VA_20B,
            ComponentId.H3_PRUNED_REF2VA_20B,
            ComponentId.H3_PRO_FL2VA_33B,
            ComponentId.H3_PRO_REF2VA_33B,
            ComponentId.H3_VIGGLE_ANIMATE_20B,
            ComponentId.H3_VIGGLE_REMAKE_20B,
        )
        return (
            self.hardware.cuda_available
            and self.hardware.total_ram_gb < 64.0
            and component_id in h3_dit_ids
        )

    @staticmethod
    def _detach_and_purge_component(
        pipe: Any,
        manager_entry: Any | None,
        pipe_attr_name: str,
    ) -> None:
        """从 ModularPipeline、ComponentsManager 与内存池句柄中彻底解绑重组件并归还宿主机内存。"""
        cm = getattr(pipe, "components_manager", None) or getattr(pipe, "_components_manager", None)
        if cm is not None and hasattr(cm, "get_ids") and hasattr(cm, "remove"):
            with contextlib.suppress(Exception):
                for cid in list(cm.get_ids(names=pipe_attr_name) or ()):
                    with contextlib.suppress(Exception):
                        cm.remove(cid)
        if hasattr(pipe, "update_components"):
            with contextlib.suppress(Exception):
                pipe.update_components(**{pipe_attr_name: None})
        if hasattr(pipe, pipe_attr_name):
            with contextlib.suppress(Exception):
                setattr(pipe, pipe_attr_name, None)
        if manager_entry is not None:
            manager_entry.handle = None
        _flush_cuda_cache()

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
    ) -> tuple[Any, Any, list[str]]:
        """在 <64 GB 内存容器上以两阶段内存隔离执行 MiniMax-H3 / H3-Image ModularPipeline。

        阶段 1：先清空 DiT 主干内存 -> 仅运行 before_encode + text_encoder（峰值 ~28 GB）。
        阶段隔离：立即释放 32B 文本编码器并触发 malloc_trim -> 内存回落至 ~4 GB。
        阶段 2：从本地缓存重加载 DiT 主干 -> 运行 vae_encoder + denoise + decode（峰值 ~24 GB）。
        """
        blocks_obj = getattr(pipe, "_blocks", None)
        sub_blocks = getattr(blocks_obj, "sub_blocks", None)
        sub_items = list(sub_blocks.items()) if isinstance(sub_blocks, dict) else []
        te_idx = next((i for i, (name, _) in enumerate(sub_items) if name == "text_encoder"), -1)
        if te_idx < 0 or blocks_obj is None:
            # 非标准分块结构回退常规执行
            transformer = primary_entry.handle
            if transformer is None:
                transformer = self.load_component(
                    primary_component_id, primary_entry.tier, primary_entry.quant_mode
                )
                primary_entry.handle = transformer
            out = self._run_pipe_with_oom_fallback(
                pipe=pipe,
                transformer=transformer,
                call_kwargs=call_kwargs,
                current_offload=plan.offload_engine,
                report=report,
                steps=steps,
            )
            return out, transformer, []

        torch_mod = importlib.import_module("torch")
        mp_mod = importlib.import_module("diffusers.modular_pipelines.modular_pipeline")
        pipeline_state_cls = mp_mod.PipelineState

        safe_kwargs = _filter_supported_pipe_kwargs(pipe, call_kwargs)
        output_key = safe_kwargs.pop("output", None)

        # 按 ModularPipeline.__call__ 相同语义填充 PipelineState
        state = pipeline_state_cls()
        passed_kwargs = dict(safe_kwargs)
        for expected_input_param in getattr(blocks_obj, "inputs", ()):
            name = expected_input_param.name
            default = expected_input_param.default
            kwargs_type = expected_input_param.kwargs_type
            if name in passed_kwargs:
                state.set(name, passed_kwargs.pop(name), kwargs_type)
            elif kwargs_type is not None and kwargs_type in passed_kwargs:
                kwargs_dict = passed_kwargs.pop(kwargs_type)
                for k, v in kwargs_dict.items():
                    state.set(k, v, kwargs_type)
            elif name is not None and name not in state.values and default is not None:
                state.set(name, default, kwargs_type)

        phase1_blocks = sub_items[: te_idx + 1]
        phase2_blocks = sub_items[te_idx + 1 :]

        # 跨请求提示词 Embedding 缓存：纯文生图/纯文生视频命中时，
        # 直接跳过卸载 DiT + 重载 32B Qwen3-VL + 编码整套流程（单次省下 ~1-2 分钟）！
        has_visual_te_inputs = any(
            k in safe_kwargs for k in ("references", "image", "last_image", "mask_image", "video")
        )
        phase1_cache_key: str | None = None
        cached_phase1: dict[str, Any] | None = None
        if getattr(plan, "enable_prompt_cache", True) and not has_visual_te_inputs:
            phase1_cache_key = PromptEmbeddingCache.make_key(
                f"h3_phase1:{primary_component_id.value}:{transformer_key}",
                prompt=str(safe_kwargs.get("prompt", "")),
                negative_prompt=str(safe_kwargs.get("negative_prompt", "")),
                extra={"do_cfg": float(safe_kwargs.get("guidance_scale", 1.0)) > 1.0},
            )
            cached_phase1 = self._prompt_cache.get(phase1_cache_key)

        if cached_phase1 is not None and hasattr(state, "intermediates"):
            for k, v in cached_phase1.items():
                state.intermediates[k] = v
            report(
                JobStage.ENCODE,
                0,
                steps,
                "命中提示词缓存，已跳过 32B 编码器直达去噪推理...",
            )
            logger.info(
                "H3 双阶段命中提示词 Embedding 缓存（%s），跳过 32B 文本编码器载入与推理。",
                primary_component_id.value,
            )
        else:
            # 阶段 1 前：先释放 DiT 主干，确保 32B 文本编码器独占宿主机内存
            if primary_entry.handle is not None:
                self._compiled_ids.discard(primary_component_id)
                self._detach_and_purge_component(pipe, primary_entry, transformer_key)

            if te_entry is not None:
                if te_entry.handle is None:
                    report(
                        JobStage.ENCODE,
                        0,
                        steps,
                        "正在从本地高速盘载入 32B 编码器（低内存双阶段 1/2）...",
                    )
                    te_entry.handle = self.load_component(
                        ComponentId.H3_TEXT_ENCODER,
                        te_entry.tier,
                        te_entry.quant_mode,
                        report_loader_activity=False,
                    )
                self._ensure_h3_text_encoder_group_offload(te_entry.handle)
                stage1_update: dict[str, Any] = {"text_encoder": te_entry.handle}
                if vae_entry is not None and vae_entry.handle is not None:
                    stage1_update["vae"] = vae_entry.handle
                pipe.update_components(**stage1_update)

            report(JobStage.ENCODE, 0, steps, "正在编码提示词与参考素材（低内存双阶段 1/2）...")
            self._log_memory_checkpoint("H3 双阶段 1/2 文本编码前")
            before_keys = (
                set(state.intermediates.keys())
                if isinstance(getattr(state, "intermediates", None), dict)
                else set()
            )
            with torch_mod.no_grad():
                for _blk_name, blk in phase1_blocks:
                    pipe, state = blk(pipe, state)
            self._log_memory_checkpoint("H3 双阶段 1/2 文本编码完成")

            if phase1_cache_key is not None and isinstance(
                getattr(state, "intermediates", None), dict
            ):
                added = {
                    k: v
                    for k, v in state.intermediates.items()
                    if k not in before_keys and v is not None
                }
                if added:
                    with contextlib.suppress(Exception):
                        self._prompt_cache.put(phase1_cache_key, added)

            # 阶段隔离屏障：立即释放 32B 文本编码器，将内存回落至 ~4 GB
            if te_entry is not None:
                self._detach_and_purge_component(pipe, te_entry, "text_encoder")
            self._log_memory_checkpoint("H3 双阶段 32B 编码器已释放")

        # 阶段 2：优先复用已驻留 DiT 主干，否则从本地缓存重加载后执行 vae_encoder + denoise + decode
        if primary_entry.handle is not None:
            transformer = primary_entry.handle
        else:
            report(
                JobStage.DENOISE, 0, steps, "正在载入 DiT 主干进入去噪推理（低内存双阶段 2/2）..."
            )
            transformer = self.load_component(
                primary_component_id,
                primary_entry.tier,
                primary_entry.quant_mode,
                report_loader_activity=False,
            )
            primary_entry.handle = transformer
        apply_attention_backend(transformer, plan.attention_backend)
        if plan.cache_strategy != CacheStrategy.TAYLOR_SEER:
            remove_taylor_cache(transformer)
        if primary_component_id not in self._compiled_ids:
            transformer, _ = apply_cache_and_compile(
                transformer,
                cache_strategy=plan.cache_strategy,
                cache_threshold=plan.cache_threshold,
                compile_mode=plan.compile_mode,
            )
            if plan.compile_mode.value != "off":
                self._compiled_ids.add(primary_component_id)
                primary_entry.handle = transformer
        elif plan.cache_strategy == CacheStrategy.TAYLOR_SEER:
            transformer, _ = apply_cache_and_compile(
                transformer,
                cache_strategy=plan.cache_strategy,
                cache_threshold=plan.cache_threshold,
                compile_mode=plan.compile_mode.OFF,
            )
        reset_taylor_cache(
            transformer,
            num_branches=2 if float(safe_kwargs.get("guidance_scale", 1.0)) > 1.0 else 1,
        )

        stage2_update: dict[str, Any] = {transformer_key: transformer}
        if vae_entry is not None and vae_entry.handle is not None:
            stage2_update["vae"] = vae_entry.handle
        pipe.update_components(**stage2_update)
        mounted_loras = self._apply_loras(pipe, effective_loras)
        h3_reserve_gb = compute_dynamic_vram_reserve_gb(
            is_video="num_frames" in safe_kwargs,
            height=int(safe_kwargs.get("height", 1024)),
            width=int(safe_kwargs.get("width", 1024)),
            duration_sec=float(safe_kwargs.get("num_frames", 120)) / 24.0,
        )
        apply_offload_engine(
            pipe, transformer, plan.offload_engine, self.hardware, reserve_vram_gb=h3_reserve_gb
        )

        self._log_memory_checkpoint("H3 双阶段 2/2 去噪开始")
        try:
            with torch_mod.no_grad():
                for _blk_name, blk in phase2_blocks:
                    pipe, state = blk(pipe, state)
        finally:
            for component in getattr(pipe, "components", {}).values():
                if hasattr(component, "_reset_stateful_cache"):
                    component._reset_stateful_cache()
        self._log_memory_checkpoint("H3 双阶段 2/2 去噪解码完成")

        if output_key is None:
            return state, transformer, mounted_loras
        return state.get(output_key), transformer, mounted_loras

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
        if not spec.cuda_supported:
            msg = spec.unsupported_reason or f"功能 '{spec.display_name}' 暂未支持真实 CUDA 推理。"
            raise RuntimeError(msg)
        plan = resolve_acceleration_plan(
            accel_config,
            self.hardware,
            is_distilled_flash=spec.is_distilled_flash,
            execution_tier=ctx.execution_tier,
        )
        configure_cuda_global_flags(plan.enable_tf32)

        primary_entry = self._manager.get_component_entry(spec.primary_component)
        isolate_h3_phases = self._should_isolate_h3_phases(spec.primary_component)
        if primary_entry is None or (primary_entry.handle is None and not isolate_h3_phases):
            msg = f"主干组件 '{spec.primary_component.value}' 尚未加载。"
            raise RuntimeError(msg)

        transformer = primary_entry.handle
        attn_active = plan.attention_backend.value
        steps = int(ctx.payload.get("steps", spec.default_steps))
        guidance_scale = float(ctx.payload.get("guidance_scale", spec.default_guidance_scale))
        if transformer is not None and not isolate_h3_phases:
            attn_active = apply_attention_backend(transformer, plan.attention_backend)
            if plan.cache_strategy != CacheStrategy.TAYLOR_SEER:
                remove_taylor_cache(transformer)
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
            elif plan.cache_strategy == CacheStrategy.TAYLOR_SEER:
                transformer, _ = apply_cache_and_compile(
                    transformer,
                    cache_strategy=plan.cache_strategy,
                    cache_threshold=plan.cache_threshold,
                    compile_mode=plan.compile_mode.OFF,
                )
            reset_taylor_cache(transformer, num_branches=2 if guidance_scale > 1.0 else 1)

        seed = int(ctx.payload.get("seed", 42))
        prompt = str(ctx.payload.get("prompt", ""))
        negative_prompt = str(ctx.payload.get("negative_prompt", "")).strip()
        loras_payload = ctx.payload.get("loras", ())
        dtype = torch_mod.bfloat16 if self.hardware.supports_bf16 else torch_mod.float16
        plan_summary = f"attn={attn_active}, offload={plan.offload_engine.value}"
        active_pipe: Any = None
        mounted_loras: list[str] = []

        try:
            png_meta = build_artifact_metadata(
                job_id=ctx.job_id,
                feature_id=ctx.feature_id.value,
                payload=ctx.payload,
            )
            # 图像生成与多图参考编辑（MiniMax-H3-Image）
            if ctx.feature_id in (
                FeatureId.IMAGE_T2I,
                FeatureId.IMAGE_EDIT,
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
                if not isolate_h3_phases:
                    update_map: dict[str, Any] = {"transformer": transformer}
                    if te_entry is not None and te_entry.handle is not None:
                        self._ensure_h3_text_encoder_group_offload(te_entry.handle)
                        update_map["text_encoder"] = te_entry.handle
                    if vae_entry is not None and vae_entry.handle is not None:
                        update_map["vae"] = vae_entry.handle
                    pipe.update_components(**update_map)
                    mounted_loras = self._apply_loras(pipe, loras_payload)

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    try:
                        pipe.vae.enable_tiling(tile_decode_batch_size=8)
                    except TypeError:
                        pipe.vae.enable_tiling()
                if not isolate_h3_phases:
                    apply_offload_engine(pipe, transformer, plan.offload_engine, self.hardware)

                width = align_dimension(int(ctx.payload.get("width", 1024)))
                height = align_dimension(int(ctx.payload.get("height", 1024)))
                call_kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "min_generation_area": width * height,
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
                mask_img_path = ctx.payload.get("mask_image_path")
                if mask_img_path:
                    call_kwargs["mask_image"] = load_rgb_image(Path(mask_img_path))

                if isolate_h3_phases:
                    images, transformer, mounted_loras = self._run_h3_modular_two_phase(
                        pipe=pipe,
                        primary_component_id=spec.primary_component,
                        primary_entry=primary_entry,
                        te_entry=te_entry,
                        vae_entry=vae_entry,
                        transformer_key="transformer",
                        call_kwargs=call_kwargs,
                        plan=plan,
                        effective_loras=list(loras_payload) if loras_payload else [],
                        report=report,
                        steps=steps,
                    )
                else:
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
                save_png_with_metadata(images[0], out_png, png_meta)
                return [out_png]

            # Qwen-Image 2.1（标准版 & 8 步 Turbo 版，免门禁 Unsloth 骨架 + 预量化组件）
            if ctx.feature_id in (FeatureId.IMAGE_QWEN_21, FeatureId.IMAGE_QWEN_21_TURBO):
                is_turbo = ctx.feature_id == FeatureId.IMAGE_QWEN_21_TURBO
                qwen_repo = (
                    "unsloth/Qwen-Image-2.1-Turbo-FP8" if is_turbo else "unsloth/Qwen-Image-2.1"
                )
                cache_key = "qwen_image_21_turbo" if is_turbo else "qwen_image_21"
                report(JobStage.ENCODE, 0, steps, f"正在准备 {spec.display_name} 推理流水线...")
                with self._pipe_lock:
                    pipe = self._pipe_cache.get(cache_key)
                    if pipe is None:
                        _ensure_wan_ftfy_available()
                        diffusers_mod = importlib.import_module("diffusers")
                        te_entry = self._manager.get_component_entry(
                            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER
                        )
                        vae_entry = self._manager.get_component_entry(ComponentId.QWEN_IMAGE_21_VAE)
                        pipe_kwargs: dict[str, Any] = {
                            "transformer": transformer,
                            "torch_dtype": dtype,
                            "cache_dir": str(self.settings.cache_dir),
                            "token": self.settings.hf_token,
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
                        self._pipe_cache[cache_key] = pipe
                active_pipe = pipe
                mounted_loras = self._apply_loras(pipe, loras_payload)

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    try:
                        pipe.vae.enable_tiling(tile_decode_batch_size=8)
                    except TypeError:
                        pipe.vae.enable_tiling()
                # QwenImage21Pipeline 是标准 DiffusionPipeline（无 ComponentsManager）：
                # 全组件总计 ~16.1 GB（TE 8.75 GB + DiT 6.76 GB + VAE 0.63 GB）。
                # L4（22.03 GB total / 20.03 GB usable）在独占显存时可 100% 全常驻 CUDA，零换页；
                # 若与其它模型共存导致当前空闲显存 < 10 GB，则自动启用 model_cpu_offload 防 OOM。
                qwen_offload = plan.offload_engine
                if qwen_offload == OffloadEngine.NONE_RESIDENT:
                    te_on_cuda = False
                    te_mod = getattr(pipe, "text_encoder", None)
                    if te_mod is not None:
                        with contextlib.suppress(StopIteration, Exception):
                            te_on_cuda = next(te_mod.parameters()).is_cuda
                    free_vram_gb = 0.0
                    if torch_mod.cuda.is_available():
                        with contextlib.suppress(Exception):
                            torch_mod.cuda.empty_cache()
                            free_vram_gb = torch_mod.cuda.mem_get_info()[0] / (1024**3)
                    can_full_vram = self.hardware.usable_vram_gb >= 19.0 and (
                        te_on_cuda or free_vram_gb >= 10.0
                    )
                    if can_full_vram and not getattr(pipe, "_h3_model_cpu_offload_applied", False):
                        pipe.to("cuda")
                        logger.info(
                            "Qwen-Image 2.1 全组件已常驻 CUDA 显存"
                            "（零 CPU 换页，当前空闲显存 %.2f GB）",
                            free_vram_gb,
                        )
                    elif hasattr(pipe, "enable_model_cpu_offload"):
                        if not getattr(pipe, "_h3_model_cpu_offload_applied", False):
                            pipe.enable_model_cpu_offload()
                            pipe._h3_model_cpu_offload_applied = True
                        qwen_offload = OffloadEngine.DIFFUSERS_AUTO_CPU
                else:
                    apply_offload_engine(pipe, transformer, qwen_offload, self.hardware)

                width = align_dimension(int(ctx.payload.get("width", 1024)))
                height = align_dimension(int(ctx.payload.get("height", 1024)))
                qwen_prompt = compile_qwen21_prompt(
                    prompt,
                    transparent_background=bool(ctx.payload.get("transparent_background", False)),
                    qwen_layer_mode=str(ctx.payload.get("qwen_layer_mode", "none")),
                    poster_text=str(ctx.payload.get("poster_text", "")),
                )
                qwen_kwargs: dict[str, Any] = {
                    "prompt": qwen_prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "true_cfg_scale": 1.0 if is_turbo else guidance_scale,
                    "generator": torch_mod.Generator("cuda").manual_seed(seed),
                    "callback_on_step_end": self._build_step_callback(
                        ctx, report, steps, plan_summary
                    ),
                }
                if not is_turbo and guidance_scale > 1.0:
                    # 上游 QwenImage21Pipeline 要求 true_cfg_scale > 1 时提供 negative_prompt
                    # 才激活真正的 CFG，未填时默认传空字符串 "" 以免静默退化为 1.0。
                    qwen_kwargs["negative_prompt"] = negative_prompt or ""
                ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
                if ref_paths:
                    loaded_refs = [load_rgb_image(p) for p in ref_paths]
                    qwen_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs
                mask_img_path = ctx.payload.get("mask_image_path")
                if mask_img_path:
                    qwen_kwargs["mask_image"] = load_rgb_image(Path(mask_img_path))

                # 纯文生图启用跨请求提示词 Embedding 缓存（换种子/批处理跳过 8.75 GB Qwen-VL 编码）
                if (
                    plan.enable_prompt_cache
                    and not ref_paths
                    and not mask_img_path
                    and hasattr(pipe, "encode_prompt")
                ):
                    qwen_p_key = PromptEmbeddingCache.make_key(
                        f"qwen21:{cache_key}",
                        prompt=qwen_prompt,
                        negative_prompt=str(qwen_kwargs.get("negative_prompt", "")),
                        extra={
                            "cfg": qwen_kwargs["true_cfg_scale"],
                            "dtype": str(dtype),
                        },
                    )
                    cached_q = self._prompt_cache.get(qwen_p_key)
                    if cached_q is not None:
                        exec_dev = getattr(pipe, "_execution_device", torch_mod.device("cuda"))
                        qwen_kwargs.pop("prompt", None)
                        qwen_kwargs["prompt_embeds"] = cached_q["prompt_embeds"].to(
                            device=exec_dev, dtype=dtype
                        )
                        if (
                            "prompt_embeds_mask" in cached_q
                            and cached_q["prompt_embeds_mask"] is not None
                        ):
                            qwen_kwargs["prompt_embeds_mask"] = cached_q["prompt_embeds_mask"].to(
                                device=exec_dev
                            )
                        if "negative_prompt_embeds" in cached_q:
                            qwen_kwargs.pop("negative_prompt", None)
                            qwen_kwargs["negative_prompt_embeds"] = cached_q[
                                "negative_prompt_embeds"
                            ].to(device=exec_dev, dtype=dtype)
                            if (
                                "negative_prompt_embeds_mask" in cached_q
                                and cached_q["negative_prompt_embeds_mask"] is not None
                            ):
                                qwen_kwargs["negative_prompt_embeds_mask"] = cached_q[
                                    "negative_prompt_embeds_mask"
                                ].to(device=exec_dev)
                        logger.info(
                            "Qwen-Image 2.1 命中提示词 Embedding 缓存，跳过 8.75 GB 文本编码。"
                        )
                    else:
                        try:
                            exec_dev = getattr(pipe, "_execution_device", torch_mod.device("cuda"))
                            with torch_mod.no_grad():
                                enc_pos = pipe.encode_prompt(
                                    prompt=qwen_prompt,
                                    device=exec_dev,
                                )
                            pe, pe_mask = (
                                (enc_pos[0], enc_pos[1])
                                if isinstance(enc_pos, tuple) and len(enc_pos) >= 2
                                else (enc_pos, None)
                            )
                            store_q: dict[str, Any] = {"prompt_embeds": pe}
                            if pe_mask is not None:
                                store_q["prompt_embeds_mask"] = pe_mask
                            if "negative_prompt" in qwen_kwargs:
                                with torch_mod.no_grad():
                                    enc_neg = pipe.encode_prompt(
                                        prompt=str(qwen_kwargs["negative_prompt"]),
                                        device=exec_dev,
                                    )
                                npe, npe_mask = (
                                    (enc_neg[0], enc_neg[1])
                                    if isinstance(enc_neg, tuple) and len(enc_neg) >= 2
                                    else (enc_neg, None)
                                )
                                store_q["negative_prompt_embeds"] = npe
                                if npe_mask is not None:
                                    store_q["negative_prompt_embeds_mask"] = npe_mask
                                qwen_kwargs.pop("negative_prompt", None)
                                qwen_kwargs["negative_prompt_embeds"] = npe
                                if npe_mask is not None:
                                    qwen_kwargs["negative_prompt_embeds_mask"] = npe_mask
                            self._prompt_cache.put(qwen_p_key, store_q)
                            qwen_kwargs.pop("prompt", None)
                            qwen_kwargs["prompt_embeds"] = pe
                            if pe_mask is not None:
                                qwen_kwargs["prompt_embeds_mask"] = pe_mask
                        except Exception as exc:
                            logger.debug("Qwen-Image 2.1 提示词缓存预编码回退常规路径（%s）", exc)

                qwen_out = self._run_pipe_with_oom_fallback(
                    pipe=pipe,
                    transformer=transformer,
                    call_kwargs=qwen_kwargs,
                    current_offload=qwen_offload,
                    report=report,
                    steps=steps,
                )
                out_images = getattr(qwen_out, "images", qwen_out)
                report(JobStage.DECODE, steps, steps, "正在保存 Qwen-Image 2.1 PNG 图像...")
                out_png = ctx.output_dir / "output.png"
                save_png_with_metadata(out_images[0], out_png, png_meta)
                return [out_png]

            # FLUX.3 Image Klein（5.6B · 16 步 · 免门禁 Unsloth 骨架与预量化组件）
            if ctx.feature_id == FeatureId.IMAGE_FLUX3_KLEIN:
                report(
                    JobStage.ENCODE,
                    0,
                    steps,
                    "正在复用 FLUX.3 Image Klein 免门禁模块化流水线...",
                )
                flux_repo = "unsloth/flux-3-image-klein-FP8"
                self._log_memory_checkpoint("FLUX.3 Klein 推理开始")
                with self._pipe_lock:
                    pipe = self._pipe_cache.get("flux3_klein")
                    if pipe is None:
                        diffusers_mod = importlib.import_module("diffusers")
                        transformers_mod = importlib.import_module("transformers")
                        components_manager = diffusers_mod.ComponentsManager()
                        # FLUX.3 Klein 全组件总计仅 ~11.3 GB：可用显存 >= 16 GB（含 L4/A100/H100）
                        # 直接全常驻显存，省去每轮推理 CPU<->GPU 反复搬运。
                        if self.hardware.usable_vram_gb < 16.0:
                            components_manager.enable_auto_cpu_offload(device="cuda")
                        logger.info("FLUX.3 Klein：正在初始化免门禁 ModularPipeline 骨架...")
                        pipe = diffusers_mod.ModularPipeline.from_pretrained(
                            flux_repo,
                            components_manager=components_manager,
                            cache_dir=str(self.settings.cache_dir),
                            token=self.settings.hf_token,
                            trust_remote_code=True,
                        )
                        # 按上游 Flux3AutoPromptUpsampleStep 文档移除 prompt_upsampler 子块，
                        # 避免未加载 18GB 门禁 Qwen3.5-9B 时报 NoneType.apply_chat_template。
                        for blocks_attr in ("blocks", "_blocks"):
                            blocks_obj = getattr(pipe, blocks_attr, None)
                            sub_blocks = getattr(blocks_obj, "sub_blocks", None)
                            if sub_blocks is not None and hasattr(sub_blocks, "pop"):
                                sub_blocks.pop("prompt_upsampler", None)
                        # scheduler 与 image_processor 均为 from_config 本地零下载构造，
                        # 绝不调用全量 load_components（modular_model_index 指向门禁仓 BFL）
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
                        # 从免门禁 Unsloth 仓库加载分词/多模态处理器，不回源 BFL gated 仓库
                        logger.info("FLUX.3 Klein：正在从免门禁仓库加载 AutoProcessor...")
                        proc = transformers_mod.AutoProcessor.from_pretrained(
                            flux_repo,
                            subfolder="text_encoder",
                            cache_dir=str(self.settings.cache_dir),
                            token=self.settings.hf_token,
                        )
                        pipe.update_components(tokenizer=proc)
                        self._pipe_cache["flux3_klein"] = pipe
                active_pipe = pipe

                te_entry = self._manager.get_component_entry(ComponentId.FLUX3_KLEIN_TEXT_ENCODER)
                vae_entry = self._manager.get_component_entry(ComponentId.FLUX3_KLEIN_VAE)
                flux_update: dict[str, Any] = {"transformer": transformer}
                if te_entry is not None and te_entry.handle is not None:
                    flux_update["text_encoder"] = te_entry.handle
                if vae_entry is not None and vae_entry.handle is not None:
                    flux_update["vae"] = vae_entry.handle
                logger.info(
                    "FLUX.3 Klein：正在注入组件 %s",
                    ", ".join(flux_update.keys()),
                )
                pipe.update_components(**flux_update)
                mounted_loras = self._apply_loras(pipe, loras_payload)

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    try:
                        pipe.vae.enable_tiling(tile_decode_batch_size=8)
                    except TypeError:
                        pipe.vae.enable_tiling()
                # FLUX.3 Klein 已由 ComponentsManager.enable_auto_cpu_offload 统一托管：
                # NONE_RESIDENT 时不再强行 transformer.to("cuda") 破坏自动换页钩子与显存峰值控制。
                flux_offload = plan.offload_engine
                if (
                    flux_offload == OffloadEngine.NONE_RESIDENT
                    and self.hardware.usable_vram_gb >= 16.0
                ):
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
                    apply_offload_engine(pipe, transformer, flux_offload, self.hardware)

                width = align_dimension(int(ctx.payload.get("width", 1024)))
                height = align_dimension(int(ctx.payload.get("height", 1024)))
                bboxes = ctx.payload.get("bounding_boxes", ())
                flux_prompt = compile_flux3_layout_prompt(prompt, bboxes)
                flux_kwargs: dict[str, Any] = {
                    "prompt": flux_prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "generator": torch_mod.Generator("cuda").manual_seed(seed),
                    "callback_on_step_end": self._build_step_callback(
                        ctx, report, steps, plan_summary
                    ),
                    "output": "images",
                }
                ref_paths = [Path(p) for p in ctx.payload.get("reference_image_paths", ())]
                if ref_paths:
                    loaded_refs = [load_rgb_image(p) for p in ref_paths]
                    flux_kwargs["image"] = loaded_refs[0] if len(loaded_refs) == 1 else loaded_refs

                self._log_memory_checkpoint("FLUX.3 Klein 开始前向推理")
                flux_images = self._run_pipe_with_oom_fallback(
                    pipe=pipe,
                    transformer=transformer,
                    call_kwargs=flux_kwargs,
                    current_offload=flux_offload,
                    report=report,
                    steps=steps,
                )
                report(JobStage.DECODE, steps, steps, "正在保存 FLUX.3 Image Klein PNG 图像...")
                out_png = ctx.output_dir / "output.png"
                save_png_with_metadata(flux_images[0], out_png, png_meta)
                return [out_png]

            # Wan 2.2 A14B MoE 视频生成（T2V / I2V · 双 14B 专家 · 16fps 原生 5s）
            if ctx.feature_id in (
                FeatureId.VIDEO_WAN22_T2V_A14B,
                FeatureId.VIDEO_WAN22_I2V_A14B,
            ):
                is_wan_i2v = ctx.feature_id == FeatureId.VIDEO_WAN22_I2V_A14B
                wan_repo = (
                    "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
                    if is_wan_i2v
                    else "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
                )
                low_cid = (
                    ComponentId.WAN22_I2V_LOW_14B if is_wan_i2v else ComponentId.WAN22_T2V_LOW_14B
                )
                cache_key = "wan22_i2v_a14b" if is_wan_i2v else "wan22_t2v_a14b"
                report(
                    JobStage.ENCODE,
                    0,
                    steps,
                    f"正在准备 Wan 2.2 {'I2V' if is_wan_i2v else 'T2V'} A14B 双专家 MoE 流水线...",
                )
                low_entry = self._manager.get_component_entry(low_cid)
                te_entry = self._manager.get_component_entry(ComponentId.WAN22_TEXT_ENCODER)
                vae_entry = self._manager.get_component_entry(ComponentId.WAN22_VAE)
                if low_entry is None or low_entry.handle is None:
                    msg = f"Wan 2.2 低噪专家组件 '{low_cid.value}' 未加载，无法执行双专家推理。"
                    raise RuntimeError(msg)
                low_transformer = low_entry.handle
                apply_attention_backend(low_transformer, plan.attention_backend)

                with self._pipe_lock:
                    pipe = self._pipe_cache.get(cache_key)
                    if pipe is None:
                        _ensure_wan_ftfy_available()
                        diffusers_mod = importlib.import_module("diffusers")
                        pipe_cls_name = "WanImageToVideoPipeline" if is_wan_i2v else "WanPipeline"
                        pipe_cls = getattr(
                            diffusers_mod,
                            pipe_cls_name,
                            diffusers_mod.DiffusionPipeline,
                        )
                        wan_pipe_kwargs: dict[str, Any] = {
                            "transformer": transformer,
                            "transformer_2": low_transformer,
                            "torch_dtype": dtype,
                            "cache_dir": str(self.settings.cache_dir),
                            "token": self.settings.hf_token,
                        }
                        if te_entry is not None and te_entry.handle is not None:
                            wan_pipe_kwargs["text_encoder"] = te_entry.handle
                        if vae_entry is not None and vae_entry.handle is not None:
                            wan_pipe_kwargs["vae"] = vae_entry.handle
                        pipe = pipe_cls.from_pretrained(wan_repo, **wan_pipe_kwargs)
                        self._pipe_cache[cache_key] = pipe
                active_pipe = pipe
                mounted_loras = self._apply_loras(pipe, loras_payload)

                # Wan 2.2 Lightning 4 步极速蒸馏 LoRA（lightx2v 官方双专家权重，10x 提速免 CFG）
                _flush_cuda_cache()
                use_wan_lightning = bool(ctx.payload.get("wan_lightning", False))
                lightning_tag = "i2v_v1" if is_wan_i2v else "t2v_v2"
                if use_wan_lightning and transformer is not None:
                    if getattr(transformer, "_wan_lightning_tag", None) != lightning_tag:
                        lora_repo = "lightx2v/Wan2.2-Lightning"
                        lora_dir = (
                            "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
                            if is_wan_i2v
                            else "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0"
                        )
                        report(
                            JobStage.ENCODE,
                            0,
                            steps,
                            "正在准备 Wan 2.2 Lightning 4 步蒸馏加速 LoRA（首次约 2.4 GB）...",
                        )
                        high_lora_path = download_hf_component_with_progress(
                            repo_id=lora_repo,
                            subfolder=None,
                            weight_file=f"{lora_dir}/high_noise_model.safetensors",
                            cache_dir=self.settings.cache_dir,
                            token=self.settings.hf_token,
                            component_id=spec.primary_component,
                            component_name="Wan 2.2 Lightning 高噪 4 步 LoRA",
                            target_tier=StorageTier.RAM,
                            estimated_total_gb=1.2,
                            activity=self._activity,
                        )
                        low_lora_path = download_hf_component_with_progress(
                            repo_id=lora_repo,
                            subfolder=None,
                            weight_file=f"{lora_dir}/low_noise_model.safetensors",
                            cache_dir=self.settings.cache_dir,
                            token=self.settings.hf_token,
                            component_id=low_cid,
                            component_name="Wan 2.2 Lightning 低噪 4 步 LoRA",
                            target_tier=StorageTier.RAM,
                            estimated_total_gb=1.2,
                            activity=self._activity,
                        )
                        if high_lora_path is not None and low_lora_path is not None:
                            n_hi = attach_wan_lightning_lora(transformer, high_lora_path)
                            n_lo = attach_wan_lightning_lora(low_transformer, low_lora_path)
                            transformer._wan_lightning_tag = lightning_tag
                            low_transformer._wan_lightning_tag = lightning_tag
                            logger.info(
                                "已启用 Wan 2.2 Lightning 4 步蒸馏加速（高噪 %d 层 / 低噪 %d 层）",
                                n_hi,
                                n_lo,
                            )
                    guidance_scale = 1.0
                    sched = getattr(pipe, "scheduler", None)
                    if sched is not None and hasattr(sched, "config"):
                        with contextlib.suppress(Exception):
                            sched.config["flow_shift"] = 5.0
                else:
                    if (
                        transformer is not None
                        and getattr(transformer, "_wan_lightning_tag", None) is not None
                    ):
                        clear_wan_lightning_lora(transformer)
                        clear_wan_lightning_lora(low_transformer)
                        transformer._wan_lightning_tag = None
                        low_transformer._wan_lightning_tag = None
                    sched = getattr(pipe, "scheduler", None)
                    if sched is not None and hasattr(sched, "config"):
                        with contextlib.suppress(Exception):
                            sched.config["flow_shift"] = 3.0

                if (
                    plan.enable_tiled_vae
                    and hasattr(pipe, "vae")
                    and hasattr(pipe.vae, "enable_tiling")
                ):
                    with contextlib.suppress(Exception):
                        pipe.vae.enable_tiling()

                # Wan 2.2 双专家 TaylorSeer 残差缓存管理（Lightning 4 步蒸馏自动禁用）
                if plan.cache_strategy == CacheStrategy.TAYLOR_SEER and not use_wan_lightning:
                    wan_branches = 2 if guidance_scale > 1.0 else 1
                    apply_cache_and_compile(
                        transformer,
                        cache_strategy=CacheStrategy.TAYLOR_SEER,
                        cache_threshold=plan.cache_threshold,
                        compile_mode=plan.compile_mode.OFF,
                    )
                    apply_cache_and_compile(
                        low_transformer,
                        cache_strategy=CacheStrategy.TAYLOR_SEER,
                        cache_threshold=plan.cache_threshold,
                        compile_mode=plan.compile_mode.OFF,
                    )
                    reset_taylor_cache(transformer, num_branches=wan_branches)
                    reset_taylor_cache(low_transformer, num_branches=wan_branches)
                else:
                    remove_taylor_cache(transformer)
                    remove_taylor_cache(low_transformer)

                # Wan 2.2 A14B 双专家每次仅激活 1 个 14.3GB FP8 专家：
                # 80G 卡全常驻 GPU；L4 22GB / A100 40GB 自动启用整模型 CPU Offload，
                # 仅在编码 -> 高噪 -> 低噪 -> VAE 间整块切换，单专家满速上卡不爆显存。
                wan_offload = plan.offload_engine
                if (
                    self.hardware.usable_vram_gb < 45.0
                    or wan_offload != OffloadEngine.NONE_RESIDENT
                ):
                    if hasattr(pipe, "enable_model_cpu_offload") and not getattr(
                        pipe, "_h3_model_cpu_offload_applied", False
                    ):
                        pipe.enable_model_cpu_offload()
                        pipe._h3_model_cpu_offload_applied = True
                    wan_offload = OffloadEngine.DIFFUSERS_AUTO_CPU
                else:
                    pipe.to("cuda")

                width = align_dimension(int(ctx.payload.get("width", 832)), multiple=16)
                height = align_dimension(int(ctx.payload.get("height", 480)), multiple=16)
                duration_sec = float(ctx.payload.get("duration_sec", 5.0))
                num_frames = align_wan_num_frames(duration_sec, fps=16)
                default_neg = (
                    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
                    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
                    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
                    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
                )
                base_step_cb = self._build_step_callback(ctx, report, steps, plan_summary)
                wan_step_cb: Any = base_step_cb

                # Wan 2.2 T2V 长视频续写段（第 2..N 段收到上一段尾帧 first_frame_path）：
                # 利用因果 3D VAE 将尾帧编码为潜空间第 0 帧 z0，并在去噪前 85% 步通过
                # Rectified Flow 轨迹锚定（(1-sigma)*z0 + sigma*eps0）实现零额外权重平滑续写。
                t2v_tail_path = ctx.payload.get("first_frame_path") if not is_wan_i2v else None
                if t2v_tail_path and hasattr(pipe, "vae") and pipe.vae is not None:
                    with contextlib.suppress(Exception):
                        np_mod = importlib.import_module("numpy")
                        pil_mod = importlib.import_module("PIL.Image")
                        tail_img = load_rgb_image(Path(t2v_tail_path)).resize(
                            (width, height), pil_mod.Resampling.LANCZOS
                        )
                        arr = (np_mod.asarray(tail_img, dtype=np_mod.float32) / 127.5) - 1.0
                        frame_t = (
                            torch_mod.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
                        )
                        vae_mod = pipe.vae
                        orig_vae_dev = next(vae_mod.parameters()).device
                        vae_dtype = next(vae_mod.parameters()).dtype
                        moved_vae = str(orig_vae_dev) != "cuda" and torch_mod.cuda.is_available()
                        if moved_vae:
                            vae_mod.to("cuda")
                        try:
                            with torch_mod.no_grad():
                                enc_in = frame_t.to(
                                    device=next(vae_mod.parameters()).device,
                                    dtype=vae_dtype,
                                )
                                enc_out = vae_mod.encode(enc_in)
                                z0 = enc_out.latent_dist.mode()
                                l_mean = torch_mod.tensor(
                                    vae_mod.config.latents_mean,
                                    device=z0.device,
                                    dtype=z0.dtype,
                                ).view(1, vae_mod.config.z_dim, 1, 1, 1)
                                l_std = 1.0 / torch_mod.tensor(
                                    vae_mod.config.latents_std,
                                    device=z0.device,
                                    dtype=z0.dtype,
                                ).view(1, vae_mod.config.z_dim, 1, 1, 1)
                                anchor_z0 = ((z0 - l_mean) * l_std).detach().to("cpu")
                        finally:
                            if moved_vae:
                                vae_mod.to(orig_vae_dev)
                                _flush_cuda_cache()

                        anchor_gen = torch_mod.Generator("cpu").manual_seed(seed + 7919)
                        anchor_eps = torch_mod.randn(
                            anchor_z0.shape, generator=anchor_gen, dtype=torch_mod.float32
                        )
                        anchor_cutoff = max(1, int(steps * 0.85))

                        def _wan_t2v_continue_cb(
                            pipe_obj: Any,
                            step_idx: int,
                            timestep: Any,
                            callback_kwargs: dict[str, Any],
                        ) -> dict[str, Any]:
                            out_kw: dict[str, Any] = base_step_cb(
                                pipe_obj, step_idx, timestep, callback_kwargs
                            )
                            lat = out_kw.get("latents")
                            if (
                                lat is not None
                                and step_idx < anchor_cutoff
                                and lat.ndim == 5
                                and lat.shape[1] == anchor_z0.shape[1]
                                and lat.shape[3:] == anchor_z0.shape[3:]
                            ):
                                sigmas = getattr(
                                    getattr(pipe_obj, "scheduler", None), "sigmas", None
                                )
                                if sigmas is not None and step_idx + 1 < len(sigmas):
                                    next_sigma = float(sigmas[step_idx + 1])
                                else:
                                    next_sigma = max(0.0, 1.0 - (step_idx + 1) / max(steps, 1))
                                z_dev = anchor_z0.to(device=lat.device, dtype=lat.dtype)
                                e_dev = anchor_eps.to(device=lat.device, dtype=lat.dtype)
                                lat = lat.clone()
                                lat[:, :, 0:1, :, :] = (
                                    1.0 - next_sigma
                                ) * z_dev + next_sigma * e_dev
                                out_kw["latents"] = lat
                            return out_kw

                        wan_step_cb = _wan_t2v_continue_cb

                # 末段去噪步 CFG-Zero* 跳过（仅针对 >=15 步非蒸馏且 guidance_scale>1.0）：
                # 在最后 20% 步自动关闭无条件分支，提速约 15-20% 且构图与细节几乎无损。
                late_cfg_cutoff = (
                    int(steps * 0.8)
                    if (
                        plan.enable_late_cfg_skip
                        and not use_wan_lightning
                        and steps >= 15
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
                        out_kw: dict[str, Any] = prev_cb(
                            pipe_obj, step_idx, timestep, callback_kwargs
                        )
                        if step_idx + 1 == late_cfg_cutoff and hasattr(pipe_obj, "_guidance_scale"):
                            pipe_obj._guidance_scale = 1.0
                            reset_taylor_cache(transformer, num_branches=1)
                            reset_taylor_cache(low_transformer, num_branches=1)
                            logger.info(
                                "Wan 2.2 末段 CFG 跳过已生效（第 %d/%d 步起单分支加速）",
                                step_idx + 2,
                                steps,
                            )
                        return out_kw

                    wan_step_cb = _wan_late_cfg_cb

                effective_neg = negative_prompt or default_neg
                do_wan_cfg = guidance_scale > 1.0
                wan_kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "negative_prompt": effective_neg,
                    "width": width,
                    "height": height,
                    "num_frames": num_frames,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance_scale,
                    "guidance_scale_2": guidance_scale,
                    "generator": torch_mod.Generator("cuda").manual_seed(seed),
                    "output_type": "pil",
                    "callback_on_step_end": wan_step_cb,
                }

                # 跨请求提示词 Embedding 缓存（跳过 11.4GB UMT5-XXL 重复编码，长视频 2..N 段零耗时）
                if plan.enable_prompt_cache and hasattr(pipe, "encode_prompt"):
                    wan_prompt_key = PromptEmbeddingCache.make_key(
                        f"wan22:{cache_key}",
                        prompt=prompt,
                        negative_prompt=effective_neg if do_wan_cfg else "",
                        extra={"do_cfg": do_wan_cfg, "dtype": str(dtype)},
                    )
                    cached_wan_embeds = self._prompt_cache.get(wan_prompt_key)
                    if cached_wan_embeds is not None:
                        exec_dev = getattr(pipe, "_execution_device", torch_mod.device("cuda"))
                        wan_kwargs["prompt"] = None
                        wan_kwargs["negative_prompt"] = None
                        wan_kwargs["prompt_embeds"] = cached_wan_embeds["prompt_embeds"].to(
                            device=exec_dev, dtype=dtype
                        )
                        if do_wan_cfg and "negative_prompt_embeds" in cached_wan_embeds:
                            wan_kwargs["negative_prompt_embeds"] = cached_wan_embeds[
                                "negative_prompt_embeds"
                            ].to(device=exec_dev, dtype=dtype)
                        logger.info(
                            "Wan 2.2 命中提示词 Embedding 缓存，已跳过 11.4GB UMT5-XXL 文本编码。"
                        )
                    else:
                        try:
                            exec_dev = getattr(pipe, "_execution_device", torch_mod.device("cuda"))
                            with torch_mod.no_grad():
                                pe, npe = pipe.encode_prompt(
                                    prompt=prompt,
                                    negative_prompt=effective_neg if do_wan_cfg else None,
                                    do_classifier_free_guidance=do_wan_cfg,
                                    device=exec_dev,
                                    dtype=dtype,
                                )
                            to_store: dict[str, Any] = {"prompt_embeds": pe}
                            if do_wan_cfg and npe is not None:
                                to_store["negative_prompt_embeds"] = npe
                            self._prompt_cache.put(wan_prompt_key, to_store)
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
                    first_img = load_rgb_image(Path(first_path)).resize(
                        (width, height), pil_mod.Resampling.LANCZOS
                    )
                    wan_kwargs["image"] = first_img
                    last_path = ctx.payload.get("last_frame_path")
                    if last_path:
                        wan_kwargs["last_image"] = load_rgb_image(Path(last_path)).resize(
                            (width, height), pil_mod.Resampling.LANCZOS
                        )

                try:
                    wan_out = self._run_pipe_with_oom_fallback(
                        pipe=pipe,
                        transformer=transformer,
                        call_kwargs=wan_kwargs,
                        current_offload=wan_offload,
                        report=report,
                        steps=steps,
                    )
                finally:
                    if late_cfg_cutoff is not None and hasattr(pipe, "_guidance_scale"):
                        pipe._guidance_scale = guidance_scale
                raw_frames = getattr(wan_out, "frames", wan_out)
                frames = (
                    raw_frames[0] if isinstance(raw_frames, (list, tuple)) and raw_frames else []
                )
                report(JobStage.MUX, steps, steps, "正在将 Wan 2.2 16fps 视频帧封装为 MP4...")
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
                return artifacts

            # 视频 + 原生立体声音频生成（T2VA / FL2VA / Ref2VA / Viggle 换角与重拍）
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
            has_keyframes = bool(
                ctx.payload.get("first_frame_path") or ctx.payload.get("last_frame_path")
            )
            if is_ref2va:
                workflow = "ref2va"
            elif has_keyframes:
                workflow = "fl2va"
            else:
                workflow = "t2va"

            if is_flash_video:
                steps = _snap_hyperflow_flash_steps(steps)

            cache_key = f"flash_{workflow}" if is_flash_video else workflow
            report(
                JobStage.ENCODE,
                0,
                steps,
                f"正在复用 MiniMax-H3 ({cache_key}) 模块化流水线...",
            )

            pipe = self._get_or_build_pipeline(
                cache_key=cache_key,
                repo_id="MiniMaxAI/MiniMax-H3",
                workflow=workflow,
                dtype=dtype,
                use_hyperflow_flash_blocks=is_flash_video,
            )
            active_pipe = pipe

            te_entry = self._manager.get_component_entry(ComponentId.H3_TEXT_ENCODER)
            vae_entry = self._manager.get_component_entry(ComponentId.H3_VIDEO_VAE)
            # 上游 MiniMaxH3ModularPipeline 的 fl2va 使用 transformer，ref2va 使用 transformer_ref
            transformer_key = "transformer_ref" if is_ref2va else "transformer"
            effective_loras = list(loras_payload) if loras_payload else []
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
            if not isolate_h3_phases:
                update_map = {transformer_key: transformer}
                if te_entry is not None and te_entry.handle is not None:
                    self._ensure_h3_text_encoder_group_offload(te_entry.handle)
                    update_map["text_encoder"] = te_entry.handle
                if vae_entry is not None and vae_entry.handle is not None:
                    update_map["vae"] = vae_entry.handle
                pipe.update_components(**update_map)
                mounted_loras = self._apply_loras(pipe, effective_loras)

            if (
                plan.enable_tiled_vae
                and hasattr(pipe, "vae")
                and hasattr(pipe.vae, "enable_tiling")
            ):
                pipe.vae.enable_tiling()
            self._try_enable_light_vae(pipe, plan.use_light_vae)
            if not isolate_h3_phases:
                vid_reserve_gb = compute_dynamic_vram_reserve_gb(
                    is_video=True,
                    height=int(ctx.payload.get("height", 768)),
                    width=int(ctx.payload.get("width", 1280)),
                    duration_sec=float(ctx.payload.get("duration_sec", 5.0)),
                )
                apply_offload_engine(
                    pipe,
                    transformer,
                    plan.offload_engine,
                    self.hardware,
                    reserve_vram_gb=vid_reserve_gb,
                )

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
                upscale_vid_path = ctx.payload.get("upscale_source_video_path")
                if first_path:
                    call_kwargs["image"] = load_rgb_image(Path(first_path))
                if last_path:
                    call_kwargs["last_image"] = load_rgb_image(Path(last_path))
                if upscale_vid_path:
                    call_kwargs["video"] = str(upscale_vid_path)
                    call_kwargs["strength"] = float(ctx.payload.get("denoise_strength", 0.35))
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

            if isolate_h3_phases:
                result, transformer, mounted_loras = self._run_h3_modular_two_phase(
                    pipe=pipe,
                    primary_component_id=spec.primary_component,
                    primary_entry=primary_entry,
                    te_entry=te_entry,
                    vae_entry=vae_entry,
                    transformer_key=transformer_key,
                    call_kwargs=call_kwargs,
                    plan=plan,
                    effective_loras=effective_loras,
                    report=report,
                    steps=steps,
                )
            else:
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
            if (
                transformer is not None
                and ctx.execution_tier in (StorageTier.RAM, StorageTier.OFFLOAD_STREAM)
                and not getattr(transformer, "_h3_group_offload_applied", False)
                and hasattr(transformer, "to")
            ):
                with contextlib.suppress(Exception):
                    transformer.to("cpu")
            _flush_cuda_cache()
