from __future__ import annotations

import contextlib
import importlib
import logging
import math
import time
import traceback
from collections.abc import Iterator
from typing import Any

from h3_combo.acceleration import (
    CacheStrategy,
    CompileMode,
    H3TextEncoderMode,
    apply_attention_backend,
    apply_cache_and_compile,
    apply_chunked_feed_forward,
    apply_hyperflow_flash_optimizations,
    apply_offload_engine,
    compute_dynamic_vram_reserve_gb,
    remove_chunked_feed_forward,
    remove_partial_block_swap,
    remove_taylor_cache,
    reset_taylor_cache,
    unwrap_compiled_modules,
)
from h3_combo.catalog import ComponentId, StorageTier
from h3_combo.config import HardwareProfile
from h3_combo.pipelines.clipproj import is_clipproj_encoder
from h3_combo.pipelines.prompt_cache import PromptEmbeddingCache
from h3_combo.pipelines.quant_loaders import _filter_supported_pipe_kwargs
from h3_combo.scheduler.queue import JobStage, ProgressReporter

logger = logging.getLogger(__name__)

_H3_DIT_IDS = (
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


def should_isolate_h3_phases(
    hardware: HardwareProfile,
    component_id: ComponentId,
    *,
    te_uses_bnb_4bit: bool = False,
    te_uses_clipproj: bool = False,
) -> bool:
    """在低内存容器（< 64 GB RAM）或小显存卡上启用两阶段显存/内存隔离调度。

    - 8B/4B ClipProj 在 < 36 GB 显存卡（L4 22G / RTX 4090 24G）上使用“内存常驻轮换”：
      DiT 仅降级到宿主机 CPU RAM（~0.5s，零磁盘重载），8B ClipProj 上卡编码（~2s）后回落 CPU RAM，
      DiT 再回显存去噪；
    - 32B 原版编码器在 < 64 GB RAM 或 4-bit < 48 GB VRAM 卡上使用“磁盘隔离”彻底释放内存峰值；
    - A100 80 GB 与 H100 80 GB 显存充裕，保持单阶段全常驻显存。
    """
    if not hardware.cuda_available or component_id not in _H3_DIT_IDS:
        return False
    if hardware.total_ram_gb < 64.0:
        return True
    if te_uses_clipproj and hardware.total_vram_gb < 36.0:
        return True
    return te_uses_bnb_4bit and hardware.total_vram_gb < 48.0


def is_cuda_oom_error(exc: BaseException) -> bool:
    """判断异常是否属于 PyTorch CUDA 显存不足（OutOfMemoryError）。"""
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "out of memory" in msg


def _snapshot_pipeline_state(state: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    vals = dict(getattr(state, "values", {}) or {})
    inters = dict(getattr(state, "intermediates", {}) or {})
    return vals, inters


def _restore_pipeline_state(
    pipeline_state_cls: Any,
    vals: dict[str, Any],
    inters: dict[str, Any],
) -> Any:
    fresh = pipeline_state_cls()
    if hasattr(fresh, "values") and isinstance(fresh.values, dict):
        fresh.values.update(vals)
    if hasattr(fresh, "intermediates") and isinstance(fresh.intermediates, dict):
        fresh.intermediates.update(inters)
    return fresh


def is_bnb_quantized_model(mod: Any) -> bool:
    """识别 bitsandbytes 4-bit/8-bit 量化模型，防止调用 .to() 或挂载 group_offload 引发崩溃。"""
    if mod is None:
        return False
    if bool(getattr(mod, "is_loaded_in_4bit", False)) or bool(
        getattr(mod, "is_loaded_in_8bit", False)
    ):
        return True
    q_method = str(getattr(mod, "quantization_method", "") or "").lower()
    if "bitsandbytes" in q_method or "bnb" in q_method:
        return True
    cfg = getattr(mod, "config", None)
    q_cfg = getattr(cfg, "quantization_config", None)
    if isinstance(q_cfg, dict):
        return "bitsandbytes" in str(q_cfg.get("quant_method", "")).lower() or bool(
            q_cfg.get("load_in_4bit") or q_cfg.get("load_in_8bit")
        )
    if q_cfg is not None:
        return "bitsandbytes" in str(getattr(q_cfg, "quant_method", "")).lower() or bool(
            getattr(q_cfg, "load_in_4bit", False) or getattr(q_cfg, "load_in_8bit", False)
        )
    return False


def strip_offload_hooks(module: Any, *, include_taylor_cache: bool = False) -> None:
    """递归摘除 Partial BlockSwap / Chunked FFN / TaylorSeer / diffusers / accelerate 钩子。"""
    if module is None:
        return
    with contextlib.suppress(Exception):
        remove_partial_block_swap(module)
    inner_lm = getattr(getattr(module, "model", None), "language_model", None)
    if inner_lm is not None:
        with contextlib.suppress(Exception):
            remove_partial_block_swap(inner_lm)
    with contextlib.suppress(Exception):
        remove_chunked_feed_forward(module)
    if include_taylor_cache:
        with contextlib.suppress(Exception):
            remove_taylor_cache(module)
    with contextlib.suppress(Exception):
        hooks_mod = importlib.import_module("diffusers.hooks")
        remove_fn = getattr(hooks_mod, "remove_group_offloading", None)
        if callable(remove_fn):
            remove_fn(module)
        if include_taylor_cache and hasattr(hooks_mod, "HookRegistry"):
            for sub in module.modules() if hasattr(module, "modules") else (module,):
                reg = getattr(sub, "_diffusers_hook", None)
                if reg is not None and hasattr(reg, "hooks"):
                    for hook_name in list(reg.hooks.keys()):
                        with contextlib.suppress(Exception):
                            reg.remove_hook(hook_name, recurse=False)
    with contextlib.suppress(Exception):
        acc_hooks = importlib.import_module("accelerate.hooks")
        remove_acc = getattr(acc_hooks, "remove_hook_from_module", None)
        if callable(remove_acc):
            remove_acc(module, recurse=True)
    if hasattr(module, "_h3_group_offload_applied"):
        with contextlib.suppress(Exception):
            delattr(module, "_h3_group_offload_applied")


def _clear_pipe_component_slot(pipe: Any, pipe_attr_name: str) -> None:
    """仅从 ModularPipeline 与 ComponentsManager 摘除组件引用，不销毁底层对象。"""
    cm = getattr(pipe, "components_manager", None) or getattr(pipe, "_components_manager", None)
    if cm is not None and hasattr(cm, "get_ids") and hasattr(cm, "remove"):
        with contextlib.suppress(Exception):
            for cid in list(cm.get_ids(names=pipe_attr_name) or ()):
                with contextlib.suppress(Exception):
                    cm.remove(cid)
    if hasattr(pipe, "update_components"):
        with contextlib.suppress(Exception):
            pipe.update_components(**{pipe_attr_name: None})
    for comp_dict_attr in ("_components", "components"):
        comp_dict = getattr(pipe, comp_dict_attr, None)
        if isinstance(comp_dict, dict) and pipe_attr_name in comp_dict:
            with contextlib.suppress(Exception):
                comp_dict[pipe_attr_name] = None
    if hasattr(pipe, pipe_attr_name):
        with contextlib.suppress(Exception):
            setattr(pipe, pipe_attr_name, None)


def _apply_early_creativity_churn(
    out: Any,
    *,
    scheduler: Any,
    step_idx: int,
    total_steps: int,
    creativity: float,
    seed: int,
) -> Any:
    """在构图前 40% 去噪步注入方差守恒的轻量 SDE 潜空间扰动，不破坏后 60% 细节与缓存。"""
    ts = getattr(scheduler, "timesteps", None)
    ts_len = len(ts) if ts is not None and hasattr(ts, "__len__") else 0
    eff_total = max(int(total_steps), ts_len, 1)
    churn_cutoff = max(1, int(eff_total * 0.4))
    if step_idx >= churn_cutoff:
        return out

    if hasattr(out, "prev_sample"):
        prev_sample = out.prev_sample
    elif isinstance(out, tuple) and len(out) > 0:
        prev_sample = out[0]
    else:
        prev_sample = out

    if (
        prev_sample is None
        or not hasattr(prev_sample, "is_floating_point")
        or not prev_sample.is_floating_point()
        or (hasattr(prev_sample, "numel") and int(prev_sample.numel()) < 2)
    ):
        return out

    try:
        torch_mod = importlib.import_module("torch")
        sigmas = getattr(scheduler, "sigmas", None)
        if sigmas is not None and step_idx + 1 < len(sigmas):
            sigma_next = float(sigmas[step_idx + 1])
        else:
            sigma_next = max(0.05, 1.0 - (step_idx + 1) / float(eff_total))
        sigma_next = max(0.05, min(0.95, sigma_next))

        # 按扰动步数开方归一化，保证 4/6/8 步蒸馏与 40 步标准模型的累计创意幅度一致
        gamma = (creativity * 0.24 / math.sqrt(churn_cutoff)) * sigma_next
        if gamma <= 1e-6:
            return out

        gen = torch_mod.Generator(device=prev_sample.device).manual_seed(
            (int(seed) + 10007 * (step_idx + 1)) & 0x7FFFFFFF
        )
        noise = torch_mod.randn(
            prev_sample.shape,
            generator=gen,
            device=prev_sample.device,
            dtype=torch_mod.float32,
        )
        prev_f32 = prev_sample.float()
        std_cur = prev_f32.std().clamp(min=0.1)
        scale_norm = 1.0 / math.sqrt(1.0 + gamma * gamma)
        mixed = ((prev_f32 + noise * (gamma * std_cur)) * scale_norm).to(dtype=prev_sample.dtype)
    except Exception as exc:
        logger.debug("随机创意度微扰动回退跳过（step=%d，%s）", step_idx, exc)
        return out
    else:
        if hasattr(out, "prev_sample"):
            out.prev_sample = mixed
            if isinstance(out, dict):
                out["prev_sample"] = mixed
            return out
        if isinstance(out, tuple) and len(out) > 0:
            return (mixed, *out[1:])
        return mixed


@contextlib.contextmanager
def track_scheduler_step_progress(
    pipe: Any,
    step_callback: Any | None,
    *,
    creativity: float = 0.0,
    total_steps: int = 0,
    seed: int = 42,
) -> Iterator[None]:
    """为流水线注入逐步进度上报、取消拦截以及可选的前段方差守恒随机创意度扰动。

    MiniMax-H3-Image、MiniMax-H3 视频、HyperFlow Flash、Qwen-Image 2.1、FLUX.3 Klein
    与 Wan 2.2 在每个去噪步结束时均调用 `pipe.scheduler.step(...)`。拦截此方法可实时推送
    `第 1/N → 2/N → … → N/N 步` 与每步 ETA，支持中途立即取消，并在 `creativity > 0` 时
    为构图前 40% 步注入方差守恒微扰动（不失效任何提示词或编译缓存）；退出时自动还原。
    """
    reset_timer_fn = getattr(step_callback, "reset_timer", None)
    if callable(reset_timer_fn):
        reset_timer_fn()

    eff_creativity = max(0.0, min(1.0, float(creativity)))
    scheduler = getattr(pipe, "scheduler", None)
    orig_step = getattr(scheduler, "step", None)
    if (
        (step_callback is None and eff_creativity <= 1e-4)
        or scheduler is None
        or not callable(orig_step)
    ):
        yield
        return

    step_counter = [0]

    def _wrapped_step(*args: Any, **kwargs: Any) -> Any:
        out = orig_step(*args, **kwargs)
        idx = step_counter[0]
        step_counter[0] += 1
        if eff_creativity > 1e-4:
            out = _apply_early_creativity_churn(
                out,
                scheduler=scheduler,
                step_idx=idx,
                total_steps=total_steps,
                creativity=eff_creativity,
                seed=seed,
            )
        if step_callback is not None:
            step_callback(pipe, idx, None, {})
        return out

    scheduler.step = _wrapped_step
    try:
        yield
    finally:
        scheduler.step = orig_step


def _module_has_cuda_tensors(module: Any) -> bool:
    """快速检查模块是否仍残留任意 CUDA 参数或缓冲区。"""
    if module is None:
        return False
    if hasattr(module, "parameters"):
        with contextlib.suppress(Exception):
            for p in module.parameters():
                if getattr(getattr(p, "device", None), "type", "") == "cuda":
                    return True
    if hasattr(module, "buffers"):
        with contextlib.suppress(Exception):
            for b in module.buffers():
                if getattr(getattr(b, "device", None), "type", "") == "cuda":
                    return True
    return False


def demote_component_to_ram(
    pipe: Any,
    manager_entry: Any | None,
    pipe_attr_name: str,
    *,
    flush_cuda_cache: Any,
) -> None:
    """摘除换页钩子并将组件从 CUDA 显存迁回 CPU RAM，优先走零 D2H 影子恢复。"""
    target = (
        manager_entry.handle
        if manager_entry is not None and manager_entry.handle is not None
        else getattr(pipe, pipe_attr_name, None)
    )
    if target is not None:
        strip_offload_hooks(target)
        if hasattr(target, "move_to_device"):
            with contextlib.suppress(Exception):
                target.move_to_device("cpu")
        elif (
            hasattr(target, "to")
            and not is_bnb_quantized_model(target)
            and (
                # 若 remove_partial_block_swap 已通过只读 CPU 影子引用零写回恢复完毕，
                # 直接跳过耗时 ~10s 的整模型 .to("cpu") D2H 拷贝！
                not hasattr(target, "parameters") or _module_has_cuda_tensors(target)
            )
        ):
            with contextlib.suppress(Exception):
                target.to("cpu")
    _clear_pipe_component_slot(pipe, pipe_attr_name)
    del target
    flush_cuda_cache()


def detach_and_purge_component(
    pipe: Any,
    manager_entry: Any | None,
    pipe_attr_name: str,
    *,
    flush_cuda_cache: Any,
) -> None:
    """从 ModularPipeline、ComponentsManager 与内存池句柄中彻底解绑重组件并归还宿主机内存。"""
    targets: list[Any] = []
    if manager_entry is not None and manager_entry.handle is not None:
        targets.append(manager_entry.handle)
    pipe_target = getattr(pipe, pipe_attr_name, None)
    if pipe_target is not None and all(pipe_target is not t for t in targets):
        targets.append(pipe_target)

    for target in targets:
        strip_offload_hooks(target)

    _clear_pipe_component_slot(pipe, pipe_attr_name)
    if manager_entry is not None:
        manager_entry.handle = None

    # 必须在 gc.collect() / malloc_trim(0) 之前彻底清空本地强引用，否则模型无法被回收
    targets.clear()
    del targets, pipe_target
    flush_cuda_cache()


def _encoding_key(
    component: ComponentId,
    plan: Any,
    kwargs: dict[str, Any],
    visual_fp: str | None,
    loras: Any,
) -> str | None:
    visual = any(k in kwargs for k in ("references", "image", "last_image", "mask_image", "video"))
    if not getattr(plan, "enable_prompt_cache", True) or (visual and not visual_fp) or loras:
        return None
    extra = {
        "encoder": getattr(plan, "h3_text_encoder_mode", H3TextEncoderMode.FULL_32B),
        "quant": getattr(plan, "text_encoder_quant", None),
        "cfg": kwargs.get("guidance_scale", 1.0),
        "visual": visual_fp,
    }
    if visual:
        # Ref2VA 的归一化会按时长截帧，首尾帧会按画布尺寸预处理。
        extra.update({k: kwargs.get(k) for k in ("width", "height", "num_frames")})
    return PromptEmbeddingCache.make_key(
        f"h3_te:{component.value}",
        prompt=str(kwargs.get("prompt", "")),
        negative_prompt=str(kwargs.get("negative_prompt", "")),
        extra=extra,
    )


def _save_encoding(cache: PromptEmbeddingCache, key: str, state: Any) -> None:
    # 只保存文本块输出。图像、关键帧、参考音视频及本次请求参数仍由前置块生成。
    values = getattr(state, "intermediates", None)
    if values is None:
        values = state.values
    if values.get("prompt_embeds") is None:
        return
    tensors = {k: values[k] for k in ("prompt_embeds", "text_token_tags") if k in values}
    tensors["device"] = str(getattr(tensors["prompt_embeds"], "device", "cpu"))
    cache.put(key, tensors)


def _restore_encoding(state: Any, cached: dict[str, Any]) -> None:
    device = cached.pop("device")
    if device != "cpu":
        cached["prompt_embeds"] = cached["prompt_embeds"].to(device)
    # Diffusers 的 text_token_tags 由编码器在 CPU 上创建。
    for name, value in cached.items():
        if hasattr(state, "intermediates"):
            state.intermediates[name] = value
        else:
            state.set(name, value)


class _CachedEncoder:
    """仅在本次单阶段调用中代理文本块，保留流水线自身的组装、卸载及 OOM 重试。"""

    def __init__(self, block: Any, cache: PromptEmbeddingCache, key: str) -> None:
        self.block = block
        self.cache = cache
        self.key = key

    def __getattr__(self, name: str) -> Any:
        return getattr(self.block, name)

    def __call__(self, pipe: Any, state: Any, **kwargs: Any) -> tuple[Any, Any]:
        cached = self.cache.get(self.key)
        if cached is not None:
            _restore_encoding(state, cached)
            return pipe, state
        pipe, state = self.block(pipe, state, **kwargs)
        _save_encoding(self.cache, self.key, state)
        return pipe, state


class _StageBlock:
    """单阶段推理在进入去噪和解码前切换计时阶段。"""

    def __init__(self, block: Any, rc: Any, stage: JobStage) -> None:
        self.block = block
        self.rc = rc
        self.stage = stage

    def __getattr__(self, name: str) -> Any:
        return getattr(self.block, name)

    def __call__(self, pipe: Any, state: Any, **kwargs: Any) -> tuple[Any, Any]:
        if self.stage == JobStage.DENOISE:
            self.rc.report(self.stage, 0, self.rc.steps, "正在去噪...")
        else:
            self.rc.report(self.stage, self.rc.steps, self.rc.steps, "正在解码...")
        result: tuple[Any, Any] = self.block(pipe, state, **kwargs)
        return result


@contextlib.contextmanager
def cache_single_phase_encoder(
    engine: Any,
    pipe: Any,
    rc: Any,
    kwargs: dict[str, Any],
    visual_fp: str | None,
) -> Iterator[None]:
    blocks = getattr(getattr(pipe, "_blocks", None), "sub_blocks", {})
    original = {}
    try:
        if "text_encoder" in blocks and hasattr(engine, "_prompt_cache"):
            key = _encoding_key(
                rc.spec.primary_component, rc.plan, kwargs, visual_fp, rc.loras_payload
            )
            if key:
                original["text_encoder"] = blocks["text_encoder"]
                blocks["text_encoder"] = _CachedEncoder(
                    blocks["text_encoder"], engine._prompt_cache, key
                )
        for stage in (JobStage.DENOISE, JobStage.DECODE):
            name = next((n for n in blocks if n.split(".")[0] == stage.value), None)
            if name:
                original[name] = blocks[name]
                blocks[name] = _StageBlock(blocks[name], rc, stage)
        yield
    finally:
        for name, block in original.items():
            blocks[name] = block


def run_h3_modular_two_phase(
    engine: Any,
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
            transformer = engine.load_component(
                primary_component_id, primary_entry.tier, primary_entry.quant_mode
            )
            primary_entry.handle = transformer
        out = engine._run_pipe_with_oom_fallback(
            pipe=pipe,
            transformer=transformer,
            call_kwargs=call_kwargs,
            current_offload=plan.offload_engine,
            report=report,
            steps=steps,
            creativity=creativity,
            seed=seed,
        )
        return out, transformer, []

    torch_mod = importlib.import_module("torch")
    mp_mod = importlib.import_module("diffusers.modular_pipelines.modular_pipeline")
    pipeline_state_cls = mp_mod.PipelineState

    step_callback = call_kwargs.get("callback_on_step_end")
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

    def _prepare() -> None:
        nonlocal pipe, state
        with torch_mod.no_grad():
            for _, prepare in sub_items[:te_idx]:
                pipe, state = prepare(pipe, state)

    encoder_block = sub_items[te_idx][1]
    phase2_blocks = sub_items[te_idx + 1 :]

    te_mode = getattr(plan, "h3_text_encoder_mode", H3TextEncoderMode.FULL_32B)
    is_clipproj_mode = te_mode in (
        H3TextEncoderMode.CLIPPROJ_8B,
        H3TextEncoderMode.CLIPPROJ_4B,
    )
    te_mode_label = (
        "8B ClipProj"
        if te_mode == H3TextEncoderMode.CLIPPROJ_8B
        else ("4B ClipProj" if te_mode == H3TextEncoderMode.CLIPPROJ_4B else "32B 原版")
    )

    has_visual_te_inputs = any(
        k in safe_kwargs for k in ("references", "image", "last_image", "mask_image", "video")
    )
    phase1_cache_key = _encoding_key(
        primary_component_id, plan, safe_kwargs, visual_fingerprint, effective_loras
    )
    cached_phase1 = engine._prompt_cache.get(phase1_cache_key) if phase1_cache_key else None
    if cached_phase1 is not None:
        _prepare()
        _restore_encoding(state, cached_phase1)
        report(
            JobStage.ENCODE,
            0,
            steps,
            f"命中多模态提示词缓存，已跳过 {te_mode_label} 编码器直达去噪推理...",
        )
        logger.info(
            "H3 双阶段命中多模态 Embedding 缓存（%s，编码器=%s，含参考素材=%s），跳过编码器推理。",
            primary_component_id.value,
            te_mode.value,
            bool(visual_fingerprint),
        )
    else:
        # 8B/4B ClipProj（5–9.4 GB）可与预量化/剪枝 DiT 同时驻留 53 GB RAM，
        # 阶段 1 前仅将 DiT 迁回 CPU RAM（~0.5s），彻底省去 60s SSD 重载！
        is_huge_unquantized_video_dit = primary_component_id in (
            ComponentId.H3_PRO_FL2VA_33B,
            ComponentId.H3_PRO_REF2VA_33B,
        )
        keep_dit_in_ram = (
            is_clipproj_mode
            and engine.hardware.total_ram_gb >= 32.0
            and not (is_huge_unquantized_video_dit and engine.hardware.total_ram_gb < 64.0)
        )
        if primary_entry.handle is not None:
            if keep_dit_in_ram:
                fast_flush = getattr(engine, "_flush_cuda_cache_fast", engine._flush_cache)
                demote_component_to_ram(
                    pipe,
                    primary_entry,
                    transformer_key,
                    flush_cuda_cache=fast_flush,
                )
            else:
                engine._compiled_ids.discard(primary_component_id)
                engine._detach_and_purge_component(pipe, primary_entry, transformer_key)

        te_uses_bnb_4bit = (not is_clipproj_mode) and bool(
            getattr(engine, "_h3_text_encoder_uses_bnb_4bit", lambda: False)()
        )
        cm = getattr(pipe, "components_manager", None) or getattr(pipe, "_components_manager", None)
        disabled_auto_offload = False

        try:
            if te_entry is not None:
                # 若用户热切换了 H3 编码器模式（如 8b_clipproj <-> 32b_full），先同步替换句柄
                if hasattr(engine, "_ensure_h3_text_encoder_for_mode"):
                    engine._ensure_h3_text_encoder_for_mode(
                        pipe=pipe,
                        te_entry=te_entry,
                        desired_mode=te_mode,
                        needs_visual_encoder=has_visual_te_inputs,
                        report=report,
                        steps=steps,
                    )
                elif te_entry.handle is None:
                    load_tier = StorageTier.VRAM if te_uses_bnb_4bit else te_entry.tier
                    report(
                        JobStage.ENCODE,
                        0,
                        steps,
                        (
                            f"正在载入 {te_mode_label} 编码器（双阶段 1/2）..."
                            if is_clipproj_mode
                            else (
                                "正在直载 32B 4-bit 编码器到显存（双阶段 1/2）..."
                                if te_uses_bnb_4bit
                                else "正在从本地高速盘载入 32B 编码器（低内存双阶段 1/2）..."
                            )
                        ),
                    )
                    try:
                        te_entry.handle = engine.load_component(
                            ComponentId.H3_TEXT_ENCODER,
                            load_tier,
                            te_entry.quant_mode,
                            report_loader_activity=False,
                            needs_visual_encoder=has_visual_te_inputs,
                            h3_text_encoder_mode=te_mode,
                        )
                    except TypeError:
                        te_entry.handle = engine.load_component(
                            ComponentId.H3_TEXT_ENCODER,
                            load_tier,
                            te_entry.quant_mode,
                            report_loader_activity=False,
                        )

                is_clipproj_handle = is_clipproj_encoder(te_entry.handle)
                is_bnb_handle = is_bnb_quantized_model(te_entry.handle)
                if is_clipproj_handle:
                    # ClipProj（5–9.4 GB）整块快速移入 CUDA 执行编码，暂停自动卸载避免二次搬运
                    if cm is not None and hasattr(cm, "disable_auto_cpu_offload"):
                        with contextlib.suppress(Exception):
                            cm.disable_auto_cpu_offload()
                            disabled_auto_offload = True
                    te_entry.handle.move_to_device("cuda")
                else:
                    if not is_bnb_handle:
                        try:
                            engine._ensure_h3_text_encoder_group_offload(
                                te_entry.handle,
                                needs_visual_encoder=has_visual_te_inputs,
                            )
                        except TypeError:
                            engine._ensure_h3_text_encoder_group_offload(te_entry.handle)
                    uses_te_pbs = bool(getattr(te_entry.handle, "_h3_te_partial_block_swap", False))
                    # 4-bit 单卡直载或 Partial BlockSwap 编码器须暂停 ComponentsManager 自动卸载，
                    # 防止其在 phase1_blocks 前后调用 .to("cuda")/.to("cpu") 破坏布局或抛异常。
                    if (
                        (is_bnb_handle or uses_te_pbs)
                        and cm is not None
                        and hasattr(cm, "disable_auto_cpu_offload")
                    ):
                        with contextlib.suppress(Exception):
                            cm.disable_auto_cpu_offload()
                            disabled_auto_offload = True

                stage1_update: dict[str, Any] = {"text_encoder": te_entry.handle}
                if vae_entry is not None and vae_entry.handle is not None:
                    stage1_update["vae"] = vae_entry.handle
                pipe.update_components(**stage1_update)
                # 立即清空局部字典强引用，避免滞留到阶段 2 阻止编码器被释放
                stage1_update.clear()
                del stage1_update

            report(
                JobStage.ENCODE,
                0,
                steps,
                f"正在使用 {te_mode_label} 编码提示词与参考素材（双阶段 1/2）...",
            )
            engine._log_memory_checkpoint(f"H3 双阶段 1/2 文本编码前（{te_mode_label}）")
            _prepare()
            encode_start = time.perf_counter()
            with torch_mod.no_grad():
                pipe, state = encoder_block(pipe, state)
            if hasattr(engine, "_job_metrics"):
                engine._job_metrics["encoder_call_s"] = round(time.perf_counter() - encode_start, 5)
            engine._log_memory_checkpoint(f"H3 双阶段 1/2 文本编码完成（{te_mode_label}）")
            if phase1_cache_key is not None:
                _save_encoding(engine._prompt_cache, phase1_cache_key, state)
        finally:
            # 阶段隔离屏障：
            # - ClipProj 编码器：仅迁回宿主机 CPU RAM 常驻待命（~0.5s，零显存占用、下次秒用）；
            # - 32B 原版编码器：彻底卸载并归还宿主机 RAM 与 CUDA 显存。
            if te_entry is not None:
                if is_clipproj_encoder(te_entry.handle):
                    fast_flush = getattr(engine, "_flush_cuda_cache_fast", engine._flush_cache)
                    demote_component_to_ram(
                        pipe,
                        te_entry,
                        "text_encoder",
                        flush_cuda_cache=fast_flush,
                    )
                else:
                    engine._detach_and_purge_component(pipe, te_entry, "text_encoder")
            if disabled_auto_offload and cm is not None and hasattr(cm, "enable_auto_cpu_offload"):
                with contextlib.suppress(Exception):
                    cm.enable_auto_cpu_offload(device="cuda")
            engine._log_memory_checkpoint(f"H3 双阶段 {te_mode_label} 编码器已迁出显存")

    # 仅计本次去噪前的主干准备，复用既有 CUDA 同步点，避免为计时打断异步搬运。
    metrics = getattr(engine, "_job_metrics", {})
    durations: dict[str, float] = {}
    metrics["dit_prepare_s"] = durations
    metrics["dit_handle_reused"] = primary_entry.handle is not None
    last_mark = time.perf_counter()

    def mark(name: str) -> None:
        nonlocal last_mark
        now = time.perf_counter()
        durations[name] = round(now - last_mark, 4)
        last_mark = now

    # 阶段 2：优先复用已驻留 DiT 主干，否则从本地缓存重加载后执行 vae_encoder + denoise + decode
    if primary_entry.handle is not None:
        transformer = primary_entry.handle
    else:
        report(JobStage.DENOISE, 0, steps, "正在载入 DiT 主干进入去噪推理（低内存双阶段 2/2）...")
        engine._compiled_ids.discard(primary_component_id)
        transformer = engine.load_component(
            primary_component_id,
            primary_entry.tier,
            primary_entry.quant_mode,
            report_loader_activity=False,
        )
        primary_entry.handle = transformer
    mark("load_or_reuse")
    is_video = "num_frames" in safe_kwargs
    req_height = int(safe_kwargs.get("height", 1024))
    req_width = int(safe_kwargs.get("width", 1024))
    req_duration_sec = float(safe_kwargs.get("num_frames", 120)) / 24.0
    pixel_seconds = (max(req_height, 64) * max(req_width, 64) / 1_000_000.0) * max(
        req_duration_sec, 1.0
    )
    want_block_chunk = is_video and (engine.hardware.total_vram_gb < 36.0 or pixel_seconds > 18.0)
    # 须在挂载编译与换页钩子之前应用 HyperFlow 官方调优（factored INT8 / lowrank=8 / block_chunk）
    hf_opt = apply_hyperflow_flash_optimizations(
        transformer,
        enable_block_chunk=want_block_chunk,
    )
    mark("hyperflow_setup")
    apply_attention_backend(transformer, plan.attention_backend, metrics=metrics)
    # fp32 音频解码器单独使用原生 SDPA。
    audio_vae = getattr(pipe, "audio_vae", None)
    if audio_vae is not None and hasattr(audio_vae, "set_attention_backend"):
        with contextlib.suppress(Exception):
            audio_vae.set_attention_backend("native")
    mark("attention")
    if plan.cache_strategy not in (CacheStrategy.TAYLOR_SEER, CacheStrategy.MAG_CACHE):
        remove_taylor_cache(transformer)
    if plan.compile_mode == CompileMode.OFF and primary_component_id in engine._compiled_ids:
        unwrap_compiled_modules(transformer)
        engine._compiled_ids.discard(primary_component_id)
    if primary_component_id not in engine._compiled_ids:
        transformer, applied = apply_cache_and_compile(
            transformer,
            cache_strategy=plan.cache_strategy,
            cache_threshold=plan.cache_threshold,
            compile_mode=plan.compile_mode,
        )
        if any(tag.startswith("regional_compile(") for tag in applied or ()):
            engine._compiled_ids.add(primary_component_id)
            primary_entry.handle = transformer
    else:
        transformer, _ = apply_cache_and_compile(
            transformer,
            cache_strategy=plan.cache_strategy,
            cache_threshold=plan.cache_threshold,
            compile_mode=plan.compile_mode.OFF,
        )
    reset_taylor_cache(
        transformer,
        num_branches=1,
    )
    chunked_count = apply_chunked_feed_forward(transformer)

    mark("cache_compile_ffn")
    stage2_update: dict[str, Any] = {transformer_key: transformer}
    if vae_entry is not None and vae_entry.handle is not None:
        stage2_update["vae"] = vae_entry.handle
    pipe.update_components(**stage2_update)
    mark("bind_components")
    stage2_update.clear()
    del stage2_update
    mounted_loras = engine._apply_loras(pipe, effective_loras)
    mark("lora")
    h3_reserve_gb = compute_dynamic_vram_reserve_gb(
        is_video=is_video,
        height=req_height,
        width=req_width,
        duration_sec=req_duration_sec,
        chunked_ffn=chunked_count > 0,
        block_chunked=bool(hf_opt.get("block_chunked")),
    )
    # 少步（<=10 步，如 Flash 14B 6 步 / H3-Image 6 步）跳过 ~50s 连续块打包与锁页池分配，
    # 直接使用零打包双流异步预取，初始化从 ~55s 压至 ~4s。
    use_coalesced_swap = steps > 10
    selected_offload = apply_offload_engine(
        pipe,
        transformer,
        plan.offload_engine,
        engine.hardware,
        reserve_vram_gb=h3_reserve_gb,
        coalesce_swapped=use_coalesced_swap,
        mark=mark,
    )
    mark("offload_setup")
    # 若实际 Partial BlockSwap 计算结果是全块常驻（swapped_blocks == 0，零换页钩子），
    # 且用户开启了区域编译，则安全放行 compile_repeated_blocks()（HyperFlow INT8 在内部跳过）。
    metrics["offload"] = selected_offload
    swap_plan = getattr(transformer, "_h3_partial_block_swap_plan", None)
    req_compile = getattr(engine, "_requested_compile_mode", None)
    if (
        swap_plan is not None
        and getattr(swap_plan, "swapped_blocks", 1) == 0
        and primary_component_id not in engine._compiled_ids
        and plan.compile_mode == CompileMode.OFF
        and req_compile == CompileMode.REGIONAL_DEFAULT
    ):
        transformer, compiled_tags = apply_cache_and_compile(
            transformer,
            cache_strategy=plan.cache_strategy,
            cache_threshold=plan.cache_threshold,
            compile_mode=CompileMode.REGIONAL_DEFAULT,
        )
        if any(tag.startswith("regional_compile(") for tag in compiled_tags):
            engine._compiled_ids.add(primary_component_id)
            primary_entry.handle = transformer

    mark("resident_compile")
    decode_idx = next(
        (i for i, (name, _) in enumerate(phase2_blocks) if "decode" in name.lower()),
        -1,
    )
    if decode_idx > 0:
        denoise_blocks = phase2_blocks[:decode_idx]
        decode_blocks = phase2_blocks[decode_idx:]
    else:
        denoise_blocks = phase2_blocks
        decode_blocks = []

    saved_vals, saved_inters = _snapshot_pipeline_state(state)
    saved_mapping = {k: list(v) for k, v in getattr(state, "kwargs_mapping", {}).items()}
    generator: Any = safe_kwargs.get("generator")
    rng_state = generator.get_state() if hasattr(generator, "get_state") else None
    mark("state_snapshot")
    logger.info("H3 去噪前 DiT 准备分项（秒）%s", durations)
    report(JobStage.DENOISE, 0, steps, f"正在绘制画面（第 0/{steps} 步）...")
    engine._log_memory_checkpoint("H3 双阶段 2/2 去噪开始")

    def _run_blocks_once(blocks_seq: list[tuple[str, Any]], cur_state: Any) -> Any:
        nonlocal pipe
        try:
            with (
                torch_mod.no_grad(),
                track_scheduler_step_progress(
                    pipe,
                    step_callback,
                    creativity=creativity,
                    total_steps=steps,
                    seed=seed,
                ),
            ):
                for _blk_name, blk in blocks_seq:
                    pipe, cur_state = blk(pipe, cur_state)
            return cur_state
        finally:
            for component in getattr(pipe, "components", {}).values():
                if hasattr(component, "_reset_stateful_cache"):
                    component._reset_stateful_cache()

    try:
        state = _run_blocks_once(denoise_blocks, state)
    except Exception as p2_exc:
        if not is_cuda_oom_error(p2_exc):
            raise
        if p2_exc.__traceback__ is not None:
            traceback.clear_frames(p2_exc.__traceback__)
        err_brief = f"{type(p2_exc).__name__}: {p2_exc}"
        del p2_exc

        # 自动抬高激活预留 +4.0 GB（下放更多常驻块到 CPU 换页）并复用阶段 1 编码结果无损重试
        retry_reserve = min(
            h3_reserve_gb + 4.0,
            max(engine.hardware.usable_vram_gb - 3.0, h3_reserve_gb + 1.5),
        )
        logger.warning(
            "H3 双阶段 2/2 去噪触发 CUDA OOM（%s），自动将激活预留从 %.1f GB 抬高至 %.1f GB "
            "并复用阶段 1 编码结果重试...",
            err_brief,
            h3_reserve_gb,
            retry_reserve,
        )
        remove_partial_block_swap(transformer)
        engine._flush_cache()
        apply_hyperflow_flash_optimizations(transformer, enable_block_chunk=True)
        retry_offload = apply_offload_engine(
            pipe,
            transformer,
            plan.offload_engine,
            engine.hardware,
            reserve_vram_gb=retry_reserve,
            coalesce_swapped=False,
        )
        if hasattr(engine, "_job_metrics"):
            engine._job_metrics.update(offload=retry_offload, oom_retry=True)
        reset_taylor_cache(
            transformer,
            num_branches=1,
        )
        report(
            JobStage.DENOISE,
            0,
            steps,
            f"检测到长视频/高分显存峰值，已自动提高预留至 {retry_reserve:.1f} GB 安全重试...",
        )
        engine._log_memory_checkpoint(
            f"H3 双阶段 2/2 OOM 自愈重试开始（预留 {retry_reserve:.1f} GB）"
        )
        retry_state = _restore_pipeline_state(pipeline_state_cls, saved_vals, saved_inters)
        if saved_mapping:
            retry_state.kwargs_mapping.update(saved_mapping)
        if rng_state is not None:
            generator.set_state(rng_state)
        state = retry_state
        state = _run_blocks_once(denoise_blocks, state)

    if mounted_loras:
        # 双阶段解码前会解绑 transformer，必须先在组件仍可达时卸载适配器。
        remove_partial_block_swap(transformer)
        engine._unload_loras()
        mounted_loras = []
    if decode_blocks:
        # 去噪完毕立即将 DiT 零写回迁出显存（~0.3s 归还 ~14 GB VRAM），
        # 让 Sol-H3-VAE / 标准 3D VAE 与立体声 audio_vae 独享整卡显存，杜绝解码 OOM！
        fast_flush = getattr(engine, "_flush_cuda_cache_fast", engine._flush_cache)
        demote_component_to_ram(
            pipe,
            primary_entry,
            transformer_key,
            flush_cuda_cache=fast_flush,
        )
        report(JobStage.DECODE, steps, steps, "去噪完成，正在进行视频/音频 VAE 高速解码...")
        engine._log_memory_checkpoint("H3 双阶段 2/2 DiT 已迁出显存，进入 VAE 解码")
        with torch_mod.no_grad():
            for _blk_name, blk in decode_blocks:
                pipe, state = blk(pipe, state)

    engine._log_memory_checkpoint("H3 双阶段 2/2 去噪解码完成")

    if output_key is None:
        return state, transformer, mounted_loras
    return state.get(output_key), transformer, mounted_loras
