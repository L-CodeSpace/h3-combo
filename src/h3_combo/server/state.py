from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.config import AppSettings, HardwareProfile, probe_hardware
from h3_combo.pipelines import (
    AssetStore,
    DiffusersSubprocessSession,
    OnnxMattingService,
    OnnxRifeService,
    PromptLlmService,
    TelaUpscalerService,
)
from h3_combo.scheduler import (
    ServerActivityTracker,
    VramPriorityJobQueue,
)
from h3_combo.scheduler.eta import recipe_bundle_ids
from h3_combo.server.log_store import InMemoryFileLogStore
from h3_combo.tela_assets import TelaWeightPrefetcher

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """由 FastAPI lifespan 托管生命周期的应用运行时容器，挂载在 app.state 上。"""

    settings: AppSettings
    hardware: HardwareProfile
    log_store: InMemoryFileLogStore
    assets: AssetStore
    activity: ServerActivityTracker
    prompt_llm: PromptLlmService
    matting: OnnxMattingService
    rife: OnnxRifeService
    upscaler: TelaUpscalerService
    queue: VramPriorityJobQueue
    prefetcher: TelaWeightPrefetcher
    admission_lock: threading.Lock = field(default_factory=threading.Lock)


def build_container(settings: AppSettings | None = None) -> AppContainer:
    """装配纯 Tela 运行时配置、硬件探测、活动追踪器、素材库、提示词润色与单卡队列。"""
    cfg = settings or AppSettings()
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.upload_dir.mkdir(parents=True, exist_ok=True)

    log_path = cfg.log_file or (cfg.cache_dir / "logs" / "h3_combo.log")
    log_store = InMemoryFileLogStore(log_path)
    log_store.attach_to_logging()

    hardware = probe_hardware(cfg)
    assets = AssetStore(cfg.upload_dir)
    activity = ServerActivityTracker(max_events=30)
    prompt_llm = PromptLlmService(cfg)
    hf_token = cfg.resolved_hf_token()
    matting = OnnxMattingService(
        mock=hardware.effective_engine.value == "mock",
        hf_token=hf_token,
    )
    rife = OnnxRifeService(
        mock=hardware.effective_engine.value == "mock",
        hf_token=hf_token,
    )
    upscaler = TelaUpscalerService(
        mock=hardware.effective_engine.value == "mock",
        hf_token=hf_token,
    )
    prefetcher = TelaWeightPrefetcher(hf_token=hf_token)

    cache_lock = threading.Lock()
    bundle_missing_cache: dict[str, float] = {}
    bundle_cache_ts = 0.0

    def _missing_weights_gib(recipe: VideoRecipe | ImageRecipe, payload: dict[str, Any]) -> float:
        nonlocal bundle_cache_ts
        if hardware.effective_engine.value == "mock":
            return 0.0
        now = time.monotonic()
        with cache_lock:
            if not bundle_missing_cache or (now - bundle_cache_ts) >= 15.0:
                try:
                    snap = prefetcher.snapshot()
                    bundles = snap.get("bundles") or []
                    bundle_missing_cache.clear()
                    for b in bundles:
                        bid = str(b.get("bundle_id", ""))
                        if bid:
                            bundle_missing_cache[bid] = float(b.get("missing_gib") or 0.0)
                    bundle_cache_ts = now
                except Exception:
                    return 0.0
            total = 0.0
            for bid in recipe_bundle_ids(recipe, payload):
                total += bundle_missing_cache.get(bid, 0.0)
            return round(total, 2)

    diffusers_session = DiffusersSubprocessSession(
        cache_dir=cfg.cache_dir,
        hf_token=hf_token,
        python_executable=cfg.diffusers_python,
        idle_s=cfg.diffusers_idle_s,
        auto_install=cfg.diffusers_auto_install,
        qwen_image_21_repo=cfg.qwen_image_21_repo,
        flux3_klein_repo=cfg.flux3_klein_repo,
        krea2_repo=cfg.krea2_repo,
        wan22_t2v_repo=cfg.wan22_t2v_repo,
        wan22_i2v_repo=cfg.wan22_i2v_repo,
        wan22_lightning_repo=cfg.wan22_lightning_repo,
    )
    queue = VramPriorityJobQueue(
        hardware=hardware,
        output_root=cfg.output_dir,
        tela_idle_s=cfg.tela_idle_s,
        hf_token=hf_token,
        cache_dir=cfg.cache_dir,
        matting=matting,
        diffusers_session=diffusers_session,
        output_ttl_hours=cfg.output_ttl_hours,
        output_max_gb=cfg.output_max_gb,
        activity=activity,
        missing_weights_fn=_missing_weights_gib,
    )
    return AppContainer(
        settings=cfg,
        hardware=hardware,
        log_store=log_store,
        assets=assets,
        activity=activity,
        prompt_llm=prompt_llm,
        matting=matting,
        rife=rife,
        upscaler=upscaler,
        queue=queue,
        prefetcher=prefetcher,
    )
