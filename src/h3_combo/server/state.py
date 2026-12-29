from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from h3_combo.catalog import ComponentId, FeatureId, QuantMode, StorageTier
from h3_combo.config import AppSettings, EngineMode, HardwareProfile, probe_hardware
from h3_combo.pipelines import AssetStore, H3PipelineService, PromptLlmService
from h3_combo.scheduler import (
    AsyncModelLoader,
    BackgroundPrefetchManager,
    ModelManager,
    ServerActivityTracker,
    VramPriorityJobQueue,
)
from h3_combo.server.log_store import InMemoryFileLogStore

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """由 FastAPI lifespan 托管生命周期的应用运行时容器，挂载在 app.state 上。"""

    settings: AppSettings
    hardware: HardwareProfile
    log_store: InMemoryFileLogStore
    assets: AssetStore
    activity: ServerActivityTracker
    pipeline_service: H3PipelineService
    prompt_llm: PromptLlmService
    manager: ModelManager
    loader: AsyncModelLoader
    prefetcher: BackgroundPrefetchManager
    queue: VramPriorityJobQueue
    admission_lock: threading.Lock = field(default_factory=threading.Lock)


def build_container(settings: AppSettings | None = None) -> AppContainer:
    """装配应用配置、硬件探测、活动追踪器、模型管理器、异步加载器与单卡优先队列。"""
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
    pipeline_service = H3PipelineService(hardware, cfg, activity=activity)
    prompt_llm = PromptLlmService(cfg)
    prefetcher = BackgroundPrefetchManager(
        cfg,
        hardware,
        activity=activity,
        accel_config_getter=pipeline_service.get_acceleration_config,
    )

    def _tracked_loader(
        component_id: ComponentId,
        tier: StorageTier,
        quant_mode: QuantMode,
        *,
        stop_event: threading.Event | None = None,
    ) -> Any:
        if hardware.effective_engine == EngineMode.CUDA:
            handle = pipeline_service.cuda_engine.load_component(
                component_id, tier, quant_mode, stop_event=stop_event
            )
        else:
            handle = pipeline_service.mock_engine.load_component(component_id, tier, quant_mode)
        prefetcher.mark_component_cached(component_id)
        return handle

    if hardware.effective_engine == EngineMode.CUDA:
        manager = ModelManager(
            hardware,
            cfg,
            loader=_tracked_loader,
            mover=pipeline_service.cuda_engine.move_component,
            unloader=pipeline_service.cuda_engine.unload_component,
            activity=activity,
        )
    else:
        manager = ModelManager(
            hardware,
            cfg,
            loader=_tracked_loader,
            activity=activity,
        )

    pipeline_service.attach_manager(manager)
    queue = VramPriorityJobQueue(
        manager=manager,
        output_root=cfg.output_dir,
        executor=pipeline_service.execute_job,
        tela_idle_s=cfg.tela_idle_s,
        max_vram_streak=cfg.max_vram_streak,
        output_ttl_hours=cfg.output_ttl_hours,
        output_max_gb=cfg.output_max_gb,
        activity=activity,
    )
    loader = AsyncModelLoader(manager=manager, activity=activity, queue=queue)
    return AppContainer(
        settings=cfg,
        hardware=hardware,
        log_store=log_store,
        assets=assets,
        activity=activity,
        pipeline_service=pipeline_service,
        prompt_llm=prompt_llm,
        manager=manager,
        loader=loader,
        prefetcher=prefetcher,
        queue=queue,
    )


def schedule_startup_preloads(container: AppContainer) -> list[FeatureId]:
    """解析 H3_PRELOAD_FEATURES 并在启动时后台异步预载指定功能。"""
    raw = container.settings.preload_features.strip()
    if not raw:
        return []
    scheduled: list[FeatureId] = []
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        if ":" in item:
            fid_str, tier_str = item.split(":", 1)
            fid_str = fid_str.strip()
            tier_str = tier_str.strip().upper()
        else:
            fid_str, tier_str = item, ""

        try:
            fid = FeatureId(fid_str)
        except ValueError:
            logger.warning("忽略无效的启动预载功能 ID：%s", fid_str)
            continue

        target_tier: StorageTier | None = None
        if tier_str:
            try:
                target_tier = StorageTier(tier_str)
            except ValueError:
                logger.warning("忽略无效的预载存储层级：%s（功能=%s）", tier_str, fid.value)

        try:
            container.loader.enqueue_load(fid, target_tier=target_tier)
            scheduled.append(fid)
        except Exception as exc:
            logger.warning("启动预载功能 %s 调度失败：%s", fid.value, exc)
    return scheduled
