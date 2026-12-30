from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from h3_combo.config import AppSettings, HardwareProfile, probe_hardware
from h3_combo.pipelines import AssetStore, OnnxMattingService, PromptLlmService
from h3_combo.scheduler import ServerActivityTracker, VramPriorityJobQueue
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
    queue = VramPriorityJobQueue(
        hardware=hardware,
        output_root=cfg.output_dir,
        tela_idle_s=cfg.tela_idle_s,
        hf_token=hf_token,
        cache_dir=cfg.cache_dir,
        matting=matting,
        output_ttl_hours=cfg.output_ttl_hours,
        output_max_gb=cfg.output_max_gb,
        activity=activity,
    )
    prefetcher = TelaWeightPrefetcher(hf_token=hf_token)
    return AppContainer(
        settings=cfg,
        hardware=hardware,
        log_store=log_store,
        assets=assets,
        activity=activity,
        prompt_llm=prompt_llm,
        matting=matting,
        queue=queue,
        prefetcher=prefetcher,
    )
