from __future__ import annotations

import asyncio
import threading
import uuid
from collections import deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.catalog import ComponentId, FeatureId, StorageTier


class ActivityPhase(StrEnum):
    """服务器当前所处的全局活动阶段。"""

    IDLE = "idle"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    MOVING = "moving"
    INFERENCING = "inferencing"
    UNLOADING = "unloading"
    ERROR = "error"


class ActivityEventLevel(StrEnum):
    """活动时间线事件级别。"""

    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"


class LoaderActivity(BaseModel):
    """当前后台模型下载、权重载入、层级迁移或卸载的实时进度。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    phase: ActivityPhase = Field(
        description="当前加载通道阶段（downloading/loading/moving/unloading）。"
    )
    feature_id: FeatureId | None = Field(default=None, description="涉及的功能 ID。")
    component_id: ComponentId | None = Field(default=None, description="正在处理的底层组件 ID。")
    component_name: str | None = Field(default=None, description="正在处理的组件中文名称。")
    filename: str | None = Field(default=None, description="当前正在下载或读取的权重文件名。")
    progress: float = Field(
        default=0.0, ge=0.0, le=1.0, description="当前子任务进度（0.0 ~ 1.0）。"
    )
    downloaded_gb: float | None = Field(default=None, description="当前已下载体积（GB）。")
    total_gb: float | None = Field(default=None, description="当前文件/组件总体积（GB）。")
    speed_mb_s: float | None = Field(default=None, description="当前实时下载速度（MB/s）。")
    eta_seconds: float | None = Field(default=None, description="预计剩余耗时（秒）。")
    target_tier: StorageTier | None = Field(default=None, description="目标存储层级。")
    queued_loads: tuple[FeatureId, ...] = Field(
        default=(), description="正在排队等待加载的后续功能 ID 列表。"
    )
    message: str = Field(description="人类可读的中文实时播报。")
    updated_at: datetime = Field(description="最近更新时间（UTC）。")


class InferenceActivity(BaseModel):
    """当前 GPU 正在执行的推理任务实时进度（完整透明播报）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(description="当前正在执行的任务 ID。")
    feature_id: FeatureId = Field(description="当前正在执行的功能 ID。")
    feature_name: str = Field(description="当前功能的中文展示名称。")
    prompt_preview: str = Field(description="截断后的任务提示词预览。")
    stage: str = Field(description="当前推理阶段（encode/denoise/decode/mux/tela/benchmark）。")
    started_at: datetime | None = Field(default=None, description="任务实际开始执行时间（UTC）。")
    detail: str = Field(default="", description="当前阶段的实时执行情况。")
    stage_progress: float | None = Field(
        default=None, ge=0, le=1, description="实际可测的阶段进度。"
    )
    step: int = Field(description="当前已完成步数。")
    total_steps: int = Field(description="总采样步数或对比测试计划轮数。")
    progress: float = Field(ge=0.0, le=1.0, description="推理进度百分比（0.0 ~ 1.0）。")
    execution_tier: StorageTier | None = Field(default=None, description="实际执行层级。")
    message: str = Field(description="当前推理阶段中文说明。")
    updated_at: datetime = Field(description="最近更新时间（UTC）。")


class ActivityEvent(BaseModel):
    """服务器活动时间线中的单条历史事件记录。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(description="事件唯一 ID。")
    timestamp: datetime = Field(description="事件发生时间（UTC）。")
    level: ActivityEventLevel = Field(description="事件级别（info/success/warning/error）。")
    phase: ActivityPhase = Field(description="所属活动阶段。")
    message: str = Field(description="中文事件详情。")
    feature_id: FeatureId | None = Field(default=None, description="关联功能 ID（可选）。")
    component_id: ComponentId | None = Field(default=None, description="关联组件 ID（可选）。")
    job_id: str | None = Field(default=None, description="关联任务 ID（可选）。")


class ServerActivitySnapshot(BaseModel):
    """类 WanGP 顶栏的服务器全局实时活动状态与最近事件时间线快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    overall_phase: ActivityPhase = Field(description="服务器整体主状态。")
    headline: str = Field(description="顶部单行中文实时播报文案。")
    primary_progress: float | None = Field(
        default=None,
        description="主进度条百分比（0.0 ~ 1.0；空闲时为 null）。",
    )
    loader: LoaderActivity | None = Field(
        default=None, description="当前后台下载/载入/迁移通道状态（空闲时为 null）。"
    )
    prefetch: LoaderActivity | None = Field(
        default=None, description="当前独立后台预下载通道状态（0 显存占用，与生成不冲突）。"
    )
    inference: InferenceActivity | None = Field(
        default=None, description="当前 GPU 推理通道状态（空闲时为 null）。"
    )
    last_error: str | None = Field(
        default=None, description="最近一次错误摘要（无错误时为 null）。"
    )
    recent_events: tuple[ActivityEvent, ...] = Field(
        description="按时间倒序排列的最近服务器活动事件日志。"
    )
    updated_at: datetime = Field(description="快照生成时间（UTC）。")


class ServerActivityTracker:
    """线程安全的全局服务器活动追踪器，支持轮询快照与多客户端 SSE 实时广播。"""

    def __init__(self, *, max_events: int = 30) -> None:
        self._lock = threading.RLock()
        self._loader: LoaderActivity | None = None
        self._prefetch: LoaderActivity | None = None
        self._inference: InferenceActivity | None = None
        self._last_error: str | None = None
        self._events: deque[ActivityEvent] = deque(maxlen=max_events)
        self._subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[ServerActivitySnapshot]]
        ] = []

    def _build_snapshot_locked(self) -> ServerActivitySnapshot:
        now = datetime.now(UTC)
        loader = self._loader
        prefetch = self._prefetch
        inference = self._inference

        bg_parts: list[str] = []
        if loader is not None:
            bg_parts.append(loader.message)
        if prefetch is not None:
            bg_parts.append(prefetch.message)
        bg_summary = " ｜ ".join(bg_parts)

        if inference is not None and bg_summary:
            overall = ActivityPhase.INFERENCING
            headline = f"{inference.message} ｜ 后台：{bg_summary}"
            primary_progress: float | None = inference.progress
        elif inference is not None:
            overall = ActivityPhase.INFERENCING
            headline = inference.message
            primary_progress = inference.progress
        elif loader is not None:
            overall = loader.phase
            headline = f"{loader.message} ｜ {prefetch.message}" if prefetch else loader.message
            primary_progress = loader.progress
        elif prefetch is not None:
            overall = ActivityPhase.DOWNLOADING
            headline = prefetch.message
            primary_progress = prefetch.progress
        elif self._last_error is not None:
            overall = ActivityPhase.ERROR
            headline = f"最近异常：{self._last_error}"
            primary_progress = None
        else:
            overall = ActivityPhase.IDLE
            headline = "服务器空闲待命"
            primary_progress = None

        return ServerActivitySnapshot(
            overall_phase=overall,
            headline=headline,
            primary_progress=round(primary_progress, 4) if primary_progress is not None else None,
            loader=loader,
            prefetch=prefetch,
            inference=inference,
            last_error=self._last_error,
            recent_events=tuple(self._events),
            updated_at=now,
        )

    def _broadcast_locked(self) -> ServerActivitySnapshot:
        snap = self._build_snapshot_locked()
        for loop, q in list(self._subscribers):
            if not loop.is_closed():
                loop.call_soon_threadsafe(q.put_nowait, snap)
        return snap

    def record_event(
        self,
        *,
        level: ActivityEventLevel,
        phase: ActivityPhase,
        message: str,
        feature_id: FeatureId | None = None,
        component_id: ComponentId | None = None,
        job_id: str | None = None,
        set_last_error: bool = False,
        clear_last_error: bool = False,
    ) -> ServerActivitySnapshot:
        """向全局时间线追加一条事件并推送最新快照。"""
        with self._lock:
            if clear_last_error:
                self._last_error = None
            if set_last_error:
                self._last_error = message
            self._events.appendleft(
                ActivityEvent(
                    event_id=uuid.uuid4().hex[:12],
                    timestamp=datetime.now(UTC),
                    level=level,
                    phase=phase,
                    message=message,
                    feature_id=feature_id,
                    component_id=component_id,
                    job_id=job_id,
                )
            )
            return self._broadcast_locked()

    @staticmethod
    def _build_loader_activity(
        *,
        phase: ActivityPhase,
        message: str,
        progress: float,
        feature_id: FeatureId | None,
        component_id: ComponentId | None,
        component_name: str | None,
        filename: str | None,
        downloaded_gb: float | None,
        total_gb: float | None,
        speed_mb_s: float | None,
        eta_seconds: float | None,
        target_tier: StorageTier | None,
        queued_loads: tuple[FeatureId, ...],
    ) -> LoaderActivity:
        return LoaderActivity(
            phase=phase,
            feature_id=feature_id,
            component_id=component_id,
            component_name=component_name,
            filename=filename,
            progress=min(max(progress, 0.0), 1.0),
            downloaded_gb=round(downloaded_gb, 3) if downloaded_gb is not None else None,
            total_gb=round(total_gb, 3) if total_gb is not None else None,
            speed_mb_s=round(speed_mb_s, 1) if speed_mb_s is not None else None,
            eta_seconds=round(eta_seconds, 1) if eta_seconds is not None else None,
            target_tier=target_tier,
            queued_loads=queued_loads,
            message=message,
            updated_at=datetime.now(UTC),
        )

    def update_loader(
        self,
        *,
        phase: ActivityPhase,
        message: str,
        progress: float = 0.0,
        feature_id: FeatureId | None = None,
        component_id: ComponentId | None = None,
        component_name: str | None = None,
        filename: str | None = None,
        downloaded_gb: float | None = None,
        total_gb: float | None = None,
        speed_mb_s: float | None = None,
        eta_seconds: float | None = None,
        target_tier: StorageTier | None = None,
        queued_loads: tuple[FeatureId, ...] = (),
    ) -> ServerActivitySnapshot:
        """更新后台下载/载入/迁移/卸载通道的实时进度。"""
        with self._lock:
            self._last_error = None
            self._loader = self._build_loader_activity(
                phase=phase,
                message=message,
                progress=progress,
                feature_id=feature_id,
                component_id=component_id,
                component_name=component_name,
                filename=filename,
                downloaded_gb=downloaded_gb,
                total_gb=total_gb,
                speed_mb_s=speed_mb_s,
                eta_seconds=eta_seconds,
                target_tier=target_tier,
                queued_loads=queued_loads,
            )
            return self._broadcast_locked()

    def clear_loader(self) -> ServerActivitySnapshot:
        """清空加载通道活跃态（加载/卸载流程结束时调用）。"""
        with self._lock:
            self._loader = None
            return self._broadcast_locked()

    def update_prefetch(
        self,
        *,
        message: str,
        progress: float = 0.0,
        feature_id: FeatureId | None = None,
        component_id: ComponentId | None = None,
        component_name: str | None = None,
        filename: str | None = None,
        downloaded_gb: float | None = None,
        total_gb: float | None = None,
        speed_mb_s: float | None = None,
        eta_seconds: float | None = None,
    ) -> ServerActivitySnapshot:
        """更新独立后台预下载通道的实时进度（不占用显存，不干扰推理）。"""
        with self._lock:
            self._prefetch = self._build_loader_activity(
                phase=ActivityPhase.DOWNLOADING,
                message=message,
                progress=progress,
                feature_id=feature_id,
                component_id=component_id,
                component_name=component_name,
                filename=filename,
                downloaded_gb=downloaded_gb,
                total_gb=total_gb,
                speed_mb_s=speed_mb_s,
                eta_seconds=eta_seconds,
                target_tier=StorageTier.DISK,
                queued_loads=(),
            )
            return self._broadcast_locked()

    def clear_prefetch(self) -> ServerActivitySnapshot:
        """清空独立后台预下载通道活跃态。"""
        with self._lock:
            self._prefetch = None
            return self._broadcast_locked()

    def update_inference(
        self,
        *,
        job_id: str,
        feature_id: FeatureId,
        feature_name: str,
        prompt_preview: str,
        stage: str,
        step: int,
        total_steps: int,
        progress: float,
        execution_tier: StorageTier | None,
        message: str,
        started_at: datetime | None = None,
        detail: str = "",
        stage_progress: float | None = None,
    ) -> ServerActivitySnapshot:
        """更新 GPU 推理通道的实时步数与阶段状态。"""
        with self._lock:
            self._last_error = None
            self._inference = InferenceActivity(
                job_id=job_id,
                feature_id=feature_id,
                feature_name=feature_name,
                prompt_preview=prompt_preview[:80],
                stage=stage,
                started_at=started_at,
                detail=detail,
                stage_progress=stage_progress,
                step=step,
                total_steps=max(total_steps, 1),
                progress=min(max(progress, 0.0), 1.0),
                execution_tier=execution_tier,
                message=message,
                updated_at=datetime.now(UTC),
            )
            return self._broadcast_locked()

    def clear_inference(self) -> ServerActivitySnapshot:
        """清空推理通道活跃态（单次推理任务结束时调用）。"""
        with self._lock:
            self._inference = None
            return self._broadcast_locked()

    def snapshot(self) -> ServerActivitySnapshot:
        """获取当前完整的服务器全局活动快照。"""
        with self._lock:
            return self._build_snapshot_locked()

    async def subscribe(self) -> AsyncIterator[ServerActivitySnapshot]:
        """建立全局服务器活动 SSE 订阅流。"""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[ServerActivitySnapshot] = asyncio.Queue()
        with self._lock:
            initial = self._build_snapshot_locked()
            self._subscribers.append((loop, q))

        try:
            yield initial
            while True:
                snap = await q.get()
                yield snap
        finally:
            with self._lock:
                self._subscribers = [item for item in self._subscribers if item[1] is not q]
