from __future__ import annotations

import asyncio
import threading
import uuid
from collections import deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.catalog import FeatureId


class ActivityPhase(StrEnum):
    """服务器当前所处的全局活动阶段。"""

    IDLE = "idle"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    INFERENCING = "inferencing"
    ERROR = "error"


class ActivityEventLevel(StrEnum):
    """活动时间线事件级别。"""

    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"


class InferenceActivity(BaseModel):
    """当前 GPU 正在执行的 Tela 推理任务实时进度。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(description="当前正在执行的任务 ID。")
    feature_id: FeatureId = Field(description="当前正在执行的功能 ID。")
    feature_name: str = Field(description="当前功能的中文展示名称。")
    prompt_preview: str = Field(description="截断后的任务提示词预览。")
    stage: str = Field(description="当前推理阶段（tela / benchmark / done）。")
    started_at: datetime | None = Field(default=None, description="任务实际开始执行时间（UTC）。")
    detail: str = Field(default="", description="当前阶段的实时执行情况。")
    stage_progress: float | None = Field(
        default=None, ge=0.0, le=1.0, description="实际可测的阶段进度。"
    )
    step: int = Field(description="当前已完成步数或轮次。")
    total_steps: int = Field(description="总采样步数或对比测试计划轮数。")
    progress: float = Field(ge=0.0, le=1.0, description="推理进度百分比（0.0 ~ 1.0）。")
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
    job_id: str | None = Field(default=None, description="关联任务 ID（可选）。")


class ServerActivitySnapshot(BaseModel):
    """服务器全局实时活动状态与最近事件时间线快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    overall_phase: ActivityPhase = Field(description="服务器整体主状态。")
    headline: str = Field(description="顶部单行中文实时播报文案。")
    primary_progress: float | None = Field(
        default=None,
        description="主进度条百分比（0.0 ~ 1.0；空闲时为 null）。",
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
        self._inference: InferenceActivity | None = None
        self._last_error: str | None = None
        self._events: deque[ActivityEvent] = deque(maxlen=max_events)
        self._subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[ServerActivitySnapshot]]
        ] = []

    def _build_snapshot_locked(self) -> ServerActivitySnapshot:
        now = datetime.now(UTC)
        inference = self._inference

        if inference is not None:
            overall = ActivityPhase.INFERENCING
            headline = inference.message
            primary_progress: float | None = inference.progress
        elif self._last_error is not None:
            overall = ActivityPhase.ERROR
            headline = f"最近异常：{self._last_error}"
            primary_progress = None
        else:
            overall = ActivityPhase.IDLE
            headline = "Tela 引擎空闲待命"
            primary_progress = None

        return ServerActivitySnapshot(
            overall_phase=overall,
            headline=headline,
            primary_progress=round(primary_progress, 4) if primary_progress is not None else None,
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
                    job_id=job_id,
                )
            )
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
        message: str,
        started_at: datetime | None = None,
        detail: str = "",
        stage_progress: float | None = None,
    ) -> ServerActivitySnapshot:
        """更新 GPU 推理通道的实时进度与阶段状态。"""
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
