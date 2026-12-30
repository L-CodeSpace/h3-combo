from __future__ import annotations

import asyncio
import contextlib
import gc
import importlib
import logging
import shutil
import threading
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.catalog import FEATURES, ComponentId, FeatureId, QualityPreset, StorageTier
from h3_combo.config import EngineMode
from h3_combo.pipelines.media_io import concat_video_segments_mp4, extract_video_frame
from h3_combo.scheduler.activity import (
    ActivityEventLevel,
    ActivityPhase,
    ServerActivityTracker,
)
from h3_combo.scheduler.errors import (
    ArtifactNotFoundError,
    FeatureDrainingError,
    FeatureLoadingError,
    JobNotFoundError,
    ModelNotLoadedError,
)
from h3_combo.scheduler.history_store import (
    cleanup_long_video_scratch,
    cleanup_output_dirs,
    guess_mime,
    hash_file_sha256,
    load_snapshot_from_disk,
    persist_snapshot_meta,
)
from h3_combo.scheduler.manager import BudgetSnapshot, ModelManager, UnloadResult
from h3_combo.tela_session import TelaSession

logger = logging.getLogger(__name__)


class JobStatus(StrEnum):
    """排队任务的生命周期状态。"""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStage(StrEnum):
    """进度遥测中上报的细粒度流水线阶段。"""

    QUEUED = "queued"
    BENCHMARK = "benchmark"
    TELA = "tela"
    ENCODE = "encode"
    DENOISE = "denoise"
    DECODE = "decode"
    MUX = "mux"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PriorityTier(StrEnum):
    """依据模型主干是否常驻显存推导出的队列调度优先级。"""

    VRAM_PRIORITY = "VRAM_PRIORITY"
    RAM_WARM = "RAM_WARM"


class JobPriority(StrEnum):
    """同显存层级内的显式任务优先级（长视频自动续写段自动提升为 HIGH）。"""

    HIGH = "HIGH"
    NORMAL = "NORMAL"
    LOW = "LOW"


_JOB_PRIORITY_RANK: dict[JobPriority, int] = {
    JobPriority.HIGH: 0,
    JobPriority.NORMAL: 1,
    JobPriority.LOW: 2,
}


class ArtifactMeta(BaseModel):
    """严格归属于单个 job_id 的单个输出文件元信息。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str = Field(description="产物文件名（如 output.png 或 output.mp4）。")
    content_type: str = Field(description="MIME 媒体类型。")
    size_bytes: int = Field(description="文件字节大小。")
    sha256: str = Field(description="文件 SHA-256 校验摘要。")
    download_url: str = Field(description="按 job_id 隔离的下载路径。")


class JobProgressSnapshot(BaseModel):
    """单个 job_id 的不可变实时进度、队列顺位与产物快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(description="全局唯一任务 ID（UUID）。")
    owner_id: str | None = Field(
        default=None,
        description=(
            "提交该任务的用户标识（优先沿用 localStorage 旧 ID，首次访问按浏览器指纹生成）。"
        ),
    )
    feature_id: FeatureId = Field(description="该任务调用的 H3 功能 ID。")
    prompt_preview: str = Field(
        default="",
        description="任务提示词摘要（最多 500 字），便于服务端作品库与管理员视角回显。",
    )
    params_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="任务关键参数摘要（宽、高、时长、步数、CFG、Seed 等），便于跨刷新回显与复用。",
    )
    metrics: dict[str, Any] = Field(
        default_factory=dict, description="推理实测指标，长视频按段记录。"
    )
    status: JobStatus = Field(description="任务状态（queued/running/completed/failed/cancelled）。")
    stage: JobStage = Field(
        description="当前执行阶段（encode/denoise/decode/mux/tela/benchmark/done）。"
    )
    step: int = Field(description="已完成去噪步数或对比测试轮次。")
    total_steps: int = Field(description="总去噪步数或对比测试轮次。")
    progress: float = Field(description="进度百分比（0.0 ~ 1.0）。")
    message: str = Field(description="当前阶段状态描述。")
    queue_position: int | None = Field(description="排队中的实际执行顺位（运行或完成后为 null）。")
    priority_tier: PriorityTier = Field(
        description="当前所属调度优先级（VRAM_PRIORITY 优先于 RAM_WARM）。"
    )
    job_priority: JobPriority = Field(
        default=JobPriority.NORMAL,
        description="同层级内的显式任务优先级（HIGH > NORMAL > LOW；长视频续写段自动提为 HIGH）。",
    )
    is_long_video: bool = Field(
        default=False,
        description="是否为超出模型原生最长时长后的自动分段续写长视频任务。",
    )
    segment_durations: tuple[float, ...] = Field(
        default=(),
        description=(
            "长视频各分段时长清单（秒），按模型原生最长能力切分（如 H3 为 15s、Wan 2.2 为 5s）。"
        ),
    )
    completed_segments: int = Field(
        default=0,
        description="长视频已完成并可立即预览的分段数量。",
    )
    current_segment: int = Field(
        default=1,
        description="当前正在排队或生成的分段序号（1-indexed）。",
    )
    total_segments: int = Field(
        default=1,
        description="总分段数（普通任务为 1，长视频为 N）。",
    )
    execution_tier: StorageTier | None = Field(description="实际推理时的存储层级。")
    created_at: datetime = Field(description="入队时间（UTC）。")
    started_at: datetime | None = Field(description="开始执行时间（UTC）。")
    finished_at: datetime | None = Field(description="结束时间（UTC）。")
    step_duration_s: float | None = Field(
        default=None, description="去噪阶段平均每步耗时（秒/步，s/it）。"
    )
    eta_seconds: float | None = Field(
        default=None, description="预计剩余完成时间（秒，仅去噪阶段实时更新）。"
    )
    thumbnail_url: str | None = Field(
        default=None, description="轻量缩略图下载路径（如视频封面 thumb.webp）。"
    )
    artifacts: tuple[ArtifactMeta, ...] = Field(description="该任务生成的产物清单。")
    error: str | None = Field(description="失败时的错误详情（成功时为 null）。")


class QueueSummary(BaseModel):
    """匿名队列深度统计，绝不暴露其他用户的 job_id 或产物信息。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tela_resident: bool = False
    tela_idle_s: int = 0
    tela_idle_remaining_s: float | None = None
    total_queued: int = Field(description="当前总排队任务数。")
    vram_priority_queued: int = Field(description="显存优先队列中的等待任务数。")
    ram_warm_queued: int = Field(description="内存热待命队列中的等待任务数。")
    running_feature: FeatureId | None = Field(description="当前正在 GPU 上运行的功能 ID。")
    queued_by_feature: dict[FeatureId, int] = Field(description="按功能统计的排队任务数。")


ProgressReporter = Callable[[JobStage, int, int, str], None]
JobExecutorFn = Callable[
    ["JobContext", ProgressReporter],
    list[Path],
]


@dataclass(frozen=True)
class BenchmarkResult:
    artifacts: list[Path]
    metrics: dict[str, Any]
    error: str | None


BenchmarkRunner = Callable[
    [Path, threading.Event, Callable[[int, str, float | None], None]], BenchmarkResult
]


class BenchmarkBusyError(RuntimeError):
    """模型或队列尚未空闲。"""


class JobCancelledError(RuntimeError):
    """推理回调收到明确取消信号。"""


@dataclass
class JobContext:
    """传递给具体推理流水线执行器的上下文对象。"""

    job_id: str
    feature_id: FeatureId
    payload: dict[str, Any]
    output_dir: Path
    execution_tier: StorageTier
    cancel_event: threading.Event
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class _JobRecord:
    job_id: str
    feature_id: FeatureId
    payload: dict[str, Any]
    quality_preset: QualityPreset
    video_duration_sec: float
    output_dir: Path
    created_at: datetime
    owner_id: str | None = None
    prompt_preview: str = ""
    params_summary: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    job_priority: JobPriority = JobPriority.NORMAL
    enqueue_seq: int = 0
    is_long_video: bool = False
    segment_durations: tuple[float, ...] = ()
    completed_segments: int = 0
    current_segment: int = 1
    total_segments: int = 1
    completed_segment_paths: list[Path] = field(default_factory=list)
    last_segment_frame_path: Path | None = None
    status: JobStatus = JobStatus.QUEUED
    stage: JobStage = JobStage.QUEUED
    step: int = 0
    total_steps: int = 0
    progress: float = 0.0
    message: str = "等待调度中..."
    execution_tier: StorageTier | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    denoise_started_mono: float | None = None
    step_duration_s: float | None = None
    eta_seconds: float | None = None
    artifacts: list[ArtifactMeta] = field(default_factory=list)
    artifact_paths: dict[str, Path] = field(default_factory=dict)
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    tela_recipe: VideoRecipe | ImageRecipe | None = None
    benchmark: BenchmarkRunner | None = None
    stage_progress: float | None = None

    @property
    def display_name(self) -> str:
        if self.tela_recipe:
            return self.tela_recipe.label
        if self.benchmark is not None:
            if self.params_summary["benchmark_profile"] == "custom":
                return "视频组合测试"
            return f"Tela 对比 · {self.params_summary['benchmark_profile']}"
        return FEATURES[self.feature_id].display_name


class VramPriorityJobQueue:
    """单卡串行推理队列：支持严格准入校验、显存模型优先调度与排空式安全卸载。"""

    def __init__(
        self,
        manager: ModelManager,
        output_root: Path,
        executor: JobExecutorFn,
        *,
        tela_idle_s: int = 600,
        max_vram_streak: int = 0,
        output_ttl_hours: float = 0.0,
        output_max_gb: float = 0.0,
        activity: ServerActivityTracker | None = None,
    ) -> None:
        self._manager = manager
        self._output_root = output_root
        self._output_root.mkdir(parents=True, exist_ok=True)
        self._executor = executor
        self._tela = TelaSession(tela_idle_s)
        self._max_vram_streak = max_vram_streak
        self._output_ttl_hours = output_ttl_hours
        self._output_max_gb = output_max_gb
        self._activity = activity

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._jobs: dict[str, _JobRecord] = {}
        self._pending_ids: list[str] = []
        self._enqueue_counter = 0
        self._pending_counts: dict[FeatureId, int] = defaultdict(int)
        self._running_counts: dict[FeatureId, int] = defaultdict(int)
        self._running_job_id: str | None = None
        self._draining_release_pinned: dict[FeatureId, bool] = {}
        self._vram_streak = 0

        self._subscribers: dict[
            str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[JobProgressSnapshot]]]
        ] = defaultdict(list)
        self._restore_persisted_jobs()

    def _persist_job_meta_locked(self, rec: _JobRecord) -> None:
        """将终态任务快照落盘到 outputs/<job_id>/meta.json，重启后仍可按 job_id 查回产物。"""
        persist_snapshot_meta(rec.output_dir, rec.job_id, self._build_snapshot_locked(rec))

    def _load_job_from_disk_locked(self, job_id: str) -> _JobRecord | None:
        loaded = load_snapshot_from_disk(self._output_root, job_id, JobProgressSnapshot)
        if loaded is None:
            return None
        snap, valid_artifacts, artifact_paths = loaded
        job_dir = self._output_root / job_id

        rec = _JobRecord(
            job_id=snap.job_id,
            feature_id=snap.feature_id,
            payload={},
            quality_preset=QualityPreset.P720,
            video_duration_sec=5.0,
            output_dir=job_dir,
            created_at=snap.created_at,
            owner_id=snap.owner_id,
            prompt_preview=snap.prompt_preview,
            params_summary=dict(snap.params_summary),
            metrics=dict(snap.metrics),
            job_priority=snap.job_priority,
            is_long_video=snap.is_long_video,
            segment_durations=snap.segment_durations,
            completed_segments=snap.completed_segments,
            current_segment=snap.current_segment,
            total_segments=snap.total_segments,
            status=snap.status,
            stage=snap.stage,
            step=snap.step,
            total_steps=snap.total_steps,
            progress=snap.progress,
            message=snap.message,
            execution_tier=snap.execution_tier,
            started_at=snap.started_at,
            finished_at=snap.finished_at,
            step_duration_s=snap.step_duration_s,
            eta_seconds=snap.eta_seconds,
            artifacts=valid_artifacts,
            artifact_paths=artifact_paths,
            error=snap.error,
        )
        if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            rec.status = JobStatus.FAILED
            rec.stage = JobStage.FAILED
            rec.eta_seconds = None
            rec.finished_at = datetime.now(UTC)
            rec.error = rec.message = "服务重启中断任务，历史快照不含完整输入，请重新提交。"
        self._jobs[rec.job_id] = rec
        return rec

    def _restore_persisted_jobs(self) -> None:
        """服务启动时扫描产物目录恢复历史终态任务索引。"""
        with self._lock:
            if not self._output_root.is_dir():
                return
            for entry in self._output_root.iterdir():
                if not entry.is_dir():
                    continue
                if entry.name in self._jobs:
                    continue
                self._load_job_from_disk_locked(entry.name)

    def cleanup_outputs(
        self,
        *,
        ttl_hours: float | None = None,
        max_gb: float | None = None,
    ) -> list[str]:
        """按过期时间与磁盘配额清理最老的已完成任务目录，保护 Colab 磁盘不爆满。"""
        eff_ttl = self._output_ttl_hours if ttl_hours is None else ttl_hours
        eff_max_gb = self._output_max_gb if max_gb is None else max_gb
        if eff_ttl <= 0.0 and eff_max_gb <= 0.0:
            return []

        with self._lock:
            active_ids = set(self._pending_ids)
            if self._running_job_id is not None:
                active_ids.add(self._running_job_id)
            return cleanup_output_dirs(
                output_root=self._output_root,
                jobs=self._jobs,
                active_ids=active_ids,
                active_statuses=(JobStatus.QUEUED, JobStatus.RUNNING),
                ttl_hours=eff_ttl,
                max_gb=eff_max_gb,
                on_remove=lambda jid: self._jobs.pop(jid, None),
            )

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="h3-gpu-worker",
                daemon=True,
            )
            self._worker.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            self._stop_event.set()
            if self._running_job_id and self._running_job_id in self._jobs:
                self._jobs[self._running_job_id].cancel_event.set()
            self._cond.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(timeout=timeout_s)

    def busy_components(self) -> set[ComponentId]:
        with self._lock:
            if self._running_job_id is None:
                return set()
            rec = self._jobs[self._running_job_id]
            return set(FEATURES[rec.feature_id].dependencies)

    @staticmethod
    def _extract_display_meta(
        payload: dict[str, Any],
        *,
        quality_preset: QualityPreset,
        video_duration_sec: float,
    ) -> tuple[str, dict[str, Any]]:
        prompt_preview = str(payload.get("prompt", "")).strip()[:500]
        summary: dict[str, Any] = {"quality_preset": quality_preset.value}
        for key in (
            "width",
            "height",
            "duration_sec",
            "steps",
            "guidance_scale",
            "creativity",
            "seed",
            "variation_seed",
            "variation_strength",
            "generate_audio",
            "negative_prompt",
        ):
            val = payload.get(key)
            if val is None:
                continue
            if key == "negative_prompt":
                neg = str(val).strip()[:300]
                if neg:
                    summary[key] = neg
            elif key == "creativity":
                if isinstance(val, (int, float)) and float(val) > 0.0:
                    summary[key] = round(float(val), 3)
            elif isinstance(val, (int, float, bool, str)):
                summary[key] = val
        if "duration_sec" not in summary and video_duration_sec > 0:
            summary["duration_sec"] = video_duration_sec
        return prompt_preview, summary

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._running_job_id is not None or bool(self._pending_ids)

    @property
    def benchmark_active(self) -> bool:
        with self._lock:
            if self._running_job_id and self._jobs[self._running_job_id].benchmark:
                return True
            return any(self._jobs[j].benchmark is not None for j in self._pending_ids)

    @property
    def tela_active(self) -> bool:
        with self._lock:
            if self._running_job_id and self._jobs[self._running_job_id].tela_recipe:
                return True
            return any(self._jobs[j].tela_recipe is not None for j in self._pending_ids)

    def release_idle_tela(self) -> bool:
        with self._lock:
            if self.tela_active or not self._tela.key:
                return False
            self._tela.close()
            return True

    def submit_job(
        self,
        *,
        feature_id: FeatureId,
        payload: dict[str, Any],
        quality_preset: QualityPreset = QualityPreset.P720,
        video_duration_sec: float = 5.0,
        priority: JobPriority = JobPriority.NORMAL,
        segment_durations: tuple[float, ...] = (),
        owner_id: str | None = None,
        tela_recipe: VideoRecipe | ImageRecipe | None = None,
        benchmark: BenchmarkRunner | None = None,
    ) -> JobProgressSnapshot:
        """准入受控入队：支持显式优先级、多段长视频自动链式续写与多用户归属绑定。"""
        with self._lock:
            if tela_recipe is not None:
                budget = self.get_budget_snapshot()
                if (
                    self.benchmark_active
                    or budget.budget.components
                    or any(f.state.value != "UNLOADED" for f in budget.features)
                ):
                    raise BenchmarkBusyError("请等待对比结束并卸载模型池中的模型后再使用 Tela。")
            elif benchmark is not None:
                budget = self.get_budget_snapshot()
                if (
                    self._running_job_id
                    or self._pending_ids
                    or budget.budget.components
                    or any(f.state.value != "UNLOADED" for f in budget.features)
                ):
                    raise BenchmarkBusyError("对比测试需要空闲队列且所有模型和组件已卸载。")
            else:
                state = self._manager.get_feature_state(feature_id)
                if state.value == "UNLOADED":
                    raise ModelNotLoadedError(feature_id)
                if state.value == "LOADING":
                    raise FeatureLoadingError(feature_id)
                if state.value == "DRAINING":
                    remaining = self._pending_counts[feature_id] + self._running_counts[feature_id]
                    raise FeatureDrainingError(feature_id, remaining_jobs=remaining)

            job_id = uuid.uuid4().hex
            job_dir = self._output_root / job_id
            job_dir.mkdir(parents=True, exist_ok=True)

            is_long = len(segment_durations) > 1
            eff_segments = segment_durations if is_long else ()
            first_seg_duration = eff_segments[0] if is_long else video_duration_sec
            self._enqueue_counter += 1
            prompt_preview, params_summary = self._extract_display_meta(
                payload,
                quality_preset=quality_preset,
                video_duration_sec=float(payload.get("duration_sec", video_duration_sec)),
            )

            if benchmark is not None:
                params_summary = dict(payload)
            if tela_recipe:
                params_summary["tela_recipe"] = tela_recipe.model_dump()
            rec = _JobRecord(
                tela_recipe=tela_recipe,
                benchmark=benchmark,
                job_id=job_id,
                feature_id=feature_id,
                payload=dict(payload),
                quality_preset=quality_preset,
                video_duration_sec=first_seg_duration,
                output_dir=job_dir,
                created_at=datetime.now(UTC),
                owner_id=owner_id.strip() if owner_id and owner_id.strip() else None,
                prompt_preview=prompt_preview,
                params_summary=params_summary,
                job_priority=priority,
                enqueue_seq=self._enqueue_counter,
                is_long_video=is_long,
                segment_durations=eff_segments,
                completed_segments=0,
                current_segment=1,
                total_segments=len(eff_segments) if is_long else 1,
                total_steps=int(payload.get("steps", FEATURES[feature_id].default_steps)),
                message=(
                    f"长视频共 {len(eff_segments)} 段"
                    f"（每段 ≤{FEATURES[feature_id].native_max_duration_sec:g}s），"
                    f"等待生成第 1/{len(eff_segments)} 段..."
                    if is_long
                    else "等待调度中..."
                ),
            )
            self._jobs[job_id] = rec
            self._pending_ids.append(job_id)
            self._pending_counts[feature_id] += 1
            if benchmark is None and tela_recipe is None:
                self._manager.touch_feature_used(feature_id)
            self._persist_job_meta_locked(rec)
            snapshot = self._build_snapshot_locked(rec)
            self._cond.notify_all()
            return snapshot

    def request_unload_feature(
        self,
        feature_id: FeatureId,
        *,
        release_pinned: bool = False,
    ) -> UnloadResult:
        """空闲时立即卸载；若存在排队或运行中任务则进入 DRAINING 等待跑完后自动卸载。"""
        with self._lock:
            remaining = self._pending_counts[feature_id] + self._running_counts[feature_id]
            current_state = self._manager.get_feature_state(feature_id)
            if current_state.value == "UNLOADED":
                return UnloadResult(
                    feature_id=feature_id,
                    state=current_state,
                    remaining_jobs=0,
                    released_components=(),
                    message=f"功能 '{feature_id.value}' 当前已处于未加载状态。",
                )
            if current_state.value == "LOADING":
                raise FeatureLoadingError(feature_id)

            if remaining == 0:
                released = self._manager.finalize_unload_feature(
                    feature_id, release_pinned=release_pinned
                )
                self._draining_release_pinned.pop(feature_id, None)
                return UnloadResult(
                    feature_id=feature_id,
                    state=self._manager.get_feature_state(feature_id),
                    remaining_jobs=0,
                    released_components=released,
                    message=f"功能 '{feature_id.value}' 已立即卸载释放。",
                )

            self._manager.mark_feature_draining(feature_id)
            self._draining_release_pinned[feature_id] = (
                self._draining_release_pinned.get(feature_id, False) or release_pinned
            )
            return UnloadResult(
                feature_id=feature_id,
                state=self._manager.get_feature_state(feature_id),
                remaining_jobs=remaining,
                released_components=(),
                message=(
                    f"功能 '{feature_id.value}' 已进入排空状态（DRAINING），"
                    f"已拦截新任务，待剩余 {remaining} 个存量任务全部跑完后自动卸载。"
                ),
            )

    def _register_artifact_locked(
        self,
        rec: _JobRecord,
        path: Path,
        *,
        prepend: bool = False,
    ) -> None:
        resolved = path.resolve()
        if not resolved.is_file():
            return
        fname = resolved.name
        meta = ArtifactMeta(
            filename=fname,
            content_type=guess_mime(fname),
            size_bytes=resolved.stat().st_size,
            sha256=hash_file_sha256(resolved),
            download_url=f"/jobs/{rec.job_id}/artifacts/{fname}",
        )
        rec.artifacts = [a for a in rec.artifacts if a.filename != fname]
        if prepend:
            rec.artifacts.insert(0, meta)
        else:
            rec.artifacts.append(meta)
        rec.artifact_paths[fname] = resolved

    def _cleanup_long_video_scratch(self, output_dir: Path) -> None:
        cleanup_long_video_scratch(output_dir)

    def _merge_completed_segments_if_any(self, rec: _JobRecord) -> Path | None:
        seg_paths = list(rec.completed_segment_paths)
        if not seg_paths:
            return None
        merged_mp4 = rec.output_dir / "output.mp4"
        concat_video_segments_mp4(
            seg_paths,
            merged_mp4,
            fps=FEATURES[rec.feature_id].native_fps,
            metadata_tag=f"job={rec.job_id};long_video=1",
            durations=rec.segment_durations[: len(seg_paths)],
            allow_mock=self._manager.hardware.effective_engine == EngineMode.MOCK,
        )
        return merged_mp4

    def cancel_job(self, job_id: str) -> JobProgressSnapshot:
        merge_needed = False
        seg_paths_to_merge: list[Path] = []
        target_rec: _JobRecord | None = None

        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)

            if rec.status == JobStatus.QUEUED:
                if job_id in self._pending_ids:
                    self._pending_ids.remove(job_id)
                    self._pending_counts[rec.feature_id] = max(
                        0, self._pending_counts[rec.feature_id] - 1
                    )
                rec.cancel_event.set()
                if rec.is_long_video and rec.completed_segment_paths:
                    merge_needed = True
                    seg_paths_to_merge = list(rec.completed_segment_paths)
                    target_rec = rec
                else:
                    rec.status = JobStatus.CANCELLED
                    rec.stage = JobStage.CANCELLED
                    rec.message = "已在排队阶段取消。"
                    rec.finished_at = datetime.now(UTC)
                    self._persist_job_meta_locked(rec)
                    self._maybe_finalize_drain_locked(rec.feature_id)
                    snap = self._build_snapshot_locked(rec)
                    self._publish_locked(snap)
                    return snap

            elif rec.status == JobStatus.RUNNING:
                rec.cancel_event.set()
                rec.message = (
                    f"已请求提前中止，稍后将自动拼接前 {rec.completed_segments} 段已生成片段..."
                    if rec.is_long_video and rec.completed_segments > 0
                    else "已请求取消运行中的任务..."
                )
                snap = self._build_snapshot_locked(rec)
                self._publish_locked(snap)
                return snap
            else:
                return self._build_snapshot_locked(rec)

        # 排队阶段提前中止但已有已完成分段：锁外执行无损拼接并立即收尾
        assert target_rec is not None
        merged_path: Path | None = None
        if merge_needed and seg_paths_to_merge:
            try:
                merged_path = target_rec.output_dir / "output.mp4"
                concat_video_segments_mp4(
                    seg_paths_to_merge,
                    merged_path,
                    fps=FEATURES[target_rec.feature_id].native_fps,
                    metadata_tag=f"job={target_rec.job_id};partial=1",
                    durations=target_rec.segment_durations[: len(seg_paths_to_merge)],
                    allow_mock=self._manager.hardware.effective_engine == EngineMode.MOCK,
                )
            except Exception as exc:
                logger.warning("提前中止拼接长视频失败（job=%s）：%s", job_id, exc)
                merged_path = None
            self._cleanup_long_video_scratch(target_rec.output_dir)

        with self._lock:
            if merged_path is not None and merged_path.is_file():
                self._register_artifact_locked(target_rec, merged_path, prepend=True)
            target_rec.status = JobStatus.CANCELLED
            target_rec.stage = JobStage.CANCELLED
            target_rec.eta_seconds = 0.0
            target_rec.message = (
                f"已提前中止：前 {target_rec.completed_segments}/{target_rec.total_segments} "
                + ("段已自动拼接为完整视频" if merged_path else "段已保留，拼接失败")
            )
            target_rec.finished_at = datetime.now(UTC)
            self._persist_job_meta_locked(target_rec)
            self._maybe_finalize_drain_locked(target_rec.feature_id)
            snap = self._build_snapshot_locked(target_rec)
            self._publish_locked(snap)
            return snap

    def get_job_snapshot(self, job_id: str) -> JobProgressSnapshot:
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            return self._build_snapshot_locked(rec)

    def list_jobs(
        self,
        *,
        owner_id: str | None = None,
        include_all: bool = False,
        modality: str = "all",
        status_filter: JobStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[JobProgressSnapshot], int, list[tuple[str | None, int, datetime]]]:
        """按归属用户或管理员全员视角分页查询任务列表（按创建时间倒序）。"""
        with self._lock:
            all_records = sorted(
                self._jobs.values(),
                key=lambda r: r.created_at,
                reverse=True,
            )

            owner_stats: list[tuple[str | None, int, datetime]] = []
            if include_all:
                agg: dict[str | None, tuple[int, datetime]] = {}
                for rec in all_records:
                    prev = agg.get(rec.owner_id)
                    if prev is None:
                        agg[rec.owner_id] = (1, rec.created_at)
                    else:
                        agg[rec.owner_id] = (prev[0] + 1, max(prev[1], rec.created_at))
                owner_stats = sorted(
                    ((oid, cnt, latest) for oid, (cnt, latest) in agg.items()),
                    key=lambda item: item[2],
                    reverse=True,
                )

            if not include_all:
                clean_owner = owner_id.strip() if owner_id else ""
                if not clean_owner:
                    return [], 0, []
                filtered = [rec for rec in all_records if rec.owner_id == clean_owner]
            else:
                if owner_id is not None and owner_id.strip():
                    target_owner = owner_id.strip()
                    if target_owner == "__legacy__":
                        filtered = [rec for rec in all_records if rec.owner_id is None]
                    else:
                        filtered = [rec for rec in all_records if rec.owner_id == target_owner]
                else:
                    filtered = all_records

            if modality == "image":
                filtered = [rec for rec in filtered if rec.feature_id.value.startswith("image")]
            elif modality == "video":
                filtered = [rec for rec in filtered if rec.feature_id.value.startswith("video")]

            if status_filter is not None:
                filtered = [rec for rec in filtered if rec.status == status_filter]

            total = len(filtered)
            page = filtered[offset : offset + limit]
            snapshots = [self._build_snapshot_locked(rec) for rec in page]
            return snapshots, total, owner_stats

    def get_job_artifacts(self, job_id: str) -> tuple[ArtifactMeta, ...]:
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            return tuple(rec.artifacts)

    def resolve_artifact_path(self, job_id: str, filename: str) -> tuple[Path, str]:
        """严格校验并解析归属于指定 job_id 的产物绝对路径。"""
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            path = rec.artifact_paths.get(filename)
            if path is None or not path.is_file():
                raise ArtifactNotFoundError(job_id, filename)
            content_type = guess_mime(path.name)
            return path, content_type

    def get_queue_summary(self) -> QueueSummary:
        with self._lock:
            vram_q = 0
            ram_q = 0
            by_feat: dict[FeatureId, int] = {}
            for jid in self._pending_ids:
                rec = self._jobs[jid]
                if self._manager.is_feature_primary_in_vram(rec.feature_id):
                    vram_q += 1
                else:
                    ram_q += 1
                by_feat[rec.feature_id] = by_feat.get(rec.feature_id, 0) + 1

            running_feature = (
                self._jobs[self._running_job_id].feature_id
                if self._running_job_id and self._running_job_id in self._jobs
                else None
            )
            tela_active = self.tela_active
            resident = bool(self._tela.key) if tela_active else self._tela.ready
            remaining = None
            if resident and not tela_active:
                remaining = max(0.0, self._tela.idle_s - (time.monotonic() - self._tela.last_used))
            return QueueSummary(
                tela_resident=resident,
                tela_idle_remaining_s=remaining,
                tela_idle_s=self._tela.idle_s,
                total_queued=len(self._pending_ids),
                vram_priority_queued=vram_q,
                ram_warm_queued=ram_q,
                running_feature=running_feature,
                queued_by_feature=by_feat,
            )

    def get_feature_job_counts(self) -> tuple[dict[FeatureId, int], dict[FeatureId, int]]:
        """返回各功能当前的排队任务数与运行中任务数快照。"""
        with self._lock:
            return dict(self._pending_counts), dict(self._running_counts)

    def get_budget_snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return self._manager.get_budget_snapshot(
                pending_by_feature=dict(self._pending_counts),
                running_by_feature=dict(self._running_counts),
            )

    async def subscribe(self, job_id: str) -> AsyncIterator[JobProgressSnapshot]:
        """为指定 job_id 建立异步 SSE 进度推送订阅。"""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[JobProgressSnapshot] = asyncio.Queue()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            initial = self._build_snapshot_locked(rec)
            self._subscribers[job_id].append((loop, q))

        try:
            yield initial
            if initial.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                return
            while True:
                snap = await q.get()
                yield snap
                if snap.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                    return
        finally:
            with self._lock:
                subs = self._subscribers.get(job_id)
                if subs:
                    self._subscribers[job_id] = [item for item in subs if item[1] is not q]
                    if not self._subscribers[job_id]:
                        del self._subscribers[job_id]

    def _ordered_pending_ids_locked(self) -> list[str]:
        """按“显存模型优先 -> 同级显式优先级（HIGH > NORMAL > LOW）-> FIFO”计算调度顺序。"""
        vram_ids: list[str] = []
        ram_ids: list[str] = []
        for jid in self._pending_ids:
            rec = self._jobs[jid]
            if self._manager.is_feature_primary_in_vram(rec.feature_id):
                vram_ids.append(jid)
            else:
                ram_ids.append(jid)

        def _sort_key(jid: str) -> tuple[int, int]:
            rec = self._jobs[jid]
            return (_JOB_PRIORITY_RANK[rec.job_priority], rec.enqueue_seq)

        vram_ids.sort(key=_sort_key)
        ram_ids.sort(key=_sort_key)

        if self._max_vram_streak > 0 and self._vram_streak >= self._max_vram_streak and ram_ids:
            return [ram_ids[0], *vram_ids, *ram_ids[1:]]
        return [*vram_ids, *ram_ids]

    def _build_snapshot_locked(self, rec: _JobRecord) -> JobProgressSnapshot:
        in_vram = self._manager.is_feature_primary_in_vram(rec.feature_id)
        priority_tier = PriorityTier.VRAM_PRIORITY if in_vram else PriorityTier.RAM_WARM
        queue_pos: int | None = None
        if rec.status == JobStatus.QUEUED:
            ordered = self._ordered_pending_ids_locked()
            if rec.job_id in ordered:
                queue_pos = ordered.index(rec.job_id) + 1
        thumb_url = next(
            (art.download_url for art in rec.artifacts if art.filename == "thumb.webp"),
            None,
        )
        return JobProgressSnapshot(
            job_id=rec.job_id,
            owner_id=rec.owner_id,
            feature_id=rec.feature_id,
            prompt_preview=rec.prompt_preview,
            params_summary=dict(rec.params_summary),
            metrics=dict(rec.metrics),
            status=rec.status,
            stage=rec.stage,
            step=rec.step,
            total_steps=rec.total_steps,
            progress=round(rec.progress, 4),
            message=rec.message,
            queue_position=queue_pos,
            priority_tier=priority_tier,
            job_priority=rec.job_priority,
            is_long_video=rec.is_long_video,
            segment_durations=rec.segment_durations,
            completed_segments=rec.completed_segments,
            current_segment=rec.current_segment,
            total_segments=rec.total_segments,
            execution_tier=rec.execution_tier,
            created_at=rec.created_at,
            started_at=rec.started_at,
            finished_at=rec.finished_at,
            step_duration_s=(
                round(rec.step_duration_s, 3) if rec.step_duration_s is not None else None
            ),
            eta_seconds=round(rec.eta_seconds, 1) if rec.eta_seconds is not None else None,
            thumbnail_url=thumb_url,
            artifacts=tuple(rec.artifacts),
            error=rec.error,
        )

    def _publish_locked(self, snap: JobProgressSnapshot) -> None:
        subs = list(self._subscribers.get(snap.job_id, ()))
        for loop, q in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(q.put_nowait, snap)

    def _pick_next_job_locked(self) -> _JobRecord | None:
        if not self._pending_ids:
            return None
        ordered = self._ordered_pending_ids_locked()
        if not ordered:
            return None
        chosen_id = ordered[0]
        rec = self._jobs[chosen_id]
        was_vram = self._manager.is_feature_primary_in_vram(rec.feature_id)
        if was_vram:
            self._vram_streak += 1
        else:
            self._vram_streak = 0
        self._pending_ids.remove(chosen_id)
        self._pending_counts[rec.feature_id] = max(0, self._pending_counts[rec.feature_id] - 1)
        self._running_counts[rec.feature_id] += 1
        self._running_job_id = chosen_id
        return rec

    def _maybe_finalize_drain_locked(self, feature_id: FeatureId) -> None:
        """当功能存量任务归零时，自动收尾执行排空卸载或用完即焚释放。"""
        remaining = self._pending_counts[feature_id] + self._running_counts[feature_id]
        if remaining > 0:
            return
        state = self._manager.get_feature_state(feature_id)
        if state.value == "DRAINING":
            release_pinned = self._draining_release_pinned.pop(feature_id, False)
            self._manager.finalize_unload_feature(feature_id, release_pinned=release_pinned)
            return
        if FEATURES[feature_id].ephemeral and state.value != "UNLOADED":
            self._manager.finalize_unload_feature(feature_id, release_pinned=False)

    def _publish_inference_activity(self, rec: _JobRecord) -> None:
        if self._activity is None:
            return
        prompt_text = str(rec.payload.get("prompt", "")).strip()
        prompt_short = prompt_text[:60] + ("..." if len(prompt_text) > 60 else "")
        pct = round(rec.progress * 100.0, 1)
        stage_label = {
            JobStage.BENCHMARK: rec.message,
            JobStage.TELA: rec.message,
            JobStage.ENCODE: "文本/参考编码",
            JobStage.DENOISE: f"去噪第 {rec.step}/{max(rec.total_steps, 1)} 步",
            JobStage.DECODE: "VAE 解码",
            JobStage.MUX: "音视频混流",
        }.get(rec.stage, rec.stage.value)
        headline = (
            f"正在推理：{rec.display_name} · {stage_label} ({pct:.0f}%)"
            f" · job={rec.job_id[:8]}" + (f' · "{prompt_short}"' if prompt_short else "")
        )
        self._activity.update_inference(
            job_id=rec.job_id,
            feature_id=rec.feature_id,
            feature_name=rec.display_name,
            prompt_preview=prompt_short,
            stage=rec.stage.value,
            step=rec.step,
            total_steps=max(rec.total_steps, 1),
            progress=rec.progress,
            execution_tier=rec.execution_tier,
            message=headline,
            started_at=rec.started_at,
            detail=rec.message,
            stage_progress=rec.stage_progress,
        )

    def _make_progress_reporter(self, rec: _JobRecord) -> ProgressReporter:
        def _report(stage: JobStage, step: int, total_steps: int, message: str) -> None:
            with self._lock:
                rec.stage = stage
                rec.step = step
                rec.total_steps = max(total_steps, 1)
                seg_prog = min(max(step / rec.total_steps, 0.0), 1.0)
                if rec.is_long_video and rec.total_segments > 1:
                    rec.progress = min(
                        max((rec.completed_segments + seg_prog) / rec.total_segments, 0.0),
                        0.99,
                    )
                    prefix = f"[第 {rec.current_segment}/{rec.total_segments} 段] "
                    rec.message = message if message.startswith("[第 ") else f"{prefix}{message}"
                else:
                    rec.progress = seg_prog
                    rec.message = message
                now_mono = time.monotonic()
                if stage == JobStage.ENCODE:
                    rec.denoise_started_mono = now_mono
                elif stage == JobStage.DENOISE:
                    if rec.denoise_started_mono is None:
                        rec.denoise_started_mono = now_mono
                    if step > 0:
                        elapsed = max(now_mono - rec.denoise_started_mono, 1e-4)
                        rec.step_duration_s = elapsed / step
                        remaining_steps = max(rec.total_steps - step, 0)
                        if rec.is_long_video and rec.total_segments > 1:
                            remaining_segs = max(rec.total_segments - rec.current_segment, 0)
                            remaining_steps += remaining_segs * rec.total_steps
                        rec.eta_seconds = remaining_steps * rec.step_duration_s
                elif stage in (JobStage.DECODE, JobStage.MUX):
                    rec.eta_seconds = 1.0
                self._publish_locked(self._build_snapshot_locked(rec))
                self._publish_inference_activity(rec)

        return _report

    @staticmethod
    def _raise_missing_segment_mp4(seg_num: int) -> None:
        msg = f"第 {seg_num} 段未产出有效 MP4 视频。"
        raise RuntimeError(msg)

    def _execute_or_cancel(self, ctx: JobContext, rec: _JobRecord) -> list[Path]:
        try:
            return self._executor(ctx, self._make_progress_reporter(rec))
        except JobCancelledError:
            if not ctx.cancel_event.is_set():
                raise
            return []
        finally:
            if ctx.metrics:
                with self._lock:
                    if rec.is_long_video:
                        rec.metrics[f"segment_{rec.current_segment}"] = dict(ctx.metrics)
                    else:
                        rec.metrics = dict(ctx.metrics)

    def _build_segment_payload(self, rec: _JobRecord, seg_idx: int) -> dict[str, Any]:
        """构造长视频第 seg_idx（0-based）段推理参数：递增 Seed、接力尾帧、末段收敛目标尾帧。"""
        seg_payload = dict(rec.payload)
        seg_duration = rec.segment_durations[seg_idx]
        base_seed = int(rec.payload.get("seed", 42))
        seg_payload["duration_sec"] = seg_duration
        seg_payload["seed"] = base_seed + seg_idx

        if seg_idx > 0 and rec.last_segment_frame_path is not None:
            seg_payload["first_frame_path"] = str(rec.last_segment_frame_path)
        if seg_idx < rec.total_segments - 1:
            # 目标尾帧仅在最后一段收敛
            seg_payload["last_frame_path"] = None
        return seg_payload

    def _finish_single_job(
        self, rec: _JobRecord, output_paths: list[Path], failure: str | None = None
    ) -> None:
        with self._lock:
            cancelled = rec.cancel_event.is_set()
            if not cancelled or rec.benchmark:
                for path in output_paths:
                    self._register_artifact_locked(rec, path)
            if cancelled:
                rec.status = JobStatus.CANCELLED
                rec.stage = JobStage.CANCELLED
                rec.message = "任务已在执行过程中取消。"
                rec.finished_at = datetime.now(UTC)
            elif failure:
                raise RuntimeError(failure)
            else:
                rec.status = JobStatus.COMPLETED
                rec.stage = JobStage.DONE
                rec.progress = 1.0
                rec.step = max(rec.total_steps, 1)
                rec.eta_seconds = 0.0
                rec.message = "已完成"
                rec.finished_at = datetime.now(UTC)
            self._persist_job_meta_locked(rec)
            self._publish_locked(self._build_snapshot_locked(rec))
            if self._activity is not None:
                if rec.status == JobStatus.COMPLETED:
                    self._activity.record_event(
                        level=ActivityEventLevel.SUCCESS,
                        phase=ActivityPhase.INFERENCING,
                        feature_id=rec.feature_id,
                        job_id=rec.job_id,
                        message=(
                            f"任务完成 {rec.job_id[:8]}"
                            f"（{rec.display_name}，"
                            f"产出 {len(rec.artifacts)} 个文件）"
                        ),
                    )
                else:
                    self._activity.record_event(
                        level=ActivityEventLevel.WARNING,
                        phase=ActivityPhase.INFERENCING,
                        feature_id=rec.feature_id,
                        job_id=rec.job_id,
                        message=f"任务已取消 {rec.job_id[:8]}",
                    )

    def _run_tela(self, rec: _JobRecord, recipe: VideoRecipe | ImageRecipe) -> None:
        report = self._make_progress_reporter(rec)

        def notify(message: str, fraction: float | None) -> None:
            logger.info("Tela [%s] %s", rec.job_id[:8], message)
            with self._lock:
                rec.stage_progress = fraction
                report(JobStage.TELA, 0, rec.total_steps, message)

        image = isinstance(recipe, ImageRecipe)
        output = rec.output_dir / ("output.png" if image else "output.mp4")
        try:
            metrics = self._tela.generate(
                recipe,
                (rec.payload["width"], rec.payload["height"])
                if image
                else rec.quality_preset.value,
                rec.payload["prompt"],
                rec.payload["seed"],
                output,
                rec.cancel_event,
                notify,
                owner_id=rec.owner_id,
                variation_seed=rec.payload.get("variation_seed"),
                variation_strength=rec.payload.get("variation_strength", 0),
            )
        except InterruptedError:
            if not rec.cancel_event.is_set():
                raise
            self._finish_single_job(rec, [])
            return
        logger.info(
            "Tela [%s] 会话第 %s 条 · 装载 %ss · 生成 %ss · 阶段 %s",
            rec.job_id[:8],
            metrics["session_run"],
            metrics["load_s"],
            metrics["elapsed_s"],
            metrics["stage_wall_s"],
        )
        with self._lock:
            rec.metrics = metrics
        self._finish_single_job(rec, [output])

    def _run_benchmark(self, rec: _JobRecord, run: BenchmarkRunner) -> None:
        report = self._make_progress_reporter(rec)

        def notify(completed: int, message: str, fraction: float | None) -> None:
            logger.info("Tela [%s] %s", rec.job_id[:8], message)
            with self._lock:
                rec.stage_progress = fraction
                report(JobStage.BENCHMARK, completed, rec.total_steps, message)

        result = run(rec.output_dir, rec.cancel_event, notify)
        with self._lock:
            rec.metrics = result.metrics
        self._finish_single_job(rec, result.artifacts, result.error)

    def _worker_loop(self) -> None:
        """单卡后台工作线程主循环，支持单段任务与多段长视频高优自动续写队列。"""
        while True:
            with self._lock:
                while not self._ordered_pending_ids_locked() and not self._stop_event.is_set():
                    self._tela.expire()
                    self._cond.wait(timeout=0.2)
                if self._stop_event.is_set():
                    self._tela.close()
                    return
                rec = self._pick_next_job_locked()
                if rec is None:
                    continue

                seg_idx = rec.completed_segments
                rec.current_segment = seg_idx + 1 if rec.is_long_video else 1
                rec.status = JobStatus.RUNNING
                rec.stage = JobStage.BENCHMARK if rec.benchmark else JobStage.ENCODE
                if rec.started_at is None:
                    rec.started_at = datetime.now(UTC)
                rec.denoise_started_mono = time.monotonic()
                rec.message = (
                    f"[第 {rec.current_segment}/{rec.total_segments} 段] "
                    f"正在准备显存中的模型（本段 {rec.segment_durations[seg_idx]:.0f}s）..."
                    if rec.is_long_video
                    else "正在准备显存中的模型..."
                )
                if rec.tela_recipe:
                    rec.stage = JobStage.TELA
                    rec.message = "准备 Tela 生成"
                if rec.benchmark:
                    rec.message = "正在准备对比测试..."
                self._publish_locked(self._build_snapshot_locked(rec))
                self._publish_inference_activity(rec)
                if self._activity is not None:
                    seg_note = (
                        f" · 第 {rec.current_segment}/{rec.total_segments} 段"
                        if rec.is_long_video
                        else ""
                    )
                    self._activity.record_event(
                        level=ActivityEventLevel.INFO,
                        phase=ActivityPhase.INFERENCING,
                        feature_id=rec.feature_id,
                        job_id=rec.job_id,
                        message=(f"开始执行任务 {rec.job_id[:8]}（{rec.display_name}{seg_note}）"),
                    )

            merging = False
            try:
                if rec.tela_recipe is not None:
                    self._run_tela(rec, rec.tela_recipe)
                    continue
                if rec.benchmark is not None:
                    self._run_benchmark(rec, rec.benchmark)
                    continue
                exec_tier = self._manager.promote_feature_for_execution(
                    rec.feature_id,
                    quality_preset=rec.quality_preset,
                    video_duration_sec=rec.video_duration_sec,
                )
                with self._lock:
                    rec.execution_tier = exec_tier
                    self._publish_locked(self._build_snapshot_locked(rec))

                if not rec.is_long_video:
                    ctx = JobContext(
                        job_id=rec.job_id,
                        feature_id=rec.feature_id,
                        payload=rec.payload,
                        output_dir=rec.output_dir,
                        execution_tier=exec_tier,
                        cancel_event=rec.cancel_event,
                    )
                    output_paths = self._execute_or_cancel(ctx, rec)

                    self._finish_single_job(rec, output_paths)
                else:
                    # 长视频自动链式分段：每跑完 1 段立即发布分段产物并高优续排下一段
                    seg_num = seg_idx + 1
                    seg_scratch = rec.output_dir / f"_seg_{seg_num:02d}"
                    seg_scratch.mkdir(parents=True, exist_ok=True)
                    seg_payload = self._build_segment_payload(rec, seg_idx)

                    ctx = JobContext(
                        job_id=rec.job_id,
                        feature_id=rec.feature_id,
                        payload=seg_payload,
                        output_dir=seg_scratch,
                        execution_tier=exec_tier,
                        cancel_event=rec.cancel_event,
                    )
                    seg_outputs = self._execute_or_cancel(ctx, rec)

                    if not rec.cancel_event.is_set():
                        seg_mp4_src = next(
                            (p for p in seg_outputs if p.suffix.lower() == ".mp4" and p.is_file()),
                            None,
                        )
                        seg_thumb_src = next(
                            (p for p in seg_outputs if p.name == "thumb.webp" and p.is_file()),
                            None,
                        )
                        if seg_mp4_src is None:
                            self._raise_missing_segment_mp4(seg_num)
                        assert seg_mp4_src is not None

                        seg_mp4_dst = rec.output_dir / f"seg_{seg_num:02d}.mp4"
                        shutil.copy2(seg_mp4_src, seg_mp4_dst)

                        cover_dst: Path | None = None
                        if seg_num == 1 and seg_thumb_src is not None:
                            cover_dst = rec.output_dir / "thumb.webp"
                            shutil.copy2(seg_thumb_src, cover_dst)

                        has_more = seg_num < rec.total_segments
                        next_frame_path: Path | None = None
                        if has_more:
                            next_frame_path = rec.output_dir / f"_seg_{seg_num:02d}_last.png"
                            extract_video_frame(
                                seg_mp4_dst,
                                next_frame_path,
                                position="last",
                                fallback_image_path=seg_thumb_src,
                                allow_mock=self._manager.hardware.effective_engine
                                == EngineMode.MOCK,
                            )

                        with self._lock:
                            self._register_artifact_locked(rec, seg_mp4_dst)
                            if cover_dst is not None:
                                self._register_artifact_locked(rec, cover_dst)
                            rec.completed_segment_paths.append(seg_mp4_dst)
                            rec.completed_segments = len(rec.completed_segment_paths)
                            rec.last_segment_frame_path = next_frame_path

                            should_continue = (
                                rec.completed_segments < rec.total_segments
                                and not rec.cancel_event.is_set()
                            )
                            if should_continue:
                                # 自动将下一段以 HIGH 高优先级放回队列，保持连续跑完
                                rec.job_priority = JobPriority.HIGH
                                self._enqueue_counter += 1
                                rec.enqueue_seq = self._enqueue_counter
                                rec.current_segment = rec.completed_segments + 1
                                rec.video_duration_sec = rec.segment_durations[
                                    rec.completed_segments
                                ]
                                rec.status = JobStatus.QUEUED
                                rec.stage = JobStage.QUEUED
                                rec.progress = round(rec.completed_segments / rec.total_segments, 4)
                                rec.message = (
                                    f"第 {rec.completed_segments}/{rec.total_segments} "
                                    f"段已出片，高优续排第 {rec.current_segment} 段..."
                                )
                                self._pending_ids.append(rec.job_id)
                                self._pending_counts[rec.feature_id] += 1
                                self._persist_job_meta_locked(rec)
                                self._publish_locked(self._build_snapshot_locked(rec))
                                if self._activity is not None:
                                    self._activity.record_event(
                                        level=ActivityEventLevel.INFO,
                                        phase=ActivityPhase.INFERENCING,
                                        feature_id=rec.feature_id,
                                        job_id=rec.job_id,
                                        message=(
                                            f"长视频 {rec.job_id[:8]} 完成第 "
                                            f"{rec.completed_segments}/{rec.total_segments} 段，"
                                            f"已高优入队续写第 {rec.current_segment} 段"
                                        ),
                                    )
                                continue

                    # 全部完成或运行中被提前中止 -> 若有已完成片段则自动无缝拼接 output.mp4
                    merged_mp4: Path | None = None
                    if rec.completed_segment_paths:
                        with self._lock:
                            rec.stage = JobStage.MUX
                            done_cnt = len(rec.completed_segment_paths)
                            rec.message = f"正在将 {done_cnt} 段视频无缝拼接为完整成片..."
                            self._publish_locked(self._build_snapshot_locked(rec))
                        merging = True
                        merged_mp4 = self._merge_completed_segments_if_any(rec)
                    self._cleanup_long_video_scratch(rec.output_dir)

                    with self._lock:
                        if merged_mp4 is not None and merged_mp4.is_file():
                            self._register_artifact_locked(rec, merged_mp4, prepend=True)
                        if rec.cancel_event.is_set():
                            rec.status = JobStatus.CANCELLED
                            rec.stage = JobStage.CANCELLED
                            rec.eta_seconds = 0.0
                            rec.message = (
                                f"已提前中止：前 {rec.completed_segments}/{rec.total_segments} "
                                "段已自动拼接为完整视频"
                                if rec.completed_segments > 0
                                else "任务已在执行过程中取消。"
                            )
                            rec.finished_at = datetime.now(UTC)
                        else:
                            rec.status = JobStatus.COMPLETED
                            rec.stage = JobStage.DONE
                            rec.progress = 1.0
                            rec.step = max(rec.total_steps, 1)
                            rec.eta_seconds = 0.0
                            rec.message = f"全部 {rec.total_segments} 段已完成并无缝拼接"
                            rec.finished_at = datetime.now(UTC)
                        self._persist_job_meta_locked(rec)
                        self._publish_locked(self._build_snapshot_locked(rec))
                        if self._activity is not None:
                            lvl = (
                                ActivityEventLevel.SUCCESS
                                if rec.status == JobStatus.COMPLETED
                                else ActivityEventLevel.WARNING
                            )
                            done_verb = (
                                "全部完成并拼接"
                                if rec.status == JobStatus.COMPLETED
                                else "已提前中止"
                            )
                            self._activity.record_event(
                                level=lvl,
                                phase=ActivityPhase.INFERENCING,
                                feature_id=rec.feature_id,
                                job_id=rec.job_id,
                                message=(
                                    f"长视频 {rec.job_id[:8]} {done_verb}"
                                    f"（产出 {rec.completed_segments}/{rec.total_segments} 段）"
                                ),
                            )
            except Exception as exc:
                logger.exception(
                    "任务 %s（%s）执行失败",
                    rec.job_id[:8],
                    rec.feature_id.value,
                )
                # 即使某段异常，若已有已完成片段也自动拼接保留，不浪费已算出的视频
                partial_merged: Path | None = None
                if rec.is_long_video and rec.completed_segment_paths:
                    if not merging:
                        try:
                            partial_merged = self._merge_completed_segments_if_any(rec)
                        except Exception:
                            logger.exception("任务 %s 的已完成分段拼接失败", rec.job_id[:8])
                    self._cleanup_long_video_scratch(rec.output_dir)
                with self._lock:
                    if partial_merged is not None and partial_merged.is_file():
                        self._register_artifact_locked(rec, partial_merged, prepend=True)
                    rec.status = JobStatus.FAILED
                    rec.stage = JobStage.FAILED
                    rec.error = f"{type(exc).__name__}: {exc}"
                    rec.message = (
                        f"第 {rec.current_segment}/{rec.total_segments} 段执行失败"
                        + (
                            f"（已保留并拼接前 {rec.completed_segments} 段）"
                            if partial_merged is not None
                            else ""
                        )
                        if rec.is_long_video
                        else "执行失败"
                    )
                    if merging:
                        rec.message = "长视频拼接失败，分段成片已保留。"
                    rec.eta_seconds = None
                    rec.finished_at = datetime.now(UTC)
                    self._persist_job_meta_locked(rec)
                    self._publish_locked(self._build_snapshot_locked(rec))
                    if self._activity is not None:
                        self._activity.record_event(
                            level=ActivityEventLevel.ERROR,
                            phase=ActivityPhase.ERROR,
                            feature_id=rec.feature_id,
                            job_id=rec.job_id,
                            message=f"任务失败 {rec.job_id[:8]}：{rec.error}",
                            set_last_error=True,
                        )
                # 彻底清理异常栈帧持有的局部模型/张量引用并归还 CUDA 显存，杜绝 OOM 后显存永久残留
                if exc.__traceback__ is not None:
                    with contextlib.suppress(Exception):
                        traceback.clear_frames(exc.__traceback__)
                gc.collect()
                with contextlib.suppress(Exception):
                    torch_mod = importlib.import_module("torch")
                    if torch_mod.cuda.is_available():
                        torch_mod.cuda.empty_cache()
                        if hasattr(torch_mod.cuda, "ipc_collect"):
                            torch_mod.cuda.ipc_collect()
            finally:
                with self._lock:
                    self._running_counts[rec.feature_id] = max(
                        0, self._running_counts[rec.feature_id] - 1
                    )
                    self._running_job_id = None
                    if self._activity is not None:
                        self._activity.clear_inference()
                    self._maybe_finalize_drain_locked(rec.feature_id)
                    self._cond.notify_all()
                self.cleanup_outputs()
