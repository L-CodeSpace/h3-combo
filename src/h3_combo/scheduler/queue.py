from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psutil
from PIL import Image

from h3_combo.benchmark_recipes import (
    ImageRecipe,
    VideoRecipe,
    is_diffusers_model,
)
from h3_combo.catalog import FEATURES, FeatureId, QualityPreset
from h3_combo.config import EngineMode, HardwareProfile
from h3_combo.pipelines.diffusers_bridge import (
    DIFFUSERS_MODEL_SPECS,
    DiffusersSubprocessSession,
)
from h3_combo.pipelines.media_io import (
    extract_video_frame,
    save_thumbnail_webp,
)
from h3_combo.pipelines.onnx_matting import MattingModelId, OnnxMattingService
from h3_combo.scheduler.activity import (
    ActivityEventLevel,
    ActivityPhase,
    ServerActivityTracker,
)
from h3_combo.scheduler.errors import (
    ArtifactNotFoundError,
    BenchmarkBusyError,
    JobNotFoundError,
)
from h3_combo.scheduler.eta import (
    DEFAULT_AFFINITY_JUMP_BUDGET_S,
    AffinityState,
    JobEstimate,
    QueuedJobSpec,
    QueueTimingEstimator,
    TransitionKind,
    classify_transition,
    pick_next_index,
    recipe_affinity,
    simulate_queue,
)
from h3_combo.scheduler.history_store import (
    cleanup_output_dirs,
    guess_mime,
    hash_file_sha256,
    load_snapshot_from_disk,
    persist_snapshot_meta,
)
from h3_combo.scheduler.mock_runner import render_mock_tela
from h3_combo.scheduler.model_residency import (
    ModelResidencyResponse,
    build_model_residency_snapshot,
    resolve_model_slot,
)
from h3_combo.scheduler.models import (
    ArtifactMeta,
    JobProgressSnapshot,
    JobStage,
    JobStatus,
    ProgressReporter,
    QueueSummary,
    ReferenceInputMeta,
    ReferenceRole,
    ResidentModelInfo,
    build_resident_model_info,
)
from h3_combo.scheduler.prewarmer import PageCacheHotnessProbe
from h3_combo.scheduler.reference_archiver import archive_job_references
from h3_combo.tela_session import TelaSessionPool, pool_slot_key

logger = logging.getLogger(__name__)

_build_resident_model_info = build_resident_model_info
__all__ = [
    "ArtifactMeta",
    "JobProgressSnapshot",
    "JobStage",
    "JobStatus",
    "ProgressReporter",
    "QueueSummary",
    "ReferenceInputMeta",
    "ReferenceRole",
    "ResidentModelInfo",
    "VramPriorityJobQueue",
]


@dataclass
class _JobRecord:
    job_id: str
    feature_id: FeatureId
    payload: dict[str, Any]
    quality_preset: QualityPreset
    output_dir: Path
    created_at: datetime
    owner_id: str | None = None
    prompt_preview: str = ""
    params_summary: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    enqueue_seq: int = 0
    status: JobStatus = JobStatus.QUEUED
    stage: JobStage = JobStage.QUEUED
    step: int = 0
    total_steps: int = 0
    progress: float = 0.0
    message: str = "等待调度中..."
    started_at: datetime | None = None
    finished_at: datetime | None = None
    step_duration_s: float | None = None
    eta_seconds: float | None = None
    artifacts: list[ArtifactMeta] = field(default_factory=list)
    artifact_paths: dict[str, Path] = field(default_factory=dict)
    references: list[ReferenceInputMeta] = field(default_factory=list)
    reference_paths: dict[str, Path] = field(default_factory=dict)
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    tela_recipe: VideoRecipe | ImageRecipe | None = None
    stage_progress: float | None = None
    preview_data_url: str | None = None
    skipped_budget_s: float = 0.0
    planned_load_s: float = 0.0
    planned_transition: TransitionKind = "reuse"

    @property
    def display_name(self) -> str:
        if self.tela_recipe:
            return self.tela_recipe.label
        return FEATURES[self.feature_id].display_name


class VramPriorityJobQueue:
    """纯 Tela 单卡串行队列：支持会话热复用、空闲释放、取消、SSE 进度推送与产物隔离。"""

    def __init__(
        self,
        hardware: HardwareProfile,
        output_root: Path,
        *,
        tela_idle_s: int = 600,
        hf_token: str | None = None,
        cache_dir: Path | None = None,
        matting: OnnxMattingService | None = None,
        diffusers_session: DiffusersSubprocessSession | None = None,
        output_ttl_hours: float = 0.0,
        output_max_gb: float = 0.0,
        activity: ServerActivityTracker | None = None,
        jump_budget_s: float = DEFAULT_AFFINITY_JUMP_BUDGET_S,
        missing_weights_fn: Callable[[VideoRecipe | ImageRecipe, dict[str, Any]], float]
        | None = None,
        page_cache_hotness_fn: Callable[[VideoRecipe | ImageRecipe], float] | None = None,
    ) -> None:
        self._hardware = hardware
        self._output_root = output_root
        self._output_root.mkdir(parents=True, exist_ok=True)
        pool_ram_budget = max(21.0, min(34.0, float(hardware.total_ram_gb) - 18.0))
        self._tela = TelaSessionPool(
            tela_idle_s,
            hf_token=hf_token,
            cache_dir=cache_dir,
            ram_budget_gib=pool_ram_budget,
        )
        self._warm_park_req: (
            tuple[
                str,
                str,
                VideoRecipe | ImageRecipe,
                Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None,
            ]
            | None
        ) = None
        self._warm_park_active = False
        self._warm_park_cancel = threading.Event()
        self._warm_park_status: dict[str, Any] | None = None
        self._matting = matting or OnnxMattingService(
            mock=hardware.effective_engine == EngineMode.MOCK,
            hf_token=hf_token,
        )
        self._diffusers = diffusers_session or DiffusersSubprocessSession(
            cache_dir=cache_dir or (output_root.parent / "cache"),
            hf_token=hf_token,
        )
        self._output_ttl_hours = output_ttl_hours
        self._output_max_gb = output_max_gb
        self._activity = activity
        self._jump_budget_s = max(0.0, float(jump_budget_s))
        self._missing_weights_fn = missing_weights_fn
        ema_storage = (cache_dir / "timing_ema.json") if cache_dir is not None else None
        self._estimator = QueueTimingEstimator(storage_path=ema_storage)
        self._hotness_probe = PageCacheHotnessProbe()
        self._last_queue_broadcast_ts = 0.0
        self._mock_last_affinity: AffinityState | None = None
        self._backbone_last_used: dict[str, float] = {}
        self._custom_hotness_fn = page_cache_hotness_fn

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._jobs: dict[str, _JobRecord] = {}
        self._pending_ids: list[str] = []
        self._enqueue_counter = 0
        self._running_job_id: str | None = None
        self._postprocessing_ids: set[str] = set()
        self._post_executor: ThreadPoolExecutor | None = None

        self._subscribers: dict[
            str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[JobProgressSnapshot]]]
        ] = defaultdict(list)
        self._restore_persisted_jobs()

    def _persist_job_meta_locked(self, rec: _JobRecord) -> None:
        persist_snapshot_meta(rec.output_dir, rec.job_id, self._build_snapshot_locked(rec))

    def _load_job_from_disk_locked(self, job_id: str) -> _JobRecord | None:
        loaded = load_snapshot_from_disk(self._output_root, job_id, JobProgressSnapshot)
        if loaded is None:
            return None
        snap, valid_artifacts, artifact_paths, valid_references, reference_paths = loaded
        job_dir = self._output_root / job_id

        rec = _JobRecord(
            job_id=snap.job_id,
            feature_id=snap.feature_id,
            payload={},
            quality_preset=QualityPreset.P720,
            output_dir=job_dir,
            created_at=snap.created_at,
            owner_id=snap.owner_id,
            prompt_preview=snap.prompt_preview,
            params_summary=dict(snap.params_summary),
            metrics=dict(snap.metrics),
            status=snap.status,
            stage=snap.stage,
            step=snap.step,
            total_steps=snap.total_steps,
            progress=snap.progress,
            message=snap.message,
            started_at=snap.started_at,
            finished_at=snap.finished_at,
            step_duration_s=snap.step_duration_s,
            eta_seconds=snap.eta_seconds,
            artifacts=valid_artifacts,
            artifact_paths=artifact_paths,
            references=valid_references,
            reference_paths=reference_paths,
            error=snap.error,
        )
        if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            rec.status = JobStatus.FAILED
            rec.stage = JobStage.FAILED
            rec.eta_seconds = None
            rec.finished_at = datetime.now(UTC)
            rec.error = rec.message = "服务重启中断任务，请重新提交。"
        self._jobs[rec.job_id] = rec
        return rec

    def _restore_persisted_jobs(self) -> None:
        with self._lock:
            if not self._output_root.is_dir():
                return
            for entry in self._output_root.iterdir():
                if not entry.is_dir() or entry.name in self._jobs:
                    continue
                self._load_job_from_disk_locked(entry.name)

    def cleanup_outputs(
        self,
        *,
        ttl_hours: float | None = None,
        max_gb: float | None = None,
    ) -> list[str]:
        eff_ttl = self._output_ttl_hours if ttl_hours is None else ttl_hours
        eff_max_gb = self._output_max_gb if max_gb is None else max_gb
        if eff_ttl <= 0.0 and eff_max_gb <= 0.0:
            return []

        with self._lock:
            active_ids = set(self._pending_ids) | set(self._postprocessing_ids)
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
            if self._post_executor is None:
                self._post_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="h3-postprocess",
                )
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="h3-tela-worker",
                daemon=True,
            )
            self._worker.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            self._stop_event.set()
            self._warm_park_req = None
            self._warm_park_cancel.set()
            if self._running_job_id and self._running_job_id in self._jobs:
                self._jobs[self._running_job_id].cancel_event.set()
            self._cond.notify_all()
            worker = self._worker
            post_exec = self._post_executor
            self._post_executor = None
        if worker is not None:
            worker.join(timeout=timeout_s)
        if post_exec is not None:
            post_exec.shutdown(wait=True)

    @staticmethod
    def _extract_display_meta(
        payload: dict[str, Any],
        *,
        quality_preset: QualityPreset,
    ) -> tuple[str, dict[str, Any]]:
        prompt_preview = str(payload.get("prompt", "")).strip()[:500]
        summary: dict[str, Any] = {"quality_preset": quality_preset.value}
        for key in (
            "width",
            "height",
            "duration_sec",
            "steps",
            "seed",
            "variation_seed",
            "variation_strength",
            "generate_audio",
            "audio_mode",
            "mode",
            "match_ref_size",
            "ref_count",
            "ref_video_count",
            "ref_audio_count",
            "has_first_frame",
            "has_last_frame",
            "has_canvas",
            "has_mask",
            "remove_background",
            "native_rgba",
            "matting_model",
            "remake_pins",
            "denoise",
            "mask_feather",
            "mask_invert",
            "facefix",
            "extend_anchor",
            "extend_soft",
            "negative_prompt",
            "guidance_scale",
            "guidance_scale_2",
            "dynamic_prompt_mode",
        ):
            val = payload.get(key)
            if val is not None and isinstance(val, (int, float, bool, str)):
                summary[key] = val
        tpl = payload.get("dynamic_prompt_template")
        if isinstance(tpl, str) and tpl:
            summary["dynamic_prompt_template"] = tpl[:16000]
        return prompt_preview, summary

    @property
    def busy(self) -> bool:
        with self._lock:
            return (
                self._running_job_id is not None
                or bool(self._pending_ids)
                or self._warm_park_active
            )

    @property
    def tela_active(self) -> bool:
        with self._lock:
            if (
                self._running_job_id
                and self._running_job_id in self._jobs
                and self._jobs[self._running_job_id].tela_recipe is not None
            ):
                return True
            return any(
                j in self._jobs and self._jobs[j].tela_recipe is not None for j in self._pending_ids
            )

    def release_idle_tela(
        self, *, mode: Literal["vram", "full"] = "vram"
    ) -> tuple[bool, bool, float]:
        """释放空闲显存引擎：vram 模式优先热停泊小模型/Tela；full 模式彻底释放显存与内存池。"""
        with self._lock:
            if self.tela_active or self._warm_park_active:
                return False, False, 0.0
            diffusers_s = 0.0
            diffusers_released = False
            diffusers_parked = False
            if self._diffusers.ready:
                if (
                    mode == "vram"
                    and self._diffusers.active_in_vram
                    and self._diffusers.can_park_active()
                ):
                    dp_ok, diffusers_s = self._diffusers.park()
                    diffusers_released = True
                    diffusers_parked = dp_ok
                elif mode == "full" or self._diffusers.active_in_vram:
                    diffusers_s = self._diffusers.close()
                    diffusers_released = True
            has_any = bool(self._tela.key) or bool(self._tela.list_parked_slots())
            if not has_any:
                return diffusers_released, diffusers_parked, diffusers_s
            if mode == "vram":
                if not self._tela.key:
                    return diffusers_released, diffusers_parked, diffusers_s
                parked, unload_s = self._tela.park()
                if parked:
                    return True, True, round(unload_s + diffusers_s, 3)
                # 若底层库不支持 tela_free_vram，则回退彻底释放
                if not self._tela.ready:
                    return True, diffusers_parked, round(unload_s + diffusers_s, 3)
                full_s = self._tela.close()
                return True, diffusers_parked, round(unload_s + full_s + diffusers_s, 3)
            unload_s = self._tela.close()
            return True, False, round(unload_s + diffusers_s, 3)

    def submit_job(
        self,
        *,
        feature_id: FeatureId,
        payload: dict[str, Any],
        quality_preset: QualityPreset = QualityPreset.P720,
        owner_id: str | None = None,
        tela_recipe: VideoRecipe | ImageRecipe | None = None,
    ) -> JobProgressSnapshot:
        """提交纯 Tela 生成任务。"""
        if tela_recipe is None:
            raise ValueError("必须提供 tela_recipe 配方。")
        with self._lock:
            job_id = uuid.uuid4().hex
            job_dir = self._output_root / job_id
            job_dir.mkdir(parents=True, exist_ok=True)

            self._enqueue_counter += 1
            prompt_preview, params_summary = self._extract_display_meta(
                payload,
                quality_preset=quality_preset,
            )
            params_summary["tela_recipe"] = tela_recipe.model_dump()

            total_steps = int(payload.get("steps") or tela_recipe.steps)
            rec = _JobRecord(
                tela_recipe=tela_recipe,
                job_id=job_id,
                feature_id=feature_id,
                payload=dict(payload),
                quality_preset=quality_preset,
                output_dir=job_dir,
                created_at=datetime.now(UTC),
                owner_id=owner_id.strip() if owner_id and owner_id.strip() else None,
                prompt_preview=prompt_preview,
                params_summary=params_summary,
                enqueue_seq=self._enqueue_counter,
                total_steps=max(total_steps, 1),
                message="等待调度中...",
            )
            self._archive_references_locked(rec, payload)
            self._jobs[job_id] = rec
            self._pending_ids.append(job_id)
            # 若存在空闲热停泊预载任务，立即取消以优先响应用户真实生成任务
            if self._warm_park_req is not None or self._warm_park_active:
                self._warm_park_req = None
                self._warm_park_cancel.set()
            estimates, _ = self._simulate_queue_locked()
            self._persist_job_meta_locked(rec)
            snapshot = self._build_snapshot_locked(rec, estimates=estimates)
            self._broadcast_queued_snapshots_locked(force=True, exclude_id=job_id)
            self._cond.notify_all()
            return snapshot

    def _archive_references_locked(self, rec: _JobRecord, payload: dict[str, Any]) -> None:
        """将任务提交时的参考素材归档至 outputs/<job_id>/refs/（硬链接优先，零额外磁盘占用）。"""
        refs, ref_paths = archive_job_references(
            job_id=rec.job_id,
            output_dir=rec.output_dir,
            payload=payload,
            allow_mock=self._hardware.effective_engine == EngineMode.MOCK,
        )
        rec.references.extend(refs)
        rec.reference_paths.update(ref_paths)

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
        gen_ts = round((rec.started_at or rec.created_at).timestamp(), 3)
        meta = ArtifactMeta(
            filename=fname,
            content_type=guess_mime(fname),
            size_bytes=resolved.stat().st_size,
            sha256=hash_file_sha256(resolved),
            download_url=f"/jobs/{rec.job_id}/artifacts/{fname}",
            generated_at=gen_ts,
        )
        rec.artifacts = [a for a in rec.artifacts if a.filename != fname]
        if prepend:
            rec.artifacts.insert(0, meta)
        else:
            rec.artifacts.append(meta)
        rec.artifact_paths[fname] = resolved

    def cancel_job(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
        is_admin: bool = True,
    ) -> JobProgressSnapshot:
        clean_owner = owner_id.strip() if owner_id else None
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            if not is_admin and rec.owner_id is not None and rec.owner_id != clean_owner:
                raise PermissionError("无权取消其他用户的任务。")

            if rec.status == JobStatus.QUEUED:
                if job_id in self._pending_ids:
                    self._pending_ids.remove(job_id)
                rec.cancel_event.set()
                rec.status = JobStatus.CANCELLED
                rec.stage = JobStage.CANCELLED
                rec.message = "已在排队阶段取消。"
                rec.finished_at = datetime.now(UTC)
                self._persist_job_meta_locked(rec)
                snap = self._build_snapshot_locked(rec)
                self._publish_locked(snap)
                self._broadcast_queued_snapshots_locked(force=True)
                return snap

            if rec.status == JobStatus.RUNNING:
                rec.cancel_event.set()
                rec.message = "已请求取消运行中的任务..."
                snap = self._build_snapshot_locked(rec)
                self._publish_locked(snap)
                return snap

            return self._build_snapshot_locked(rec)

    def delete_job(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
        is_admin: bool = False,
    ) -> None:
        """删除已完成/失败/取消的历史任务及其磁盘产物（校验归属或管理员权限）。"""
        clean_owner = owner_id.strip() if owner_id else None
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            if not is_admin and rec.owner_id is not None and rec.owner_id != clean_owner:
                raise PermissionError("无权删除其他用户的任务产物。")
            if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                raise BenchmarkBusyError("任务正在排队或执行中，请先取消后再删除。")
            self._jobs.pop(job_id, None)
            shutil.rmtree(rec.output_dir, ignore_errors=True)

    def batch_delete_jobs(
        self,
        *,
        job_ids: tuple[str, ...] | None = None,
        owner_id: str | None = None,
        is_admin: bool = False,
        target_owner_id: str | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        """批量真删除已结束任务及其磁盘产物，自动跳过排队或运行中任务。"""
        clean_owner = owner_id.strip() if owner_id else None
        clean_target = target_owner_id.strip() if target_owner_id else None
        deleted: list[str] = []
        skipped_running: list[str] = []
        denied_or_missing: list[str] = []

        with self._lock:
            if job_ids is not None:
                seen: set[str] = set()
                for raw_id in job_ids:
                    jid = raw_id.strip()
                    if not jid or jid in seen:
                        continue
                    seen.add(jid)
                    rec = self._jobs.get(jid) or self._load_job_from_disk_locked(jid)
                    if rec is None:
                        denied_or_missing.append(jid)
                        continue
                    if not is_admin and rec.owner_id is not None and rec.owner_id != clean_owner:
                        denied_or_missing.append(jid)
                        continue
                    if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                        skipped_running.append(jid)
                        continue
                    self._jobs.pop(jid, None)
                    shutil.rmtree(rec.output_dir, ignore_errors=True)
                    deleted.append(jid)
                return deleted, skipped_running, denied_or_missing

            candidates = list(self._jobs.values())
            for rec in candidates:
                if is_admin:
                    if clean_target == "__legacy__":
                        if rec.owner_id is not None:
                            continue
                    elif clean_target is not None and rec.owner_id != clean_target:
                        continue
                else:
                    if rec.owner_id is not None and (
                        not clean_owner or rec.owner_id != clean_owner
                    ):
                        continue
                if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                    skipped_running.append(rec.job_id)
                    continue
                self._jobs.pop(rec.job_id, None)
                shutil.rmtree(rec.output_dir, ignore_errors=True)
                deleted.append(rec.job_id)
            return deleted, skipped_running, denied_or_missing

    def get_job_snapshot(self, job_id: str) -> JobProgressSnapshot:
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            return self._build_snapshot_locked(rec)

    def _filter_records_locked(
        self,
        *,
        owner_id: str | None = None,
        include_all: bool = False,
        job_id: str | None = None,
        modality: str = "all",
        status_filter: JobStatus | None = None,
        started_after_ts: float | None = None,
        started_before_ts: float | None = None,
        query: str | None = None,
    ) -> tuple[list[_JobRecord], list[tuple[str | None, int, datetime]]]:
        all_records = sorted(
            self._jobs.values(),
            key=lambda r: (r.started_at or r.created_at).timestamp(),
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
            if clean_owner:
                filtered = [
                    rec
                    for rec in all_records
                    if rec.owner_id == clean_owner or rec.owner_id is None
                ]
            else:
                filtered = [rec for rec in all_records if rec.owner_id is None]
        elif owner_id is not None and owner_id.strip():
            target_owner = owner_id.strip()
            if target_owner == "__legacy__":
                filtered = [rec for rec in all_records if rec.owner_id is None]
            else:
                filtered = [rec for rec in all_records if rec.owner_id == target_owner]
        else:
            filtered = all_records

        if job_id is not None and job_id.strip():
            needle = job_id.strip().lstrip("#").lower()
            filtered = [rec for rec in filtered if needle in rec.job_id.lower()]

        if modality == "image":
            filtered = [rec for rec in filtered if rec.feature_id.value.startswith("image")]
        elif modality == "video":
            filtered = [rec for rec in filtered if rec.feature_id.value.startswith("video")]

        if status_filter is not None:
            filtered = [rec for rec in filtered if rec.status == status_filter]

        if started_after_ts is not None:
            filtered = [
                rec
                for rec in filtered
                if (rec.started_at or rec.created_at).timestamp() >= started_after_ts
            ]
        if started_before_ts is not None:
            filtered = [
                rec
                for rec in filtered
                if (rec.started_at or rec.created_at).timestamp() <= started_before_ts
            ]

        if query is not None and query.strip():
            q = query.strip().lstrip("#").lower()
            filtered = [
                rec
                for rec in filtered
                if (
                    q in rec.job_id.lower()
                    or q in rec.prompt_preview.lower()
                    or q in rec.feature_id.value.lower()
                    or (rec.owner_id is not None and q in rec.owner_id.lower())
                    or any(q in a.filename.lower() for a in rec.artifacts)
                )
            ]

        return filtered, owner_stats

    def list_jobs(
        self,
        *,
        owner_id: str | None = None,
        include_all: bool = False,
        job_id: str | None = None,
        modality: str = "all",
        status_filter: JobStatus | None = None,
        started_after_ts: float | None = None,
        started_before_ts: float | None = None,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[JobProgressSnapshot], int, list[tuple[str | None, int, datetime]]]:
        """按归属用户/管理员视角与 ID、时间、媒体类型条件分页查询任务列表（按开始时间倒序）。"""
        with self._lock:
            filtered, owner_stats = self._filter_records_locked(
                owner_id=owner_id,
                include_all=include_all,
                job_id=job_id,
                modality=modality,
                status_filter=status_filter,
                started_after_ts=started_after_ts,
                started_before_ts=started_before_ts,
                query=query,
            )
            total = len(filtered)
            page = filtered[offset : offset + limit]
            has_active = any(r.status in (JobStatus.QUEUED, JobStatus.RUNNING) for r in page)
            estimates = self._simulate_queue_locked()[0] if has_active else None
            snapshots = [self._build_snapshot_locked(rec, estimates=estimates) for rec in page]
            return snapshots, total, owner_stats

    def list_artifacts(
        self,
        *,
        owner_id: str | None = None,
        include_all: bool = False,
        job_id: str | None = None,
        media_type: Literal["all", "image", "video"] = "all",
        started_after_ts: float | None = None,
        started_before_ts: float | None = None,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """按 ID、生成开始时间戳与媒体类型（图片/视频）分页筛选扁平产物清单。"""
        with self._lock:
            records, _ = self._filter_records_locked(
                owner_id=owner_id,
                include_all=include_all,
                job_id=job_id,
                modality="all",
                started_after_ts=None,
                started_before_ts=None,
                query=query,
            )
            rows: list[dict[str, Any]] = []
            for rec in records:
                fallback_ts = round((rec.started_at or rec.created_at).timestamp(), 3)
                finished_ts = (
                    round(rec.finished_at.timestamp(), 3) if rec.finished_at is not None else None
                )
                thumb_url = (
                    f"/jobs/{rec.job_id}/artifacts/thumb.webp"
                    if "thumb.webp" in rec.artifact_paths
                    else None
                )
                for art in rec.artifacts:
                    if art.filename == "thumb.webp":
                        continue
                    if art.content_type.startswith("image/"):
                        kind: Literal["image", "video"] = "image"
                    elif art.content_type.startswith("video/"):
                        kind = "video"
                    else:
                        continue
                    if media_type != "all" and kind != media_type:
                        continue
                    gen_ts = art.generated_at if art.generated_at is not None else fallback_ts
                    if started_after_ts is not None and gen_ts < started_after_ts:
                        continue
                    if started_before_ts is not None and gen_ts > started_before_ts:
                        continue
                    rows.append(
                        {
                            "job_id": rec.job_id,
                            "owner_id": rec.owner_id,
                            "feature_id": rec.feature_id,
                            "media_type": kind,
                            "prompt_preview": rec.prompt_preview,
                            "generated_at": gen_ts,
                            "finished_at": finished_ts,
                            "filename": art.filename,
                            "content_type": art.content_type,
                            "size_bytes": art.size_bytes,
                            "sha256": art.sha256,
                            "download_url": art.download_url,
                            "thumbnail_url": thumb_url if kind == "video" else None,
                        }
                    )
            rows.sort(key=lambda item: float(item["generated_at"]), reverse=True)
            total = len(rows)
            return rows[offset : offset + limit], total

    def get_job_artifacts(self, job_id: str) -> tuple[ArtifactMeta, ...]:
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            return tuple(rec.artifacts)

    def resolve_artifact_path(self, job_id: str, filename: str) -> tuple[Path, str]:
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            path = rec.artifact_paths.get(filename)
            if path is None or not path.is_file():
                raise ArtifactNotFoundError(job_id, filename)
            return path, guess_mime(path.name)

    def resolve_reference_path(self, job_id: str, filename: str) -> tuple[Path, str]:
        """解析任务归档的参考输入素材（或视频封面）路径，严格拦截路径穿越。"""
        if not filename or Path(filename).name != filename or filename in (".", ".."):
            raise ArtifactNotFoundError(job_id, filename)
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            path = rec.reference_paths.get(filename)
            if path is None or not path.is_file():
                raise ArtifactNotFoundError(job_id, filename)
            return path, guess_mime(path.name)

    def assert_job_access(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
        is_admin: bool = False,
    ) -> None:
        """校验调用方是否有权对指定任务的产物执行衍生操作（如一键去背景）。"""
        clean_owner = owner_id.strip() if owner_id else None
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            if not is_admin and rec.owner_id is not None and rec.owner_id != clean_owner:
                raise PermissionError("无权操作其他用户的任务产物。")

    def register_derived_artifact(
        self,
        job_id: str,
        path: Path,
        *,
        prepend: bool = True,
        matting_meta: dict[str, Any] | None = None,
    ) -> JobProgressSnapshot:
        """将后处理衍生产物（如透明通道 PNG）登记到已有任务并持久化 meta.json。"""
        with self._lock:
            rec = self._jobs.get(job_id) or self._load_job_from_disk_locked(job_id)
            if rec is None:
                raise JobNotFoundError(job_id)
            self._register_artifact_locked(rec, path, prepend=prepend)
            if matting_meta:
                rec.metrics.update(matting_meta)
            self._persist_job_meta_locked(rec)
            snap = self._build_snapshot_locked(rec)
            self._publish_locked(snap)
            return snap

    def get_queue_summary(self) -> QueueSummary:
        with self._lock:
            by_feat: dict[FeatureId, int] = {}
            for jid in self._pending_ids:
                rec = self._jobs[jid]
                by_feat[rec.feature_id] = by_feat.get(rec.feature_id, 0) + 1

            running_rec = (
                self._jobs[self._running_job_id]
                if self._running_job_id and self._running_job_id in self._jobs
                else None
            )
            running_feature = running_rec.feature_id if running_rec is not None else None
            tela_active = self.tela_active
            running_tela = running_rec is not None and running_rec.tela_recipe is not None
            diffusers_vram = self._diffusers.active_in_vram
            diffusers_parked_list = self._diffusers.list_parked_models()
            diffusers_any = diffusers_vram or bool(diffusers_parked_list)
            resident = (
                True
                if (running_tela or diffusers_any)
                else (bool(self._tela.key) if tela_active else self._tela.ready)
            )
            parked = (
                (not tela_active)
                and (not running_tela)
                and (not diffusers_vram)
                and (self._tela.parked or (not self._tela.ready and bool(diffusers_parked_list)))
            )
            if diffusers_vram and not tela_active:
                remaining = self._diffusers.idle_remaining_s
            elif self._tela.ready and not tela_active:
                remaining = self._tela.idle_remaining_s
            elif diffusers_parked_list and not tela_active:
                remaining = self._diffusers.idle_remaining_s
            else:
                remaining = None
            resident_model: ResidentModelInfo | None = None
            if running_tela and running_rec is not None and running_rec.tela_recipe is not None:
                raw_mode = running_rec.payload.get("mode")
                resident_model = _build_resident_model_info(
                    running_rec.tela_recipe,
                    raw_mode if isinstance(raw_mode, str) else None,
                )
            elif diffusers_vram and self._diffusers.active_recipe is not None:
                resident_model = _build_resident_model_info(self._diffusers.active_recipe, None)
            elif self._tela.ready and self._tela.active_recipe is not None:
                resident_model = _build_resident_model_info(
                    self._tela.active_recipe,
                    self._tela.active_video_mode,
                )
            elif diffusers_parked_list:
                resident_model = _build_resident_model_info(diffusers_parked_list[-1].recipe, None)
            est_total_rem: float | None = None
            if running_rec is not None or self._pending_ids:
                _, est_total_rem = self._simulate_queue_locked()
            return QueueSummary(
                tela_resident=resident,
                tela_parked=parked,
                tela_idle_remaining_s=remaining,
                tela_idle_s=self._tela.idle_s,
                resident_model=resident_model,
                total_queued=len(self._pending_ids),
                running_feature=running_feature,
                queued_by_feature=by_feat,
                estimated_queue_remaining_seconds=est_total_rem,
            )

    def get_model_residency(self) -> ModelResidencyResponse:
        """返回按显存 → 内存(热停泊/Page Cache) → 内存+硬盘 → 硬盘排序的全部可切换模型列表。"""
        with self._lock:
            running_rec = (
                self._jobs[self._running_job_id]
                if self._running_job_id and self._running_job_id in self._jobs
                else None
            )
            tela_active = self.tela_active
            running_tela = running_rec is not None and running_rec.tela_recipe is not None
            diffusers_vram = self._diffusers.active_in_vram
            diffusers_parked = self._diffusers.list_parked_models()
            resident = (
                True
                if (running_tela or diffusers_vram)
                else (bool(self._tela.key) if tela_active else self._tela.ready)
            )
            parked = (
                (not tela_active)
                and (not running_tela)
                and (not diffusers_vram)
                and self._tela.parked
            )
            active_recipe: VideoRecipe | ImageRecipe | None = None
            active_vmode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None = None
            short_label: str | None = None
            if running_tela and running_rec is not None and running_rec.tela_recipe is not None:
                active_recipe = running_rec.tela_recipe
                raw_mode = running_rec.payload.get("mode")
                active_vmode = (
                    raw_mode
                    if raw_mode in ("t2v", "fl2va", "ref2va", "remake", "extend", "dub")
                    else None
                )
                short_label = _build_resident_model_info(active_recipe, active_vmode).short_label
            elif diffusers_vram and self._diffusers.active_recipe is not None:
                active_recipe = self._diffusers.active_recipe
                short_label = _build_resident_model_info(active_recipe, None).short_label
            elif resident and self._tela.active_recipe is not None:
                active_recipe = self._tela.active_recipe
                active_vmode = self._tela.active_video_mode
                short_label = _build_resident_model_info(active_recipe, active_vmode).short_label
            parked_slots = self._tela.list_parked_slots()
            warm_status = dict(self._warm_park_status) if self._warm_park_status else None
            is_mock = self._hardware.effective_engine == EngineMode.MOCK
            estimator = self._estimator

        # mincore(2) 与 HF 缓存探测在锁外执行，零磁盘读取且不阻塞排队锁
        return build_model_residency_snapshot(
            resident_recipe=active_recipe,
            resident_video_mode=active_vmode,
            resident_short_label=short_label,
            tela_resident=resident,
            tela_parked=parked,
            estimator=estimator,
            parked_slots=parked_slots,
            diffusers_parked=diffusers_parked,
            diffusers_repo_resolver=self._diffusers.resolve_repo_id,
            prewarm_status=warm_status,
            mock=is_mock,
        )

    def start_manual_model_prewarm(
        self,
        model_id: str,
        *,
        mode: Literal["auto", "warm_park"] = "warm_park",
    ) -> ModelResidencyResponse:
        """GPU 空闲时将指定模型预载热停泊入内存池（完成后约 3.5～6s 秒切）。"""
        del mode
        slot = resolve_model_slot(model_id)
        if slot is None:
            raise KeyError(f"未知模型槽位：{model_id}")
        current = self.get_model_residency()
        matched = next((m for m in current.models if m.id == model_id), None)
        if matched is not None:
            if matched.is_resident_vram:
                raise ValueError(f"{matched.short_label} 当前已在显存中，无需预载到内存。")
            if matched.is_parked_ram:
                raise ValueError(f"{matched.short_label} 已完整热停泊在主机内存中，无需重复预载。")
            is_diffusers_slot = is_diffusers_model(slot.recipe.model)
            if is_diffusers_slot:
                dspec = DIFFUSERS_MODEL_SPECS.get(slot.recipe.model)
                if dspec is not None and not dspec.ram_cacheable:
                    raise ValueError(
                        f"{matched.short_label} 体积较大采用独占显存/内存运行，"
                        "不支持常驻热停泊，请直接在顶部「权重预下载」中提前拉取到本地。"
                    )
            if (not is_diffusers_slot) and matched.missing_gib > 0.01:
                raise ValueError(
                    f"{matched.short_label} 本地磁盘缺失 {matched.missing_gib:.1f} GiB 权重，"
                    "请先在顶部「权重预下载」中拉取到本地。"
                )

        with self._lock:
            gpu_idle = self._running_job_id is None and not self._pending_ids
            if not gpu_idle:
                raise ValueError("当前 GPU 正在执行任务，无法热停泊预载，请等待队列空闲后再预载。")
            is_cuda = self._hardware.effective_engine != EngineMode.MOCK
            if is_cuda:
                self._warm_park_cancel.clear()
                self._warm_park_req = (
                    slot.slot_id,
                    slot.short_label,
                    slot.recipe,
                    slot.video_mode,
                )
                self._warm_park_status = {
                    "active": True,
                    "source": "manual",
                    "model_id": slot.slot_id,
                    "model_label": slot.short_label,
                    "current_file": "热停泊入池（完成后约 6s 秒切）",
                    "files_done": 0,
                    "files_total": 1,
                    "bytes_done": 0,
                    "bytes_total": 0,
                    "progress": 0.05,
                    "speed_mib_s": None,
                    "message": f"正在将 {slot.short_label} 热停泊入内存池（完成后约 6s 秒切）…",
                    "last_error": None,
                }
                self._cond.notify_all()
            else:
                self._warm_park_status = {
                    "active": False,
                    "source": "manual",
                    "model_id": slot.slot_id,
                    "model_label": slot.short_label,
                    "current_file": None,
                    "files_done": 1,
                    "files_total": 1,
                    "bytes_done": 0,
                    "bytes_total": 0,
                    "progress": 1.0,
                    "speed_mib_s": None,
                    "message": f"{slot.short_label} 已模拟热停泊预载完成",
                    "last_error": None,
                }
        return self.get_model_residency()

    def cancel_model_prewarm(self) -> ModelResidencyResponse:
        """立即取消正在进行的空闲热停泊预载。"""
        with self._lock:
            was_wp = self._warm_park_req is not None or self._warm_park_active
            self._warm_park_req = None
            self._warm_park_cancel.set()
            if was_wp and self._warm_park_status is not None:
                self._warm_park_status = {
                    **self._warm_park_status,
                    "active": False,
                    "current_file": None,
                    "speed_mib_s": None,
                    "message": "已取消后台热停泊预载",
                }
        return self.get_model_residency()

    def evict_parked_model(self, model_id: str) -> ModelResidencyResponse:
        """手动释放热停泊池中指定模型的主机内存与 CUDA 上下文（支持 Tela 与小模型池）。"""
        slot = resolve_model_slot(model_id)
        if slot is None:
            raise KeyError(f"未知模型槽位：{model_id}")
        if is_diffusers_model(slot.recipe.model):
            evicted, unload_s = self._diffusers.evict(slot.recipe.model)
            if not evicted:
                raise ValueError(f"{slot.short_label} 当前不在内存热停泊池中，无需卸载。")
            logger.info(
                "用户手动释放 Diffusers 热停泊模型 %s（耗时 %.3fs）", slot.short_label, unload_s
            )
            return self.get_model_residency()
        with self._lock:
            evicted, unload_s = self._tela.evict_slot(pool_slot_key(slot.recipe))
            if not evicted:
                raise ValueError(f"{slot.short_label} 当前不在热停泊池中，无需卸载。")
            logger.info("用户手动释放热停泊模型 %s（耗时 %.3fs）", slot.short_label, unload_s)
        return self.get_model_residency()

    def get_live_queue_view(
        self,
        *,
        viewer_user_id: str | None = None,
        is_admin: bool = False,
    ) -> dict[str, Any]:
        """返回按真实亲和执行顺序排列的运行中与排队任务视图（含隐私脱敏与取消权限）。"""
        clean_viewer = viewer_user_id.strip() if viewer_user_id and viewer_user_id.strip() else None
        with self._lock:
            running_rec = (
                self._jobs[self._running_job_id]
                if self._running_job_id and self._running_job_id in self._jobs
                else None
            )
            if running_rec is None and not self._pending_ids:
                return {
                    "estimated_queue_remaining_seconds": None,
                    "running": None,
                    "queued": [],
                }

            estimates, est_total_rem = self._simulate_queue_locked()

            def _format_item(rec: _JobRecord, est: JobEstimate | None) -> dict[str, Any]:
                is_mine = (
                    rec.owner_id is not None
                    and clean_viewer is not None
                    and rec.owner_id == clean_viewer
                )
                can_cancel = bool(is_admin or rec.owner_id is None or is_mine)
                should_redact = (not is_mine) and (rec.owner_id is not None) and (not is_admin)
                return {
                    "job_id": f"{rec.job_id[:8]}..." if should_redact else rec.job_id,
                    "feature_id": rec.feature_id,
                    "display_name": rec.display_name,
                    "prompt_preview": "其他用户的任务" if should_redact else rec.prompt_preview,
                    "status": rec.status,
                    "queue_position": est.queue_position if est is not None else None,
                    "queue_wait_seconds": (
                        0.0
                        if rec.status == JobStatus.RUNNING
                        else (est.queue_wait_seconds if est is not None else None)
                    ),
                    "estimated_load_seconds": (
                        est.estimated_load_seconds if est is not None else None
                    ),
                    "eta_seconds": est.eta_seconds if est is not None else None,
                    "missing_weights_gib": (est.missing_weights_gib if est is not None else None),
                    "owner_id": rec.owner_id,
                    "is_mine": is_mine,
                    "can_cancel": can_cancel,
                }

            running_view = (
                _format_item(running_rec, estimates.get(running_rec.job_id))
                if running_rec is not None
                else None
            )
            queued_pairs: list[tuple[int, dict[str, Any]]] = []
            for fallback_idx, jid in enumerate(self._pending_ids, start=1):
                rec = self._jobs.get(jid)
                if rec is None:
                    continue
                est = estimates.get(jid)
                pos = (
                    est.queue_position
                    if (est is not None and est.queue_position is not None)
                    else fallback_idx
                )
                queued_pairs.append((pos, _format_item(rec, est)))
            queued_pairs.sort(key=lambda item: item[0])

            return {
                "estimated_queue_remaining_seconds": est_total_rem,
                "running": running_view,
                "queued": [item for _, item in queued_pairs],
            }

    def estimate_submission(
        self,
        *,
        recipe: VideoRecipe | ImageRecipe,
        payload: dict[str, Any],
        count: int = 1,
    ) -> dict[str, Any]:
        """无副作用地模拟向当前实时队列追加 count 条任务，返回切换状态、排队位次与耗时预估。"""
        eff_count = max(1, int(count))
        hyp_ids = [f"__estimate_{idx}__" for idx in range(eff_count)]
        extra_specs = [
            QueuedJobSpec(
                job_id=hid,
                recipe=recipe,
                payload=dict(payload),
                skipped_budget_s=0.0,
            )
            for hid in hyp_ids
        ]
        with self._lock:
            estimates, _ = self._simulate_queue_locked(extra_pending=extra_specs)

        first_est = estimates[hyp_ids[0]]
        last_est = estimates[hyp_ids[-1]]
        transition: TransitionKind = first_est.transition or "reuse"
        will_switch_model = transition in (
            "lora_switch",
            "backbone_switch",
            "cold_ideogram",
            "cold_h3",
            "cold_diffusers",
        )
        total_load_s = round(sum(estimates[hid].estimated_load_seconds for hid in hyp_ids), 1)
        total_infer_s = round(sum(estimates[hid].estimated_infer_seconds for hid in hyp_ids), 1)
        queue_wait_s = round(first_est.queue_wait_seconds, 1)
        eta_s = round(last_est.eta_seconds, 1)
        missing_gib = first_est.missing_weights_gib
        queue_pos = first_est.queue_position or 1

        return {
            "will_switch_model": will_switch_model,
            "transition": transition,
            "queue_position": queue_pos,
            "queue_wait_seconds": queue_wait_s,
            "estimated_load_seconds": total_load_s,
            "estimated_infer_seconds": total_infer_s,
            "eta_seconds": eta_s,
            "missing_weights_gib": missing_gib,
        }

    async def subscribe(self, job_id: str) -> AsyncIterator[JobProgressSnapshot]:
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

    def _current_resident_affinity_locked(self) -> AffinityState | None:
        if self._diffusers.active_in_vram and self._diffusers.active_recipe is not None:
            return recipe_affinity(self._diffusers.active_recipe, parked=False)
        if self._tela.ready and self._tela.active_recipe is not None:
            return recipe_affinity(self._tela.active_recipe, parked=self._tela.parked)
        if self._hardware.effective_engine == EngineMode.MOCK:
            return self._mock_last_affinity
        return None

    def _current_parked_affinities_locked(self) -> list[AffinityState]:
        affs = [
            recipe_affinity(info.recipe, parked=True) for info in self._tela.list_parked_slots()
        ]
        affs.extend(
            recipe_affinity(info.recipe, parked=True)
            for info in self._diffusers.list_parked_models()
        )
        return affs

    def _recipe_hotness(self, recipe: VideoRecipe | ImageRecipe) -> float:
        """返回配方在 Linux Page Cache 中的热度 (0~1)；非 Linux 或 Mock 回退最近使用时间衰减。"""
        if self._custom_hotness_fn is not None:
            return max(0.0, min(1.0, float(self._custom_hotness_fn(recipe))))
        if self._hardware.effective_engine != EngineMode.MOCK:
            sampled = self._hotness_probe.get_hotness(recipe)
            if sampled is not None:
                return sampled
        aff = recipe_affinity(recipe)
        ts = self._backbone_last_used.get(aff.backbone)
        if ts is None:
            return 0.0
        age_s = max(0.0, time.monotonic() - ts)
        if age_s >= 600.0:
            return 0.0
        return round(0.85 * (1.0 - age_s / 600.0), 4)

    def _simulate_queue_locked(
        self,
        *,
        extra_pending: Sequence[QueuedJobSpec] = (),
    ) -> tuple[dict[str, JobEstimate], float]:
        running_rec = (
            self._jobs[self._running_job_id]
            if self._running_job_id and self._running_job_id in self._jobs
            else None
        )
        running_elapsed = 0.0
        if running_rec is not None and running_rec.started_at is not None:
            running_elapsed = max(0.0, (datetime.now(UTC) - running_rec.started_at).total_seconds())
        pending_specs = [
            QueuedJobSpec(
                job_id=jid,
                recipe=self._jobs[jid].tela_recipe,
                payload=self._jobs[jid].payload,
                skipped_budget_s=self._jobs[jid].skipped_budget_s,
            )
            for jid in self._pending_ids
            if jid in self._jobs
        ]
        if extra_pending:
            pending_specs.extend(extra_pending)
        return simulate_queue(
            running_job_id=running_rec.job_id if running_rec is not None else None,
            running_recipe=running_rec.tela_recipe if running_rec is not None else None,
            running_payload=running_rec.payload if running_rec is not None else None,
            running_elapsed_s=running_elapsed,
            running_step=running_rec.step if running_rec is not None else 0,
            running_total_steps=running_rec.total_steps if running_rec is not None else 0,
            running_step_duration_s=(
                running_rec.step_duration_s if running_rec is not None else None
            ),
            running_load_s=running_rec.planned_load_s if running_rec is not None else 0.0,
            resident_state=self._current_resident_affinity_locked(),
            pending=pending_specs,
            estimator=self._estimator,
            jump_budget_s=self._jump_budget_s,
            missing_gib_fn=self._missing_weights_fn,
            hotness_fn=self._recipe_hotness,
            parked_affinities=self._current_parked_affinities_locked(),
        )

    def _broadcast_queued_snapshots_locked(
        self, *, force: bool = False, exclude_id: str | None = None
    ) -> None:
        if not self._pending_ids:
            return
        now = time.monotonic()
        if not force and (now - self._last_queue_broadcast_ts) < 3.0:
            return
        targets = [
            jid
            for jid in self._pending_ids
            if jid != exclude_id and jid in self._jobs and self._subscribers.get(jid)
        ]
        if not targets:
            return
        self._last_queue_broadcast_ts = now
        estimates, _ = self._simulate_queue_locked()
        for jid in targets:
            self._publish_locked(self._build_snapshot_locked(self._jobs[jid], estimates=estimates))

    def _build_snapshot_locked(
        self,
        rec: _JobRecord,
        *,
        estimates: dict[str, JobEstimate] | None = None,
    ) -> JobProgressSnapshot:
        queue_pos: int | None = None
        queue_wait: float | None = None
        est_load: float | None = None
        eta_val: float | None = round(rec.eta_seconds, 1) if rec.eta_seconds is not None else None
        missing_gib: float | None = None

        if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            eff_est = estimates if estimates is not None else self._simulate_queue_locked()[0]
            est = eff_est.get(rec.job_id)
            if est is not None:
                queue_pos = est.queue_position
                queue_wait = est.queue_wait_seconds if rec.status == JobStatus.QUEUED else 0.0
                est_load = est.estimated_load_seconds
                eta_val = est.eta_seconds
                missing_gib = est.missing_weights_gib
            elif rec.status == JobStatus.QUEUED and rec.job_id in self._pending_ids:
                queue_pos = self._pending_ids.index(rec.job_id) + 1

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
            created_at=rec.created_at,
            started_at=rec.started_at,
            started_at_ts=round((rec.started_at or rec.created_at).timestamp(), 3),
            finished_at=rec.finished_at,
            step_duration_s=(
                round(rec.step_duration_s, 3) if rec.step_duration_s is not None else None
            ),
            eta_seconds=eta_val,
            queue_wait_seconds=queue_wait,
            estimated_load_seconds=est_load,
            missing_weights_gib=missing_gib,
            thumbnail_url=thumb_url,
            preview_data_url=rec.preview_data_url if rec.status == JobStatus.RUNNING else None,
            artifacts=tuple(rec.artifacts),
            references=tuple(rec.references),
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
        current_state = self._current_resident_affinity_locked()
        pending_specs = [
            QueuedJobSpec(
                job_id=jid,
                recipe=self._jobs[jid].tela_recipe,
                payload=self._jobs[jid].payload,
                skipped_budget_s=self._jobs[jid].skipped_budget_s,
            )
            for jid in self._pending_ids
            if jid in self._jobs
        ]
        parked_affs = self._current_parked_affinities_locked()
        pick_idx = pick_next_index(
            pending_specs,
            current_state,
            self._estimator,
            jump_budget_s=self._jump_budget_s,
            hotness_fn=self._recipe_hotness,
            parked_affinities=parked_affs,
        )
        head_before_pick = self._jobs.get(self._pending_ids[0]) if self._pending_ids else None
        chosen_id = self._pending_ids.pop(pick_idx)
        rec = self._jobs[chosen_id]
        if rec.tela_recipe is not None:
            next_aff = recipe_affinity(rec.tela_recipe, parked=False)
            trans = classify_transition(current_state, next_aff, parked_affinities=parked_affs)
            est_load = self._estimator.estimate_load_s(trans)
            est_infer = self._estimator.estimate_infer_s(
                rec.tela_recipe,
                rec.payload,
                cold_encoder=trans in ("cold_ideogram", "cold_h3"),
            )
            rec.planned_transition = trans
            rec.planned_load_s = est_load
            if (
                pick_idx > 0
                and head_before_pick is not None
                and head_before_pick.tela_recipe is not None
                and (current_state is None or next_aff.backbone != current_state.backbone)
            ):
                logger.info(
                    "队列二阶 Page Cache 亲和：优先切向内存更热的 %s（热度 %.0f%% vs 队首 %.0f%%）",
                    rec.display_name,
                    self._recipe_hotness(rec.tela_recipe) * 100.0,
                    self._recipe_hotness(head_before_pick.tela_recipe) * 100.0,
                )
            if pick_idx > 0 and self._pending_ids:
                head_rec = self._jobs.get(self._pending_ids[0])
                if head_rec is not None:
                    head_rec.skipped_budget_s += est_load + est_infer
        else:
            rec.planned_transition = "reuse"
            rec.planned_load_s = 0.0
        self._running_job_id = chosen_id
        return rec

    def _publish_inference_activity(self, rec: _JobRecord) -> None:
        if self._activity is None:
            return
        prompt_text = str(rec.payload.get("prompt", "")).strip()
        prompt_short = prompt_text[:60] + ("..." if len(prompt_text) > 60 else "")
        pct = round(rec.progress * 100.0, 1)
        headline = (
            f"正在推理：{rec.display_name} · {rec.message} ({pct:.0f}%)"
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
                if rec.stage_progress is not None:
                    rec.progress = min(max(rec.stage_progress, 0.0), 0.99)
                else:
                    rec.progress = min(max(step / rec.total_steps, 0.0), 0.99)
                rec.message = message
                self._publish_locked(self._build_snapshot_locked(rec))
                self._publish_inference_activity(rec)
                self._broadcast_queued_snapshots_locked(force=False)

        return _report

    def _finish_single_job(
        self, rec: _JobRecord, output_paths: list[Path], failure: str | None = None
    ) -> None:
        with self._lock:
            rec.preview_data_url = None
            cancelled = rec.cancel_event.is_set()
            if not cancelled:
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
                            f"（{rec.display_name}，产出 {len(rec.artifacts)} 个文件）"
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

    def _run_async_matting_postprocess(
        self,
        rec: _JobRecord,
        output: Path,
        matting_model: MattingModelId,
    ) -> None:
        """在独立后台后处理线程执行 ONNX 透明抠图，使 GPU 立即投入下一条任务的去噪。"""
        transparent_path = rec.output_dir / "output_transparent.png"

        def _matting_progress(msg: str, frac: float | None) -> None:
            with self._lock:
                if rec.status != JobStatus.RUNNING:
                    return
                rec.stage_progress = 0.96 if frac is None else min(0.99, 0.95 + 0.04 * frac)
                rec.progress = rec.stage_progress
                rec.message = msg
                self._publish_locked(self._build_snapshot_locked(rec))

        try:
            if rec.cancel_event.is_set():
                self._finish_single_job(rec, [])
                return

            with self._lock:
                gpu_idle = self._running_job_id is None and not self._pending_ids
                tela_using_vram = self._tela.ready and not self._tela.parked
            prefer_gpu = gpu_idle and not tela_using_vram and self._matting.cuda_available()

            m_res = self._matting.remove_background(
                output,
                transparent_path,
                model=matting_model,
                prefer_gpu=prefer_gpu,
                release_gpu_after=prefer_gpu,
                progress=_matting_progress,
            )

            with self._lock:
                rec.metrics["matting_model"] = m_res.model
                rec.metrics["matting_s"] = m_res.elapsed_s
                rec.metrics["matting_provider"] = m_res.provider
                stages = rec.metrics.get("stage_wall_s")
                if isinstance(stages, dict):
                    stages["matting"] = m_res.elapsed_s
                if rec.cancel_event.is_set():
                    rec.status = JobStatus.CANCELLED
                    rec.stage = JobStage.CANCELLED
                    rec.message = "任务已在后处理过程中取消。"
                    rec.finished_at = datetime.now(UTC)
                else:
                    self._register_artifact_locked(rec, m_res.output_path, prepend=True)
                    rec.status = JobStatus.COMPLETED
                    rec.stage = JobStage.DONE
                    rec.progress = 1.0
                    rec.step = max(rec.total_steps, 1)
                    rec.eta_seconds = 0.0
                    rec.message = "已完成"
                    rec.finished_at = datetime.now(UTC)
                self._persist_job_meta_locked(rec)
                self._publish_locked(self._build_snapshot_locked(rec))
                if self._activity is not None and rec.status == JobStatus.COMPLETED:
                    self._activity.record_event(
                        level=ActivityEventLevel.SUCCESS,
                        phase=ActivityPhase.INFERENCING,
                        feature_id=rec.feature_id,
                        job_id=rec.job_id,
                        message=(
                            f"任务完成 {rec.job_id[:8]}"
                            f"（{rec.display_name}，产出 {len(rec.artifacts)} 个文件，"
                            f"异步抠图 {m_res.elapsed_s:.2f}s）"
                        ),
                    )
        except Exception as exc:
            logger.exception("任务 %s 异步 ONNX 抠图失败", rec.job_id[:8])
            with self._lock:
                rec.status = JobStatus.FAILED
                rec.stage = JobStage.FAILED
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.message = "异步 ONNX 抠图失败"
                rec.eta_seconds = None
                rec.finished_at = datetime.now(UTC)
                self._persist_job_meta_locked(rec)
                self._publish_locked(self._build_snapshot_locked(rec))
                if self._activity is not None:
                    self._activity.record_event(
                        level=ActivityEventLevel.ERROR,
                        phase=ActivityPhase.INFERENCING,
                        feature_id=rec.feature_id,
                        job_id=rec.job_id,
                        message=f"异步抠图失败 {rec.job_id[:8]}：{rec.error}",
                        set_last_error=True,
                    )
        finally:
            with self._lock:
                self._postprocessing_ids.discard(rec.job_id)

    def _handoff_async_matting(
        self,
        rec: _JobRecord,
        base_outputs: list[Path],
        output: Path,
        matting_model: MattingModelId,
    ) -> bool:
        """将 ONNX 抠图交由后台线程池异步执行并释放 GPU；若线程池未启用返回 False。"""
        with self._lock:
            post_exec = self._post_executor
            if post_exec is None or self._stop_event.is_set():
                return False
            for path in base_outputs:
                self._register_artifact_locked(rec, path)
            rec.progress = 0.96
            rec.stage_progress = 0.96
            rec.message = (
                f"原图已生成，后台异步 ONNX 透明抠图中（{matting_model.upper()} · GPU 已释放）…"
            )
            self._postprocessing_ids.add(rec.job_id)
            self._persist_job_meta_locked(rec)
            self._publish_locked(self._build_snapshot_locked(rec))
            post_exec.submit(self._run_async_matting_postprocess, rec, output, matting_model)
            return True

    def _run_tela(self, rec: _JobRecord, recipe: VideoRecipe | ImageRecipe) -> None:
        report = self._make_progress_reporter(rec)
        denoise_start_t: float | None = None
        last_step_seen = 0

        def notify(
            message: str,
            fraction: float | None,
            step_num: int | None = None,
            preview_data_url: str | None = None,
        ) -> None:
            nonlocal denoise_start_t, last_step_seen
            logger.info("Tela [%s] %s", rec.job_id[:8], message)
            now_t = time.monotonic()
            with self._lock:
                rec.stage_progress = fraction
                if preview_data_url is not None:
                    rec.preview_data_url = preview_data_url
                step_val = rec.step if step_num is None else max(0, min(rec.total_steps, step_num))
                if step_num is not None:
                    if step_val == 0 and "开始去噪" in message:
                        denoise_start_t = now_t
                    elif step_val > last_step_seen:
                        if denoise_start_t is None:
                            denoise_start_t = now_t
                        elif now_t > denoise_start_t:
                            rec.step_duration_s = (now_t - denoise_start_t) / step_val
                        last_step_seen = step_val
                report(JobStage.TELA, step_val, rec.total_steps, message)

        def mock_notify(
            message: str,
            fraction: float | None,
            step_num: int | None = None,
            preview_data_url: str | None = None,
        ) -> None:
            notify(message, fraction, step_num, preview_data_url)

        image = isinstance(recipe, ImageRecipe)
        output = rec.output_dir / ("output.png" if image else "output.mp4")
        want_matting = image and bool(rec.payload.get("remove_background"))
        matting_model_raw = str(rec.payload.get("matting_model") or "ben2")
        matting_model: MattingModelId = "birefnet" if matting_model_raw == "birefnet" else "ben2"

        def _png_has_transparency(png_path: Path) -> bool:
            try:
                with Image.open(png_path) as im:
                    if im.mode not in ("RGBA", "LA"):
                        return False
                    alpha = im.getchannel("A")
                    extrema = alpha.getextrema()
                    return (
                        isinstance(extrema, tuple)
                        and len(extrema) == 2
                        and isinstance(extrema[0], (int, float))
                        and extrema[0] < 250
                    )
            except Exception:
                return False

        def _maybe_run_matting(
            base_metrics: dict[str, Any], base_outputs: list[Path]
        ) -> list[Path]:
            if not want_matting or not output.is_file():
                return base_outputs
            if _png_has_transparency(output):
                base_metrics["matting_skipped"] = "already_transparent"
                notify(
                    "产物已包含原生透明通道（RGBA），跳过重复 ONNX 抠图。", 0.98, rec.total_steps
                )
                return base_outputs
            notify(f"正在 ONNX 透明抠图（{matting_model.upper()} · CPU）…", 0.96, rec.total_steps)
            transparent_path = rec.output_dir / "output_transparent.png"
            m_res = self._matting.remove_background(
                output,
                transparent_path,
                model=matting_model,
                progress=lambda msg, frac: notify(
                    msg, 0.96 if frac is None else 0.95 + 0.04 * frac, rec.total_steps
                ),
            )
            base_metrics["matting_model"] = m_res.model
            base_metrics["matting_s"] = m_res.elapsed_s
            base_metrics["matting_provider"] = m_res.provider
            stages = base_metrics.get("stage_wall_s")
            if isinstance(stages, dict):
                stages["matting"] = m_res.elapsed_s
            # 透明 PNG 置顶预览，同时保留原图 output.png
            return [transparent_path, *base_outputs]

        if self._hardware.effective_engine == EngineMode.MOCK:
            try:
                metrics, outputs = render_mock_tela(
                    job_id=rec.job_id,
                    feature_id=rec.feature_id,
                    payload=rec.payload,
                    prompt_preview=rec.prompt_preview,
                    output_dir=rec.output_dir,
                    cancel_event=rec.cancel_event,
                    recipe=recipe,
                    output=output,
                    notify=mock_notify,
                )
            except InterruptedError:
                if not rec.cancel_event.is_set():
                    raise
                self._finish_single_job(rec, [])
                return
            with self._lock:
                rec.metrics = metrics
                self._mock_last_affinity = recipe_affinity(recipe, parked=False)
                self._backbone_last_used[self._mock_last_affinity.backbone] = time.monotonic()
            if (
                want_matting
                and output.is_file()
                and not rec.cancel_event.is_set()
                and not _png_has_transparency(output)
                and self._handoff_async_matting(rec, outputs, output, matting_model)
            ):
                return
            outputs = _maybe_run_matting(metrics, outputs)
            with self._lock:
                rec.metrics = metrics
            self._finish_single_job(rec, outputs)
            return

        is_diffusers = is_diffusers_model(recipe.model)
        size = (int(rec.payload.get("width", 1280)), int(rec.payload.get("height", 768)))
        duration_sec = float(rec.payload.get("duration_sec", 5.0))
        generate_audio = bool(rec.payload.get("generate_audio", not image))
        steps_override = rec.payload.get("steps")
        ref_paths = tuple(Path(p) for p in rec.payload.get("reference_image_paths", ()))
        ref_video_paths = tuple(Path(p) for p in rec.payload.get("reference_video_paths", ()))
        ref_audio_paths = tuple(Path(p) for p in rec.payload.get("reference_audio_paths", ()))
        first_frame_raw = rec.payload.get("first_frame_path")
        last_frame_raw = rec.payload.get("last_frame_path")
        audio_mode_raw = rec.payload.get("audio_mode", "auto")
        raw_vmode = rec.payload.get("mode")
        eff_vmode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None = (
            raw_vmode
            if raw_vmode in ("t2v", "fl2va", "ref2va", "remake", "extend", "dub")
            else None
        )
        remake_pins_raw = rec.payload.get("remake_pins")
        edit_opts: dict[str, Any] = {}
        for k in (
            "canvas_path",
            "mask_path",
            "denoise",
            "mask_feather",
            "mask_invert",
            "facefix",
            "extend_video_path",
            "extend_anchor",
            "extend_soft",
            "dub_video_path",
            "negative_prompt",
            "guidance_scale",
        ):
            if k in rec.payload and rec.payload[k] is not None:
                edit_opts[k] = rec.payload[k]
        try:
            if is_diffusers:
                spec = DIFFUSERS_MODEL_SPECS.get(recipe.model)
                if isinstance(recipe, VideoRecipe):
                    # Wan 2.2 A14B 采用独占显存与主机内存模式：先彻底关闭 Tela 进程池防 53G OOM
                    if self._tela.ready or self._tela.list_parked_slots():
                        notify(
                            "正在释放 Tela 进程池以让出独占显存与内存给 Wan 2.2 A14B…",
                            0.02,
                            0,
                        )
                        self._tela.close()
                    metrics = self._diffusers.generate_video(
                        recipe,
                        size,
                        str(rec.payload["prompt"]),
                        int(rec.payload["seed"]),
                        output,
                        rec.cancel_event,
                        lambda msg, frac, step_n, preview_url=None: notify(
                            msg, frac, step_n, preview_url
                        ),
                        duration_sec=duration_sec,
                        steps=int(steps_override) if steps_override is not None else None,
                        variation_seed=rec.payload.get("variation_seed"),
                        variation_strength=int(rec.payload.get("variation_strength", 0)),
                        first_frame_path=Path(first_frame_raw) if first_frame_raw else None,
                        last_frame_path=Path(last_frame_raw) if last_frame_raw else None,
                        negative_prompt=str(rec.payload.get("negative_prompt") or ""),
                        guidance_scale=rec.payload.get("guidance_scale"),
                        guidance_scale_2=rec.payload.get("guidance_scale_2"),
                    )
                else:
                    # 1. 启动轻量 Diffusers 生图前先热停泊 Tela 释放显存；内存充裕时保留 Tela 停泊池
                    if self._tela.key:
                        notify("正在热停泊 Tela 显存以让位给 Diffusers 隔离进程…", 0.02, 0)
                        parked_ok, _ = self._tela.park()
                        if not parked_ok and self._tela.ready:
                            self._tela.close()
                    already_warm = (
                        self._diffusers.active_model == recipe.model
                        or self._diffusers.is_model_parked(recipe.model)
                    )
                    need_ram_gib = (
                        0.0
                        if already_warm
                        else ((spec.estimated_ram_gib if spec is not None else 20.0) + 4.0)
                    )
                    avail_ram_gib = psutil.virtual_memory().available / (1024**3)
                    if (
                        need_ram_gib > 0.0
                        and avail_ram_gib < need_ram_gib
                        and (self._tela.ready or self._tela.list_parked_slots())
                    ):
                        notify(
                            f"主机可用内存 {avail_ram_gib:.1f} GiB 偏紧，"
                            "先释放 Tela 停泊池以防 OOM…",
                            0.03,
                            0,
                        )
                        self._tela.close()
                    metrics = self._diffusers.generate(
                        recipe,
                        size,
                        str(rec.payload["prompt"]),
                        int(rec.payload["seed"]),
                        output,
                        rec.cancel_event,
                        lambda msg, frac, step_n, preview_url=None: notify(
                            msg, frac, step_n, preview_url
                        ),
                        steps=int(steps_override) if steps_override is not None else None,
                        variation_seed=rec.payload.get("variation_seed"),
                        variation_strength=int(rec.payload.get("variation_strength", 0)),
                        reference_paths=ref_paths,
                        native_rgba=bool(rec.payload.get("native_rgba")),
                    )
            else:
                # 切回纯 Tela：轻量 W4A8/Ideogram 优先将小模型热停泊到 CPU RAM（2~3s 切回），
                # 重型 INT8 视频或大体积 Diffusers 则彻底退出子进程 100% 归还 CUDA Context 防 OOM。
                lightweight_tela = recipe.model in (
                    "tela-w4a8",
                    "tela-ref2va-w4a8",
                    "tela-viggle-swap-w4a8",
                    "tela-viggle-edit-w4a8",
                    "ideogram-4.6",
                )
                if self._diffusers.ready:
                    if lightweight_tela and self._diffusers.can_park_active():
                        if self._diffusers.active_in_vram:
                            notify(
                                "正在将轻量 Diffusers 模型热停泊至主机内存（保留 2~3s 秒切）…",
                                0.02,
                                0,
                            )
                            parked_ok, _ = self._diffusers.park()
                            if not parked_ok:
                                self._diffusers.close()
                    else:
                        notify("正在关闭 Diffusers 隔离进程以 100% 归还显存给 Tela…", 0.02, 0)
                        self._diffusers.close()
                metrics = self._tela.generate(
                    recipe,
                    size,
                    str(rec.payload["prompt"]),
                    int(rec.payload["seed"]),
                    output,
                    rec.cancel_event,
                    notify,
                    owner_id=rec.owner_id,
                    duration_sec=duration_sec,
                    generate_audio=generate_audio,
                    steps=int(steps_override) if steps_override is not None else None,
                    variation_seed=rec.payload.get("variation_seed"),
                    variation_strength=int(rec.payload.get("variation_strength", 0)),
                    reference_paths=ref_paths,
                    reference_video_paths=ref_video_paths,
                    reference_audio_paths=ref_audio_paths,
                    first_frame_path=Path(first_frame_raw) if first_frame_raw else None,
                    last_frame_path=Path(last_frame_raw) if last_frame_raw else None,
                    audio_mode=audio_mode_raw,
                    video_mode=eff_vmode,
                    remake_pins=str(remake_pins_raw) if remake_pins_raw else None,
                    edit_opts=edit_opts or None,
                )
        except InterruptedError:
            if not rec.cancel_event.is_set():
                raise
            self._finish_single_job(rec, [])
            return
        base_outputs = [output]
        if not image and output.is_file():
            thumb_path = rec.output_dir / "thumb.webp"
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    frame_png = Path(tmp_dir) / "cover.png"
                    extract_video_frame(output, frame_png, position="first", allow_mock=False)
                    with Image.open(frame_png) as frame_img:
                        save_thumbnail_webp(frame_img.convert("RGB"), thumb_path)
                if thumb_path.is_file():
                    base_outputs.append(thumb_path)
            except Exception as exc:
                logger.debug("生成视频封面缩略图失败（job=%s）：%s", rec.job_id[:8], exc)
        with self._lock:
            rec.metrics = metrics
            self._backbone_last_used[recipe_affinity(recipe).backbone] = time.monotonic()
            self._hotness_probe.invalidate()
            obs_load = float(metrics.get("load_s") or 0.0) + float(
                metrics.get("reconfigure_s") or 0.0
            )
            obs_elapsed = float(metrics.get("elapsed_s") or 0.0)
            self._estimator.record_observation(
                transition=rec.planned_transition,
                recipe=recipe,
                payload=rec.payload,
                load_s=obs_load,
                elapsed_s=obs_elapsed,
            )
        logger.info(
            "Tela [%s] 会话第 %s 条 · 装载/切参 %ss · 生成 %ss · 阶段 %s · 诊断 %s",
            rec.job_id[:8],
            metrics.get("session_run"),
            metrics.get("load_s"),
            metrics.get("elapsed_s"),
            metrics.get("stage_wall_s"),
            metrics.get("diagnostics", []),
        )
        if (
            want_matting
            and output.is_file()
            and not rec.cancel_event.is_set()
            and not _png_has_transparency(output)
            and self._handoff_async_matting(rec, base_outputs, output, matting_model)
        ):
            return
        final_outputs = _maybe_run_matting(metrics, base_outputs)
        with self._lock:
            rec.metrics = metrics
        self._finish_single_job(rec, final_outputs)

    def _run_warm_park(
        self,
        slot_id: str,
        label: str,
        recipe: VideoRecipe | ImageRecipe,
        video_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None,
    ) -> None:
        def _notify(
            msg: str,
            fraction: float | None,
            _step: int | None,
            _preview: str | None,
        ) -> None:
            with self._lock:
                if self._warm_park_status is not None and self._warm_park_status.get("active"):
                    prog = (
                        max(0.05, min(0.95, float(fraction)))
                        if fraction is not None
                        else self._warm_park_status.get("progress")
                    )
                    self._warm_park_status = {
                        **self._warm_park_status,
                        "progress": prog,
                        "current_file": msg[:80],
                        "message": f"正在热停泊 {label}：{msg}",
                    }

        try:
            if is_diffusers_model(recipe.model):
                res = self._diffusers.warm_park(
                    recipe,
                    self._warm_park_cancel,
                    lambda msg, frac, _step: _notify(msg, frac, None, None),
                )
            else:
                res = self._tela.warm_park(
                    recipe,
                    self._warm_park_cancel,
                    _notify,
                    video_mode=video_mode,
                )
            with self._lock:
                total_s = res.get("total_s", 0.0)
                is_diff_slot = is_diffusers_model(recipe.model)
                if res.get("kept_in_vram"):
                    done_msg = (
                        f"{label} 已双热预载入显存（原模型保留在内存热停泊，"
                        f"耗时 {total_s}s，双向 3～6s 秒切）"
                    )
                elif is_diff_slot:
                    done_msg = f"{label} 已热停泊入主机内存池（耗时 {total_s}s，切换约 2～3s）"
                else:
                    done_msg = f"{label} 已热停泊入内存池（耗时 {total_s}s，切换约 6s）"
                self._warm_park_status = {
                    "active": False,
                    "source": "manual",
                    "model_id": slot_id,
                    "model_label": label,
                    "current_file": None,
                    "files_done": 1,
                    "files_total": 1,
                    "bytes_done": 0,
                    "bytes_total": 0,
                    "progress": 1.0,
                    "speed_mib_s": None,
                    "message": done_msg,
                    "last_error": None,
                }
            logger.info("空闲热停泊预载完成：%s（%s）", label, res)
        except InterruptedError:
            with self._lock:
                self._warm_park_status = {
                    "active": False,
                    "source": "manual",
                    "model_id": slot_id,
                    "model_label": label,
                    "current_file": None,
                    "files_done": 0,
                    "files_total": 1,
                    "bytes_done": 0,
                    "bytes_total": 0,
                    "progress": 0.0,
                    "speed_mib_s": None,
                    "message": f"已中断 {label} 热停泊预载",
                    "last_error": None,
                }
        except Exception as exc:
            logger.warning("空闲热停泊预载失败（%s）：%s", label, exc)
            with self._lock:
                self._warm_park_status = {
                    "active": False,
                    "source": "manual",
                    "model_id": slot_id,
                    "model_label": label,
                    "current_file": None,
                    "files_done": 0,
                    "files_total": 1,
                    "bytes_done": 0,
                    "bytes_total": 0,
                    "progress": 0.0,
                    "speed_mib_s": None,
                    "message": f"热停泊 {label} 失败：{exc}",
                    "last_error": str(exc),
                }

    def _worker_loop(self) -> None:
        while True:
            warm_req: (
                tuple[
                    str,
                    str,
                    VideoRecipe | ImageRecipe,
                    Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None,
                ]
                | None
            ) = None
            with self._lock:
                while (
                    not self._pending_ids
                    and self._warm_park_req is None
                    and not self._stop_event.is_set()
                ):
                    self._tela.expire()
                    self._diffusers.expire()
                    self._cond.wait(timeout=0.2)
                if self._stop_event.is_set():
                    self._diffusers.close()
                    self._tela.close()
                    return
                if not self._pending_ids and self._warm_park_req is not None:
                    warm_req = self._warm_park_req
                    self._warm_park_req = None
                    self._warm_park_active = True
                    rec = None
                else:
                    rec = self._pick_next_job_locked()
                    if rec is None:
                        continue

            if warm_req is not None:
                try:
                    self._run_warm_park(*warm_req)
                finally:
                    with self._lock:
                        self._warm_park_active = False
                        self._cond.notify_all()
                continue

            assert rec is not None
            with self._lock:
                rec.status = JobStatus.RUNNING
                rec.stage = JobStage.TELA
                if rec.started_at is None:
                    rec.started_at = datetime.now(UTC)
                rec.message = "准备 Tela 生成"
                estimates, _ = self._simulate_queue_locked()
                self._publish_locked(self._build_snapshot_locked(rec, estimates=estimates))
                self._broadcast_queued_snapshots_locked(force=True)
                self._publish_inference_activity(rec)
                if self._activity is not None:
                    self._activity.record_event(
                        level=ActivityEventLevel.INFO,
                        phase=ActivityPhase.INFERENCING,
                        feature_id=rec.feature_id,
                        job_id=rec.job_id,
                        message=f"开始执行任务 {rec.job_id[:8]}（{rec.display_name}）",
                    )

            try:
                if rec.tela_recipe is not None:
                    self._run_tela(rec, rec.tela_recipe)
            except Exception as exc:
                logger.exception("任务 %s（%s）执行失败", rec.job_id[:8], rec.feature_id.value)
                with self._lock:
                    rec.status = JobStatus.FAILED
                    rec.stage = JobStage.FAILED
                    rec.error = f"{type(exc).__name__}: {exc}"
                    rec.message = "执行失败"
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
                if exc.__traceback__ is not None:
                    with contextlib.suppress(Exception):
                        traceback.clear_frames(exc.__traceback__)
                gc.collect()
            finally:
                with self._lock:
                    self._running_job_id = None
                    if self._activity is not None:
                        self._activity.clear_inference()
                    self._cond.notify_all()
                self.cleanup_outputs()
