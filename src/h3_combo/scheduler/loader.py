from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    FeatureId,
    QualityPreset,
    QuantMode,
    StorageTier,
)
from h3_combo.scheduler.activity import (
    ActivityEventLevel,
    ActivityPhase,
    ServerActivityTracker,
)
from h3_combo.scheduler.budget import FeatureLifecycleState
from h3_combo.scheduler.errors import (
    BudgetExceededError,
    FeatureDrainingError,
    LoadCancelledError,
)
from h3_combo.scheduler.manager import FeatureRuntimeInfo, ModelManager
from h3_combo.scheduler.queue import VramPriorityJobQueue
from h3_combo.scheduler.smart_load import SmartActionKind, SmartLoadPlan

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LoadTask:
    feature_id: FeatureId
    target_tier: StorageTier | None
    quant_mode: QuantMode | None
    quality_preset: QualityPreset | None
    video_duration_sec: float | None
    already_reserved: bool = True
    wait_drain_features: tuple[FeatureId, ...] = ()
    demote_components: tuple[ComponentId, ...] = ()


class AsyncModelLoader:
    """后台串行模型加载与智能腾挪调度器：避免下载/排空阻塞 HTTP 与 Cloudflare 100s 超时。"""

    def __init__(
        self,
        manager: ModelManager,
        activity: ServerActivityTracker,
        queue: VramPriorityJobQueue | None = None,
    ) -> None:
        self._manager = manager
        self._activity = activity
        self._job_queue = queue
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._queue: deque[_LoadTask] = deque()
        self._active_feature: FeatureId | None = None

    def attach_queue(self, queue: VramPriorityJobQueue) -> None:
        self._job_queue = queue

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="h3-model-loader",
                daemon=True,
            )
            self._worker.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            self._stop_event.set()
            self._cond.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(timeout=timeout_s)

    def _queued_feature_ids_locked(self) -> tuple[FeatureId, ...]:
        return tuple(t.feature_id for t in self._queue)

    def enqueue_load(
        self,
        feature_id: FeatureId,
        *,
        target_tier: StorageTier | None = None,
        quant_mode: QuantMode | None = None,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> tuple[FeatureRuntimeInfo, bool]:
        """校验预算并异步排队加载模型。

        返回 `(FeatureRuntimeInfo, is_async_loading)`：
        - 若模型已按目标层级就绪，直接返回 `(info, False)`（HTTP 200）；
        - 若需下载/载入/切换，则原子置为 `LOADING` 并入队，返回 `(info, True)`（HTTP 202）。
        """
        with self._lock:
            state = self._manager.get_feature_state(feature_id)
            if state == FeatureLifecycleState.DRAINING:
                raise FeatureDrainingError(feature_id, remaining_jobs=1)

            if state == FeatureLifecycleState.LOADING:
                return self._manager.get_feature_info(feature_id), True

            if state in (FeatureLifecycleState.LOADED_RAM, FeatureLifecycleState.LOADED_VRAM):
                info = self._manager.get_feature_info(feature_id)
                if target_tier is None or info.primary_tier == target_tier:
                    return info, False

            reserved_info = self._manager.reserve_feature_loading(
                feature_id,
                target_tier=target_tier,
                quant_mode=quant_mode,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
            )

            task = _LoadTask(
                feature_id=feature_id,
                target_tier=target_tier,
                quant_mode=quant_mode,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
                already_reserved=True,
            )
            self._queue.append(task)
            spec = FEATURES[feature_id]
            tier_label = target_tier.value if target_tier is not None else "默认层级"
            self._activity.record_event(
                level=ActivityEventLevel.INFO,
                phase=ActivityPhase.LOADING,
                message=f"已加入后台加载队列：{spec.display_name}（目标：{tier_label}）",
                feature_id=feature_id,
                clear_last_error=True,
            )
            if self._active_feature is None:
                self._activity.update_loader(
                    phase=ActivityPhase.LOADING,
                    feature_id=feature_id,
                    target_tier=target_tier,
                    queued_loads=self._queued_feature_ids_locked(),
                    progress=0.0,
                    message=f"准备加载：{spec.display_name}（目标：{tier_label}）",
                )
            self._cond.notify_all()
            return reserved_info, True

    def enqueue_smart_load(
        self,
        plan: SmartLoadPlan,
        queue: VramPriorityJobQueue,
        *,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> tuple[FeatureRuntimeInfo, bool]:
        """执行智能腾挪方案：自动降级旧模型到内存、卸载或排空最久未用模型，再载入目标功能。"""
        if plan.already_ready:
            return self._manager.get_feature_info(plan.target_feature), False

        if not plan.executable:
            raise BudgetExceededError(
                plan.warnings[-1]
                if plan.warnings
                else "硬件显存或内存上限不足，无法执行智能载入。",
                vram_required_gb=plan.after_budget.total_vram_gb,
                vram_limit_gb=plan.after_budget.vram_limit_gb,
                ram_required_gb=plan.after_budget.static_ram_gb,
                ram_limit_gb=plan.after_budget.ram_limit_gb,
                suggestions=plan.after_budget.suggestions,
            )

        with self._lock:
            target = plan.target_feature
            state = self._manager.get_feature_state(target)
            if state == FeatureLifecycleState.DRAINING:
                raise FeatureDrainingError(target, remaining_jobs=1)
            if state == FeatureLifecycleState.LOADING:
                return self._manager.get_feature_info(target), True

            # 1. 先处理需要卸载/排空的功能组（将与目标主干同组的相关旧功能一并按引用计数安全处理）
            wait_drain: list[FeatureId] = []
            demote_components: list[ComponentId] = []

            for act in plan.actions:
                if act.kind in (
                    SmartActionKind.UNLOAD_TO_DISK,
                    SmartActionKind.DRAIN_AND_UNLOAD,
                ):
                    group_fids = [
                        fid
                        for fid in FeatureId
                        if FEATURES[fid].primary_component == act.component_id
                        and self._manager.get_feature_state(fid) != FeatureLifecycleState.UNLOADED
                    ]
                    for gf in group_fids:
                        if self._manager.get_feature_state(gf) == FeatureLifecycleState.LOADING:
                            self._queue = deque(t for t in self._queue if t.feature_id != gf)
                            self._manager.cancel_feature_loading(gf)
                            continue
                        res = queue.request_unload_feature(gf, release_pinned=False)
                        if res.state == FeatureLifecycleState.DRAINING:
                            wait_drain.append(gf)
                elif act.kind == SmartActionKind.DEMOTE_TO_RAM:
                    loading_fids = [
                        fid
                        for fid in FeatureId
                        if FEATURES[fid].primary_component == act.component_id
                        and self._manager.get_feature_state(fid) == FeatureLifecycleState.LOADING
                    ]
                    if loading_fids:
                        for lf in loading_fids:
                            self._queue = deque(t for t in self._queue if t.feature_id != lf)
                            self._manager.cancel_feature_loading(lf)
                    else:
                        demote_components.append(act.component_id)

            # 2. 若无需等待排空，则立刻完成空闲显存底模的 RAM 降级，并原子预留目标 LOADING 状态
            if not wait_drain:
                busy_comps = queue.busy_components()
                remaining_demotes: list[ComponentId] = []
                for cid in demote_components:
                    if cid in busy_comps:
                        remaining_demotes.append(cid)
                    else:
                        entry = self._manager.get_component_entry(cid)
                        if entry is not None and entry.tier != StorageTier.RAM:
                            self._manager.set_component_tier(
                                cid, StorageTier.RAM, busy_components=busy_comps
                            )

                if not remaining_demotes:
                    reserved_info = self._manager.reserve_feature_loading(
                        target,
                        target_tier=plan.resolved_target_tier,
                        quality_preset=quality_preset,
                        video_duration_sec=video_duration_sec,
                    )
                    task = _LoadTask(
                        feature_id=target,
                        target_tier=plan.resolved_target_tier,
                        quant_mode=None,
                        quality_preset=quality_preset,
                        video_duration_sec=video_duration_sec,
                        already_reserved=True,
                    )
                    self._queue.append(task)
                    self._activity.record_event(
                        level=ActivityEventLevel.INFO,
                        phase=ActivityPhase.LOADING,
                        feature_id=target,
                        message=f"智能载入已启动：{plan.summary}",
                        clear_last_error=True,
                    )
                    self._cond.notify_all()
                    return reserved_info, True
                demote_components = remaining_demotes

            # 3. 存在需等待队列排空或等待当前推理结束的组件：交由后台加载线程依次等待并接续加载
            task = _LoadTask(
                feature_id=target,
                target_tier=plan.resolved_target_tier,
                quant_mode=None,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
                already_reserved=False,
                wait_drain_features=tuple(wait_drain),
                demote_components=tuple(demote_components),
            )
            self._queue.append(task)
            self._activity.record_event(
                level=ActivityEventLevel.INFO,
                phase=ActivityPhase.LOADING,
                feature_id=target,
                message=f"智能载入已排队（需等待旧队列排空）：{plan.summary}",
                clear_last_error=True,
            )
            self._cond.notify_all()
            return self._manager.get_feature_info(target), True

    def _wait_for_draining_and_demote(self, task: _LoadTask) -> None:
        """等待排空中的旧功能释放完毕，并等待运行中组件当前 1 条任务结束后安全降级到 RAM。"""
        spec = FEATURES[task.feature_id]
        if task.wait_drain_features:
            names = "、".join(FEATURES[f].display_name for f in task.wait_drain_features)
            while not self._stop_event.is_set():
                still_draining = [
                    f
                    for f in task.wait_drain_features
                    if self._manager.get_feature_state(f) != FeatureLifecycleState.UNLOADED
                ]
                if not still_draining:
                    break
                self._activity.update_loader(
                    phase=ActivityPhase.UNLOADING,
                    feature_id=task.feature_id,
                    target_tier=task.target_tier,
                    progress=0.1,
                    message=f"正在等待【{names}】存量队列排空后再载入【{spec.display_name}】...",
                )
                time.sleep(0.1)

        if not task.demote_components:
            return

        held = set(task.demote_components)
        if self._job_queue is not None:
            # 临时暂停待降级底模的新任务派发（队列不丢失），确保当前跑完后立即搬进 RAM
            self._job_queue.hold_components(held)
        try:
            for cid in task.demote_components:
                if self._stop_event.is_set():
                    return
                if self._job_queue is not None:
                    while (
                        not self._stop_event.is_set() and cid in self._job_queue.busy_components()
                    ):
                        self._activity.update_loader(
                            phase=ActivityPhase.MOVING,
                            feature_id=task.feature_id,
                            component_id=cid,
                            component_name=COMPONENTS[cid].display_name,
                            target_tier=StorageTier.RAM,
                            progress=0.15,
                            message=(
                                f"正在等待【{COMPONENTS[cid].display_name}】当前运行任务安全收尾后"
                                "降级到内存热待命..."
                            ),
                        )
                        time.sleep(0.05)

                entry = self._manager.get_component_entry(cid)
                if entry is not None and entry.tier != StorageTier.RAM:
                    self._activity.update_loader(
                        phase=ActivityPhase.MOVING,
                        feature_id=task.feature_id,
                        component_id=cid,
                        component_name=COMPONENTS[cid].display_name,
                        target_tier=StorageTier.RAM,
                        progress=0.25,
                        message=f"正在将【{COMPONENTS[cid].display_name}】降级到内存热待命...",
                    )
                    busy_now = (
                        self._job_queue.busy_components() if self._job_queue is not None else None
                    )
                    self._manager.set_component_tier(cid, StorageTier.RAM, busy_components=busy_now)
        finally:
            if self._job_queue is not None:
                self._job_queue.release_held_components(held)

    def _worker_loop(self) -> None:
        """串行后台加载线程，逐个执行排空等待、下载与权重载入。"""
        while True:
            with self._lock:
                while not self._queue and not self._stop_event.is_set():
                    self._cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    return
                task = self._queue.popleft()
                self._active_feature = task.feature_id
                queued_after = self._queued_feature_ids_locked()

            spec = FEATURES[task.feature_id]
            reserved_ok = task.already_reserved
            try:
                if task.wait_drain_features or task.demote_components:
                    self._wait_for_draining_and_demote(task)
                    if self._stop_event.is_set():
                        return

                if not reserved_ok:
                    self._manager.reserve_feature_loading(
                        task.feature_id,
                        target_tier=task.target_tier,
                        quant_mode=task.quant_mode,
                        quality_preset=task.quality_preset,
                        video_duration_sec=task.video_duration_sec,
                    )
                    reserved_ok = True

                self._activity.update_loader(
                    phase=ActivityPhase.LOADING,
                    feature_id=task.feature_id,
                    target_tier=task.target_tier,
                    queued_loads=queued_after,
                    progress=0.05,
                    message=f"开始加载 {spec.display_name}...",
                )
                info = self._manager.complete_reserved_load(
                    task.feature_id,
                    target_tier=task.target_tier,
                    quant_mode=task.quant_mode,
                    quality_preset=task.quality_preset,
                    video_duration_sec=task.video_duration_sec,
                    queued_loads=queued_after,
                )
                self._activity.record_event(
                    level=ActivityEventLevel.SUCCESS,
                    phase=ActivityPhase.LOADING,
                    message=(
                        f"加载完成：{spec.display_name} 已就绪"
                        f"（状态：{info.state.value}，主干层级：{info.primary_tier.value}）"
                    ),
                    feature_id=task.feature_id,
                )
            except LoadCancelledError:
                # 已被用户切换模型主动中止，状态和预留空间已在 cancel_feature_loading 中释放
                self._activity.record_event(
                    level=ActivityEventLevel.INFO,
                    phase=ActivityPhase.UNLOADING,
                    message=f"已中止旧模型后台加载：{spec.display_name}",
                    feature_id=task.feature_id,
                )
            except Exception as exc:
                logger.exception("后台加载 %s 失败", spec.display_name)
                if reserved_ok:
                    self._manager.rollback_feature_loading(task.feature_id)
                err_msg = f"加载 {spec.display_name} 失败（已回滚为 UNLOADED）：{exc}"
                self._activity.record_event(
                    level=ActivityEventLevel.ERROR,
                    phase=ActivityPhase.ERROR,
                    message=err_msg,
                    feature_id=task.feature_id,
                    set_last_error=True,
                )
            finally:
                with self._lock:
                    self._active_feature = None
                    if not self._queue:
                        self._activity.clear_loader()
