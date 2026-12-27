from __future__ import annotations

import gc
import importlib
import inspect
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    ComponentKind,
    FeatureId,
    FeatureModality,
    QualityPreset,
    QuantMode,
    StorageTier,
    estimate_peak_activation_vram,
)
from h3_combo.config import AppSettings, HardwareProfile
from h3_combo.scheduler.activity import (
    ActivityEventLevel,
    ActivityPhase,
    ServerActivityTracker,
)
from h3_combo.scheduler.budget import (
    BudgetCalculation,
    DryRunResult,
    FeatureLifecycleState,
    ResourceBudgetCalculator,
)
from h3_combo.scheduler.errors import (
    BudgetExceededError,
    FeatureBusyError,
    FeatureDrainingError,
    LoadCancelledError,
)


@dataclass
class ComponentRuntimeEntry:
    """单个已加载组件的运行时句柄与存储状态记录。"""

    component_id: ComponentId
    tier: StorageTier
    quant_mode: QuantMode
    loaded_at: float
    last_used_at: float
    pinned: bool
    handle: Any | None = None


class FeatureRuntimeInfo(BaseModel):
    """单个功能的运行时生命周期状态与排队压力快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: FeatureId = Field(description="功能 ID。")
    display_name: str = Field(description="功能中文展示名称。")
    modality: FeatureModality = Field(description="所属模态（image / video / utility）。")
    state: FeatureLifecycleState = Field(
        description="当前状态（UNLOADED / LOADING / LOADED_RAM / LOADED_VRAM / DRAINING）。"
    )
    primary_component: ComponentId = Field(description="核心主干组件 ID。")
    primary_tier: StorageTier = Field(description="核心主干组件当前所在存储层级。")
    pending_jobs: int = Field(description="当前排队等待执行的任务数。")
    running_jobs: int = Field(description="当前正在 GPU 上执行的任务数。")
    last_used_at: datetime | None = Field(default=None, description="最近一次使用时间（UTC）。")
    idle_seconds: float | None = Field(
        default=None, description="距上次使用已经过的空闲秒数（用于 LRU 智能淘汰排序）。"
    )
    ephemeral: bool = Field(description="是否为用完即焚低频功能。")
    supports_editing: bool = Field(description="是否支持编辑能力。")


class BudgetSnapshot(BaseModel):
    """完整的实时显存/内存预算条与全部功能状态快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    budget: BudgetCalculation = Field(description="去重后的显存/内存预算计算结果。")
    features: tuple[FeatureRuntimeInfo, ...] = Field(
        description="全部 H3 功能的生命周期与队列状态。"
    )


class UnloadResult(BaseModel):
    """请求卸载功能后的返回结果（立即释放或进入排空等待状态）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: FeatureId = Field(description="目标功能 ID。")
    state: FeatureLifecycleState = Field(description="操作后的状态（UNLOADED 或 DRAINING）。")
    remaining_jobs: int = Field(description="尚未执行完毕的存量任务数（0 表示已立即卸载）。")
    released_components: tuple[ComponentId, ...] = Field(
        description="本次立即释放的底层组件 ID 列表。"
    )
    message: str = Field(description="操作结果中文说明。")


ComponentLoaderFn = Callable[[ComponentId, StorageTier, QuantMode], Any]
ComponentMoverFn = Callable[[ComponentId, Any, StorageTier], Any]
ComponentUnloaderFn = Callable[[ComponentId, Any], None]


def _default_release_cuda_cache() -> None:
    """回收 Python 引用并清空 CUDA 显存分配缓存。"""
    gc.collect()
    try:
        torch_mod = importlib.import_module("torch")
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except ImportError:
        pass


def _default_noop_loader(
    component_id: ComponentId, tier: StorageTier, quant_mode: QuantMode
) -> dict[str, str]:
    return {
        "component_id": component_id.value,
        "tier": tier.value,
        "quant_mode": quant_mode.value,
        "kind": "placeholder",
    }


def _default_noop_mover(component_id: ComponentId, handle: Any, target_tier: StorageTier) -> Any:
    if isinstance(handle, dict):
        return {**handle, "tier": target_tier.value}
    return handle


def _default_noop_unloader(component_id: ComponentId, handle: Any) -> None:
    del component_id, handle


class ModelManager:
    """三级状态池（活跃显存 VRAM / 热待命内存 RAM / 未加载磁盘）模型生命周期管理器。"""

    def __init__(
        self,
        hardware: HardwareProfile,
        settings: AppSettings,
        *,
        loader: ComponentLoaderFn | None = None,
        mover: ComponentMoverFn | None = None,
        unloader: ComponentUnloaderFn | None = None,
        activity: ServerActivityTracker | None = None,
    ) -> None:
        self.hardware = hardware
        self.settings = settings
        self.lock = threading.RLock()
        self.calculator = ResourceBudgetCalculator(
            max_vram_gb=hardware.usable_vram_gb,
            max_ram_gb=hardware.usable_ram_gb,
        )
        self._loader: ComponentLoaderFn = loader or _default_noop_loader
        self._mover: ComponentMoverFn = mover or _default_noop_mover
        self._unloader: ComponentUnloaderFn = unloader or _default_noop_unloader
        self._activity = activity

        self._feature_states: dict[FeatureId, FeatureLifecycleState] = {
            fid: FeatureLifecycleState.UNLOADED for fid in FeatureId
        }
        self._components: dict[ComponentId, ComponentRuntimeEntry] = {}
        # 异步 LOADING 期间的预留层级/量化、取消信号与回滚状态记录
        self._reserved_tiers: dict[ComponentId, StorageTier] = {}
        self._reserved_quants: dict[ComponentId, QuantMode] = {}
        self._pre_loading_states: dict[FeatureId, FeatureLifecycleState] = {}
        self._load_cancel_events: dict[FeatureId, threading.Event] = {}
        # 记录每个功能的最近一次使用时间（单调时钟 + UTC 时间），用于 LRU 智能淘汰
        self._feature_last_used_mono: dict[FeatureId, float] = {}
        self._feature_last_used_utc: dict[FeatureId, datetime] = {}

    def touch_feature_used(self, feature_id: FeatureId) -> None:
        """刷新指定功能及其依赖组件的最近使用时间戳（LRU 排序依据）。"""
        with self.lock:
            now_mono = time.monotonic()
            now_utc = datetime.now(UTC)
            self._feature_last_used_mono[feature_id] = now_mono
            self._feature_last_used_utc[feature_id] = now_utc
            for dep in FEATURES[feature_id].dependencies:
                if dep in self._components:
                    self._components[dep].last_used_at = now_mono

    def get_feature_last_used(self, feature_id: FeatureId) -> tuple[float | None, datetime | None]:
        """获取指定功能的最近使用单调时钟与 UTC 时间。"""
        with self.lock:
            return (
                self._feature_last_used_mono.get(feature_id),
                self._feature_last_used_utc.get(feature_id),
            )

    def _active_feature_set_locked(self) -> set[FeatureId]:
        return {
            fid for fid, st in self._feature_states.items() if st != FeatureLifecycleState.UNLOADED
        }

    def _current_tiers_locked(self) -> dict[ComponentId, StorageTier]:
        merged = dict(self._reserved_tiers)
        for cid, entry in self._components.items():
            merged[cid] = entry.tier
        return merged

    def _current_quants_locked(self) -> dict[ComponentId, QuantMode]:
        merged = dict(self._reserved_quants)
        for cid, entry in self._components.items():
            merged[cid] = entry.quant_mode
        return merged

    def _extra_pinned_locked(self) -> set[ComponentId]:
        return {cid for cid, entry in self._components.items() if entry.pinned}

    def _refresh_feature_tiers_locked(self) -> None:
        """同步非排空、非加载态功能的状态与主干组件的实际存储层级。"""
        for fid, state in list(self._feature_states.items()):
            if state in (
                FeatureLifecycleState.UNLOADED,
                FeatureLifecycleState.LOADING,
                FeatureLifecycleState.DRAINING,
            ):
                continue
            primary = FEATURES[fid].primary_component
            entry = self._components.get(primary)
            if entry is None:
                self._feature_states[fid] = FeatureLifecycleState.UNLOADED
            elif entry.tier in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM):
                self._feature_states[fid] = FeatureLifecycleState.LOADED_VRAM
            else:
                self._feature_states[fid] = FeatureLifecycleState.LOADED_RAM

    def get_feature_state(self, feature_id: FeatureId) -> FeatureLifecycleState:
        with self.lock:
            return self._feature_states[feature_id]

    def get_feature_info(
        self,
        feature_id: FeatureId,
        *,
        pending_jobs: int = 0,
        running_jobs: int = 0,
    ) -> FeatureRuntimeInfo:
        with self.lock:
            spec = FEATURES[feature_id]
            entry = self._components.get(spec.primary_component)
            if entry is not None:
                primary_tier = entry.tier
            elif spec.primary_component in self._reserved_tiers:
                primary_tier = self._reserved_tiers[spec.primary_component]
            else:
                primary_tier = StorageTier.DISK
            last_mono = self._feature_last_used_mono.get(feature_id)
            last_utc = self._feature_last_used_utc.get(feature_id)
            idle_sec = (
                round(max(time.monotonic() - last_mono, 0.0), 1) if last_mono is not None else None
            )
            return FeatureRuntimeInfo(
                feature_id=feature_id,
                display_name=spec.display_name,
                modality=spec.modality,
                state=self._feature_states[feature_id],
                primary_component=spec.primary_component,
                primary_tier=primary_tier,
                pending_jobs=pending_jobs,
                running_jobs=running_jobs,
                last_used_at=last_utc,
                idle_seconds=idle_sec,
                ephemeral=spec.ephemeral,
                supports_editing=spec.supports_editing,
            )

    def is_feature_loaded(self, feature_id: FeatureId) -> bool:
        with self.lock:
            return self._feature_states[feature_id] in (
                FeatureLifecycleState.LOADED_RAM,
                FeatureLifecycleState.LOADED_VRAM,
            )

    def is_feature_primary_in_vram(self, feature_id: FeatureId) -> bool:
        """判断指定功能的主干去噪模型当前是否驻留在显存（含异步换页窗口）中。"""
        with self.lock:
            state = self._feature_states[feature_id]
            if state in (FeatureLifecycleState.UNLOADED, FeatureLifecycleState.LOADING):
                return False
            primary = FEATURES[feature_id].primary_component
            entry = self._components.get(primary)
            if entry is None:
                return False
            return entry.tier in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM)

    def get_component_entry(self, component_id: ComponentId) -> ComponentRuntimeEntry | None:
        with self.lock:
            return self._components.get(component_id)

    def set_quality_context(self, quality_preset: QualityPreset, video_duration_sec: float) -> None:
        with self.lock:
            self.calculator.quality_preset = quality_preset
            self.calculator.video_duration_sec = video_duration_sec

    def dry_run_load(
        self,
        feature_id: FeatureId,
        *,
        target_tier: StorageTier | None = None,
        quant_mode: QuantMode | None = None,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> DryRunResult:
        with self.lock:
            return self.calculator.dry_run_load(
                current_features=self._active_feature_set_locked(),
                feature_id=feature_id,
                current_tiers=self._current_tiers_locked(),
                current_quants=self._current_quants_locked(),
                extra_pinned_components=self._extra_pinned_locked(),
                target_tier=target_tier,
                quant_mode=quant_mode,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
            )

    def _evict_unreferenced_ram_lru_locked(self) -> list[ComponentId]:
        """按 LRU 顺序淘汰无功能引用且非 Pinned 的内存热缓存组件。"""
        referenced: set[ComponentId] = set()
        for fid in self._active_feature_set_locked():
            referenced.update(FEATURES[fid].dependencies)

        evictable = [
            entry
            for cid, entry in self._components.items()
            if cid not in referenced and not entry.pinned
        ]
        evictable.sort(key=lambda e: e.last_used_at)

        released: list[ComponentId] = []
        for entry in evictable:
            self._unloader(entry.component_id, entry.handle)
            del self._components[entry.component_id]
            released.append(entry.component_id)
        if released:
            _default_release_cuda_cache()
        return released

    def _validate_load_budget_locked(
        self,
        feature_id: FeatureId,
        *,
        target_tier: StorageTier | None,
        quant_mode: QuantMode | None,
        quality_preset: QualityPreset | None,
        video_duration_sec: float | None,
    ) -> None:
        if self._feature_states[feature_id] == FeatureLifecycleState.DRAINING:
            raise FeatureDrainingError(feature_id, remaining_jobs=1)

        if target_tier == StorageTier.DISK:
            msg = "加载功能时 target_tier 不能设为 DISK。"
            raise ValueError(msg)

        dry = self.calculator.dry_run_load(
            current_features=self._active_feature_set_locked(),
            feature_id=feature_id,
            current_tiers=self._current_tiers_locked(),
            current_quants=self._current_quants_locked(),
            extra_pinned_components=self._extra_pinned_locked(),
            target_tier=target_tier,
            quant_mode=quant_mode,
            quality_preset=quality_preset,
            video_duration_sec=video_duration_sec,
        )

        if not dry.allowed and dry.projected.ram_overflow_gb > 0:
            self._evict_unreferenced_ram_lru_locked()
            dry = self.calculator.dry_run_load(
                current_features=self._active_feature_set_locked(),
                feature_id=feature_id,
                current_tiers=self._current_tiers_locked(),
                current_quants=self._current_quants_locked(),
                extra_pinned_components=self._extra_pinned_locked(),
                target_tier=target_tier,
                quant_mode=quant_mode,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
            )

        if not dry.allowed:
            raise BudgetExceededError(
                dry.reason,
                vram_required_gb=dry.projected.total_vram_gb,
                vram_limit_gb=dry.projected.vram_limit_gb,
                ram_required_gb=dry.projected.static_ram_gb,
                ram_limit_gb=dry.projected.ram_limit_gb,
                suggestions=dry.projected.suggestions,
            )

    def reserve_feature_loading(
        self,
        feature_id: FeatureId,
        *,
        target_tier: StorageTier | None = None,
        quant_mode: QuantMode | None = None,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> FeatureRuntimeInfo:
        """原子校验预算并预留 LOADING 状态，供后台异步加载线程接管。"""
        with self.lock:
            self._validate_load_budget_locked(
                feature_id,
                target_tier=target_tier,
                quant_mode=quant_mode,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
            )
            self._pre_loading_states[feature_id] = self._feature_states[feature_id]
            self._feature_states[feature_id] = FeatureLifecycleState.LOADING
            self._load_cancel_events[feature_id] = threading.Event()

            feat_spec = FEATURES[feature_id]
            for comp_id in feat_spec.dependencies:
                comp_spec = COMPONENTS[comp_id]
                desired_tier = (
                    target_tier
                    if (comp_id == feat_spec.primary_component and target_tier is not None)
                    else comp_spec.default_tier
                )
                desired_quant = (
                    quant_mode
                    if (comp_id == feat_spec.primary_component and quant_mode is not None)
                    else comp_spec.default_quant
                )
                if comp_id not in self._components:
                    self._reserved_tiers[comp_id] = desired_tier
                    self._reserved_quants[comp_id] = desired_quant
                elif comp_id == feat_spec.primary_component and target_tier is not None:
                    self._reserved_tiers[comp_id] = target_tier
            return self.get_feature_info(feature_id)

    def cancel_feature_loading(self, feature_id: FeatureId) -> bool:
        """立即中止正在后台 LOADING 的功能，触发下载取消信号并回滚释放预留显存/内存。"""
        with self.lock:
            if self._feature_states[feature_id] != FeatureLifecycleState.LOADING:
                return False
            cancel_evt = self._load_cancel_events.get(feature_id)
            if cancel_evt is not None:
                cancel_evt.set()
            self.rollback_feature_loading(feature_id)
            if self._activity is not None:
                self._activity.record_event(
                    level=ActivityEventLevel.INFO,
                    phase=ActivityPhase.UNLOADING,
                    feature_id=feature_id,
                    message=(
                        f"已中止加载中的【{FEATURES[feature_id].display_name}】并释放预留空间"
                    ),
                )
            return True

    def _invoke_loader(
        self,
        comp_id: ComponentId,
        tier: StorageTier,
        quant: QuantMode,
        cancel_event: threading.Event | None,
    ) -> Any:
        try:
            params = inspect.signature(self._loader).parameters
            if "stop_event" in params:
                return self._loader(comp_id, tier, quant, stop_event=cancel_event)  # type: ignore[call-arg]
        except (TypeError, ValueError):
            pass
        return self._loader(comp_id, tier, quant)

    def complete_reserved_load(
        self,
        feature_id: FeatureId,
        *,
        target_tier: StorageTier | None = None,
        quant_mode: QuantMode | None = None,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
        queued_loads: tuple[FeatureId, ...] = (),
    ) -> FeatureRuntimeInfo:
        """在锁外执行耗时的权重下载与载入，避免阻塞其他显存模型的推理与查询。"""
        del quality_preset, video_duration_sec
        feat_spec = FEATURES[feature_id]
        deps = feat_spec.dependencies
        total_deps = max(len(deps), 1)
        with self.lock:
            cancel_event = self._load_cancel_events.get(feature_id)

        def _is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        for idx, comp_id in enumerate(deps):
            if _is_cancelled():
                raise LoadCancelledError(feature_id)

            comp_spec = COMPONENTS[comp_id]
            desired_tier = (
                target_tier
                if (comp_id == feat_spec.primary_component and target_tier is not None)
                else comp_spec.default_tier
            )
            desired_quant = (
                quant_mode
                if (comp_id == feat_spec.primary_component and quant_mode is not None)
                else comp_spec.default_quant
            )

            with self.lock:
                existing = self._components.get(comp_id)

            if existing is None:
                if self._activity is not None:
                    self._activity.update_loader(
                        phase=ActivityPhase.LOADING,
                        feature_id=feature_id,
                        component_id=comp_id,
                        component_name=comp_spec.display_name,
                        target_tier=desired_tier,
                        queued_loads=queued_loads,
                        progress=round(idx / total_deps, 4),
                        message=(
                            f"正在载入权重（{idx + 1}/{total_deps}）："
                            f"{comp_spec.display_name} -> {desired_tier.value}"
                        ),
                    )
                # 耗时下载/量化/载入不持全局锁，允许 GPU 继续推理其他已加载模型
                try:
                    handle = self._invoke_loader(comp_id, desired_tier, desired_quant, cancel_event)
                except Exception:
                    if _is_cancelled():
                        raise LoadCancelledError(feature_id) from None
                    raise
                if _is_cancelled():
                    self._unloader(comp_id, handle)
                    _default_release_cuda_cache()
                    raise LoadCancelledError(feature_id)

                now = time.monotonic()
                with self.lock:
                    if _is_cancelled() or (
                        self._feature_states[feature_id] != FeatureLifecycleState.LOADING
                    ):
                        self._unloader(comp_id, handle)
                        _default_release_cuda_cache()
                        raise LoadCancelledError(feature_id)
                    self._components[comp_id] = ComponentRuntimeEntry(
                        component_id=comp_id,
                        tier=desired_tier,
                        quant_mode=desired_quant,
                        loaded_at=now,
                        last_used_at=now,
                        pinned=comp_spec.pinned,
                        handle=handle,
                    )
                    self._reserved_tiers.pop(comp_id, None)
                    self._reserved_quants.pop(comp_id, None)
            else:
                with self.lock:
                    existing.last_used_at = time.monotonic()
                    need_move = (
                        comp_id == feat_spec.primary_component
                        and target_tier is not None
                        and existing.tier != target_tier
                    )
                if need_move and target_tier is not None:
                    if self._activity is not None:
                        self._activity.update_loader(
                            phase=ActivityPhase.MOVING,
                            feature_id=feature_id,
                            component_id=comp_id,
                            component_name=comp_spec.display_name,
                            target_tier=target_tier,
                            queued_loads=queued_loads,
                            progress=round((idx + 0.5) / total_deps, 4),
                            message=(
                                f"正在迁移权重：{comp_spec.display_name} -> {target_tier.value}"
                            ),
                        )
                    moved_handle = self._mover(comp_id, existing.handle, target_tier)
                    with self.lock:
                        existing.handle = moved_handle
                        existing.tier = target_tier
                        self._reserved_tiers.pop(comp_id, None)
                        if target_tier == StorageTier.RAM:
                            _default_release_cuda_cache()

        with self.lock:
            if _is_cancelled() or self._feature_states[feature_id] != FeatureLifecycleState.LOADING:
                raise LoadCancelledError(feature_id)
            self._pre_loading_states.pop(feature_id, None)
            self._load_cancel_events.pop(feature_id, None)
            primary_entry = self._components[feat_spec.primary_component]
            if primary_entry.tier in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM):
                self._feature_states[feature_id] = FeatureLifecycleState.LOADED_VRAM
            else:
                self._feature_states[feature_id] = FeatureLifecycleState.LOADED_RAM
            self.touch_feature_used(feature_id)
            self._refresh_feature_tiers_locked()
            return self.get_feature_info(feature_id)

    def rollback_feature_loading(self, feature_id: FeatureId) -> None:
        """异步加载失败或被中止时自动回滚至 UNLOADED，并清理无引用组件与预留项。"""
        with self.lock:
            self._pre_loading_states.pop(feature_id, None)
            self._feature_states[feature_id] = FeatureLifecycleState.UNLOADED

            remaining_features = self._active_feature_set_locked()
            still_needed: set[ComponentId] = set()
            for fid in remaining_features:
                still_needed.update(FEATURES[fid].dependencies)

            for comp_id in list(self._reserved_tiers.keys()):
                if comp_id not in still_needed:
                    self._reserved_tiers.pop(comp_id, None)
                    self._reserved_quants.pop(comp_id, None)

            released_any = False
            for comp_id in list(self._components.keys()):
                if comp_id in still_needed:
                    continue
                entry = self._components[comp_id]
                if entry.pinned:
                    continue
                self._unloader(comp_id, entry.handle)
                del self._components[comp_id]
                released_any = True

            if released_any:
                _default_release_cuda_cache()
            self._refresh_feature_tiers_locked()

    def load_feature(
        self,
        feature_id: FeatureId,
        *,
        target_tier: StorageTier | None = None,
        quant_mode: QuantMode | None = None,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> FeatureRuntimeInfo:
        """同步加载功能（供单元测试与脚本调用；HTTP 接口走 AsyncModelLoader 异步路径）。"""
        self.reserve_feature_loading(
            feature_id,
            target_tier=target_tier,
            quant_mode=quant_mode,
            quality_preset=quality_preset,
            video_duration_sec=video_duration_sec,
        )
        try:
            return self.complete_reserved_load(
                feature_id,
                target_tier=target_tier,
                quant_mode=quant_mode,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
            )
        except Exception:
            self.rollback_feature_loading(feature_id)
            raise

    def set_component_tier(
        self,
        component_id: ComponentId,
        target_tier: StorageTier,
        *,
        busy_components: set[ComponentId] | None = None,
    ) -> ComponentRuntimeEntry:
        """手动将已加载且空闲的组件在 VRAM、RAM（热待命）与 OFFLOAD_STREAM 间迁移。"""
        with self.lock:
            if target_tier == StorageTier.DISK:
                msg = "如需彻底卸载释放到磁盘，请调用功能卸载接口。"
                raise ValueError(msg)

            if busy_components and component_id in busy_components:
                raise FeatureBusyError(component_id)

            entry = self._components.get(component_id)
            if entry is None:
                msg = f"组件 '{component_id.value}' 当前未加载。"
                raise ValueError(msg)

            if entry.tier == target_tier:
                return entry

            next_tiers = self._current_tiers_locked()
            next_tiers[component_id] = target_tier
            projected = self.calculator.calculate(
                self._active_feature_set_locked(),
                tier_overrides=next_tiers,
                quant_overrides=self._current_quants_locked(),
                extra_pinned_components=self._extra_pinned_locked(),
            )
            if not projected.fits:
                raise BudgetExceededError(
                    f"无法将 '{component_id.value}' 迁移到 {target_tier.value}："
                    f"显存 {projected.total_vram_gb:.1f}/{projected.vram_limit_gb:.1f} GB，"
                    f"内存 {projected.static_ram_gb:.1f}/{projected.ram_limit_gb:.1f} GB。",
                    vram_required_gb=projected.total_vram_gb,
                    vram_limit_gb=projected.vram_limit_gb,
                    ram_required_gb=projected.static_ram_gb,
                    ram_limit_gb=projected.ram_limit_gb,
                    suggestions=projected.suggestions,
                )

            spec = COMPONENTS[component_id]
            if self._activity is not None:
                self._activity.update_loader(
                    phase=ActivityPhase.MOVING,
                    component_id=component_id,
                    component_name=spec.display_name,
                    target_tier=target_tier,
                    progress=0.5,
                    message=f"正在迁移权重：{spec.display_name} -> {target_tier.value}",
                )
            try:
                entry.handle = self._mover(component_id, entry.handle, target_tier)
                entry.tier = target_tier
                entry.last_used_at = time.monotonic()
                if target_tier == StorageTier.RAM:
                    _default_release_cuda_cache()
                self._refresh_feature_tiers_locked()
            finally:
                if self._activity is not None:
                    self._activity.clear_loader()
            if self._activity is not None:
                self._activity.record_event(
                    level=ActivityEventLevel.INFO,
                    phase=ActivityPhase.MOVING,
                    component_id=component_id,
                    message=f"已迁移权重：{spec.display_name} -> {target_tier.value}",
                )
            return entry

    def promote_feature_for_execution(
        self,
        feature_id: FeatureId,
        *,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> StorageTier:
        """任务执行前确保主干模型就绪在显存（必要时自动将空闲底模降级到热待命内存）。"""
        with self.lock:
            feat_spec = FEATURES[feature_id]
            primary_id = feat_spec.primary_component
            entry = self._components.get(primary_id)
            if entry is None:
                msg = f"主干组件 '{primary_id.value}' 尚未加载。"
                raise RuntimeError(msg)

            now = time.monotonic()
            self.touch_feature_used(feature_id)

            if entry.tier in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM):
                return entry.tier

            q_preset = quality_preset or self.calculator.quality_preset
            dur_sec = (
                video_duration_sec
                if video_duration_sec is not None
                else self.calculator.video_duration_sec
            )
            needed_act = estimate_peak_activation_vram(feature_id, q_preset, dur_sec)

            desired_tier = StorageTier.VRAM
            trial_tiers = self._current_tiers_locked()
            trial_tiers[primary_id] = StorageTier.VRAM

            projected = self.calculator.calculate(
                self._active_feature_set_locked(),
                tier_overrides=trial_tiers,
                quant_overrides=self._current_quants_locked(),
                extra_pinned_components=self._extra_pinned_locked(),
                quality_preset=q_preset,
                video_duration_sec=dur_sec,
            )

            if projected.vram_overflow_gb > 0:
                demote_candidates = [
                    other
                    for cid, other in self._components.items()
                    if cid != primary_id
                    and other.tier in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM)
                    and COMPONENTS[cid].kind in (ComponentKind.DIT_IMAGE, ComponentKind.DIT_VIDEO)
                ]
                demote_candidates.sort(key=lambda e: e.last_used_at)
                for other in demote_candidates:
                    other.handle = self._mover(other.component_id, other.handle, StorageTier.RAM)
                    other.tier = StorageTier.RAM
                    trial_tiers[other.component_id] = StorageTier.RAM
                    if self._activity is not None:
                        self._activity.record_event(
                            level=ActivityEventLevel.INFO,
                            phase=ActivityPhase.MOVING,
                            component_id=other.component_id,
                            message=(
                                "显存腾挪：已将空闲底模 "
                                f"{COMPONENTS[other.component_id].display_name} "
                                "降级到内存热待命（RAM）"
                            ),
                        )
                _default_release_cuda_cache()

                projected_after = self.calculator.calculate(
                    self._active_feature_set_locked(),
                    tier_overrides=trial_tiers,
                    quant_overrides=self._current_quants_locked(),
                    extra_pinned_components=self._extra_pinned_locked(),
                    quality_preset=q_preset,
                    video_duration_sec=dur_sec,
                )
                if projected_after.vram_overflow_gb > 0 or (
                    COMPONENTS[primary_id].size_gb_by_quant.get(entry.quant_mode, 0.0) + needed_act
                    > self.calculator.max_vram_gb
                ):
                    desired_tier = StorageTier.OFFLOAD_STREAM

            entry.handle = self._mover(primary_id, entry.handle, desired_tier)
            entry.tier = desired_tier
            entry.last_used_at = now
            self._refresh_feature_tiers_locked()
            if self._activity is not None:
                self._activity.record_event(
                    level=ActivityEventLevel.INFO,
                    phase=ActivityPhase.MOVING,
                    feature_id=feature_id,
                    component_id=primary_id,
                    message=(
                        f"已从内存热待命提升主干 {COMPONENTS[primary_id].display_name} "
                        f"到 {desired_tier.value}"
                    ),
                )
            return desired_tier

    def mark_feature_draining(self, feature_id: FeatureId) -> None:
        with self.lock:
            if self._feature_states[feature_id] not in (
                FeatureLifecycleState.UNLOADED,
                FeatureLifecycleState.LOADING,
            ):
                self._feature_states[feature_id] = FeatureLifecycleState.DRAINING

    def finalize_unload_feature(
        self,
        feature_id: FeatureId,
        *,
        release_pinned: bool = False,
    ) -> tuple[ComponentId, ...]:
        """将功能标记为 UNLOADED，并按组件引用计数安全释放所有无引用组件。"""
        with self.lock:
            self._feature_states[feature_id] = FeatureLifecycleState.UNLOADED
            self._feature_last_used_mono.pop(feature_id, None)
            self._feature_last_used_utc.pop(feature_id, None)
            remaining_features = self._active_feature_set_locked()
            still_needed: set[ComponentId] = set()
            for fid in remaining_features:
                still_needed.update(FEATURES[fid].dependencies)

            released: list[ComponentId] = []
            for comp_id in list(self._components.keys()):
                if comp_id in still_needed:
                    continue
                entry = self._components[comp_id]
                if entry.pinned and not release_pinned:
                    continue
                self._unloader(comp_id, entry.handle)
                del self._components[comp_id]
                released.append(comp_id)

            if released:
                _default_release_cuda_cache()
            self._refresh_feature_tiers_locked()

            if self._activity is not None:
                released_names = ", ".join(c.value for c in released) or "无（共享组件仍被复用）"
                self._activity.record_event(
                    level=ActivityEventLevel.INFO,
                    phase=ActivityPhase.UNLOADING,
                    feature_id=feature_id,
                    message=(
                        f"已卸载 {FEATURES[feature_id].display_name}，"
                        f"释放底层组件：{released_names}"
                    ),
                )
            return tuple(released)

    def demote_all_idle_vram_to_ram(
        self,
        *,
        busy_components: set[ComponentId] | None = None,
    ) -> tuple[tuple[ComponentId, ...], tuple[ComponentId, ...]]:
        """手动一键将所有空闲的显存组件降级至内存热待命（RAM），安全跳过运行中组件。"""
        with self.lock:
            busy = busy_components or set()
            demoted: list[ComponentId] = []
            skipped: list[ComponentId] = []

            for comp_id, entry in list(self._components.items()):
                if entry.tier not in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM):
                    continue
                if comp_id in busy:
                    skipped.append(comp_id)
                    continue
                entry.handle = self._mover(comp_id, entry.handle, StorageTier.RAM)
                entry.tier = StorageTier.RAM
                entry.last_used_at = time.monotonic()
                demoted.append(comp_id)

            if demoted:
                _default_release_cuda_cache()
                self._refresh_feature_tiers_locked()
                if self._activity is not None:
                    self._activity.record_event(
                        level=ActivityEventLevel.INFO,
                        phase=ActivityPhase.MOVING,
                        message=(
                            f"手动释放显存：已将 {len(demoted)} 个空闲组件降级到内存热待命"
                            f"（{', '.join(c.value for c in demoted)}）"
                        ),
                    )
            return tuple(demoted), tuple(skipped)

    def unload_all_idle_features(
        self,
        *,
        pending_by_feature: dict[FeatureId, int],
        running_by_feature: dict[FeatureId, int],
        release_pinned: bool = False,
    ) -> tuple[tuple[FeatureId, ...], tuple[ComponentId, ...], tuple[FeatureId, ...]]:
        """手动一键将所有空闲且无排队任务的功能卸载到硬盘，安全跳过运行/排队/加载中功能。"""
        with self.lock:
            unloaded_features: list[FeatureId] = []
            released_all: list[ComponentId] = []
            skipped_features: list[FeatureId] = []

            for fid in FeatureId:
                state = self._feature_states[fid]
                if state == FeatureLifecycleState.UNLOADED:
                    continue
                has_jobs = (pending_by_feature.get(fid, 0) + running_by_feature.get(fid, 0)) > 0
                if (
                    state in (FeatureLifecycleState.LOADING, FeatureLifecycleState.DRAINING)
                    or has_jobs
                ):
                    skipped_features.append(fid)
                    continue
                released = self.finalize_unload_feature(fid, release_pinned=release_pinned)
                unloaded_features.append(fid)
                for cid in released:
                    if cid not in released_all:
                        released_all.append(cid)

            # 若请求同时释放 Pinned 共享编码器且当前已无活跃功能，清理残余 Pinned 组件
            if release_pinned and not self._active_feature_set_locked():
                for comp_id in list(self._components.keys()):
                    entry = self._components[comp_id]
                    self._unloader(comp_id, entry.handle)
                    del self._components[comp_id]
                    if comp_id not in released_all:
                        released_all.append(comp_id)
                if released_all:
                    _default_release_cuda_cache()

            return tuple(unloaded_features), tuple(released_all), tuple(skipped_features)

    def get_budget_snapshot(
        self,
        *,
        pending_by_feature: dict[FeatureId, int] | None = None,
        running_by_feature: dict[FeatureId, int] | None = None,
    ) -> BudgetSnapshot:
        """生成完整的显存/内存预算快照与功能状态清单。"""
        with self.lock:
            p_map = pending_by_feature or {}
            r_map = running_by_feature or {}
            calc = self.calculator.calculate(
                self._active_feature_set_locked(),
                tier_overrides=self._current_tiers_locked(),
                quant_overrides=self._current_quants_locked(),
                extra_pinned_components=self._extra_pinned_locked(),
            )
            infos = [
                self.get_feature_info(
                    fid,
                    pending_jobs=p_map.get(fid, 0),
                    running_jobs=r_map.get(fid, 0),
                )
                for fid in FeatureId
            ]
            return BudgetSnapshot(budget=calc, features=tuple(infos))
