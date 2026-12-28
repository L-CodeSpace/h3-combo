from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    FeatureId,
    QualityPreset,
    StorageTier,
    get_component_size_gb,
)
from h3_combo.scheduler.budget import BudgetCalculation, FeatureLifecycleState
from h3_combo.scheduler.manager import ModelManager


class SmartActionKind(StrEnum):
    """智能载入规划中的单步资源调度动作类型。"""

    LOAD_TO_VRAM = "LOAD_TO_VRAM"
    LOAD_TO_OFFLOAD = "LOAD_TO_OFFLOAD"
    PROMOTE_TO_VRAM = "PROMOTE_TO_VRAM"
    DEMOTE_TO_RAM = "DEMOTE_TO_RAM"
    UNLOAD_TO_DISK = "UNLOAD_TO_DISK"
    DRAIN_AND_UNLOAD = "DRAIN_AND_UNLOAD"


class SmartLoadAction(BaseModel):
    """智能载入方案中的一条明确腾挪/加载步骤（供模态框展示与后台按序执行）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: SmartActionKind = Field(
        description="动作类型（载入/提升/降级到内存/卸载到硬盘/排空卸载）。"
    )
    feature_id: FeatureId = Field(description="涉及的功能 ID。")
    feature_name: str = Field(description="涉及的功能中文名称。")
    component_id: ComponentId = Field(description="涉及的主干组件 ID。")
    from_tier: StorageTier = Field(description="原存储层级。")
    to_tier: StorageTier = Field(description="目标存储层级。")
    vram_delta_gb: float = Field(description="预计显存变化量（GB，负数表示释放显存）。")
    ram_delta_gb: float = Field(description="预计内存变化量（GB，负数表示释放内存）。")
    idle_seconds: float | None = Field(default=None, description="距上次使用已经过的空闲秒数。")
    has_active_jobs: bool = Field(default=False, description="该功能当前是否仍有排队或运行中任务。")
    reason: str = Field(description="中文原因说明（如最久未使用 LRU 淘汰或自动异步换页）。")


class LoadedFeatureUsage(BaseModel):
    """当前正在使用（已加载）的功能及其显存/内存占用和上次使用时间快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: FeatureId = Field(description="功能 ID。")
    display_name: str = Field(description="功能中文名称。")
    state: FeatureLifecycleState = Field(description="当前生命周期状态。")
    primary_component: ComponentId = Field(description="主干组件 ID。")
    primary_tier: StorageTier = Field(description="当前主干存储层级。")
    vram_gb: float = Field(description="该主干当前占用的显存（GB）。")
    ram_gb: float = Field(description="该主干当前占用的系统内存（GB）。")
    pending_jobs: int = Field(description="排队中的任务数。")
    running_jobs: int = Field(description="运行中的任务数。")
    last_used_at: datetime | None = Field(default=None, description="上次使用时间（UTC）。")
    idle_seconds: float | None = Field(default=None, description="距上次使用的空闲秒数。")
    planned_action: SmartActionKind | None = Field(
        default=None, description="本次智能载入计划对该功能执行的动作（无变动时为 null）。"
    )


class SmartLoadPlan(BaseModel):
    """智能载入与 LRU 级联腾挪的完整预演方案（供前端模态框展示确认）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_feature: FeatureId = Field(description="用户想要启用的目标功能 ID。")
    target_feature_name: str = Field(description="目标功能中文名称。")
    resolved_target_tier: StorageTier = Field(
        description="规划后目标主干将落位的层级（VRAM 或小显存兜底的 OFFLOAD_STREAM）。"
    )
    already_ready: bool = Field(description="目标功能是否已在显存中就绪（无需任何动作）。")
    can_coexist: bool = Field(description="是否无需降级或卸载任何旧模型即可与现有功能共存。")
    requires_confirmation: bool = Field(
        description="是否需要弹出确认模态框（仅当存在降级/卸载或自动切换为异步换页时为 true）。"
    )
    requires_drain_wait: bool = Field(
        description="是否存在有排队任务的旧功能需先进入 DRAINING 排空后再完成切换。"
    )
    executable: bool = Field(description="该方案是否满足显存/内存硬上限并可执行。")
    summary: str = Field(description="供模态框顶部展示的一句话中文变动总结。")
    loaded_features: tuple[LoadedFeatureUsage, ...] = Field(
        description="当前所有已加载功能、显存/内存占用与上次使用时间清单。"
    )
    actions: tuple[SmartLoadAction, ...] = Field(description="按执行顺序列出的腾挪与加载动作列表。")
    before_budget: BudgetCalculation = Field(description="执行前的显存/内存预算快照。")
    after_budget: BudgetCalculation = Field(description="执行完成后的预计显存/内存预算快照。")
    warnings: tuple[str, ...] = Field(description="需要用户注意的提示信息列表。")


def _format_idle_label(idle_seconds: float | None) -> str:
    if idle_seconds is None:
        return "未使用记录"
    if idle_seconds < 60:
        return f"{int(idle_seconds)} 秒前使用"
    if idle_seconds < 3600:
        return f"{int(idle_seconds // 60)} 分钟前使用"
    return f"{idle_seconds / 3600:.1f} 小时前使用"


def plan_smart_load(
    manager: ModelManager,
    target_feature: FeatureId,
    *,
    pending_by_feature: dict[FeatureId, int],
    running_by_feature: dict[FeatureId, int],
    quality_preset: QualityPreset | None = None,
    video_duration_sec: float | None = None,
) -> SmartLoadPlan:
    """基于 LRU（上次使用间隔最长优先）生成智能载入与级联腾挪方案。

    决策原则：
    1. 两个小功能能同时塞进显存时，0 淘汰直接共存（requires_confirmation=False）；
    2. 显存装不下时，优先跳过有排队/运行任务的模型，按最久未用把显存旧模型降级到 RAM；
    3. 单个 33B 大模型清空显存仍装不下时，自动规划为 OFFLOAD_STREAM（异步换页）；
    4. 内存超红线时，继续按最久未用（空闲优先）将内存旧模型卸载到硬盘（有队列则标 DRAINING）。
    """
    with manager.lock:
        budget_snap = manager.get_budget_snapshot(
            pending_by_feature=pending_by_feature,
            running_by_feature=running_by_feature,
        )
        before_budget = budget_snap.budget
        feat_info_map = {f.feature_id: f for f in budget_snap.features}
        target_spec = FEATURES[target_feature]
        target_info = feat_info_map[target_feature]
        target_primary = target_spec.primary_component

        active_features: set[FeatureId] = {
            f.feature_id for f in budget_snap.features if f.state != FeatureLifecycleState.UNLOADED
        }
        tiers: dict[ComponentId, StorageTier] = {
            c.component_id: c.effective_tier for c in before_budget.components
        }
        quants = {c.component_id: c.quant_mode for c in before_budget.components}
        pinned = {c.component_id for c in before_budget.components if c.pinned}
        comp_usage_map = {c.component_id: c for c in before_budget.components}

        def _build_loaded_usages(
            action_by_feat: dict[FeatureId, SmartActionKind],
        ) -> tuple[LoadedFeatureUsage, ...]:
            items: list[LoadedFeatureUsage] = []
            for f in budget_snap.features:
                if f.state == FeatureLifecycleState.UNLOADED:
                    continue
                cu = comp_usage_map.get(f.primary_component)
                items.append(
                    LoadedFeatureUsage(
                        feature_id=f.feature_id,
                        display_name=f.display_name,
                        state=f.state,
                        primary_component=f.primary_component,
                        primary_tier=f.primary_tier,
                        vram_gb=cu.vram_gb if cu is not None else 0.0,
                        ram_gb=cu.ram_gb if cu is not None else 0.0,
                        pending_jobs=f.pending_jobs,
                        running_jobs=f.running_jobs,
                        last_used_at=f.last_used_at,
                        idle_seconds=f.idle_seconds,
                        planned_action=action_by_feat.get(f.feature_id),
                    )
                )
            # 按最久未用排在前面，直观展示淘汰顺序
            items.sort(key=lambda x: -(x.idle_seconds or 0.0))
            return tuple(items)

        # 情况 0：目标功能已经在显存（或异步换页窗口）中就绪
        if target_info.state == FeatureLifecycleState.LOADED_VRAM:
            return SmartLoadPlan(
                target_feature=target_feature,
                target_feature_name=target_spec.display_name,
                resolved_target_tier=target_info.primary_tier,
                already_ready=True,
                can_coexist=True,
                requires_confirmation=False,
                requires_drain_wait=False,
                executable=True,
                summary=f"【{target_spec.display_name}】已在显存就绪，可直接使用。",
                loaded_features=_build_loaded_usages({}),
                actions=(),
                before_budget=before_budget,
                after_budget=before_budget,
                warnings=(),
            )

        def _eval(
            feats: set[FeatureId],
            tier_map: dict[ComponentId, StorageTier],
        ) -> BudgetCalculation:
            return manager.calculator.calculate(
                feats,
                tier_overrides=tier_map,
                quant_overrides=quants,
                extra_pinned_components=pinned,
                quality_preset=quality_preset,
                video_duration_sec=video_duration_sec,
            )

        # 初始状态：将目标功能放入集合，首选 VRAM 层级
        sim_features = set(active_features) | {target_feature}
        sim_tiers = dict(tiers)
        for dep in target_spec.dependencies:
            if dep not in sim_tiers:
                sim_tiers[dep] = COMPONENTS[dep].default_tier
        sim_tiers[target_primary] = StorageTier.VRAM

        resolved_tier = StorageTier.VRAM
        actions: list[SmartLoadAction] = []
        action_by_feat: dict[FeatureId, SmartActionKind] = {}
        warnings: list[str] = []
        requires_drain_wait = False

        # 工具：获取一组功能按“空闲优先 + 最久未使用（LRU）”排序的候选主干组件
        def _lru_sort_key(fid: FeatureId) -> tuple[int, float, str]:
            fi = feat_info_map[fid]
            busy = 1 if (fi.pending_jobs + fi.running_jobs) > 0 else 0
            mono, _ = manager.get_feature_last_used(fid)
            # mono 越小表示上次使用时间越早（间隔越长），越先淘汰
            return (busy, mono if mono is not None else -1.0, fid.value)

        # 第一步：判断 VRAM 是否超限；若超限则直接按 LRU 卸载旧模型到硬盘（取消 RAM 热待命堆积）。
        # 配合 Direct-to-GPU 直载与 Linux Page Cache，重切旧模型仍仅需 5-15s 且杜绝内存 OOM。
        trial = _eval(sim_features, sim_tiers)
        if trial.vram_overflow_gb > 0:
            # 按主干组件分组（同底模的功能如 image_t2i & image_edit 会一起卸载）
            vram_groups: dict[ComponentId, list[FeatureId]] = defaultdict(list)
            for fid in active_features:
                if fid == target_feature:
                    continue
                prim = FEATURES[fid].primary_component
                if prim == target_primary:
                    continue
                if sim_tiers.get(prim) in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM):
                    vram_groups[prim].append(fid)

            def _group_sort_key(
                item: tuple[ComponentId, list[FeatureId]],
            ) -> tuple[int, float, str]:
                _, fids = item
                busy = (
                    1
                    if any(
                        (feat_info_map[f].pending_jobs + feat_info_map[f].running_jobs) > 0
                        for f in fids
                    )
                    else 0
                )
                newest_mono = max((manager.get_feature_last_used(f)[0] or -1.0) for f in fids)
                return (busy, newest_mono, item[0].value)

            for prim_id, group_fids in sorted(vram_groups.items(), key=_group_sort_key):
                if trial.vram_overflow_gb <= 0:
                    break
                old_tier = sim_tiers[prim_id]
                prev_trial = trial
                for gf in group_fids:
                    sim_features.discard(gf)
                sim_tiers.pop(prim_id, None)
                trial = _eval(sim_features, sim_tiers)
                v_delta = round(trial.static_vram_gb - prev_trial.static_vram_gb, 2)
                r_delta = round(trial.static_ram_gb - prev_trial.static_ram_gb, 2)
                rep_fid = sorted(group_fids, key=_lru_sort_key)[0]
                rep_info = feat_info_map[rep_fid]
                has_jobs = any(
                    (feat_info_map[f].pending_jobs + feat_info_map[f].running_jobs) > 0
                    for f in group_fids
                )
                act_kind = (
                    SmartActionKind.DRAIN_AND_UNLOAD if has_jobs else SmartActionKind.UNLOAD_TO_DISK
                )
                if has_jobs:
                    requires_drain_wait = True
                    warnings.append(
                        f"【{rep_info.display_name}】仍有排队/运行任务，确认后将先置为 DRAINING，"
                        "待存量队列全部跑完后自动卸载并接续加载新模型。"
                    )
                for gf in group_fids:
                    action_by_feat[gf] = act_kind
                actions.append(
                    SmartLoadAction(
                        kind=act_kind,
                        feature_id=rep_fid,
                        feature_name=" / ".join(FEATURES[f].display_name for f in group_fids),
                        component_id=prim_id,
                        from_tier=old_tier,
                        to_tier=StorageTier.DISK,
                        vram_delta_gb=v_delta,
                        ram_delta_gb=r_delta,
                        idle_seconds=rep_info.idle_seconds,
                        has_active_jobs=has_jobs,
                        reason=(
                            f"显存切换腾挪（{_format_idle_label(rep_info.idle_seconds)}），"
                            + (
                                "待队列排空后卸载至硬盘"
                                if has_jobs
                                else "直接卸载至硬盘（零内存堆积，依赖系统盘缓存秒切）"
                            )
                        ),
                    )
                )

            # 清空全部显存旧底模仍装不下（如 24GB L4 跑 33B）时，自动改用异步换页
            if trial.vram_overflow_gb > 0:
                resolved_tier = StorageTier.OFFLOAD_STREAM
                sim_tiers[target_primary] = StorageTier.OFFLOAD_STREAM
                trial = _eval(sim_features, sim_tiers)
                warnings.append(
                    f"单卡可用显存（{trial.vram_limit_gb:.1f} GB）装不下完整"
                    f"【{target_spec.display_name}】，已自动规划为异步换页（OFFLOAD_STREAM）加载。"
                )

        # 第二步：判断系统内存是否超红线；若超限则按 LRU（空闲优先）将内存旧模型卸载到硬盘
        if trial.ram_overflow_gb > 0:
            ram_groups: dict[ComponentId, list[FeatureId]] = defaultdict(list)
            for fid in list(sim_features):
                if fid == target_feature:
                    continue
                prim = FEATURES[fid].primary_component
                if prim == target_primary:
                    continue
                ram_groups[prim].append(fid)

            def _ram_group_key(item: tuple[ComponentId, list[FeatureId]]) -> tuple[int, float, str]:
                _, fids = item
                busy = (
                    1
                    if any(
                        (feat_info_map[f].pending_jobs + feat_info_map[f].running_jobs) > 0
                        for f in fids
                    )
                    else 0
                )
                newest_mono = max((manager.get_feature_last_used(f)[0] or -1.0) for f in fids)
                return (busy, newest_mono, item[0].value)

            for prim_id, group_fids in sorted(ram_groups.items(), key=_ram_group_key):
                if trial.ram_overflow_gb <= 0:
                    break
                # 若该组此前规划了“降级到 RAM”，现在内存也不够了，直接升级为“卸载到硬盘”
                actions = [a for a in actions if a.component_id != prim_id]

                prev_trial = trial
                for gf in group_fids:
                    sim_features.discard(gf)
                sim_tiers.pop(prim_id, None)
                trial = _eval(sim_features, sim_tiers)

                v_delta = round(trial.static_vram_gb - prev_trial.static_vram_gb, 2)
                r_delta = round(trial.static_ram_gb - prev_trial.static_ram_gb, 2)
                rep_fid = sorted(group_fids, key=_lru_sort_key)[0]
                rep_info = feat_info_map[rep_fid]
                has_jobs = any(
                    (feat_info_map[f].pending_jobs + feat_info_map[f].running_jobs) > 0
                    for f in group_fids
                )
                act_kind = (
                    SmartActionKind.DRAIN_AND_UNLOAD if has_jobs else SmartActionKind.UNLOAD_TO_DISK
                )
                if has_jobs:
                    requires_drain_wait = True
                    warnings.append(
                        f"【{rep_info.display_name}】仍有排队/运行任务，确认后将先置为 DRAINING，"
                        "待存量队列全部跑完后自动卸载并接续加载新模型。"
                    )
                for gf in group_fids:
                    action_by_feat[gf] = act_kind
                actions.append(
                    SmartLoadAction(
                        kind=act_kind,
                        feature_id=rep_fid,
                        feature_name=" / ".join(FEATURES[f].display_name for f in group_fids),
                        component_id=prim_id,
                        from_tier=tiers.get(prim_id, StorageTier.RAM),
                        to_tier=StorageTier.DISK,
                        vram_delta_gb=v_delta,
                        ram_delta_gb=r_delta,
                        idle_seconds=rep_info.idle_seconds,
                        has_active_jobs=has_jobs,
                        reason=(
                            f"内存超红线，{_format_idle_label(rep_info.idle_seconds)}，"
                            + ("需等待队列排空后卸载至硬盘" if has_jobs else "淘汰卸载至硬盘")
                        ),
                    )
                )

        # 添加目标功能自身的载入/提升动作
        target_was_ram = target_info.state == FeatureLifecycleState.LOADED_RAM
        if resolved_tier == StorageTier.OFFLOAD_STREAM:
            target_kind = SmartActionKind.LOAD_TO_OFFLOAD
        elif target_was_ram:
            target_kind = SmartActionKind.PROMOTE_TO_VRAM
        else:
            target_kind = SmartActionKind.LOAD_TO_VRAM

        target_size = get_component_size_gb(COMPONENTS[target_primary])
        target_vram_delta = (
            COMPONENTS[target_primary].offload_vram_window_gb
            if resolved_tier == StorageTier.OFFLOAD_STREAM
            else target_size
        )
        actions.append(
            SmartLoadAction(
                kind=target_kind,
                feature_id=target_feature,
                feature_name=target_spec.display_name,
                component_id=target_primary,
                from_tier=target_info.primary_tier,
                to_tier=resolved_tier,
                vram_delta_gb=round(target_vram_delta, 2),
                ram_delta_gb=0.0,
                idle_seconds=target_info.idle_seconds,
                has_active_jobs=False,
                reason=(
                    "从内存热待命提升至显存"
                    if target_was_ram
                    else (
                        "以异步换页模式加载"
                        if resolved_tier == StorageTier.OFFLOAD_STREAM
                        else "载入显存全速运行"
                    )
                ),
            )
        )

        eviction_actions = [
            a
            for a in actions
            if a.kind
            in (
                SmartActionKind.DEMOTE_TO_RAM,
                SmartActionKind.UNLOAD_TO_DISK,
                SmartActionKind.DRAIN_AND_UNLOAD,
            )
        ]
        can_coexist = len(eviction_actions) == 0 and resolved_tier == StorageTier.VRAM
        requires_confirmation = not can_coexist
        executable = trial.fits

        if not executable:
            warnings.append(
                f"释放全部可淘汰模型后上限仍不足（显存超限 {trial.vram_overflow_gb:.1f} GB，"
                f"内存超限 {trial.ram_overflow_gb:.1f} GB），请尝试降低画质档位。"
            )

        summary_parts: list[str] = [
            f"载入【{target_spec.display_name}】到"
            f"{'异步换页显存' if resolved_tier == StorageTier.OFFLOAD_STREAM else '显存'}"
        ]
        for a in eviction_actions:
            if a.kind == SmartActionKind.DEMOTE_TO_RAM:
                summary_parts.append(f"降级【{a.feature_name}】到内存热待命")
            elif a.kind == SmartActionKind.UNLOAD_TO_DISK:
                summary_parts.append(f"卸载【{a.feature_name}】到硬盘")
            elif a.kind == SmartActionKind.DRAIN_AND_UNLOAD:
                summary_parts.append(f"排空队列后卸载【{a.feature_name}】到硬盘")

        summary = (
            f"当前资源充足，【{target_spec.display_name}】可与已载入功能直接共存。"
            if can_coexist and executable
            else "；".join(summary_parts) + "。"
        )

        return SmartLoadPlan(
            target_feature=target_feature,
            target_feature_name=target_spec.display_name,
            resolved_target_tier=resolved_tier,
            already_ready=False,
            can_coexist=can_coexist,
            requires_confirmation=requires_confirmation,
            requires_drain_wait=requires_drain_wait,
            executable=executable,
            summary=summary,
            loaded_features=_build_loaded_usages(action_by_feat),
            actions=tuple(actions),
            before_budget=before_budget,
            after_budget=trial,
            warnings=tuple(warnings),
        )
