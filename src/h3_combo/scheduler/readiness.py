from __future__ import annotations

import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    FeatureCategory,
    FeatureId,
    FeatureModality,
    StorageTier,
    estimate_feature_generation_time,
    get_component_size_gb,
)
from h3_combo.scheduler.budget import FeatureLifecycleState
from h3_combo.scheduler.manager import ModelManager
from h3_combo.scheduler.prefetch import BackgroundPrefetchManager, PrefetchStatus
from h3_combo.scheduler.smart_load import SmartActionKind, SmartLoadPlan, plan_smart_load

# 仅估算“下载完成后”的本地载入/切换吞吐速率（GB/s），按 L4 v0.1.29 实测校准：
# - Direct-to-GPU safetensors 直载 DiT：约 3.0 GB/s（FLUX.3 6GB=1.0s, Qwen 6.8GB=1.6s）
# - CPU/RAM 端文本编码器、VAE 与多专家卸载组件：约 0.45 GB/s（Qwen 总计 27s, Wan 2.2 总计 ~92s）
_VRAM_TO_RAM_GB_S = 6.0
_RAM_TO_VRAM_GB_S = 4.0
_DIRECT_GPU_LOAD_GB_S = 3.0
_DISK_TO_CPU_GB_S = 0.45


class FeatureReadinessKind(StrEnum):
    """面向普通用户的人话模型就绪状态分类。"""

    READY_NOW = "READY_NOW"
    LOADING = "LOADING"
    PREFETCHING = "PREFETCHING"
    SWITCH_FAST = "SWITCH_FAST"
    NEEDS_DOWNLOAD = "NEEDS_DOWNLOAD"
    DRAINING = "DRAINING"


class FeatureReadinessItem(BaseModel):
    """单个功能的人话可用状态、下载状态与下载后预计就绪耗时。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: FeatureId = Field(description="功能 ID。")
    display_name: str = Field(description="功能中文名称。")
    modality: FeatureModality = Field(description="所属模态（image/video/utility）。")
    category: FeatureCategory = Field(description="面向创作者 UI 的模型分组类别。")
    use_case: str = Field(description="展示在模型右侧的一句话人话用处说明。")
    speed_hint: str = Field(description="速度与步数简述（如 极速 · 6步 / 均衡 · 20步）。")
    recommended_for: str = Field(default="", description="适用场景推荐标签。")
    state: FeatureLifecycleState = Field(description="底层生命周期状态。")
    readiness: FeatureReadinessKind = Field(description="人话就绪分类。")
    can_use_immediately: bool = Field(description="是否已在显存中、0 秒立即使用。")
    is_downloaded: bool = Field(description="全部依赖权重是否已下载到本地或已驻留内存/显存。")
    is_downloading: bool = Field(description="当前是否正在后台预下载此功能。")
    download_progress: float | None = Field(
        default=None, description="正在后台预下载时的进度（0.0~1.0）。"
    )
    missing_download_gb: float = Field(
        default=0.0, description="尚未下载到本地缓存的预计体积（GB；已下载则为 0）。"
    )
    estimated_load_seconds: int = Field(
        default=0,
        description="仅估算下载完成后的本地载入/切换耗时（秒，不含网络下载时间）。",
    )
    evict_summary: str | None = Field(
        default=None,
        description="切换到本模型时将自动降级或卸载的旧模型简述（无影响则为 null）。",
    )
    headline: str = Field(description="面向普通用户的一句话状态与耗时说明。")
    short_badge: str = Field(description="用于工作台标签/按钮旁的精简状态徽章文案。")
    requires_confirmation: bool = Field(description="切换启用前是否需要弹出腾挪确认。")
    pending_jobs: int = Field(default=0, description="排队中的任务数。")
    running_jobs: int = Field(default=0, description="正在执行的任务数。")
    supports_editing: bool = Field(default=False, description="是否支持参考图/视频编辑。")
    native_min_duration_sec: float = Field(
        default=5.0, description="视频模型单次原生生成的最短时长（秒）。"
    )
    native_max_duration_sec: float = Field(
        default=15.0, description="视频模型单次原生生成的最长时长（秒，超出此值才触发分段续写）。"
    )
    native_fps: int = Field(
        default=24, description="视频模型原生帧率（H3 为 24fps，Wan 2.2 为 16fps）。"
    )
    supports_long_video: bool = Field(
        default=False, description="是否支持超出原生最长时长后的自动截尾帧分段续写（最高 60s）。"
    )
    supports_audio: bool = Field(default=True, description="是否支持原生同步音频生成。")
    supported: bool = Field(default=True, description="当前 CUDA 引擎是否已支持此功能。")
    unsupported_reason: str | None = Field(
        default=None, description="暂未支持时的原因说明（支持时为 null）。"
    )
    benchmark_spec: str = Field(
        default="", description="预估生成耗时的固定基准参数（如 1024×1024 · 6步 / 5s 720p · 6步）。"
    )
    benchmark_base_seconds: int = Field(
        default=0, description="当前 GPU 算力在无换页时的单次生成基准耗时（秒）。"
    )
    offload_penalty_pct: int = Field(
        default=100, description="当前设备显存/内存换页导致的耗时倍率百分比（100 表示无换页）。"
    )
    estimated_gen_seconds: int = Field(
        default=0, description="计入换页倍率后的单次生成总预估耗时（秒）。"
    )
    gen_estimate_label: str = Field(
        default="",
        description=(
            "面向创作者的预估耗时文案"
            "（如 预估 30s / 预估 70s×130% / 预估 55s×550% · 建议升级机器）。"
        ),
    )
    upgrade_recommended: bool = Field(
        default=False, description="是否因换页严重降速而建议升级设备（仍可正常使用）。"
    )
    upgrade_hint: str | None = Field(
        default=None, description="建议升级设备时的中文详细提示（无须升级时为 null）。"
    )


class FeaturesReadinessSnapshot(BaseModel):
    """全量 H3 功能的人话就绪总览与后台预下载状态快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ready_now_count: int = Field(description="当前可直接立即使用（显存就绪）的功能数量。")
    total_count: int = Field(description="总功能数量。")
    prefetch: PrefetchStatus = Field(description="当前单任务后台预下载通道状态。")
    features: tuple[FeatureReadinessItem, ...] = Field(description="各功能人话就绪清单。")


def _estimate_post_download_seconds(
    plan: SmartLoadPlan,
    loaded_components: set[ComponentId],
) -> int:
    """仅估算权重已在本地硬盘/内存后的载入与腾挪耗时（不含网络下载时间）。"""
    if plan.already_ready:
        return 0

    total_sec = 0.0
    for act in plan.actions:
        spec = COMPONENTS[act.component_id]
        size_gb = get_component_size_gb(spec, spec.default_quant)
        if act.kind == SmartActionKind.DEMOTE_TO_RAM:
            total_sec += max(1.0, size_gb / _VRAM_TO_RAM_GB_S)
        elif act.kind in (SmartActionKind.UNLOAD_TO_DISK, SmartActionKind.DRAIN_AND_UNLOAD):
            total_sec += 1.5
        elif act.kind == SmartActionKind.PROMOTE_TO_VRAM:
            total_sec += max(1.5, size_gb / _RAM_TO_VRAM_GB_S)
        elif act.kind in (SmartActionKind.LOAD_TO_VRAM, SmartActionKind.LOAD_TO_OFFLOAD):
            # 区分 Direct-to-GPU 直载主干与 CPU 端加载组件，贴合真实 Colab SSD 载入耗时
            feat_spec = FEATURES[act.feature_id]
            deps = feat_spec.dependencies
            direct_gpu_gb = 0.0
            cpu_disk_gb = 0.0
            for cid in deps:
                if cid in loaded_components:
                    continue
                comp_spec = COMPONENTS[cid]
                comp_gb = get_component_size_gb(comp_spec, comp_spec.default_quant)
                is_direct_vram_dit = (
                    act.kind == SmartActionKind.LOAD_TO_VRAM
                    and cid == feat_spec.primary_component
                    and comp_spec.weight_file is not None
                    and cid not in (ComponentId.WAN22_T2V_HIGH_14B, ComponentId.WAN22_I2V_HIGH_14B)
                )
                if is_direct_vram_dit:
                    direct_gpu_gb += comp_gb
                else:
                    cpu_disk_gb += comp_gb
            if direct_gpu_gb <= 0.0 and cpu_disk_gb <= 0.0:
                total_sec += 1.0
            else:
                total_sec += max(
                    3.0,
                    direct_gpu_gb / _DIRECT_GPU_LOAD_GB_S + cpu_disk_gb / _DISK_TO_CPU_GB_S + 2.0,
                )

    return max(1, math.ceil(total_sec))


def _build_evict_summary(plan: SmartLoadPlan) -> str | None:
    demoted = [
        act.feature_name for act in plan.actions if act.kind == SmartActionKind.DEMOTE_TO_RAM
    ]
    unloaded = [
        act.feature_name
        for act in plan.actions
        if act.kind in (SmartActionKind.UNLOAD_TO_DISK, SmartActionKind.DRAIN_AND_UNLOAD)
    ]
    parts: list[str] = []
    if demoted:
        parts.append(f"降级 {'、'.join(demoted)} 到内存")
    if unloaded:
        parts.append(f"卸载 {'、'.join(unloaded)} 到硬盘")
    return "，并".join(parts) if parts else None


def build_features_readiness(
    manager: ModelManager,
    prefetcher: BackgroundPrefetchManager,
    *,
    pending_by_feature: dict[FeatureId, int],
    running_by_feature: dict[FeatureId, int],
) -> FeaturesReadinessSnapshot:
    """为所有 H3 功能生成通俗易懂的就绪状态、切换耗时（下载另算）与预下载信息。"""
    budget_snap = manager.get_budget_snapshot(
        pending_by_feature=pending_by_feature,
        running_by_feature=running_by_feature,
    )
    loaded_components = {c.component_id for c in budget_snap.budget.components}
    prefetch_status = prefetcher.get_status()

    items: list[FeatureReadinessItem] = []
    ready_now_count = 0

    for info in budget_snap.features:
        fid = info.feature_id
        spec = FEATURES[fid]
        missing_cids = prefetcher.get_missing_components(
            fid,
            loaded_components=loaded_components,
        )
        missing_gb = round(
            sum(prefetcher.resolve_source(cid).download_gb for cid in missing_cids),
            1,
        )
        is_downloaded = len(missing_cids) == 0
        is_downloading = prefetch_status.active and prefetch_status.feature_id == fid
        dl_progress = prefetch_status.progress if is_downloading else None

        plan = plan_smart_load(
            manager,
            fid,
            pending_by_feature=pending_by_feature,
            running_by_feature=running_by_feature,
        )
        est_load_s = _estimate_post_download_seconds(plan, loaded_components)
        evict_summary = _build_evict_summary(plan)

        uses_offload_stream = (
            info.primary_tier == StorageTier.OFFLOAD_STREAM
            or plan.resolved_target_tier == StorageTier.OFFLOAD_STREAM
        )
        gen_est = estimate_feature_generation_time(
            fid,
            total_vram_gb=manager.hardware.total_vram_gb,
            total_ram_gb=manager.hardware.total_ram_gb,
            device_name=manager.hardware.device_name,
            sm_major=manager.hardware.sm_major,
            uses_offload_stream=uses_offload_stream,
        )

        if not spec.cuda_supported:
            readiness = FeatureReadinessKind.NEEDS_DOWNLOAD
            headline = spec.unsupported_reason or "暂未支持"
            short_badge = "暂未支持"
            can_use_now = False
            est_load_s = 0
        elif info.state == FeatureLifecycleState.LOADED_VRAM:
            ready_now_count += 1
            readiness = FeatureReadinessKind.READY_NOW
            headline = "立即使用（已在显存就绪，无需等待）"
            short_badge = "立即使用"
            can_use_now = True
            est_load_s = 0
        elif info.state == FeatureLifecycleState.LOADING:
            readiness = FeatureReadinessKind.LOADING
            headline = "正在后台载入显存，完成后立即可用..."
            short_badge = "加载中..."
            can_use_now = False
        elif info.state == FeatureLifecycleState.DRAINING:
            readiness = FeatureReadinessKind.DRAINING
            rem = info.pending_jobs + info.running_jobs
            headline = f"正在等待剩余 {rem} 个任务完成后释放"
            short_badge = "排空卸载中"
            can_use_now = False
        elif is_downloading:
            readiness = FeatureReadinessKind.PREFETCHING
            pct = round((dl_progress or 0.0) * 100)
            spd = (
                f" · {prefetch_status.speed_mb_s:.0f} MB/s"
                if prefetch_status.speed_mb_s is not None
                else ""
            )
            headline = f"正在后台预下载（{pct}%{spd}，不影响当前生成）· 下载后载入约 {est_load_s}s"
            short_badge = f"下载中 {pct}%"
            can_use_now = False
        elif is_downloaded:
            readiness = FeatureReadinessKind.SWITCH_FAST
            if evict_summary:
                headline = f"载入本模型 + {evict_summary} · 约 {est_load_s}s"
                short_badge = f"切换约 {est_load_s}s"
            elif info.state == FeatureLifecycleState.LOADED_RAM:
                headline = f"已在内存热待命 · 移入显存约 {est_load_s}s"
                short_badge = f"热切约 {est_load_s}s"
            elif all(cid in loaded_components for cid in spec.dependencies):
                headline = f"共享权重已在显存 · 秒开启用约 {est_load_s}s（0 额外显存）"
                short_badge = f"秒开约 {est_load_s}s"
            else:
                headline = f"本地已下载 · 载入就绪约 {est_load_s}s"
                short_badge = f"加载约 {est_load_s}s"
            can_use_now = False
        else:
            readiness = FeatureReadinessKind.NEEDS_DOWNLOAD
            if evict_summary:
                headline = (
                    f"需先下载约 {missing_gb:.1f} GB（下载耗时另计）· "
                    f"下载后载入+{evict_summary}约 {est_load_s}s"
                )
            else:
                headline = (
                    f"需先下载约 {missing_gb:.1f} GB（下载耗时另计）· 下载后载入约 {est_load_s}s"
                )
            short_badge = f"需下载 {missing_gb:.1f}G"
            can_use_now = False

        items.append(
            FeatureReadinessItem(
                feature_id=fid,
                display_name=spec.display_name,
                modality=spec.modality,
                category=spec.category,
                use_case=spec.use_case,
                speed_hint=spec.speed_hint,
                recommended_for=spec.recommended_for,
                state=info.state,
                readiness=readiness,
                can_use_immediately=can_use_now,
                is_downloaded=is_downloaded,
                is_downloading=is_downloading,
                download_progress=dl_progress,
                missing_download_gb=missing_gb,
                estimated_load_seconds=est_load_s,
                evict_summary=evict_summary,
                headline=headline,
                short_badge=short_badge,
                requires_confirmation=plan.requires_confirmation,
                pending_jobs=info.pending_jobs,
                running_jobs=info.running_jobs,
                supports_editing=spec.supports_editing,
                native_min_duration_sec=spec.native_min_duration_sec,
                native_max_duration_sec=spec.native_max_duration_sec,
                native_fps=spec.native_fps,
                supports_long_video=spec.supports_long_video,
                supports_audio=spec.supports_audio,
                supported=spec.cuda_supported,
                unsupported_reason=spec.unsupported_reason,
                benchmark_spec=gen_est.benchmark_spec,
                benchmark_base_seconds=gen_est.base_seconds,
                offload_penalty_pct=gen_est.offload_penalty_pct,
                estimated_gen_seconds=gen_est.estimated_seconds,
                gen_estimate_label=gen_est.label,
                upgrade_recommended=gen_est.upgrade_recommended,
                upgrade_hint=gen_est.upgrade_hint,
            )
        )

    return FeaturesReadinessSnapshot(
        ready_now_count=ready_now_count,
        total_count=len(items),
        prefetch=prefetch_status,
        features=tuple(items),
    )
