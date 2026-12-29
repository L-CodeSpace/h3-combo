from __future__ import annotations

from collections import defaultdict
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    FeatureId,
    QualityPreset,
    QuantMode,
    StorageTier,
    estimate_peak_activation_vram,
    get_component_size_gb,
)


class FeatureLifecycleState(StrEnum):
    """单个 H3 功能的生命周期状态。"""

    UNLOADED = "UNLOADED"
    LOADING = "LOADING"
    LOADED_RAM = "LOADED_RAM"
    LOADED_VRAM = "LOADED_VRAM"
    DRAINING = "DRAINING"


class ComponentUsage(BaseModel):
    """去重后的单个底层组件显存/内存占用明细。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: ComponentId = Field(description="底层组件 ID。")
    display_name: str = Field(description="组件中文展示名称。")
    effective_tier: StorageTier = Field(description="当前生效存储层级（VRAM/RAM/OFFLOAD_STREAM）。")
    quant_mode: QuantMode = Field(description="当前生效量化精度。")
    size_gb: float = Field(description="组件总权重体积（GB）。")
    vram_gb: float = Field(description="计入显存（VRAM）的占用量（GB）。")
    ram_gb: float = Field(description="计入系统内存（RAM）的占用量（GB）。")
    ref_count: int = Field(description="当前被多少个已启用功能共同引用。")
    pinned: bool = Field(description="是否为常驻保护（Pinned）共享底座。")
    shared_by_features: tuple[FeatureId, ...] = Field(description="引用该组件的功能 ID 列表。")


class BudgetCalculation(BaseModel):
    """一组功能的完整显存/内存负载预算与超限诊断结果。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    features: tuple[FeatureId, ...] = Field(description="参与计算的功能集合。")
    quality_preset: QualityPreset = Field(description="当前激活显存估算使用的画质档位。")
    video_duration_sec: float = Field(description="当前激活显存估算使用的视频时长（秒）。")
    static_vram_gb: float = Field(description="去重后的静态模型显存占用（GB）。")
    peak_activation_vram_gb: float = Field(
        description="单任务峰值激活显存“草稿纸”预留（GB，取最大值）。"
    )
    total_vram_gb: float = Field(description="总显存需求（静态显存 + 峰值激活，GB）。")
    vram_limit_gb: float = Field(description="当前硬件可用显存上限（GB）。")
    vram_overflow_gb: float = Field(description="显存超出上限的差值（GB，0 表示未超限）。")
    static_ram_gb: float = Field(description="去重后的静态系统内存占用（GB）。")
    ram_limit_gb: float = Field(description="当前硬件可用内存红线上限（GB）。")
    ram_overflow_gb: float = Field(description="内存超出红线的差值（GB，0 表示未超限）。")
    saved_by_sharing_gb: float = Field(description="通过共享底座自动去重节省的总资源量（GB）。")
    shared_components: tuple[ComponentId, ...] = Field(description="当前正在被多功共用的组件列表。")
    fits: bool = Field(description="是否同时满足显存与内存硬上限。")
    components: tuple[ComponentUsage, ...] = Field(description="逐组件显存/内存分布明细。")
    suggestions: tuple[str, ...] = Field(description="超限时的可执行优化建议。")


class DryRunResult(BaseModel):
    """预计算（Dry-Run）开启某功能或切换层级后的资源增量评估。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_feature: FeatureId = Field(description="待试算的目标功能 ID。")
    allowed: bool = Field(description="是否满足硬件硬上限允许加载。")
    delta_vram_gb: float = Field(description="预计新增显存占用（GB）。")
    delta_ram_gb: float = Field(description="预计新增系统内存占用（GB）。")
    current: BudgetCalculation = Field(description="当前资源负载状态。")
    projected: BudgetCalculation = Field(description="加入目标功能后的预计资源负载。")
    reason: str = Field(description="试算结论与超限说明。")


class ResourceBudgetCalculator:
    """类游戏特效负载条的显存/内存预算计算器，支持共享组件自动去重与硬上限拦截。"""

    def __init__(
        self,
        max_vram_gb: float,
        max_ram_gb: float,
        *,
        quality_preset: QualityPreset = QualityPreset.P720,
        video_duration_sec: float = 5.0,
    ) -> None:
        self.max_vram_gb = round(max_vram_gb, 2)
        self.max_ram_gb = round(max_ram_gb, 2)
        self.load_quants: dict[ComponentId, QuantMode] = {}
        self.h3_encoder_size_gb: float | None = None
        self.account_cpu_shadows = False
        self.quality_preset = quality_preset
        self.video_duration_sec = video_duration_sec

    def _component_split_gb(
        self,
        component_id: ComponentId,
        tier: StorageTier,
        quant_mode: QuantMode,
    ) -> tuple[float, float, float]:
        spec = COMPONENTS[component_id]
        size_gb = get_component_size_gb(spec, quant_mode)
        if component_id == ComponentId.H3_TEXT_ENCODER and self.h3_encoder_size_gb is not None:
            size_gb = self.h3_encoder_size_gb
        match tier:
            case StorageTier.VRAM:
                # Wan 2.2 双专家在可用显存 < 45 GB（如 L4 / A100 40G）上推理必走 model_cpu_offload，
                # 切入低噪专家时高噪专家（14.3 GB）会完整落入系统 RAM，必须在预算阶段计入 RAM，
                # 确保 smart_load 自动把休眠旧模型卸载到磁盘，彻底杜绝 53 GB 容器 RAM OOM (502)。
                if (
                    component_id in (ComponentId.WAN22_T2V_HIGH_14B, ComponentId.WAN22_I2V_HIGH_14B)
                    and self.max_vram_gb < 45.0
                ):
                    return size_gb, size_gb, size_gb
                return size_gb, size_gb, 0.0
            case StorageTier.RAM:
                return size_gb, 0.0, size_gb
            case StorageTier.OFFLOAD_STREAM:
                vram_win = round(min(spec.offload_vram_window_gb or size_gb * 0.4, size_gb), 2)
                # Partial BlockSwap 的常驻块仍保留 CPU 影子用于免写回卸载。
                if self.account_cpu_shadows:
                    return size_gb, vram_win, size_gb
                ram_spill = round(max(size_gb - vram_win, 0.0), 2)
                return size_gb, vram_win, ram_spill
            case StorageTier.DISK:
                return size_gb, 0.0, 0.0

    def calculate(
        self,
        active_features: set[FeatureId],
        *,
        tier_overrides: dict[ComponentId, StorageTier] | None = None,
        quant_overrides: dict[ComponentId, QuantMode] | None = None,
        extra_pinned_components: set[ComponentId] | None = None,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> BudgetCalculation:
        """按组件集合去重计算总显存、总内存、共享省流量及超限诊断建议。"""
        t_over = tier_overrides or {}
        q_over = quant_overrides or {}
        q_preset = quality_preset or self.quality_preset
        dur_sec = video_duration_sec if video_duration_sec is not None else self.video_duration_sec

        ref_map: dict[ComponentId, list[FeatureId]] = defaultdict(list)
        ordered_features = tuple(sorted(active_features, key=lambda f: f.value))
        for feat_id in ordered_features:
            for comp_id in FEATURES[feat_id].dependencies:
                ref_map[comp_id].append(feat_id)

        if extra_pinned_components:
            for comp_id in extra_pinned_components:
                ref_map.setdefault(comp_id, [])

        usages: list[ComponentUsage] = []
        static_vram = 0.0
        static_ram = 0.0
        saved_by_sharing = 0.0
        shared_ids: list[ComponentId] = []

        for comp_id in sorted(ref_map.keys(), key=lambda c: c.value):
            spec = COMPONENTS[comp_id]
            tier = t_over.get(comp_id, spec.default_tier)
            quant = q_over.get(comp_id, self.load_quants.get(comp_id, spec.default_quant))
            size_gb, vram_gb, ram_gb = self._component_split_gb(comp_id, tier, quant)
            refs = tuple(ref_map[comp_id])
            ref_count = len(refs)

            static_vram += vram_gb
            static_ram += ram_gb

            if ref_count > 1:
                shared_ids.append(comp_id)
                saved_by_sharing += (ref_count - 1) * size_gb

            usages.append(
                ComponentUsage(
                    component_id=comp_id,
                    display_name=spec.display_name,
                    effective_tier=tier,
                    quant_mode=quant,
                    size_gb=round(size_gb, 2),
                    vram_gb=round(vram_gb, 2),
                    ram_gb=round(ram_gb, 2),
                    ref_count=ref_count,
                    pinned=spec.pinned,
                    shared_by_features=refs,
                )
            )

        # 仅对当前活跃在显存（VRAM / OFFLOAD_STREAM）中的功能取激活显存最大值；
        # 已降级到 RAM 休眠待命的模型不占用当前显存激活草稿纸空间。
        vram_resident_features = [
            f
            for f in ordered_features
            if t_over.get(
                FEATURES[f].primary_component,
                COMPONENTS[FEATURES[f].primary_component].default_tier,
            )
            in (StorageTier.VRAM, StorageTier.OFFLOAD_STREAM)
        ]
        peak_act = max(
            (estimate_peak_activation_vram(f, q_preset, dur_sec) for f in vram_resident_features),
            default=0.0,
        )
        static_vram = round(static_vram, 2)
        peak_act = round(peak_act, 2)
        total_vram = round(static_vram + peak_act, 2)
        static_ram = round(static_ram, 2)

        vram_overflow = round(max(0.0, total_vram - self.max_vram_gb), 2)
        ram_overflow = round(max(0.0, static_ram - self.max_ram_gb), 2)
        fits = vram_overflow == 0.0 and ram_overflow == 0.0

        suggestions: list[str] = []
        if vram_overflow > 0.0:
            vram_backbones = [
                u.component_id.value
                for u in usages
                if u.effective_tier == StorageTier.VRAM and u.vram_gb >= 10.0
            ]
            if len(vram_backbones) > 1:
                suggestions.append(
                    f"可将非当前主力底模（{', '.join(vram_backbones)}）降级到 RAM 热待命，"
                    "仅保留 1 个底模常驻显存。"
                )
            suggestions.append(
                "或以 target_tier='OFFLOAD_STREAM'（Partial BlockSwap 异步换页）加载 33B 大模型，"
                "或适当降低画质档位。"
            )
        if ram_overflow > 0.0:
            suggestions.append(
                f"系统内存超出安全红线 {ram_overflow:.1f} GB：请先卸载低频功能，"
                "并确保 Qwen3-VL 文本编码器保持 FP8/INT8 量化。"
            )

        return BudgetCalculation(
            features=ordered_features,
            quality_preset=q_preset,
            video_duration_sec=dur_sec,
            static_vram_gb=static_vram,
            peak_activation_vram_gb=peak_act,
            total_vram_gb=total_vram,
            vram_limit_gb=self.max_vram_gb,
            vram_overflow_gb=vram_overflow,
            static_ram_gb=static_ram,
            ram_limit_gb=self.max_ram_gb,
            ram_overflow_gb=ram_overflow,
            saved_by_sharing_gb=round(saved_by_sharing, 2),
            shared_components=tuple(shared_ids),
            fits=fits,
            components=tuple(usages),
            suggestions=tuple(suggestions),
        )

    def dry_run_load(
        self,
        *,
        current_features: set[FeatureId],
        feature_id: FeatureId,
        current_tiers: dict[ComponentId, StorageTier],
        current_quants: dict[ComponentId, QuantMode],
        extra_pinned_components: set[ComponentId] | None = None,
        target_tier: StorageTier | None = None,
        quant_mode: QuantMode | None = None,
        quality_preset: QualityPreset | None = None,
        video_duration_sec: float | None = None,
    ) -> DryRunResult:
        """试算加载指定功能后的资源变化与超限详情。"""
        current = self.calculate(
            current_features,
            tier_overrides=current_tiers,
            quant_overrides=current_quants,
            extra_pinned_components=extra_pinned_components,
            quality_preset=quality_preset,
            video_duration_sec=video_duration_sec,
        )

        next_features = set(current_features) | {feature_id}
        next_tiers = dict(current_tiers)
        next_quants = dict(current_quants)
        primary = FEATURES[feature_id].primary_component
        if target_tier is not None:
            next_tiers[primary] = target_tier
        elif primary not in next_tiers:
            next_tiers[primary] = COMPONENTS[primary].default_tier
        if quant_mode is not None:
            next_quants[primary] = quant_mode

        projected = self.calculate(
            next_features,
            tier_overrides=next_tiers,
            quant_overrides=next_quants,
            extra_pinned_components=extra_pinned_components,
            quality_preset=quality_preset,
            video_duration_sec=video_duration_sec,
        )

        delta_vram = round(projected.total_vram_gb - current.total_vram_gb, 2)
        delta_ram = round(projected.static_ram_gb - current.static_ram_gb, 2)

        if projected.fits:
            reason = (
                f"允许加载 '{feature_id.value}'"
                f"（预计显存 {projected.total_vram_gb:.1f}/{projected.vram_limit_gb:.1f} GB，"
                f"内存 {projected.static_ram_gb:.1f}/{projected.ram_limit_gb:.1f} GB）。"
            )
        elif projected.vram_overflow_gb > 0:
            reason = (
                f"显存超限 {projected.vram_overflow_gb:.1f} GB"
                f"（需要 {projected.total_vram_gb:.1f} GB / "
                f"上限 {projected.vram_limit_gb:.1f} GB）。"
            )
        else:
            reason = (
                f"系统内存超限 {projected.ram_overflow_gb:.1f} GB"
                f"（需要 {projected.static_ram_gb:.1f} GB / "
                f"上限 {projected.ram_limit_gb:.1f} GB）。"
            )

        return DryRunResult(
            target_feature=feature_id,
            allowed=projected.fits,
            delta_vram_gb=delta_vram,
            delta_ram_gb=delta_ram,
            current=current,
            projected=projected,
            reason=reason,
        )
