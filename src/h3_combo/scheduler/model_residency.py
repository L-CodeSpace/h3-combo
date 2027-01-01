"""模型显存/内存(热停泊与 Page Cache)/硬盘驻留视图与切换耗时预估（零磁盘读取）。"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.benchmark_recipes import (
    FAST_TELA,
    FLUX3_KLEIN_DEFAULT,
    IDEOGRAM_DEFAULT,
    IMAGE_INT4_QUALITY,
    IMAGE_QUALITY,
    QUALITY_INT4_TELA,
    QUALITY_TELA,
    QWEN_IMAGE_21_TURBO_DEFAULT,
    REF2VA_DEFAULT,
    REF2VA_FAST,
    REF2VA_SINGULARITY_V3,
    VIGGLE_SWAP_DEFAULT,
    ImageRecipe,
    VideoRecipe,
    is_diffusers_image_model,
)
from h3_combo.pipelines.diffusers_bridge import (
    DIFFUSERS_MODEL_SPECS,
    DiffusersParkedInfo,
)
from h3_combo.scheduler.eta import (
    AffinityState,
    QueueTimingEstimator,
    TransitionKind,
    classify_transition,
    recipe_affinity,
)
from h3_combo.scheduler.prewarmer import (
    resolve_recipe_weights,
    sample_file_page_cache_ratio,
)
from h3_combo.tela_assets import Weight
from h3_combo.tela_session import ParkedSlotInfo, pool_slot_key

Recipe = ImageRecipe | VideoRecipe
ResidencyTier = Literal["vram", "ram", "hybrid", "disk", "not_downloaded"]

_TIER_RANK: dict[ResidencyTier, int] = {
    "vram": 0,
    "ram": 1,
    "hybrid": 2,
    "disk": 3,
    "not_downloaded": 4,
}


class ModelWeightComponent(BaseModel):
    """单个模型所依赖的某份权重文件在本地磁盘与内存 Page Cache 中的状态。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    role: str
    size_gib: float
    cached_on_disk: bool
    ram_pct: float


class ModelResidencyItem(BaseModel):
    """单个可一键切换模型的显存/内存/硬盘层级、占比与切换预估时长。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    short_label: str
    detail_label: str
    category: Literal["image", "video"]
    tab: Literal["image_tela", "tela"]
    video_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None = None
    model_id: str
    tier: ResidencyTier = Field(
        description=(
            "驻留层级：vram(显存中) / ram(内存中) / hybrid(内存+硬盘) / "
            "disk(硬盘) / not_downloaded(未下载)。"
        )
    )
    state_label: str = Field(
        description="中文状态摘要（如 显存中 / 内存热停泊 / 内存 62% · 硬盘 38%）。"
    )
    is_resident_vram: bool = False
    is_parked_ram: bool = False
    can_prewarm: bool = False
    can_evict: bool = False
    parked_ram_gib: float = Field(default=0.0, ge=0.0)
    ram_cached_pct: float = Field(ge=0.0, le=100.0)
    disk_only_pct: float = Field(ge=0.0, le=100.0)
    ram_cached_gib: float = Field(ge=0.0)
    disk_only_gib: float = Field(ge=0.0)
    missing_gib: float = Field(ge=0.0)
    total_gib: float = Field(ge=0.0)
    estimated_switch_seconds: float = Field(ge=0.0)
    switch_label: str = Field(
        description="精简切换耗时文案（如 0s 免重载 / 约 5s 热恢复 / 约 42s）。"
    )
    transition: TransitionKind
    recipe: dict[str, Any] = Field(default_factory=dict)
    components: tuple[ModelWeightComponent, ...] = ()


class ModelPrewarmStatus(BaseModel):
    """后台手动或自动将模型权重预载到 Linux Page Cache 内存的实时进度快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active: bool = False
    source: Literal["auto", "manual"] | None = None
    model_id: str | None = None
    model_label: str | None = None
    current_file: str | None = None
    files_done: int = 0
    files_total: int = 0
    bytes_done: int = 0
    bytes_total: int = 0
    progress: float | None = None
    speed_mib_s: float | None = None
    message: str = ""
    last_error: str | None = None


class ModelResidencyResponse(BaseModel):
    """按 显存 → 内存 → 内存+硬盘 → 硬盘 → 未下载 排序的全部可切换模型列表。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_cache_probe_supported: bool = Field(
        description="当前系统是否支持 Linux mincore(2) 内存页缓存探测（Windows/Mock 为 false）。"
    )
    models_ram_cached_gib: float = Field(
        default=0.0,
        ge=0.0,
        description="全部模型权重去重后实际驻留在系统 Page Cache 中的总容量（GiB）。",
    )
    parked_pool_count: int = Field(
        default=0,
        ge=0,
        description="当前热停泊在主机 RAM 池中待命（~6s 秒切）的模型数量。",
    )
    parked_pool_ram_gib: float = Field(
        default=0.0,
        ge=0.0,
        description="当前热停泊池估算占用的主机进程内存总量（GiB）。",
    )
    prewarm: ModelPrewarmStatus = Field(default_factory=ModelPrewarmStatus)
    models: tuple[ModelResidencyItem, ...] = ()


@dataclass(frozen=True)
class _ModelSlotSpec:
    slot_id: str
    name: str
    short_label: str
    category: Literal["image", "video"]
    tab: Literal["image_tela", "tela"]
    video_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None
    recipe: Recipe


_DEFAULT_MODEL_SLOTS: tuple[_ModelSlotSpec, ...] = (
    _ModelSlotSpec(
        slot_id="h3_image",
        name="MiniMax H3-Image",
        short_label="H3-Image",
        category="image",
        tab="image_tela",
        video_mode=None,
        recipe=IMAGE_QUALITY,
    ),
    _ModelSlotSpec(
        slot_id="h3_image_int4",
        name="MiniMax H3-Image · INT4 轻量",
        short_label="H3-Image INT4",
        category="image",
        tab="image_tela",
        video_mode=None,
        recipe=IMAGE_INT4_QUALITY,
    ),
    _ModelSlotSpec(
        slot_id="ideogram_46",
        name="Ideogram 4.6 dev",
        short_label="Ideogram 4.6",
        category="image",
        tab="image_tela",
        video_mode=None,
        recipe=IDEOGRAM_DEFAULT,
    ),
    _ModelSlotSpec(
        slot_id="flux3_klein",
        name="FLUX 3 Klein · 4-bit 6.2G 修图",
        short_label="FLUX 3 Klein",
        category="image",
        tab="image_tela",
        video_mode=None,
        recipe=FLUX3_KLEIN_DEFAULT,
    ),
    _ModelSlotSpec(
        slot_id="qwen_image_21_turbo",
        name="Qwen-Image 2.1 · 4-bit 10.7G 编辑",
        short_label="Qwen-Image 2.1",
        category="image",
        tab="image_tela",
        video_mode=None,
        recipe=QWEN_IMAGE_21_TURBO_DEFAULT,
    ),
    _ModelSlotSpec(
        slot_id="pih3_vae",
        name="π-H3 1.5 · 4步 VAE",
        short_label="π-H3 1.5 4步",
        category="video",
        tab="tela",
        video_mode="t2v",
        recipe=QUALITY_TELA,
    ),
    _ModelSlotSpec(
        slot_id="pih3_int4",
        name="AnyFlow 2.0 · INT4 轻量",
        short_label="AnyFlow INT4",
        category="video",
        tab="tela",
        video_mode="t2v",
        recipe=QUALITY_INT4_TELA,
    ),
    _ModelSlotSpec(
        slot_id="pih3_dwd",
        name="π-H3 1.5 · 2步极速 DWD",
        short_label="π-H3 DWD 2步",
        category="video",
        tab="tela",
        video_mode="t2v",
        recipe=FAST_TELA,
    ),
    _ModelSlotSpec(
        slot_id="ref2va_int8",
        name="Ref2VA · 多图视频参考",
        short_label="Ref2VA INT8",
        category="video",
        tab="tela",
        video_mode="ref2va",
        recipe=REF2VA_DEFAULT,
    ),
    _ModelSlotSpec(
        slot_id="ref2va_singularity_v3",
        name="Ref2VA · Singularity V3 动感",
        short_label="Singularity V3",
        category="video",
        tab="tela",
        video_mode="ref2va",
        recipe=REF2VA_SINGULARITY_V3,
    ),
    _ModelSlotSpec(
        slot_id="ref2va_w4a8",
        name="Ref2VA · INT4 轻量极速",
        short_label="Ref2VA INT4",
        category="video",
        tab="tela",
        video_mode="ref2va",
        recipe=REF2VA_FAST,
    ),
    _ModelSlotSpec(
        slot_id="viggle_swap_int4",
        name="Viggle Remake · 角色换人 INT4",
        short_label="Viggle 换人",
        category="video",
        tab="tela",
        video_mode="remake",
        recipe=VIGGLE_SWAP_DEFAULT,
    ),
)


_MODEL_SLOT_MAP: dict[str, _ModelSlotSpec] = {s.slot_id: s for s in _DEFAULT_MODEL_SLOTS}


def resolve_model_slot(slot_id: str) -> _ModelSlotSpec | None:
    """按模型槽位 ID 返回对应的标准配方定义。"""
    return _MODEL_SLOT_MAP.get(slot_id)


def _match_resident_slot(recipe: Recipe) -> str:
    if isinstance(recipe, ImageRecipe):
        if recipe.model == "qwen-image-2.1-turbo":
            return "qwen_image_21_turbo"
        if recipe.model == "flux-3-klein":
            return "flux3_klein"
        if is_diffusers_image_model(recipe.model):
            return recipe.model
        if recipe.model == "ideogram-4.6":
            return "ideogram_46"
        if recipe.model == "tela-image-w4a8":
            return "h3_image_int4"
        return "h3_image"
    if recipe.model in ("tela-viggle-swap-w4a8", "tela-viggle-edit-w4a8"):
        return "viggle_swap_int4"
    if recipe.model == "tela-ref2va-singularity-v3":
        return "ref2va_singularity_v3"
    if recipe.model == "tela-ref2va-w4a8":
        return "ref2va_w4a8"
    if recipe.model == "tela-ref2va-int8":
        return "ref2va_int8"
    if recipe.model == "tela-w4a8":
        return "pih3_int4"
    if recipe.decoder == "dwd":
        return "pih3_dwd"
    return "pih3_vae"


def _weight_role(weight: Weight) -> str:
    p = weight.path.lower()
    if "diffusion_models" in p or "dit/" in p or "singularity" in p:
        return "DiT 主干"
    if "text_encoders" in p or "qwen3vl" in p:
        return "文本编码器"
    if "loras" in p or "adapter" in p or "anyflow" in p:
        return "适配器"
    if "audio" in p:
        return "音频 VAE"
    return "解码器 VAE"


def _format_switch_label(
    *,
    tier: ResidencyTier,
    transition: TransitionKind,
    seconds: float,
    missing_gib: float,
) -> str:
    if tier == "vram" or (transition == "reuse" and seconds <= 0.1):
        return "0s 免重载"
    sec_i = max(1, round(seconds))
    if tier == "not_downloaded" and missing_gib > 0.01:
        return f"缺 {missing_gib:.1f}G · 约 {sec_i}s"
    if transition == "park_resume":
        return f"约 {sec_i}s 热恢复"
    if transition == "lora_switch":
        return f"约 {sec_i}s 切适配器"
    return f"约 {sec_i}s"


def _default_lookup_cached(weight: Weight) -> Path | None:
    try:
        hub: Any = importlib.import_module("huggingface_hub")
        found = hub.try_to_load_from_cache(
            weight.repo,
            weight.path,
            revision=weight.revision,
        )
    except Exception:
        return None
    if not isinstance(found, str):
        return None
    p = Path(found).resolve()
    return p if p.is_file() else None


def _default_lookup_diffusers_repo_cached(repo_id: str) -> bool:
    """零磁盘读取探测 Diffusers 仓库索引文件是否已存在于本地 HuggingFace 缓存。"""
    try:
        hub: Any = importlib.import_module("huggingface_hub")
        for idx_file in ("model_index.json", "modular_model_index.json"):
            found = hub.try_to_load_from_cache(repo_id, idx_file)
            if isinstance(found, str) and Path(found).is_file():
                return True
    except Exception:
        return False
    return False


def build_model_residency_snapshot(
    *,
    resident_recipe: Recipe | None,
    resident_video_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None,
    resident_short_label: str | None,
    tela_resident: bool,
    tela_parked: bool,
    estimator: QueueTimingEstimator,
    parked_slots: Sequence[ParkedSlotInfo] = (),
    diffusers_parked: Sequence[DiffusersParkedInfo] = (),
    diffusers_repo_resolver: Callable[[str], str] | None = None,
    prewarm_status: dict[str, Any] | None = None,
    mock: bool = False,
    lookup_cached_fn: Callable[[Weight], Path | None] | None = None,
    sample_ram_fn: Callable[[Path], float | None] | None = None,
) -> ModelResidencyResponse:
    """扫描各模型在显存/内存(热停泊池+Page Cache)/硬盘的分布并估算切换耗时，按层级排序。"""
    lookup = lookup_cached_fn or _default_lookup_cached
    sampler = sample_ram_fn or sample_file_page_cache_ratio

    resident_slot_id: str | None = None
    resident_aff: AffinityState | None = None
    if tela_resident and resident_recipe is not None:
        resident_slot_id = _match_resident_slot(resident_recipe)
        resident_aff = recipe_affinity(resident_recipe, parked=tela_parked)

    parked_by_slot_id: dict[str, ParkedSlotInfo] = {}
    diffusers_parked_by_slot_id: dict[str, DiffusersParkedInfo] = {}
    parked_affinities: list[AffinityState] = []
    for pinfo in parked_slots:
        psid = _match_resident_slot(pinfo.recipe)
        parked_by_slot_id[psid] = pinfo
        parked_affinities.append(recipe_affinity(pinfo.recipe, parked=True))
    for dinfo in diffusers_parked:
        dsid = _match_resident_slot(dinfo.recipe)
        diffusers_parked_by_slot_id[dsid] = dinfo
        parked_affinities.append(recipe_affinity(dinfo.recipe, parked=True))

    # 共享权重（如 32B 文本编码器、Video VAE）在同次请求中只查一次 HF 缓存与 mincore(2)
    weight_probe_cache: dict[tuple[str, str, str], tuple[Path | None, float | None, int]] = {}
    probe_supported = False

    def _probe_weight(w: Weight) -> tuple[Path | None, float | None]:
        nonlocal probe_supported
        key = (w.repo, w.revision, w.path)
        if key in weight_probe_cache:
            p_cached, r_cached, _ = weight_probe_cache[key]
            return p_cached, r_cached
        w_size = max(1, int(w.size))
        if mock and lookup_cached_fn is None:
            weight_probe_cache[key] = (Path(w.name), 0.0, w_size)
            return Path(w.name), 0.0
        path = lookup(w)
        ratio: float | None = None
        if path is not None:
            ratio = sampler(path)
            if ratio is not None:
                probe_supported = True
        weight_probe_cache[key] = (path, ratio, w_size)
        return path, ratio

    items: list[tuple[tuple[Any, ...], ModelResidencyItem]] = []

    for default_idx, slot in enumerate(_DEFAULT_MODEL_SLOTS):
        is_matched = resident_slot_id == slot.slot_id and resident_recipe is not None
        parked_info = parked_by_slot_id.get(slot.slot_id)
        dparked_info = diffusers_parked_by_slot_id.get(slot.slot_id)
        eff_recipe: Recipe = (
            resident_recipe
            if is_matched and resident_recipe is not None
            else (
                parked_info.recipe
                if parked_info is not None
                else (dparked_info.recipe if dparked_info is not None else slot.recipe)
            )
        )
        eff_vmode = (
            resident_video_mode
            if (is_matched and slot.tab == "tela" and resident_video_mode is not None)
            else (
                parked_info.video_mode
                if (parked_info is not None and slot.tab == "tela" and parked_info.video_mode)
                else slot.video_mode
            )
        )
        eff_short = (
            resident_short_label if (is_matched and resident_short_label) else slot.short_label
        )

        # 隔离 Diffusers 轻量小模型分支（Qwen-Image 2.1 / FLUX 3 Klein）
        if isinstance(eff_recipe, ImageRecipe) and is_diffusers_image_model(eff_recipe.model):
            dspec = DIFFUSERS_MODEL_SPECS[eff_recipe.model]
            d_total_gib = round(dspec.estimated_ram_gib, 2)
            is_vram = is_matched and tela_resident and not tela_parked
            is_parked = (not is_vram) and (
                dparked_info is not None or (is_matched and tela_resident and tela_parked)
            )
            repo_id = (
                diffusers_repo_resolver(eff_recipe.model)
                if diffusers_repo_resolver is not None
                else dspec.default_repo_id
            )
            cached_repo = (
                True
                if (is_vram or is_parked or (mock and lookup_cached_fn is None))
                else _default_lookup_diffusers_repo_cached(repo_id)
            )
            if is_vram:
                d_tier: ResidencyTier = "vram"
                d_state_label = "显存中"
                d_est_switch_s = 0.0
                d_transition: TransitionKind = "reuse"
                d_ram_pct = 0.0
                d_disk_only_pct = 0.0
                d_ram_gib = 0.0
                d_disk_only_gib = 0.0
                d_missing_gib = 0.0
                d_parked_ram_gib = 0.0
            elif is_parked:
                d_tier = "ram"
                d_state_label = "内存热停泊"
                d_est_switch_s = 2.5 if eff_recipe.model == "flux-3-klein" else 3.0
                d_transition = "park_resume"
                d_ram_pct = 100.0
                d_disk_only_pct = 0.0
                d_ram_gib = d_total_gib
                d_disk_only_gib = 0.0
                d_missing_gib = 0.0
                d_parked_ram_gib = d_total_gib
            elif cached_repo:
                d_tier = "disk"
                d_state_label = "硬盘已缓存"
                d_est_switch_s = round(max(6.0, estimator.estimate_load_s("cold_diffusers")), 1)
                d_transition = "cold_diffusers"
                d_ram_pct = 0.0
                d_disk_only_pct = 100.0
                d_ram_gib = 0.0
                d_disk_only_gib = d_total_gib
                d_missing_gib = 0.0
                d_parked_ram_gib = 0.0
            else:
                d_tier = "not_downloaded"
                d_state_label = f"按需下载 · 约 {d_total_gib:.1f}G"
                d_est_switch_s = round(max(8.0, estimator.estimate_load_s("cold_diffusers")), 1)
                d_transition = "cold_diffusers"
                d_ram_pct = 0.0
                d_disk_only_pct = 0.0
                d_ram_gib = 0.0
                d_disk_only_gib = 0.0
                d_missing_gib = d_total_gib
                d_parked_ram_gib = 0.0

            d_switch_label = _format_switch_label(
                tier=d_tier,
                transition=d_transition,
                seconds=d_est_switch_s,
                missing_gib=d_missing_gib,
            )
            d_item = ModelResidencyItem(
                id=slot.slot_id,
                name=slot.name,
                short_label=eff_short,
                detail_label=eff_recipe.label,
                category=slot.category,
                tab=slot.tab,
                video_mode=None,
                model_id=eff_recipe.model,
                tier=d_tier,
                state_label=d_state_label,
                is_resident_vram=is_vram,
                is_parked_ram=is_parked,
                can_prewarm=(not is_vram) and (not is_parked) and dspec.ram_cacheable,
                can_evict=is_parked,
                parked_ram_gib=round(d_parked_ram_gib, 1),
                ram_cached_pct=d_ram_pct,
                disk_only_pct=d_disk_only_pct,
                ram_cached_gib=d_ram_gib,
                disk_only_gib=d_disk_only_gib,
                missing_gib=d_missing_gib,
                total_gib=d_total_gib,
                estimated_switch_seconds=round(d_est_switch_s, 1),
                switch_label=d_switch_label,
                transition=d_transition,
                recipe=eff_recipe.model_dump(),
                components=(),
            )
            d_sort_key = (
                _TIER_RANK[d_tier],
                0 if is_parked else 1,
                -d_ram_pct,
                d_est_switch_s,
                default_idx,
            )
            items.append((d_sort_key, d_item))
            continue

        weights = resolve_recipe_weights(eff_recipe)
        total_bytes = 0
        cached_disk_bytes = 0
        ram_bytes = 0
        missing_bytes = 0
        dit_total_bytes = 0
        dit_ram_bytes = 0
        components: list[ModelWeightComponent] = []

        for w in weights:
            w_size = max(1, int(w.size))
            total_bytes += w_size
            path, raw_ratio = _probe_weight(w)
            cached = path is not None
            ratio = (
                max(0.0, min(1.0, float(raw_ratio))) if (cached and raw_ratio is not None) else 0.0
            )
            role = _weight_role(w)
            if role == "DiT 主干":
                dit_total_bytes += w_size
                if cached:
                    dit_ram_bytes += round(w_size * ratio)
            if cached:
                cached_disk_bytes += w_size
                ram_bytes += round(w_size * ratio)
            else:
                missing_bytes += w_size
            components.append(
                ModelWeightComponent(
                    name=Path(w.path).name,
                    role=role,
                    size_gib=round(w_size / 2**30, 2),
                    cached_on_disk=cached,
                    ram_pct=round(ratio * 100.0, 1),
                )
            )

        total_bytes = max(1, total_bytes)
        ram_pct = round(min(100.0, max(0.0, 100.0 * ram_bytes / total_bytes)), 1)
        dit_ram_pct = (
            round(min(100.0, max(0.0, 100.0 * dit_ram_bytes / dit_total_bytes)), 1)
            if dit_total_bytes > 0
            else ram_pct
        )
        disk_only_bytes = max(0, cached_disk_bytes - ram_bytes)
        disk_only_pct = round(min(100.0, max(0.0, 100.0 * disk_only_bytes / total_bytes)), 1)
        ram_gib = round(ram_bytes / 2**30, 2)
        disk_only_gib = round(disk_only_bytes / 2**30, 2)
        missing_gib = round(missing_bytes / 2**30, 2)
        total_gib = round(total_bytes / 2**30, 2)

        target_aff = recipe_affinity(eff_recipe, parked=False)
        transition = classify_transition(
            resident_aff, target_aff, parked_affinities=parked_affinities
        )

        is_vram = is_matched and tela_resident and not tela_parked
        is_parked = (not is_vram) and (
            (is_matched and tela_resident and tela_parked) or parked_info is not None
        )
        parked_ram_gib = parked_info.est_ram_gib if parked_info is not None else 0.0
        # 若跨槽位热停泊恢复需要先把当前显存进程 park (<1s)，额外计 +1s
        has_other_vram = (
            tela_resident
            and not tela_parked
            and resident_recipe is not None
            and pool_slot_key(resident_recipe) != pool_slot_key(eff_recipe)
        )

        if is_vram:
            tier: ResidencyTier = "vram"
            state_label = "显存中"
            est_switch_s = 0.0
            transition = "reuse"
            ram_pct = 0.0
            disk_only_pct = 0.0
        elif is_parked:
            tier = "ram"
            state_label = "内存热停泊"
            est_switch_s = round(
                estimator.estimate_load_s("park_resume") + (1.0 if has_other_vram else 0.0), 1
            )
            transition = "park_resume"
            ram_pct = 100.0
            disk_only_pct = 0.0
            ram_gib = total_gib
            disk_only_gib = 0.0
        elif missing_bytes > 0:
            tier = "not_downloaded"
            state_label = f"未下载 · 缺 {missing_gib:.1f}G"
            base_s = estimator.estimate_load_s(transition)
            if transition == "backbone_switch":
                base_s = min(base_s, estimator.estimate_load_s("cold_h3"))
            if eff_recipe.model in (
                "tela-image-w4a8",
                "tela-ref2va-w4a8",
                "tela-w4a8",
                "tela-viggle-swap-w4a8",
                "tela-viggle-edit-w4a8",
            ):
                base_s = min(base_s, 36.0)
            est_switch_s = round(max(8.0, base_s * (1.0 - 0.70 * (ram_pct / 100.0))), 1)
        else:
            eff_ram_for_speed = max(ram_pct, dit_ram_pct * 0.90) if dit_ram_pct >= 85.0 else ram_pct
            if ram_pct >= 85.0:
                tier = "ram"
                state_label = f"内存 {ram_pct:.0f}%"
            elif dit_ram_pct >= 85.0:
                tier = "ram"
                state_label = f"DiT 已入内存 ({dit_ram_pct:.0f}%)"
            elif ram_pct >= 5.0:
                tier = "hybrid"
                state_label = f"内存 {ram_pct:.0f}% · 硬盘 {disk_only_pct:.0f}%"
            else:
                tier = "disk"
                state_label = "硬盘已缓存"

            if transition == "reuse":
                est_switch_s = 0.0
            elif transition in ("park_resume", "lora_switch"):
                est_switch_s = estimator.estimate_load_s(transition)
            else:
                base_s = estimator.estimate_load_s(transition)
                if transition == "backbone_switch":
                    base_s = min(base_s, estimator.estimate_load_s("cold_h3"))
                if eff_recipe.model in (
                    "tela-image-w4a8",
                    "tela-ref2va-w4a8",
                    "tela-w4a8",
                    "tela-viggle-swap-w4a8",
                    "tela-viggle-edit-w4a8",
                ):
                    base_s = min(base_s, 36.0)
                min_floor = 5.0 if transition == "cold_ideogram" else 8.0
                est_switch_s = round(
                    max(min_floor, base_s * (1.0 - 0.70 * (eff_ram_for_speed / 100.0))), 1
                )

        switch_label = _format_switch_label(
            tier=tier,
            transition=transition,
            seconds=est_switch_s,
            missing_gib=missing_gib,
        )

        can_prewarm = not is_vram and not is_parked and missing_bytes == 0
        can_evict = is_parked
        item = ModelResidencyItem(
            id=slot.slot_id,
            name=slot.name,
            short_label=eff_short,
            detail_label=eff_recipe.label,
            category=slot.category,
            tab=slot.tab,
            video_mode=eff_vmode,
            model_id=eff_recipe.model,
            tier=tier,
            state_label=state_label,
            is_resident_vram=is_vram,
            is_parked_ram=is_parked,
            can_prewarm=can_prewarm,
            can_evict=can_evict,
            parked_ram_gib=round(parked_ram_gib, 1),
            ram_cached_pct=ram_pct,
            disk_only_pct=disk_only_pct,
            ram_cached_gib=ram_gib,
            disk_only_gib=disk_only_gib,
            missing_gib=missing_gib,
            total_gib=total_gib,
            estimated_switch_seconds=round(est_switch_s, 1),
            switch_label=switch_label,
            transition=transition,
            recipe=eff_recipe.model_dump(),
            components=tuple(components),
        )
        sort_key = (
            _TIER_RANK[tier],
            0 if is_parked else 1,
            -ram_pct,
            est_switch_s,
            default_idx,
        )
        items.append((sort_key, item))

    items.sort(key=lambda pair: pair[0])
    unique_models_ram_bytes = 0
    for path_c, ratio_c, size_c in weight_probe_cache.values():
        if path_c is not None and ratio_c is not None and ratio_c > 0.0:
            unique_models_ram_bytes += round(size_c * max(0.0, min(1.0, float(ratio_c))))
    models_ram_cached_gib = round(unique_models_ram_bytes / 2**30, 2)
    prewarm = (
        ModelPrewarmStatus.model_validate(prewarm_status)
        if prewarm_status is not None
        else ModelPrewarmStatus()
    )
    parked_pool_count = sum(1 for _, m in items if m.is_parked_ram)
    parked_pool_ram_gib = round(sum(m.parked_ram_gib for _, m in items if m.is_parked_ram), 1)
    return ModelResidencyResponse(
        page_cache_probe_supported=probe_supported,
        models_ram_cached_gib=models_ram_cached_gib,
        parked_pool_count=parked_pool_count,
        parked_pool_ram_gib=parked_pool_ram_gib,
        prewarm=prewarm,
        models=tuple(item for _, item in items),
    )
