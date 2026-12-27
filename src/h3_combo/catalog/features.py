from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from h3_combo.catalog.components import ComponentId


class FeatureId(StrEnum):
    """用户可按需加载/卸载的 H3 全家桶功能标识。"""

    # 图片家族
    IMAGE_T2I = "image_t2i"
    IMAGE_EDIT = "image_edit"
    IMAGE_CONTROLNET = "image_controlnet"
    IMAGE_QWEN_21 = "image_qwen_21"
    IMAGE_QWEN_21_TURBO = "image_qwen_21_turbo"
    IMAGE_FLUX3_KLEIN = "image_flux3_klein"
    # 视频通用生成（FL2VA）
    VIDEO_FLASH_FL2VA = "video_flash_fl2va"
    VIDEO_PRUNED_FL2VA = "video_pruned_fl2va"
    VIDEO_PRO_FL2VA = "video_pro_fl2va"
    # 视频精准控镜头（ControlNet-Union）
    VIDEO_CONTROLNET_PRUNED = "video_controlnet_pruned"
    VIDEO_CONTROLNET_PRO = "video_controlnet_pro"
    # 视频多参考编辑（Ref2VA）
    VIDEO_FLASH_REF2VA = "video_flash_ref2va"
    VIDEO_PRUNED_REF2VA = "video_pruned_ref2va"
    VIDEO_PRO_REF2VA = "video_pro_ref2va"
    # 角色换人与全景重拍（Viggle）
    VIDEO_VIGGLE_ANIMATE = "video_viggle_animate"
    VIDEO_VIGGLE_REMAKE = "video_viggle_remake"


class FeatureModality(StrEnum):
    """功能所属模态分类。"""

    IMAGE = "image"
    VIDEO = "video"


class FeatureCategory(StrEnum):
    """面向创作者 UI 分组展示的模型功能类别。"""

    VIDEO_GEN = "video_gen"
    VIDEO_CONTROL = "video_control"
    VIDEO_EDIT = "video_edit"
    VIDEO_VIGGLE = "video_viggle"
    IMAGE_OMNI = "image_omni"
    IMAGE_CONTROL = "image_control"
    IMAGE_QWEN = "image_qwen"
    IMAGE_FLUX3 = "image_flux3"


class QualityPreset(StrEnum):
    """用于动态估算推理峰值激活显存的分辨率/画质档位。"""

    P480 = "480p"
    P720 = "720p"
    P1080 = "1080p"
    IMG_1K = "1k"
    IMG_2K = "2k"
    IMG_4K = "4k"


class FeatureSpec(BaseModel):
    """将上层功能映射到去重后的底层组件依赖清单与创作者展示文案。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: FeatureId
    display_name: str
    modality: FeatureModality
    category: FeatureCategory
    primary_component: ComponentId
    dependencies: tuple[ComponentId, ...]
    default_steps: int
    default_guidance_scale: float
    is_distilled_flash: bool
    ephemeral: bool
    supports_editing: bool
    uses_controlnet: bool = False
    use_case: str
    speed_hint: str
    recommended_for: str = ""
    description: str
    cuda_supported: bool = True
    unsupported_reason: str | None = None


FEATURES: dict[FeatureId, FeatureSpec] = {
    # ------------------------------------------------------------------
    # 图片全家桶
    # ------------------------------------------------------------------
    FeatureId.IMAGE_T2I: FeatureSpec(
        id=FeatureId.IMAGE_T2I,
        display_name="H3-Image 33B（生图 & 修图）",
        modality=FeatureModality.IMAGE,
        category=FeatureCategory.IMAGE_OMNI,
        primary_component=ComponentId.H3_IMAGE_DIT_33B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_IMAGE_VAE,
            ComponentId.H3_IMAGE_DIT_33B,
        ),
        default_steps=6,
        default_guidance_scale=1.0,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=False,
        use_case="文字直接生成最高 4K 大图；上传参考图即自动变多图修图",
        speed_hint="旗舰 · 6步",
        recommended_for="高清直出",
        description="基于 MiniMax-H3-Image 的原生高清文生图，最高直出 4K（16MP）。",
    ),
    FeatureId.IMAGE_EDIT: FeatureSpec(
        id=FeatureId.IMAGE_EDIT,
        display_name="H3-Image 多图参考编辑（33B）",
        modality=FeatureModality.IMAGE,
        category=FeatureCategory.IMAGE_OMNI,
        primary_component=ComponentId.H3_IMAGE_DIT_33B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_IMAGE_VAE,
            ComponentId.H3_IMAGE_DIT_33B,
        ),
        default_steps=6,
        default_guidance_scale=1.0,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=True,
        use_case="上传 1–16 张参考图进行换装、换背景与多图融合，0 额外显存",
        speed_hint="旗舰 · 6步",
        recommended_for="多图合成修图",
        description=(
            "单图/多图指令编辑（最多 16 张参考图，使用 <Picture N> 语法）；"
            "与 H3-Image 文生图 100% 复用权重（额外权重占用 0 GB）。"
        ),
    ),
    FeatureId.IMAGE_CONTROLNET: FeatureSpec(
        id=FeatureId.IMAGE_CONTROLNET,
        display_name="H3-Image ControlNet-Union 33B",
        modality=FeatureModality.IMAGE,
        category=FeatureCategory.IMAGE_CONTROL,
        primary_component=ComponentId.H3_IMAGE_DIT_33B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_IMAGE_VAE,
            ComponentId.H3_IMAGE_DIT_33B,
            ComponentId.H3_CONTROLNET_UNION_IMAGE,
        ),
        default_steps=28,
        default_guidance_scale=4.0,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=True,
        uses_controlnet=True,
        use_case="按参考图的线稿、景深、人物骨架或局部重绘精准控制构图",
        speed_hint="控图 · 暂未支持",
        recommended_for="精准构图",
        description=(
            "在 H3-Image 33B 基础上叠加轻量 2GB ControlNet-Union 控制分支，"
            "支持 Canny/Depth/Pose/HED/局部重绘。"
        ),
        cuda_supported=False,
        unsupported_reason=(
            "上游 Diffusers 尚未原生支持 VideoX-Fun ControlNet-Union 分支，暂不可用"
        ),
    ),
    FeatureId.IMAGE_QWEN_21: FeatureSpec(
        id=FeatureId.IMAGE_QWEN_21,
        display_name="Qwen-Image 2.1（7B 全能·透明图）",
        modality=FeatureModality.IMAGE,
        category=FeatureCategory.IMAGE_QWEN,
        primary_component=ComponentId.QWEN_IMAGE_21_DIT_7B,
        dependencies=(
            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
            ComponentId.QWEN_IMAGE_21_VAE,
            ComponentId.QWEN_IMAGE_21_DIT_7B,
        ),
        default_steps=40,
        default_guidance_scale=4.0,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=True,
        use_case="原生 RGBA 透明底直出/抠图、顶级中英文排版与最多 10 图精细融合",
        speed_hint="高精细 · 40步",
        recommended_for="透明图 & 文字海报",
        description=(
            "通义千问 7B 单流全能生图与编辑模型，原生支持透明通道 PNG 生成/主体抠图、"
            "精准海报文字渲染及最多 10 张参考图融合。"
        ),
    ),
    FeatureId.IMAGE_QWEN_21_TURBO: FeatureSpec(
        id=FeatureId.IMAGE_QWEN_21_TURBO,
        display_name="Qwen-Image 2.1 Turbo（8 步极速·透明图）",
        modality=FeatureModality.IMAGE,
        category=FeatureCategory.IMAGE_QWEN,
        primary_component=ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
        dependencies=(
            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
            ComponentId.QWEN_IMAGE_21_VAE,
            ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
        ),
        default_steps=8,
        default_guidance_scale=1.0,
        is_distilled_flash=True,
        ephemeral=False,
        supports_editing=True,
        use_case="8 步秒出透明底贴纸/图标与多图修图，与 2.1 标准版共享编码器与 RGBA VAE",
        speed_hint="极速 · 8步",
        recommended_for="秒出透明图",
        description=(
            "Qwen-Image 2.1 官方 8 步极速加速版（CFG=1.0），同样完整支持原生透明通道、"
            "主体抠图与 10 图融合编辑。"
        ),
    ),
    FeatureId.IMAGE_FLUX3_KLEIN: FeatureSpec(
        id=FeatureId.IMAGE_FLUX3_KLEIN,
        display_name="FLUX.3 Image Klein（5.6B · 坐标框精修）",
        modality=FeatureModality.IMAGE,
        category=FeatureCategory.IMAGE_FLUX3,
        primary_component=ComponentId.FLUX3_KLEIN_DIT_5B,
        dependencies=(
            ComponentId.FLUX3_KLEIN_TEXT_ENCODER,
            ComponentId.FLUX3_KLEIN_VAE,
            ComponentId.FLUX3_KLEIN_DIT_5B,
        ),
        default_steps=16,
        default_guidance_scale=1.0,
        is_distilled_flash=True,
        ephemeral=False,
        supports_editing=True,
        use_case="5.6B 超省显存 16 步出片，原生支持 0–1000 坐标框精准排版/改移删与 10 图合成",
        speed_hint="轻快 · 16步",
        recommended_for="坐标框精准编辑",
        description=(
            "Black Forest Labs 5.6B 开源图像生成与精修模型，支持画框指定物体位置、"
            "框内局部改写、移动物体或一键消除，轻松与视频模型共存。"
        ),
    ),
    # ------------------------------------------------------------------
    # 视频通用生成（FL2VA）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_FLASH_FL2VA: FeatureSpec(
        id=FeatureId.VIDEO_FLASH_FL2VA,
        display_name="FL2VA HyperFlow Flash 14B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_GEN,
        primary_component=ComponentId.H3_FLASH_FL2VA_14B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_FLASH_FL2VA_14B,
        ),
        default_steps=6,
        default_guidance_scale=1.0,
        is_distilled_flash=True,
        ephemeral=False,
        supports_editing=False,
        use_case="4–8 步极速出片，适合文字/首尾帧快速试画面与批量抽卡",
        speed_hint="极速 · 6步",
        recommended_for="最快出片",
        description=(
            "4-8 步极速抽卡（CFG=1.0），支持文生视频、图生视频与首尾帧插值，"
            "同步输出 32kHz 立体声音轨。"
        ),
    ),
    FeatureId.VIDEO_PRUNED_FL2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRUNED_FL2VA,
        display_name="FL2VA Pruned 20B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_GEN,
        primary_component=ComponentId.H3_PRUNED_FL2VA_20B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_PRUNED_FL2VA_20B,
        ),
        default_steps=20,
        default_guidance_scale=4.5,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=False,
        use_case="画质接近旗舰且显存更省，文生/首尾帧日常主力首选",
        speed_hint="均衡 · 20步",
        recommended_for="日常主力",
        description="20B 剪枝均衡版文生/图生/首尾帧视频+立体声模型，兼顾速度与电影质感。",
    ),
    FeatureId.VIDEO_PRO_FL2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRO_FL2VA,
        display_name="FL2VA 33B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_GEN,
        primary_component=ComponentId.H3_PRO_FL2VA_33B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_PRO_FL2VA_33B,
        ),
        default_steps=28,
        default_guidance_scale=5.0,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=False,
        use_case="33B 满血电影级画质与物理动态，适合最终成片与首尾帧大片",
        speed_hint="旗舰 · 28步",
        recommended_for="最高画质",
        description=(
            "33B 满血电影质感视频+立体声生成（20-30 步，支持 MagCache/FirstBlockCache 加速）。"
        ),
    ),
    # ------------------------------------------------------------------
    # 视频精准控镜头（ControlNet-Union）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_CONTROLNET_PRUNED: FeatureSpec(
        id=FeatureId.VIDEO_CONTROLNET_PRUNED,
        display_name="FL2VA ControlNet-Union Pruned 20B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_CONTROL,
        primary_component=ComponentId.H3_PRUNED_FL2VA_20B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_PRUNED_FL2VA_20B,
            ComponentId.H3_CONTROLNET_UNION_VIDEO,
        ),
        default_steps=20,
        default_guidance_scale=4.5,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=True,
        uses_controlnet=True,
        use_case="轻量精准控镜头：按参考视频的线稿/景深/骨架重绘，省显存",
        speed_hint="控镜 · 暂未支持",
        recommended_for="精准控镜头",
        description=(
            "20B 剪枝主干叠加 2GB ControlNet-Union 分支，按 Canny/Depth/Pose/HED 精准控视频。"
        ),
        cuda_supported=False,
        unsupported_reason=(
            "上游 Diffusers 尚未原生支持 VideoX-Fun ControlNet-Union 分支，暂不可用"
        ),
    ),
    FeatureId.VIDEO_CONTROLNET_PRO: FeatureSpec(
        id=FeatureId.VIDEO_CONTROLNET_PRO,
        display_name="FL2VA ControlNet-Union 33B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_CONTROL,
        primary_component=ComponentId.H3_PRO_FL2VA_33B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_PRO_FL2VA_33B,
            ComponentId.H3_CONTROLNET_UNION_VIDEO,
        ),
        default_steps=28,
        default_guidance_scale=5.0,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=True,
        uses_controlnet=True,
        use_case="旗舰精准控镜头：33B 满血按边缘/景深/人物骨架高质量重绘视频",
        speed_hint="旗舰控镜 · 暂未支持",
        recommended_for="影视级控镜",
        description=(
            "33B 旗舰主干叠加 2GB ControlNet-Union 分支，与 FL2VA 33B 100% 复用主干权重。"
        ),
        cuda_supported=False,
        unsupported_reason=(
            "上游 Diffusers 尚未原生支持 VideoX-Fun ControlNet-Union 分支，暂不可用"
        ),
    ),
    # ------------------------------------------------------------------
    # 视频多参考编辑（Ref2VA）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_FLASH_REF2VA: FeatureSpec(
        id=FeatureId.VIDEO_FLASH_REF2VA,
        display_name="Ref2VA HyperFlow Flash 14B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_EDIT,
        primary_component=ComponentId.H3_FLASH_REF2VA_14B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_FLASH_REF2VA_14B,
        ),
        default_steps=6,
        default_guidance_scale=1.0,
        is_distilled_flash=True,
        ephemeral=False,
        supports_editing=True,
        use_case="极速多参考改片：用人物图、动作视频与音频 6 步快速融合编辑",
        speed_hint="极速 · 6步",
        recommended_for="快速多参考",
        description="4-8 步极速全能多参考视频生成与指令视频编辑，支持上传参考图片、视频与音频。",
    ),
    FeatureId.VIDEO_PRUNED_REF2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRUNED_REF2VA,
        display_name="Ref2VA Pruned 20B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_EDIT,
        primary_component=ComponentId.H3_PRUNED_REF2VA_20B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_PRUNED_REF2VA_20B,
        ),
        default_steps=20,
        default_guidance_scale=4.5,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=True,
        use_case="均衡多参考改片：高主体一致性、保留参考人物与声音且更省显存",
        speed_hint="均衡 · 20步",
        recommended_for="多参考主力",
        description="20B 剪枝多参考视频生成与编辑模型，支持多图、参考视频与音频融合。",
    ),
    FeatureId.VIDEO_PRO_REF2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRO_REF2VA,
        display_name="Ref2VA 33B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_EDIT,
        primary_component=ComponentId.H3_PRO_REF2VA_33B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_PRO_REF2VA_33B,
        ),
        default_steps=28,
        default_guidance_scale=5.0,
        is_distilled_flash=False,
        ephemeral=True,
        supports_editing=True,
        use_case="旗舰多参考改片：33B 电影级多图/多视频/音频综合重制",
        speed_hint="旗舰 · 28步",
        recommended_for="最高一致性",
        description=(
            "33B 旗舰多参考视频生成与 V2V 编辑（最多 9 图 + 3 视频 + 音频），空闲后自动卸载。"
        ),
    ),
    # ------------------------------------------------------------------
    # 角色换人与全景重拍（Viggle）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_VIGGLE_ANIMATE: FeatureSpec(
        id=FeatureId.VIDEO_VIGGLE_ANIMATE,
        display_name="Viggle Animate Pruned 20B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_VIGGLE,
        primary_component=ComponentId.H3_VIGGLE_ANIMATE_20B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_VIGGLE_ANIMATE_20B,
        ),
        default_steps=6,
        default_guidance_scale=1.0,
        is_distilled_flash=True,
        ephemeral=False,
        supports_editing=True,
        use_case="角色一键换人：传原动作视频 + 新角色图，免骨架、免文字无缝换角",
        speed_hint="极速换角 · 6步",
        recommended_for="视频换主角",
        description="基于 MiniMax-H3 的 DMD 少步角色替换模型，保留原镜头动作精准替换人物。",
    ),
    FeatureId.VIDEO_VIGGLE_REMAKE: FeatureSpec(
        id=FeatureId.VIDEO_VIGGLE_REMAKE,
        display_name="Viggle Remake Pruned 20B",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_VIGGLE,
        primary_component=ComponentId.H3_VIGGLE_REMAKE_20B,
        dependencies=(
            ComponentId.H3_TEXT_ENCODER,
            ComponentId.H3_VIDEO_VAE,
            ComponentId.H3_VIGGLE_REMAKE_20B,
        ),
        default_steps=6,
        default_guidance_scale=1.0,
        is_distilled_flash=True,
        ephemeral=False,
        supports_editing=True,
        use_case="视频全景重拍：保留原动作与镜头，替换角色、道具、天气或整片背景",
        speed_hint="极速重拍 · 6步",
        recommended_for="整片换景换物",
        description="Viggle 全景重拍模型，支持多角色替换、道具增删、天气光影与整体风格重制。",
    ),
}


def get_feature_spec(feature_id: FeatureId) -> FeatureSpec:
    """获取指定功能的不可变规格定义。"""
    return FEATURES[feature_id]


def estimate_peak_activation_vram(
    feature_id: FeatureId,
    quality: QualityPreset,
    duration_sec: float = 5.0,
) -> float:
    """估算单次任务推理时的峰值激活显存（“草稿纸”空间，单位：GB）。"""
    spec = FEATURES[feature_id]
    cn_extra = 1.5 if spec.uses_controlnet else 0.0

    if spec.modality == FeatureModality.IMAGE:
        is_lightweight_image = spec.primary_component in (
            ComponentId.QWEN_IMAGE_21_DIT_7B,
            ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
            ComponentId.FLUX3_KLEIN_DIT_5B,
        )
        scale = 0.65 if is_lightweight_image else 1.0
        match quality:
            case QualityPreset.IMG_1K | QualityPreset.P480:
                return round(3.0 * scale + cn_extra, 2)
            case QualityPreset.IMG_2K | QualityPreset.P720:
                return round(4.5 * scale + cn_extra, 2)
            case QualityPreset.IMG_4K | QualityPreset.P1080:
                return round(7.0 * scale + cn_extra, 2)

    duration_scale = max(0.7, min(duration_sec / 5.0, 2.2))
    base_video_act: float
    match quality:
        case QualityPreset.P480 | QualityPreset.IMG_1K:
            base_video_act = 6.0
        case QualityPreset.P720 | QualityPreset.IMG_2K:
            base_video_act = 10.0
        case QualityPreset.P1080 | QualityPreset.IMG_4K:
            base_video_act = 14.0

    # 33B 旗舰 > 20B 剪枝 > 14B 蒸馏
    if spec.is_distilled_flash:
        backbone_factor = 1.0
    elif spec.primary_component in (
        ComponentId.H3_PRUNED_FL2VA_20B,
        ComponentId.H3_PRUNED_REF2VA_20B,
    ):
        backbone_factor = 1.05
    else:
        backbone_factor = 1.15
    return round(min(base_video_act * duration_scale * backbone_factor + cn_extra, 23.5), 2)
