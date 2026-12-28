from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from h3_combo.catalog.components import ComponentId


class FeatureId(StrEnum):
    """用户可按需加载/卸载的 H3 全家桶功能标识。"""

    # 图片家族
    IMAGE_T2I = "image_t2i"
    IMAGE_EDIT = "image_edit"
    IMAGE_QWEN_21 = "image_qwen_21"
    IMAGE_QWEN_21_TURBO = "image_qwen_21_turbo"
    IMAGE_FLUX3_KLEIN = "image_flux3_klein"
    # 视频通用生成（FL2VA）
    VIDEO_FLASH_FL2VA = "video_flash_fl2va"
    VIDEO_PRUNED_FL2VA = "video_pruned_fl2va"
    VIDEO_PRO_FL2VA = "video_pro_fl2va"
    # Wan 2.2 A14B MoE 视频生成（T2V / I2V）
    VIDEO_WAN22_T2V_A14B = "video_wan22_t2v_a14b"
    VIDEO_WAN22_I2V_A14B = "video_wan22_i2v_a14b"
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
    VIDEO_WAN = "video_wan"
    VIDEO_EDIT = "video_edit"
    VIDEO_VIGGLE = "video_viggle"
    IMAGE_OMNI = "image_omni"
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
    use_case: str
    speed_hint: str
    recommended_for: str = ""
    description: str
    cuda_supported: bool = True
    unsupported_reason: str | None = None
    min_recommended_vram_gb: float = 16.0
    min_recommended_ram_gb: float = 24.0
    benchmark_h100_seconds: int = 20
    benchmark_spec_label: str = "1024×1024 · 默认步数"
    native_min_duration_sec: float = 5.0
    native_max_duration_sec: float = 15.0
    native_fps: int = 24
    supports_long_video: bool = False
    supports_audio: bool = True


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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=16,
        benchmark_spec_label="1024×1024 · 6步",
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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=18,
        benchmark_spec_label="1024×1024 · 6步",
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
        benchmark_h100_seconds=24,
        benchmark_spec_label="1024×1024 · 40步",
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
        benchmark_h100_seconds=5,
        benchmark_spec_label="1024×1024 · 8步",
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
        benchmark_h100_seconds=5,
        benchmark_spec_label="1024×1024 · 16步",
    ),
    # ------------------------------------------------------------------
    # 视频通用生成（FL2VA）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_FLASH_FL2VA: FeatureSpec(
        id=FeatureId.VIDEO_FLASH_FL2VA,
        display_name="H3 FL2VA HyperFlow Flash 14B",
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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=32,
        benchmark_spec_label="5s 720p · 6步",
        native_min_duration_sec=5.0,
        native_max_duration_sec=15.0,
        native_fps=24,
        supports_long_video=True,
        supports_audio=True,
    ),
    FeatureId.VIDEO_PRUNED_FL2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRUNED_FL2VA,
        display_name="H3 FL2VA Pruned 20B",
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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=80,
        benchmark_spec_label="5s 720p · 20步",
        native_min_duration_sec=5.0,
        native_max_duration_sec=15.0,
        native_fps=24,
        supports_long_video=True,
        supports_audio=True,
    ),
    FeatureId.VIDEO_PRO_FL2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRO_FL2VA,
        display_name="H3 FL2VA 33B",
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
        min_recommended_vram_gb=40.0,
        min_recommended_ram_gb=80.0,
        benchmark_h100_seconds=150,
        benchmark_spec_label="5s 720p · 28步",
        native_min_duration_sec=5.0,
        native_max_duration_sec=15.0,
        native_fps=24,
        supports_long_video=True,
        supports_audio=True,
    ),
    # ------------------------------------------------------------------
    # Wan 2.2 A14B MoE 视频生成（16fps 原生最长 5s，I2V 支持按 5s 切段续写）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_WAN22_T2V_A14B: FeatureSpec(
        id=FeatureId.VIDEO_WAN22_T2V_A14B,
        display_name="Wan 2.2 T2V A14B（文生视频 · MoE）",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_WAN,
        primary_component=ComponentId.WAN22_T2V_HIGH_14B,
        dependencies=(
            ComponentId.WAN22_TEXT_ENCODER,
            ComponentId.WAN22_VAE,
            ComponentId.WAN22_T2V_HIGH_14B,
            ComponentId.WAN22_T2V_LOW_14B,
        ),
        default_steps=40,
        default_guidance_scale=3.5,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=False,
        use_case="阿里通义万相 2.2 双专家 MoE 文生视频，超过 5s 自动按原生 5s 切段续写至 60s",
        speed_hint="MoE · 4/40步",
        recommended_for="电影质感 T2V",
        description=(
            "Wan 2.2 T2V A14B（高/低噪双 14B MoE 专家，Comfy-Org FP8 预量化），"
            "单专家仅 14.3 GB 显存，原生 5s（81 帧 16fps），超 5s 自动按 5s 切段续写至 60s。"
        ),
        min_recommended_vram_gb=20.0,
        min_recommended_ram_gb=32.0,
        benchmark_h100_seconds=32,
        benchmark_spec_label="5s 480p · Lightning 4步",
        native_min_duration_sec=2.0,
        native_max_duration_sec=5.0,
        native_fps=16,
        supports_long_video=True,
        supports_audio=False,
    ),
    FeatureId.VIDEO_WAN22_I2V_A14B: FeatureSpec(
        id=FeatureId.VIDEO_WAN22_I2V_A14B,
        display_name="Wan 2.2 I2V A14B（图生/首尾帧 · MoE）",
        modality=FeatureModality.VIDEO,
        category=FeatureCategory.VIDEO_WAN,
        primary_component=ComponentId.WAN22_I2V_HIGH_14B,
        dependencies=(
            ComponentId.WAN22_TEXT_ENCODER,
            ComponentId.WAN22_VAE,
            ComponentId.WAN22_I2V_HIGH_14B,
            ComponentId.WAN22_I2V_LOW_14B,
        ),
        default_steps=40,
        default_guidance_scale=3.5,
        is_distilled_flash=False,
        ephemeral=False,
        supports_editing=False,
        use_case="通义万相 2.2 双专家图生/首尾帧视频，超过 5s 自动按原生 5s 切段续写",
        speed_hint="MoE · 4/40步",
        recommended_for="高保真图生视频",
        description=(
            "Wan 2.2 I2V A14B（高/低噪双 14B MoE 专家，Comfy-Org FP8 预量化），"
            "与 T2V 共享 UMT5-XXL 与 VAE，原生 5s（81 帧 16fps），超过 5s 自动截尾帧续写至 60s。"
        ),
        min_recommended_vram_gb=20.0,
        min_recommended_ram_gb=32.0,
        benchmark_h100_seconds=35,
        benchmark_spec_label="5s 480p · Lightning 4步",
        native_min_duration_sec=2.0,
        native_max_duration_sec=5.0,
        native_fps=16,
        supports_long_video=True,
        supports_audio=False,
    ),
    # ------------------------------------------------------------------
    # 视频多参考编辑（Ref2VA）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_FLASH_REF2VA: FeatureSpec(
        id=FeatureId.VIDEO_FLASH_REF2VA,
        display_name="H3 Ref2VA HyperFlow Flash 14B",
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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=36,
        benchmark_spec_label="5s 720p · 6步",
    ),
    FeatureId.VIDEO_PRUNED_REF2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRUNED_REF2VA,
        display_name="H3 Ref2VA Pruned 20B",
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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=88,
        benchmark_spec_label="5s 720p · 20步",
    ),
    FeatureId.VIDEO_PRO_REF2VA: FeatureSpec(
        id=FeatureId.VIDEO_PRO_REF2VA,
        display_name="H3 Ref2VA 33B",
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
        min_recommended_vram_gb=40.0,
        min_recommended_ram_gb=80.0,
        benchmark_h100_seconds=165,
        benchmark_spec_label="5s 720p · 28步",
    ),
    # ------------------------------------------------------------------
    # 角色换人与全景重拍（Viggle）
    # ------------------------------------------------------------------
    FeatureId.VIDEO_VIGGLE_ANIMATE: FeatureSpec(
        id=FeatureId.VIDEO_VIGGLE_ANIMATE,
        display_name="H3 Viggle Animate Pruned 20B",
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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=40,
        benchmark_spec_label="5s 720p · 6步",
    ),
    FeatureId.VIDEO_VIGGLE_REMAKE: FeatureSpec(
        id=FeatureId.VIDEO_VIGGLE_REMAKE,
        display_name="H3 Viggle Remake Pruned 20B",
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
        min_recommended_vram_gb=36.0,
        min_recommended_ram_gb=64.0,
        benchmark_h100_seconds=42,
        benchmark_spec_label="5s 720p · 6步",
    ),
}


def estimate_peak_activation_vram(
    feature_id: FeatureId,
    quality: QualityPreset,
    duration_sec: float = 5.0,
) -> float:
    """估算单次任务推理时的峰值激活显存（“草稿纸”空间，单位：GB）。"""
    spec = FEATURES[feature_id]

    if spec.modality == FeatureModality.IMAGE:
        is_lightweight_image = spec.primary_component in (
            ComponentId.QWEN_IMAGE_21_DIT_7B,
            ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
            ComponentId.FLUX3_KLEIN_DIT_5B,
        )
        scale = 0.65 if is_lightweight_image else 1.0
        match quality:
            case QualityPreset.IMG_1K | QualityPreset.P480:
                return round(3.0 * scale, 2)
            case QualityPreset.IMG_2K | QualityPreset.P720:
                return round(4.5 * scale, 2)
            case QualityPreset.IMG_4K | QualityPreset.P1080:
                return round(7.0 * scale, 2)

    duration_scale = max(0.7, min(duration_sec / 5.0, 2.2))
    base_video_act: float
    match quality:
        case QualityPreset.P480 | QualityPreset.IMG_1K:
            base_video_act = 6.0
        case QualityPreset.P720 | QualityPreset.IMG_2K:
            base_video_act = 10.0
        case QualityPreset.P1080 | QualityPreset.IMG_4K:
            base_video_act = 14.0

    # 33B 旗舰 > 20B 剪枝 > Wan 2.2 14B 激活 > 14B 蒸馏
    if spec.is_distilled_flash:
        backbone_factor = 1.0
    elif spec.primary_component in (
        ComponentId.WAN22_T2V_HIGH_14B,
        ComponentId.WAN22_I2V_HIGH_14B,
    ):
        # Wan 2.2 A14B 单步仅激活 14B 单专家且 16fps 81 帧，激活显存明显小于 24fps H3 33B
        backbone_factor = 0.52
    elif spec.primary_component in (
        ComponentId.H3_PRUNED_FL2VA_20B,
        ComponentId.H3_PRUNED_REF2VA_20B,
    ):
        backbone_factor = 1.05
    else:
        backbone_factor = 1.15
    return round(min(base_video_act * duration_scale * backbone_factor, 23.5), 2)


class GenerationTimeEstimate(BaseModel):
    """基于社区公开基准数据与当前显卡/内存换页开销估算的单次生成耗时。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark_spec: str
    base_seconds: int
    offload_penalty_pct: int
    estimated_seconds: int
    label: str
    upgrade_recommended: bool = False
    upgrade_hint: str | None = None


def estimate_feature_generation_time(
    feature_id: FeatureId,
    *,
    total_vram_gb: float,
    total_ram_gb: float,
    device_name: str,
    sm_major: int = 8,
    uses_offload_stream: bool = False,
    use_clipproj: bool | None = None,
) -> GenerationTimeEstimate:
    """结合社区基准耗时与当前 GPU 算力、显存/内存换页倍率估算单次生成耗时（绝不禁用模型）。

    - 全常驻显存（无换页）：显示如 `预估 30s`
    - 轻中度换页（115%~149%）：显示如 `预估 70s×130%`
    - 重度换页/双阶段重载（≥150%）：显示如 `预估 55s×550% · 建议升级机器`
    """
    spec = FEATURES[feature_id]
    name_upper = device_name.upper()

    if any(k in name_upper for k in ("H100", "H200", "B200", "B300")) or sm_major >= 9:
        compute_factor = 1.0
    elif "A100" in name_upper or total_vram_gb >= 38.0:
        compute_factor = 1.35
    elif "L4" in name_upper or total_vram_gb >= 20.0:
        # 按 v0.1.29 SM89 FP8 + 区域编译 L4 实测校准（FLUX.3 10.6s / Qwen Turbo 11.3s）
        compute_factor = 2.2
    else:
        compute_factor = 3.2

    base_sec = max(5, round(spec.benchmark_h100_seconds * compute_factor))

    needs_32b_te = ComponentId.H3_TEXT_ENCODER in spec.dependencies
    is_wan22 = ComponentId.WAN22_TEXT_ENCODER in spec.dependencies
    if is_wan22:
        # Wan 2.2 A14B 双 14.3GB FP8 专家轮流上卡：80G 卡全常驻无换页；L4/A100 40G 仅整模型切换 2 次
        if total_vram_gb >= 48.0 and not uses_offload_stream:
            penalty_pct = 100
        elif total_vram_gb >= 20.0 and total_ram_gb >= 32.0:
            penalty_pct = 120
        else:
            penalty_pct = 240
    elif not needs_32b_te:
        if total_vram_gb >= 16.0 and not uses_offload_stream:
            penalty_pct = 100
        elif total_vram_gb >= 12.0:
            penalty_pct = 135
        else:
            penalty_pct = 220
    else:
        is_33b_pro_video = spec.min_recommended_ram_gb >= 80.0
        if total_vram_gb >= 76.0 and total_ram_gb >= 100.0 and not uses_offload_stream:
            penalty_pct = 100
        elif total_vram_gb >= 36.0 and total_ram_gb >= 64.0:
            if is_33b_pro_video:
                penalty_pct = 160
            elif uses_offload_stream or total_vram_gb < 48.0:
                penalty_pct = 130
            else:
                penalty_pct = 100
        elif total_ram_gb >= 64.0:
            penalty_pct = 250 if is_33b_pro_video else 200
        else:
            # 低内存容器（< 64 GB RAM）：
            # 启用 8B/4B ClipProj 时 8.8 GB 编码器与预量化 DiT 共存 RAM（免 60s SSD 重载），
            # L4 实测 H3-Image 33B 新提示词约 36–42s（倍率 ~115%），视频 14B/20B 约 135%。
            clipproj_active = (
                (total_ram_gb < 64.0 or total_vram_gb < 36.0)
                if use_clipproj is None
                else use_clipproj
            )
            if clipproj_active:
                if spec.modality == FeatureModality.IMAGE:
                    penalty_pct = 115
                elif is_33b_pro_video:
                    penalty_pct = 240
                else:
                    penalty_pct = 135
            elif spec.modality == FeatureModality.IMAGE:
                penalty_pct = 180
            elif is_33b_pro_video:
                penalty_pct = 320
            else:
                penalty_pct = 240

    est_total = max(base_sec, round(base_sec * penalty_pct / 100.0))
    upgrade_recommended = penalty_pct >= 150

    if penalty_pct <= 105:
        label = f"预估 {base_sec}s"
    elif upgrade_recommended:
        label = f"预估 {base_sec}s×{penalty_pct}% · 建议升级机器"
    else:
        label = f"预估 {base_sec}s×{penalty_pct}%"

    upgrade_hint: str | None = None
    if upgrade_recommended:
        rec_gpu = (
            "A100 (80G) 或 H100"
            if spec.min_recommended_ram_gb >= 80.0
            else "A100 (40G/80G) 或 H100"
        )
        upgrade_hint = (
            f"当前设备（{device_name} · {total_vram_gb:.1f} GB 显存 / "
            f"{total_ram_gb:.1f} GB 内存）运行该模型需频繁换页，按基准（"
            f"{spec.benchmark_spec_label}）预估耗时 {base_sec}s×{penalty_pct}%"
            f"（约 {est_total}s），建议升级至 {rec_gpu}（当前仍可正常使用）。"
        )

    return GenerationTimeEstimate(
        benchmark_spec=spec.benchmark_spec_label,
        base_seconds=base_sec,
        offload_penalty_pct=penalty_pct,
        estimated_seconds=est_total,
        label=label,
        upgrade_recommended=upgrade_recommended,
        upgrade_hint=upgrade_hint,
    )
