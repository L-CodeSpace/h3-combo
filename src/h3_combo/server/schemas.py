from __future__ import annotations

import secrets
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from h3_combo.acceleration import (
    AccelerationConfig,
    ResolvedAccelerationPlan,
)
from h3_combo.benchmark import COMPARISONS, default_runs
from h3_combo.benchmark_recipes import (
    DEFAULT_TELA,
    IMAGE_FAST,
    IMAGE_FAST_LARGE,
    IMAGE_FAST_LARGE_PIXELS,
    IMAGE_SPARK_MIN_PIXELS,
    MAX_RECIPES,
    SUPPORTED,
    ImageRecipe,
    VideoRecipe,
)
from h3_combo.catalog import (
    ComponentId,
    FeatureId,
    QualityPreset,
    QuantMode,
    StorageTier,
)
from h3_combo.config import HardwareProfile, LiveMemoryTelemetry
from h3_combo.pipelines import AssetRecord, PromptLlmConfigPublic
from h3_combo.scheduler import (
    ArtifactMeta,
    BudgetSnapshot,
    DryRunResult,
    FeatureReadinessItem,
    FeatureRuntimeInfo,
    FeaturesReadinessSnapshot,
    JobPriority,
    JobProgressSnapshot,
    PrefetchStatus,
    QueueSummary,
    ServerActivitySnapshot,
    SmartLoadPlan,
    UnloadResult,
)


class SystemStatusResponse(BaseModel):
    """硬件配置快照、实时显存/内存遥测、匿名队列汇总与全局服务器活动状态。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hardware: HardwareProfile = Field(description="CUDA 硬件与主机内存配置。")
    memory: LiveMemoryTelemetry = Field(description="当前实时显存与系统内存占用。")
    queue: QueueSummary = Field(description="各功能匿名排队汇总（不暴露其他用户的 job_id）。")
    activity: ServerActivitySnapshot = Field(
        description="类 WanGP 的服务器实时活动状态（下载/载入/推理步数与时间线）。"
    )


class TelaNoise(BaseModel):
    """0% 使用主种子，100% 使用变化种子，中间值做球面插值。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: int = Field(default=42, ge=0, le=2**53 - 1, strict=True)
    variation_strength: int = Field(default=0, ge=0, le=100, strict=True)
    variation_seed: int | None = Field(default=None, ge=0, le=2**53 - 1, strict=True)

    def validate_seeds(self, count: int) -> None:
        start = self.variation_seed if self.variation_strength else self.seed
        if start is None:
            return
        if start + count > 2**53:
            raise ValueError("批量种子超出安全整数范围")
        if self.variation_strength and start <= self.seed < start + count:
            raise ValueError("变化种子范围不能包含主种子")

    def noise_batch(self, count: int) -> list[dict[str, int]]:
        if not self.variation_strength:
            return [{"seed": self.seed + i} for i in range(count)]
        start = self.variation_seed
        if start is None:
            start = secrets.randbelow(2**53 - count + 1)
            while start <= self.seed < start + count:
                start = secrets.randbelow(2**53 - count + 1)
        return [
            dict(
                seed=self.seed, variation_seed=start + i, variation_strength=self.variation_strength
            )
            for i in range(count)
        ]


class TelaImageRequest(TelaNoise):
    """Tela 文生图。批量时递增主种子，启用变体时只递增变化种子。"""

    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    width: int = Field(default=1024, ge=256, le=4736, multiple_of=32, strict=True)
    height: int = Field(default=1024, ge=256, le=4736, multiple_of=32, strict=True)
    count: int = Field(default=1, ge=1, le=10, strict=True)
    recipe: ImageRecipe | None = None

    @property
    def resolved_recipe(self) -> ImageRecipe:
        if self.recipe is not None:
            return self.recipe
        return (
            IMAGE_FAST_LARGE if self.width * self.height >= IMAGE_FAST_LARGE_PIXELS else IMAGE_FAST
        )

    @model_validator(mode="after")
    def validate_image(self) -> TelaImageRequest:
        if "\x00" in self.prompt:
            raise ValueError("提示词不支持空字符")
        self.validate_seeds(self.count)
        pixels = self.width * self.height
        if pixels > 3552 * 4736:
            raise ValueError("Tela 图片最大支持 16.82 MP")
        if pixels < IMAGE_SPARK_MIN_PIXELS and self.resolved_recipe.attention == "spark":
            raise ValueError("图像不足 17 个稀疏块，请使用 Dense 或增大尺寸")
        return self


class TelaVideoRequest(TelaNoise):
    """独立文生视频，按完整组合和分辨率复用单卡会话。"""

    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    recipe: VideoRecipe = DEFAULT_TELA
    resolution: Literal["480p", "720p"] = "720p"

    @model_validator(mode="after")
    def validate_tela(self) -> TelaVideoRequest:
        self.validate_seeds(1)
        if self.recipe.model == "hyperflow" or self.recipe not in SUPPORTED:
            raise ValueError("仅支持兼容的 Tela 组合")
        self.recipe.validate_resolution(self.resolution)
        if "\x00" in self.prompt:
            raise ValueError("提示词不支持空字符")
        return self


class BenchmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: str = Field(default="tela-quick", json_schema_extra={"enum": [*COMPARISONS, "custom"]})
    combinations: tuple[VideoRecipe, ...] | None = Field(
        default=None, min_length=1, max_length=MAX_RECIPES
    )
    resolution: Literal["480p", "720p"] | None = None
    prompt_mode: Literal["varied", "cache"] = Field(
        default="varied", description="varied 固定种子逐轮换提示词，cache 固定提示词逐轮换种子。"
    )
    runs: int = Field(
        default_factory=lambda data: default_runs(
            data.get("profile", ""), data.get("prompt_mode", "")
        ),
        ge=1,
        le=5,
        strict=True,
        description="tela-ab 和 custom 默认单轮，其余方案与缓存测试至少两轮。",
    )
    prompts: (
        tuple[
            Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)],
            ...,
        ]
        | None
    ) = Field(
        default=None,
        min_length=1,
        max_length=5,
        description="按轮次填写。缓存模式只填一条，省略使用内置样本。",
    )

    @model_validator(mode="after")
    def validate_comparison(self) -> BenchmarkRequest:
        if self.profile == "custom":
            if not self.combinations or not self.resolution:
                raise ValueError("自定义测试需要指定分辨率和组合")
            if len(set(self.combinations)) != len(self.combinations):
                raise ValueError("存在重复组合，请修改或移除")
            for i, recipe in enumerate(self.combinations, 1):
                if recipe not in SUPPORTED:
                    raise ValueError(f"第 {i} 组的推理阶段不兼容")
                recipe.validate_resolution(self.resolution)
        elif self.combinations is not None or self.resolution is not None:
            raise ValueError("仅自定义测试可设置组合或分辨率")
        elif self.profile not in COMPARISONS:
            raise ValueError("未知的 Tela 对比方案")
        if self.runs < default_runs(self.profile, self.prompt_mode):
            raise ValueError("仅 tela-ab 和 custom 非缓存测试允许每组一轮")
        if self.prompts is not None:
            expected = 1 if self.prompt_mode == "cache" else self.runs
            if len(self.prompts) != expected or len(set(self.prompts)) != expected:
                raise ValueError(f"当前模式需要 {expected} 条不同的提示词")
            if any("\x00" in prompt for prompt in self.prompts):
                raise ValueError("提示词不支持空字符")
        return self


class DryRunRequest(BaseModel):
    """模拟加载某功能并预计算显存/内存增量与超限情况。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: FeatureId = Field(description="目标功能 ID。")
    target_tier: StorageTier | None = Field(
        default=None,
        description=(
            "主干网络目标存储层级：VRAM（显存）、RAM（内存热待命）或 OFFLOAD_STREAM（异步换页）。"
        ),
    )
    quant_mode: QuantMode | None = Field(
        default=None,
        description="可选的主干网络量化精度覆盖项。",
    )
    quality_preset: QualityPreset | None = Field(
        default=None,
        description="用于动态估算峰值激活显存的分辨率/画质档位。",
    )
    video_duration_sec: float | None = Field(
        default=None,
        ge=2.0,
        le=20.0,
        description="用于估算视频激活显存的目标时长（秒）。",
    )


class FeatureLoadRequest(BaseModel):
    """将指定 H3 功能载入显存、锁页内存（热待命）或异步换页流模式。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_tier: StorageTier | None = Field(
        default=None,
        description=(
            "目标层级：VRAM（最高队列优先级）、RAM（内存热待命）或 OFFLOAD_STREAM（异步换页）。"
        ),
    )
    quant_mode: QuantMode | None = Field(default=None, description="可选量化精度覆盖项。")
    quality_preset: QualityPreset | None = Field(default=None, description="可选预算画质档位。")
    video_duration_sec: float | None = Field(
        default=None, ge=2.0, le=20.0, description="可选预算视频时长（秒）。"
    )


class SmartLoadRequest(BaseModel):
    """智能载入规划或执行请求（按最久未使用 LRU 自动决定共存、降级内存或卸载硬盘）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: FeatureId = Field(description="用户准备启用的目标功能 ID。")
    quality_preset: QualityPreset | None = Field(
        default=None, description="可选画质档位覆盖（留空使用当前全局画质档位）。"
    )
    video_duration_sec: float | None = Field(
        default=None, ge=2.0, le=20.0, description="可选视频预算时长覆盖（秒）。"
    )


class SmartLoadExecuteResponse(BaseModel):
    """执行智能载入与级联腾挪后的结果返回。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: FeatureRuntimeInfo = Field(
        description="目标功能的最新状态（LOADING 或 LOADED_VRAM）。"
    )
    plan: SmartLoadPlan = Field(description="本次实际采纳执行的腾挪与载入方案。")
    async_loading: bool = Field(description="是否正在后台异步执行排空/下载/加载。")


class MaintenanceUnloadRequest(BaseModel):
    """手动一键清空空闲模型到硬盘的请求参数。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release_pinned: bool = Field(
        default=False,
        description="为 true 时，若已无活跃功能则连同 Pinned 共享 Qwen3-VL 编码器一并释放。",
    )


class MaintenanceDemoteAllResponse(BaseModel):
    """一键将所有空闲显存模型降级到内存热待命的结果返回。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    demoted_components: tuple[ComponentId, ...] = Field(description="已降级到内存的组件列表。")
    skipped_busy_components: tuple[ComponentId, ...] = Field(
        description="因正在运行推理而被安全跳过的组件列表。"
    )
    message: str = Field(description="操作结果中文说明。")


class MaintenanceUnloadIdleResponse(BaseModel):
    """一键卸载全部空闲模型到硬盘的结果返回。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unloaded_features: tuple[FeatureId, ...] = Field(description="已卸载的功能 ID 列表。")
    released_components: tuple[ComponentId, ...] = Field(description="已释放的底层组件 ID 列表。")
    skipped_features: tuple[FeatureId, ...] = Field(
        description="因存在运行/排队任务或正在加载而被安全跳过的功能列表。"
    )
    message: str = Field(description="操作结果中文说明。")


class FeatureUnloadRequest(BaseModel):
    """卸载功能请求：空闲时立即释放，有队列时先排空再自动释放。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release_pinned: bool = Field(
        default=False,
        description="为 true 时，若共享 Qwen3-VL 文本编码器引用计数归零也一并释放。",
    )


class ComponentTierRequest(BaseModel):
    """手动在 VRAM、RAM 与 OFFLOAD_STREAM 间切换空闲已加载组件。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_tier: StorageTier = Field(description="目标层级：VRAM、RAM 或 OFFLOAD_STREAM。")


class ComponentTierResponse(BaseModel):
    """组件存储层级切换后的状态返回。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: ComponentId = Field(description="组件 ID。")
    tier: StorageTier = Field(description="切换后的当前存储层级。")
    quant_mode: QuantMode = Field(description="当前量化精度。")
    pinned: bool = Field(description="是否为常驻保护（Pinned）共享底座。")


class QualityContextRequest(BaseModel):
    """更新资源预算进度条使用的全局画质与视频时长档位。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality_preset: QualityPreset = Field(description="目标画质/分辨率档位。")
    video_duration_sec: float = Field(
        default=5.0, ge=2.0, le=20.0, description="视频预算时长（秒）。"
    )


class AccelerationStatusResponse(BaseModel):
    """当前 CUDA 加速配置，以及 Flash 14B 与 Pro 33B 经护栏解析后的生效方案。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    config: AccelerationConfig = Field(description="用户当前的加速配置开关。")
    resolved_flash_vram: ResolvedAccelerationPlan = Field(
        description="Flash 14B 在 VRAM 常驻模式下的预计方案，实际值见任务 metrics。"
    )
    resolved_pro_vram: ResolvedAccelerationPlan = Field(
        description="Pro 33B 在 VRAM 常驻模式下的预计方案，实际值见任务 metrics。"
    )
    resolved_pro_offload: ResolvedAccelerationPlan = Field(
        description="Pro 33B 在异步换页模式下的预计方案，实际值见任务 metrics。"
    )


QwenLayerMode = Literal["none", "rgba_generate", "extract_subject", "poster_text"]


def _validate_bbox_coords(box: tuple[int, int, int, int], field_label: str) -> None:
    ymin, xmin, ymax, xmax = box
    if not (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000):
        msg = (
            f"{field_label} 坐标必须满足 0 <= ymin < ymax <= 1000 且 "
            f"0 <= xmin < xmax <= 1000，当前为 {list(box)}。"
        )
        raise ValueError(msg)


class BBoxRegionSpec(BaseModel):
    """FLUX.3 Image Klein 原生 0~1000 坐标框排版与精准局部编辑区域定义。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(..., min_length=1, max_length=64, description="坐标区域唯一标识。")
    action: Literal["place", "edit", "move", "remove"] = Field(
        default="place",
        description="区域操作：place 精准生成 / edit 局部改写 / move 物体移动 / remove 消除。",
    )
    bbox: tuple[int, int, int, int] = Field(
        description="目标区域 0~1000 归一化坐标 [ymin, xmin, ymax, xmax]。"
    )
    source_bbox: tuple[int, int, int, int] | None = Field(
        default=None,
        description="执行 move 物体移动时的原区域 0~1000 坐标 [ymin, xmin, ymax, xmax]。",
    )
    description: str = Field(
        default="",
        max_length=500,
        description="该区域内需要绘制、修改或替换的画面描述。",
    )
    ref_image_index: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="可选绑定第 N 张参考图（自动映射为 FLUX.3 的 <ref_image_{N-1}>）。",
    )

    @model_validator(mode="after")
    def _check_boxes(self) -> BBoxRegionSpec:
        _validate_bbox_coords(self.bbox, "bbox")
        if self.source_bbox is not None:
            _validate_bbox_coords(self.source_bbox, "source_bbox")
        return self


class LoraAdapterSpec(BaseModel):
    """动态挂载的 LoRA 风格、运镜或极速加速插件声明。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repo_or_path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Hugging Face 仓库 ID、本地 .safetensors 路径或 asset:<asset_id>。",
    )
    weight_name: str | None = Field(
        default=None,
        max_length=255,
        description="可选的 .safetensors 权重文件名（多权重仓库推荐指定）。",
    )
    scale: float = Field(
        default=0.8,
        ge=0.0,
        le=2.0,
        description="LoRA 叠加权重强度（0.0 ~ 2.0，默认 0.8）。",
    )


class LoraPresetInfo(BaseModel):
    """内置精选的 MiniMax-H3 运镜、风格与极速 LoRA 插件信息。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(description="预设唯一标识。")
    name: str = Field(description="面向创作者的中文名称。")
    category: Literal["camera", "turbo", "style"] = Field(description="插件分类。")
    repo_or_path: str = Field(description="Hugging Face 仓库 ID。")
    weight_name: str | None = Field(default=None, description="对应权重文件名。")
    default_scale: float = Field(default=0.8, ge=0.0, le=2.0, description="推荐默认强度。")
    description: str = Field(description="一句话中文效果说明。")
    modality: Literal["video", "image", "both"] = Field(description="适用模态。")


class ImageGenerateRequest(BaseModel):
    """提交图像生成任务（支持 H3-Image、Qwen-Image 2.1/Turbo 与 FLUX.3 Klein）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_variant: FeatureId | None = Field(
        default=None,
        description=(
            "可选图像模型：image_t2i / image_qwen_21 / "
            "image_qwen_21_turbo / image_flux3_klein；留空沿用 H3-Image。"
        ),
    )
    prompt: str = Field(..., min_length=1, max_length=4000, description="文生图提示词。")
    negative_prompt: str = Field(
        default="",
        max_length=2000,
        description="可选负面提示词（CFG > 1 时用于抑制不需要的元素）。",
    )
    style_preset: str | None = Field(
        default=None,
        max_length=80,
        description="可选画风预设标签（如电影实拍、电商白底、赛博霓虹等）。",
    )
    transparent_background: bool = Field(
        default=False,
        description="是否输出原生透明通道 PNG（仅 Qwen-Image 2.1 / 2.1 Turbo 支持）。",
    )
    qwen_layer_mode: QwenLayerMode = Field(
        default="none",
        description=(
            "Qwen-Image 2.1 专属模式：none / rgba_generate / extract_subject / poster_text。"
        ),
    )
    poster_text: str = Field(
        default="",
        max_length=300,
        description="海报文字渲染模式下希望在画面中精确呈现的文字内容。",
    )
    bounding_boxes: tuple[BBoxRegionSpec, ...] = Field(
        default=(),
        max_length=12,
        description="FLUX.3 Image Klein 专属 0~1000 坐标框排版/局部编辑区域清单。",
    )
    mask_image_asset_id: str | None = Field(
        default=None,
        description="局部重绘画笔涂抹生成的黑白蒙版图 asset_id（白色为重绘区域）。",
    )
    loras: tuple[LoraAdapterSpec, ...] = Field(
        default=(),
        max_length=3,
        description="可选动态挂载的 LoRA 风格插件列表（最多 3 个）。",
    )
    width: int = Field(default=1024, ge=256, le=4736, description="输出图片宽度（像素）。")
    height: int = Field(default=1024, ge=256, le=4736, description="输出图片高度（像素）。")
    steps: int | None = Field(
        default=None,
        ge=1,
        le=80,
        description="去噪采样步数（留空时按所选图像模型自动采用推荐步数）。",
    )
    guidance_scale: float | None = Field(
        default=None,
        ge=1.0,
        le=15.0,
        description="CFG 引导强度（留空时按所选图像模型自动采用推荐值）。",
    )
    creativity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "随机创意度（0=严格确定性复现；调高在前 40% 构图步注入方差守恒微扰动以衍生"
            "更多未描述细节，不失效提示词与编译缓存，Turbo/Flash 等免 CFG 模型同样生效）。"
        ),
    )
    seed: int = Field(default=42, ge=0, description="随机种子。")
    quality_preset: QualityPreset = Field(
        default=QualityPreset.IMG_2K, description="对应的激活显存估算档位。"
    )


class ImageEditRequest(BaseModel):
    """提交多图参考编辑任务（支持 H3-Image、Qwen-Image 2.1/Turbo 与 FLUX.3 Klein）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_variant: FeatureId | None = Field(
        default=None,
        description=(
            "可选图像模型：image_edit / image_qwen_21 / "
            "image_qwen_21_turbo / image_flux3_klein；留空沿用 H3-Image。"
        ),
    )
    prompt: str = Field(
        default="",
        max_length=4000,
        description="图像编辑指令，可使用 <Picture 1>、<Picture 2> 指代上传的参考图。",
    )
    negative_prompt: str = Field(
        default="",
        max_length=2000,
        description="可选负面提示词（CFG > 1 时生效）。",
    )
    style_preset: str | None = Field(
        default=None,
        max_length=80,
        description="可选画风预设标签。",
    )
    transparent_background: bool = Field(
        default=False,
        description="是否输出原生透明通道 PNG（仅 Qwen-Image 2.1 / 2.1 Turbo 支持）。",
    )
    qwen_layer_mode: QwenLayerMode = Field(
        default="none",
        description=(
            "Qwen-Image 2.1 专属模式：none / rgba_generate / extract_subject / poster_text。"
        ),
    )
    poster_text: str = Field(
        default="",
        max_length=300,
        description="海报文字渲染模式下希望精确呈现的文字内容。",
    )
    bounding_boxes: tuple[BBoxRegionSpec, ...] = Field(
        default=(),
        max_length=12,
        description="FLUX.3 Image Klein 专属 0~1000 坐标框局部改写/移动/消除区域清单。",
    )
    reference_asset_ids: tuple[str, ...] = Field(
        ...,
        min_length=1,
        max_length=16,
        description=(
            "通过 POST /assets/upload 上传得到的参考图素材 asset_id"
            "（H3 最多 16，Qwen/FLUX 最多 10）。"
        ),
    )
    mask_image_asset_id: str | None = Field(
        default=None,
        description="可选局部重绘黑白蒙版图 asset_id（白色为重绘区域）。",
    )
    loras: tuple[LoraAdapterSpec, ...] = Field(
        default=(),
        max_length=3,
        description="可选动态挂载的 LoRA 风格插件列表（最多 3 个）。",
    )
    width: int = Field(default=1024, ge=256, le=4736, description="输出图片宽度（像素）。")
    height: int = Field(default=1024, ge=256, le=4736, description="输出图片高度（像素）。")
    steps: int | None = Field(
        default=None,
        ge=1,
        le=80,
        description="去噪采样步数（留空时按所选模型自动采用推荐步数）。",
    )
    guidance_scale: float | None = Field(
        default=None,
        ge=1.0,
        le=15.0,
        description="CFG 引导强度（留空时按所选模型自动采用推荐值）。",
    )
    creativity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "随机创意度（0=严格确定性复现；调高在前 40% 构图步注入方差守恒微扰动以衍生"
            "更多未描述细节，不失效提示词与编译缓存，Turbo/Flash 等免 CFG 模型同样生效）。"
        ),
    )
    seed: int = Field(default=42, ge=0, description="随机种子。")
    quality_preset: QualityPreset = Field(
        default=QualityPreset.IMG_2K, description="对应的激活显存估算档位。"
    )


class VideoGenerateRequest(BaseModel):
    """提交 MiniMax-H3 FL2VA 视频+立体声生成任务（支持文生、图生与首尾帧）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_variant: FeatureId = Field(
        default=FeatureId.VIDEO_FLASH_FL2VA,
        description=(
            "可选：video_flash_fl2va（14B 极速）、video_pruned_fl2va（20B 均衡）、"
            "video_pro_fl2va（33B 旗舰）、video_wan22_t2v_a14b（Wan 2.2 文生 MoE）或 "
            "video_wan22_i2v_a14b（Wan 2.2 图生/首尾帧 MoE）。"
        ),
    )
    prompt: str = Field(..., min_length=1, max_length=4000, description="视频与音效描述提示词。")
    negative_prompt: str = Field(
        default="",
        max_length=2000,
        description="可选负面提示词（仅 20B/33B CFG > 1 模式生效）。",
    )
    first_frame_asset_id: str | None = Field(
        default=None,
        description="可选的首帧图片 asset_id（用于图生视频或首尾帧控制）。",
    )
    last_frame_asset_id: str | None = Field(
        default=None,
        description="可选的尾帧图片 asset_id（用于首尾帧平滑插值）。",
    )
    loras: tuple[LoraAdapterSpec, ...] = Field(
        default=(),
        max_length=3,
        description="可选动态挂载的运镜、风格或加速 LoRA 插件列表（最多 3 个）。",
    )
    width: int = Field(default=1280, ge=256, le=1920, description="输出视频宽度（像素）。")
    height: int = Field(default=768, ge=256, le=1920, description="输出视频高度（像素）。")
    duration_sec: float = Field(
        default=5.0,
        ge=2.0,
        le=60.0,
        description=(
            "视频时长（秒）；在模型原生最长能力内不分段"
            "（H3 原生 ≤15s、Wan 2.2 原生 ≤5s），超出后按原生最长能力自动切段续写，上限 60s。"
        ),
    )
    priority: JobPriority = Field(
        default=JobPriority.NORMAL,
        description="任务排队优先级（HIGH/NORMAL/LOW）。",
    )
    steps: int | None = Field(
        default=None,
        ge=1,
        le=60,
        description="采样步数，留空时按所选模型自动采用推荐步数。",
    )
    guidance_scale: float | None = Field(
        default=None,
        ge=1.0,
        le=15.0,
        description="CFG 引导强度，留空时按所选模型自动采用推荐值。",
    )
    creativity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "随机创意度（0=严格确定性复现；调高在前 40% 构图步注入方差守恒微扰动以衍生"
            "更多未描述细节，不失效提示词与编译缓存，Turbo/Flash 等免 CFG 模型同样生效）。"
        ),
    )
    generate_audio: bool = Field(
        default=True,
        description="是否同步生成 32kHz 立体声音轨并混流进 MP4。",
    )
    wan_lightning: bool = Field(
        default=True,
        description="仅 Wan 2.2 生效：默认启用 LightX2V 4 步极速蒸馏 LoRA（免 CFG，10× 提速）。",
    )
    seed: int = Field(default=42, ge=0, description="随机种子。")
    quality_preset: QualityPreset = Field(
        default=QualityPreset.P720, description="对应的激活显存估算档位。"
    )


class VideoEditRequest(BaseModel):
    """提交 MiniMax-H3 Ref2VA 多参考视频编辑、Viggle Animate 换角或 Remake 重拍任务。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_variant: FeatureId = Field(
        default=FeatureId.VIDEO_FLASH_REF2VA,
        description=(
            "可选：video_flash_ref2va（14B 极速）、video_pruned_ref2va（20B 均衡）、"
            "video_pro_ref2va（33B 旗舰）、video_viggle_animate（20B 换角）或 "
            "video_viggle_remake（20B 全景重拍）。"
        ),
    )
    prompt: str = Field(
        default="",
        max_length=4000,
        description="视频编辑或多参考提示词（Viggle Animate 换角可留空，其他模式必填）。",
    )
    negative_prompt: str = Field(
        default="",
        max_length=2000,
        description="可选负面提示词（仅 Pro 33B 等 CFG > 1 模式生效）。",
    )
    reference_image_asset_ids: tuple[str, ...] = Field(
        default=(), max_length=9, description="参考图片 asset_id 列表（最多 9 张）。"
    )
    reference_video_asset_ids: tuple[str, ...] = Field(
        default=(), max_length=3, description="参考视频 asset_id 列表（最多 3 个）。"
    )
    reference_audio_asset_ids: tuple[str, ...] = Field(
        default=(), max_length=2, description="参考音频 asset_id 列表（最多 2 个）。"
    )
    lip_sync_mode: bool = Field(
        default=False,
        description="启用对口型口播/唱歌模式（Ref2VA 专用，自动注入唇形与表情同步引导）。",
    )
    loras: tuple[LoraAdapterSpec, ...] = Field(
        default=(),
        max_length=3,
        description="可选动态挂载的运镜、风格或加速 LoRA 插件列表（最多 3 个）。",
    )
    width: int = Field(default=1280, ge=256, le=1920, description="输出视频宽度（像素）。")
    height: int = Field(default=768, ge=256, le=1920, description="输出视频高度（像素）。")
    duration_sec: float = Field(
        default=5.0,
        ge=2.0,
        le=60.0,
        description=(
            "视频时长（秒）；在模型原生最长能力内不分段"
            "（H3 原生 ≤15s、Wan 2.2 原生 ≤5s），超出后按原生最长能力自动切段续写，上限 60s。"
        ),
    )
    priority: JobPriority = Field(
        default=JobPriority.NORMAL,
        description="任务排队优先级（HIGH/NORMAL/LOW）。",
    )
    steps: int | None = Field(default=None, ge=1, le=60, description="采样步数（留空自动）。")
    guidance_scale: float | None = Field(
        default=None, ge=1.0, le=15.0, description="CFG 引导强度（留空自动）。"
    )
    creativity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "随机创意度（0=严格确定性复现；调高在前 40% 构图步注入方差守恒微扰动以衍生"
            "更多未描述细节，不失效提示词与编译缓存，Turbo/Flash 等免 CFG 模型同样生效）。"
        ),
    )
    generate_audio: bool = Field(default=True, description="是否同步生成 32kHz 立体声音轨。")
    seed: int = Field(default=42, ge=0, description="随机种子。")
    quality_preset: QualityPreset = Field(
        default=QualityPreset.P720, description="对应的激活显存估算档位。"
    )


class VideoUpscaleRequest(BaseModel):
    """两阶段高清精修请求：基于已有视频产物零上传进行 20B/33B 高清二次精修。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_job_id: str = Field(..., min_length=1, description="待精修源视频所属任务 ID。")
    filename: str = Field(default="output.mp4", min_length=1, description="源视频文件名。")
    target_variant: FeatureId = Field(
        default=FeatureId.VIDEO_PRUNED_FL2VA,
        description="精修主力/旗舰模型（video_pruned_fl2va 或 video_pro_fl2va）。",
    )
    prompt: str = Field(
        default="",
        max_length=4000,
        description="可选精修画质提示词，留空时自动强化细节与动态连贯。",
    )
    target_width: int = Field(default=1920, ge=512, le=1920, description="目标高清宽度（像素）。")
    target_height: int = Field(default=1088, ge=512, le=1920, description="目标高清高度（像素）。")
    denoise_strength: float = Field(
        default=0.35,
        ge=0.1,
        le=0.85,
        description="二次精修重绘幅度（0.1 极近原片 ~ 0.85 大幅重绘，推荐 0.35）。",
    )
    duration_sec: float = Field(
        default=5.0, ge=2.0, le=15.0, description="输出精修视频时长（秒）。"
    )
    steps: int | None = Field(default=None, ge=1, le=60, description="采样步数（留空自动）。")
    seed: int = Field(default=42, ge=0, description="随机种子。")
    generate_audio: bool = Field(default=True, description="是否保留或重制 32kHz 立体声音轨。")
    quality_preset: QualityPreset = Field(
        default=QualityPreset.P1080, description="对应的激活显存估算档位。"
    )


class ArtifactToAssetRequest(BaseModel):
    """将已有任务的产物零上传登记为输入参考素材（支持从视频抽取首帧或尾帧）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(..., min_length=1, description="源产物所属任务 ID。")
    filename: str = Field(
        ...,
        min_length=1,
        description="源产物文件名（如 output.png 或 output.mp4）。",
    )
    extract_frame: Literal["none", "first", "last"] = Field(
        default="none",
        description="若源产物是视频，可设为 first 或 last 自动抽帧为 PNG 用作首尾帧续写。",
    )


class PromptLlmConfigUpdateRequest(BaseModel):
    """保存全局共享的外接提示词润色模型配置（后端持久化）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, description="是否启用外接模型润色。")
    base_url: str = Field(
        default="",
        max_length=500,
        description="OpenAI 兼容接口 Base URL（如 https://api.openai.com/v1）。",
    )
    api_key: str | None = Field(
        default=None,
        max_length=500,
        description="外接模型 API Key；留空或省略表示保留后端已存 Key。",
    )
    clear_api_key: bool = Field(
        default=False,
        description="为 true 时清空后端已保存的 API Key。",
    )
    model: str = Field(
        default="",
        max_length=200,
        description="模型名称（如 gpt-4o-mini / gemini-2.5-flash；可留空自动探测）。",
    )
    follow_input_language: bool | None = Field(
        default=None,
        description="是否跟随用户输入语言输出描述正文（false 时采用 MiniMax 官方英文结构与描述）。",
    )
    timeout_s: float = Field(
        default=30.0,
        ge=5.0,
        le=120.0,
        description="外接模型 HTTP 请求超时时间（秒）。",
    )


class PromptLlmModelsRequest(BaseModel):
    """拉取外接模型服务的可用模型 ID 列表（可传入临时 URL/Key 或沿用后端已存配置）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)


class PromptLlmModelsResponse(BaseModel):
    """外接服务返回的可用模型 ID 列表。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    models: tuple[str, ...] = Field(description="可用模型 ID 列表。")


class PromptLlmTestRequest(BaseModel):
    """测试外接提示词润色模型连通性（可传入临时配置或沿用已保存配置）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=200)


class PromptLlmTestResponse(BaseModel):
    """外接提示词润色模型连通性测试结果。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool = Field(description="是否连通成功。")
    model: str = Field(description="实际测试使用的模型名称。")
    latency_ms: int = Field(description="往返耗时（毫秒）。")
    message: str = Field(description="测试结果中文说明。")


class PromptEnhanceVisualItem(BaseModel):
    """随单次润色请求附带的参考图/视频关键帧缩略图。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="素材槽位标签，例如 [First Frame / <Picture 1>] 或 [<Video 1> Keyframe]。",
    )
    data_url: str = Field(
        ...,
        min_length=16,
        max_length=2_000_000,
        description="压缩后的 data:image/*;base64,... 视觉参考缩略图。",
    )


class PromptEnhanceRequest(BaseModel):
    """请求按当前模型、参数与上传素材动态加载 MiniMax 官方 Skill 扩写提示词。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str = Field(..., min_length=1, max_length=4000, description="待润色的原始提示词。")
    mode: Literal["image_t2i", "image_edit", "video_gen", "video_edit"] = Field(
        default="image_t2i",
        description="目标创作大类，用于回退与基础路由。",
    )
    language: Literal["auto", "zh", "en"] = Field(
        default="auto",
        description="输出语言偏好：auto 遵从全局外接润色语言策略。",
    )
    feature_id: FeatureId | None = Field(
        default=None,
        description="当前工作台选中的具体模型 ID（用于匹配 14B/20B/33B/Viggle/Qwen/FLUX 能力）。",
    )
    width: int | None = Field(default=None, ge=64, le=8192, description="目标画幅宽度（像素）。")
    height: int | None = Field(default=None, ge=64, le=8192, description="目标画幅高度（像素）。")
    duration_sec: int | None = Field(
        default=None, ge=1, le=60, description="目标视频时长（秒），用于生成精准时间轴。"
    )
    generate_audio: bool | None = Field(default=None, description="是否开启同步立体声音效生成。")
    has_first_frame: bool = Field(default=False, description="是否已上传首帧图片。")
    has_last_frame: bool = Field(default=False, description="是否已上传尾帧图片。")
    has_mask: bool = Field(default=False, description="是否已上传局部重绘蒙版。")
    ref_image_count: int = Field(default=0, ge=0, le=16, description="已上传的参考图片数量。")
    ref_video_count: int = Field(default=0, ge=0, le=8, description="已上传的参考视频数量。")
    ref_audio_count: int = Field(default=0, ge=0, le=8, description="已上传的参考音频数量。")
    existing_negative_prompt: str = Field(
        default="", max_length=2000, description="工作台已有的负面提示词（非空时避免重复生成）。"
    )
    visual_inputs: tuple[PromptEnhanceVisualItem, ...] = Field(
        default=(),
        max_length=8,
        description="附带的压缩视觉参考图（首尾帧/参考图/参考视频关键帧）供多模态 LLM 识图。",
    )


class PromptEnhanceResponse(BaseModel):
    """提示词一键润色结果（含正向与可选负面提示词及命中的 Skill 场景）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_prompt: str = Field(description="用户输入的原始提示词。")
    enhanced_prompt: str = Field(description="润色扩写后的 H3 正向提示词。")
    negative_prompt: str = Field(
        default="",
        description="为支持 CFG 的 20B/33B 与图像模型生成的负面提示词（14B 蒸馏模型为空）。",
    )
    used_model: bool = Field(description="是否由外接大语言模型生成（false 表示内置规则润色）。")
    model_name: str | None = Field(default=None, description="实际使用的外接模型名称。")
    scene_id: str = Field(default="", description="路由命中的具体场景标识（如 video_fl2va）。")
    scene_label: str = Field(default="", description="命中的场景中文摘要（如 FL2VA 首尾帧 · 8s）。")
    skills_used: tuple[str, ...] = Field(
        default=(), description="本次调用加载的 Skill 模块名列表。"
    )
    note: str = Field(description="执行方式与说明。")


class JobArtifactsResponse(BaseModel):
    """严格绑定单个 job_id 的产物列表响应。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(description="所属任务 ID。")
    artifacts: tuple[ArtifactMeta, ...] = Field(description="该任务产出的文件元信息列表。")


class JobOwnerSummary(BaseModel):
    """管理员视角下的用户任务聚合摘要。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: str = Field(description="用户标识（历史未标记任务为 __legacy__）。")
    label: str = Field(description="面向界面的简短显示名称。")
    job_count: int = Field(ge=0, description="该用户的任务总数。")
    latest_at: datetime = Field(description="该用户最近一次提交任务的时间（UTC）。")


class JobListResponse(BaseModel):
    """按用户隔离或管理员全员视角的服务端任务列表响应。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    viewer_role: Literal["user", "admin"] = Field(
        description="当前请求生效的查看权限（user=仅看本人，admin=可看全部用户）。"
    )
    viewer_user_id: str | None = Field(
        default=None,
        description="当前请求上报的用户 ID。",
    )
    admin_secret_invalid: bool = Field(
        default=False,
        description="前端携带了非空管理员密钥但服务端未配置或校验未通过时为 true。",
    )
    total: int = Field(ge=0, description="符合筛选条件的任务总数。")
    jobs: tuple[JobProgressSnapshot, ...] = Field(
        default=(),
        description="当前页任务快照列表（按创建时间倒序）。",
    )
    owners: tuple[JobOwnerSummary, ...] = Field(
        default=(),
        description="仅管理员视角返回的全员用户聚合清单，用于筛选；普通用户恒为空。",
    )


__all__ = [
    "AccelerationConfig",
    "AccelerationStatusResponse",
    "ArtifactToAssetRequest",
    "AssetRecord",
    "BBoxRegionSpec",
    "BudgetSnapshot",
    "ComponentTierRequest",
    "ComponentTierResponse",
    "DryRunRequest",
    "DryRunResult",
    "FeatureLoadRequest",
    "FeatureReadinessItem",
    "FeatureRuntimeInfo",
    "FeatureUnloadRequest",
    "FeaturesReadinessSnapshot",
    "ImageEditRequest",
    "ImageGenerateRequest",
    "JobArtifactsResponse",
    "JobListResponse",
    "JobOwnerSummary",
    "JobPriority",
    "JobProgressSnapshot",
    "LoraAdapterSpec",
    "LoraPresetInfo",
    "MaintenanceDemoteAllResponse",
    "MaintenanceUnloadIdleResponse",
    "MaintenanceUnloadRequest",
    "PrefetchStatus",
    "PromptEnhanceRequest",
    "PromptEnhanceResponse",
    "PromptEnhanceVisualItem",
    "PromptLlmConfigPublic",
    "PromptLlmConfigUpdateRequest",
    "PromptLlmModelsRequest",
    "PromptLlmModelsResponse",
    "PromptLlmTestRequest",
    "PromptLlmTestResponse",
    "QualityContextRequest",
    "ServerActivitySnapshot",
    "SmartLoadExecuteResponse",
    "SmartLoadPlan",
    "SmartLoadRequest",
    "SystemStatusResponse",
    "UnloadResult",
    "VideoEditRequest",
    "VideoGenerateRequest",
    "VideoUpscaleRequest",
]
