from __future__ import annotations

import secrets
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from h3_combo.benchmark_recipes import (
    ALL_VIDEO_SUPPORTED,
    DEFAULT_TELA,
    IMAGE_QUALITY,
    IMAGE_SPARK_MIN_PIXELS,
    REF2VA_DEFAULT,
    REF2VA_SUPPORTED,
    SUPPORTED,
    VIGGLE_SUPPORTED,
    VIGGLE_SWAP_DEFAULT,
    WAN22_I2V_SUPPORTED,
    WAN22_T2V_SUPPORTED,
    ImageRecipe,
    VideoRecipe,
    is_diffusers_video_model,
)
from h3_combo.catalog import FeatureId
from h3_combo.config import HardwareProfile, LiveMemoryTelemetry
from h3_combo.pipelines import AssetRecord, PromptLlmConfigPublic
from h3_combo.scheduler import (
    ArtifactMeta,
    JobProgressSnapshot,
    QueueSummary,
    ServerActivitySnapshot,
)


class SystemStatusResponse(BaseModel):
    """硬件配置快照、实时显存/内存遥测、匿名队列汇总与全局服务器活动状态。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hardware: HardwareProfile = Field(description="CUDA 硬件与主机内存配置。")
    memory: LiveMemoryTelemetry = Field(description="当前实时显存与系统内存占用。")
    queue: QueueSummary = Field(description="匿名排队与 Tela 驻留会话汇总。")
    activity: ServerActivitySnapshot = Field(
        description="服务器实时活动状态（推理阶段进度与事件时间线）。"
    )


class TelaReleaseRequest(BaseModel):
    """手动释放空闲 Tela 引擎时的释放级别。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["vram", "full"] = Field(
        default="vram",
        description=(
            "vram：原生 tela_free_vram 热停泊（显存归零，权重留主机内存秒恢复）；"
            "full：彻底关闭子进程释放内存。"
        ),
    )


class TelaReleaseResponse(BaseModel):
    """手动释放空闲 Tela 驻留引擎后的结果响应。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    released: bool = Field(description="是否实际释放了已驻留的 Tela 引擎显存或进程。")
    parked: bool = Field(default=False, description="释放后权重是否仍热停泊在主机内存中。")
    mode: Literal["vram", "full"] = Field(default="vram", description="实际执行的释放模式。")
    unload_s: float = Field(default=0.0, description="本次释放/停泊操作耗时（秒）。")
    message: str = Field(description="中文操作说明。")


TelaWeightBundleId = Literal[
    "pih3_vae",
    "pih3_int4",
    "ref2va",
    "ref2va_int4",
    "ref2va_singularity_v3",
    "viggle_remake_int4",
    "pih3_dwd",
    "h3_image",
    "h3_image_int4",
    "ostris_image_vae",
    "flux3_klein",
    "qwen_image_21_turbo",
    "krea2_turbo",
    "wan22_i2v_a14b",
    "wan22_t2v_a14b",
    "wan22_lightning_lora",
    "ideogram_46",
    "upscaler_seedvr2_3b",
    "upscaler_seedvr2_7b",
    "upscaler_relayvsr_x4",
    "matting_ben2",
    "matting_birefnet",
    "rife_v425",
]


class TelaWeightBundleStatus(BaseModel):
    """单个 Tela 权重包的本地缓存状态。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_id: TelaWeightBundleId
    name: str
    description: str
    category: Literal["video", "image"]
    gated: bool
    total_files: int
    cached_files: int
    total_gib: float
    cached_gib: float
    missing_gib: float
    ready: bool


class TelaWeightsStatusResponse(BaseModel):
    """所有 Tela 权重包的缓存情况与当前预下载进度。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hf_token_configured: bool
    downloading: bool
    active_bundle_id: str | None = None
    message: str = ""
    progress: float | None = None
    last_error: str | None = None
    bundles: list[TelaWeightBundleStatus]


class TelaWeightPrefetchRequest(BaseModel):
    """发起指定 Tela 权重包的后台预下载。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_id: TelaWeightBundleId


class TelaNoise(BaseModel):
    """0% 锁定主种子，100%（默认）每次自动使用独立变化种子，1～99% 球面插值（H3 on SM89）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: int = Field(default=42, ge=0, le=2**53 - 1, strict=True)
    variation_strength: int = Field(
        default=100,
        ge=0,
        le=100,
        strict=True,
        description=(
            "随机创意度（0～100，默认 100 开启随机创意：每次自动使用独立变化种子，"
            "兼容全部模型与显卡；设为 0 严格按主种子 seed 复现；"
            "1～99 仅限 L4 SM 8.9 的 H3 模型做 SLERP 球面插值）。"
        ),
    )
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


_DYNAMIC_PROMPT_FIELD_DOC = (
    "正向提示词（支持 Dynamic Prompts 动态模板，模板最长 16000 字符，"
    "单条展开后须在 1～4000 字符内）。"
    "语法支持：{A|B|C} 随机/顺序选项、{|空分支}、权重 {3::A|1::B}、"
    "多选与范围 {2$$A|B|C} / {1-3$$、$$A|B|C}、任意嵌套与转义（\\{ \\} \\| \\\\）；"
    "不含 | 与 $$ 的 {text} 原样保留。"
)
_DYNAMIC_PROMPTS_TOGGLE_DOC = (
    "是否解析并展开 Dynamic Prompts 语法（默认 true）。"
    "开启后批量任务（count > 1）会为每条独立展开组合，"
    "并在 params_summary.dynamic_prompt_template 中保留原模板；"
    "设为 false 时按字面原样传给模型。"
)
_DYNAMIC_PROMPT_MODE_DOC = (
    "动态提示词展开策略："
    "random（默认，按种子独立随机抽取并在批内最多重试 16 次去重）"
    "或 combinatorial（按出现顺序惰性遍历笛卡尔积组合）。"
)


class TelaImageRequest(TelaNoise):
    """Tela 文生图与 Ideogram 4.6 多图编辑（支持 Dynamic Prompts 与 1～10 张批量）。"""

    prompt: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=16000),
        Field(
            description=_DYNAMIC_PROMPT_FIELD_DOC,
            examples=[
                "奇幻游戏角色，核心角色为{埃及法老|黄金巨龙|幸运女神}，采用{黑金色|蓝金色}配色，电影级光影",
                "赛博朋克霓虹雨夜，{2$$、$$发光霓虹牌|全息投影|悬浮列车|雨滴倒影}",
            ],
        ),
    ]
    dynamic_prompts: bool = Field(
        default=True,
        description=_DYNAMIC_PROMPTS_TOGGLE_DOC,
    )
    dynamic_prompt_mode: Literal["random", "combinatorial"] = Field(
        default="random",
        description=_DYNAMIC_PROMPT_MODE_DOC,
    )
    width: int = Field(default=1024, ge=256, le=4736, strict=True)
    height: int = Field(default=1024, ge=256, le=4736, strict=True)
    count: int = Field(default=1, ge=1, le=10, strict=True)
    steps: int | None = Field(default=None, ge=4, le=50, strict=True)
    reference_asset_ids: tuple[str, ...] = Field(
        default=(),
        max_length=8,
        description=(
            "参考图片 asset_id：MiniMax H3-Image / Qwen-Image 2.1 / FLUX 3 Klein 支持 1～8 张"
            "（H3-Image 用 <Picture 1..8>）；Ideogram 4.6 支持 1～4 张（--snapback）。"
        ),
    )
    match_ref_size: bool = Field(
        default=False,
        description=(
            "附带参考图时生效（Ideogram 4.6 / Qwen-Image 2.1 / FLUX 3 Klein）："
            "输出尺寸自动对齐第一张参考图。"
        ),
    )
    canvas_asset_id: str | None = Field(
        default=None,
        description="可选（H3-Image / Ideogram 4.6）：局部重绘或图生图底图 asset_id（--canvas）。",
    )
    mask_asset_id: str | None = Field(
        default=None,
        description=(
            "可选（H3-Image / Ideogram 4.6）：黑白/灰度重绘遮罩 asset_id（白=重绘，黑=保留，"
            "需配合 canvas_asset_id）。"
        ),
    )
    denoise: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="可选（配合 canvas_asset_id）：去噪重绘强度（0 < d <= 1.0，推荐 0.55～0.85）。",
    )
    mask_feather: int = Field(
        default=8,
        ge=0,
        le=64,
        strict=True,
        description="遮罩边缘羽化像素半径（0～64，默认 8）。",
    )
    mask_invert: bool = Field(
        default=False,
        description="是否反选遮罩区域（:invert）。",
    )
    facefix: bool = Field(
        default=False,
        description="是否开启 Tela FaceFix 局部高精裁切修复（需同时提供 canvas 与 mask）。",
    )
    remove_background: bool = Field(
        default=False,
        description="出图后自动使用 ONNX Runtime CPU 抠图生成透明通道 RGBA PNG（同时保留原图）。",
    )
    native_rgba: bool = Field(
        default=False,
        description=(
            "仅 Qwen-Image 2.1 支持：开启原生 64ch RGBA 透明背景直出"
            "（自动注入官方透明触发短语并直接输出真 RGBA PNG，保留半透明细节，免二次 ONNX 抠图）。"
        ),
    )
    matting_model: Literal["ben2", "birefnet"] = Field(
        default="ben2",
        description=(
            "透明通道抠图引擎：ben2（默认极速 213MB）或 birefnet（发丝/半透明精细 897MB）。"
        ),
    )
    recipe: ImageRecipe | None = None

    @property
    def resolved_recipe(self) -> ImageRecipe:
        return self.recipe or IMAGE_QUALITY

    @property
    def resolved_steps(self) -> int:
        recipe = self.resolved_recipe
        return self.steps if self.steps is not None else recipe.steps

    @model_validator(mode="after")
    def validate_image(self) -> TelaImageRequest:
        if "\x00" in self.prompt:
            raise ValueError("提示词不支持空字符")
        self.validate_seeds(self.count)
        recipe = self.resolved_recipe
        if recipe.model == "ideogram-4.6":
            if self.native_rgba:
                raise ValueError(
                    "原生 RGBA 透明直出仅支持 Qwen-Image 2.1；其他模型请使用 remove_background"
                )
            if len(self.reference_asset_ids) > 4:
                raise ValueError("Ideogram 4.6 最多支持 4 张参考图片")
            if self.steps is not None and not (4 <= self.steps <= 24):
                raise ValueError("Ideogram 4.6 步数范围 4～24")
            if 0 < self.variation_strength < 100:
                raise ValueError("Ideogram 4.6 暂不支持中间 SLERP 随机度，请选择 0% 或 100%")
            if (self.mask_asset_id or self.denoise < 1.0) and not self.canvas_asset_id:
                raise ValueError("使用遮罩或去噪强度 < 1.0 时必须提供底图 canvas_asset_id")
            if self.facefix and not (self.canvas_asset_id and self.mask_asset_id):
                raise ValueError(
                    "开启 FaceFix 必须同时提供底图 canvas_asset_id 与遮罩 mask_asset_id"
                )
            if self.match_ref_size:
                if not self.reference_asset_ids:
                    raise ValueError("跟随首图尺寸需要先上传至少 1 张参考图")
            elif not self.canvas_asset_id:
                if self.width > 4096 or self.height > 4096:
                    raise ValueError("Ideogram 4.6 单边尺寸范围 256～4096 px")
                if self.width % 16 != 0 or self.height % 16 != 0:
                    raise ValueError("Ideogram 4.6 宽高必须为 16 的倍数")
                if max(self.width, self.height) / min(self.width, self.height) > 6.0:
                    raise ValueError("Ideogram 4.6 长宽比不能超过 6:1")
            return self

        if recipe.model in ("qwen-image-2.1-turbo", "flux-3-klein", "krea-2-turbo"):
            is_qwen21 = recipe.model == "qwen-image-2.1-turbo"
            is_krea2 = recipe.model == "krea-2-turbo"
            label = (
                "Qwen-Image 2.1" if is_qwen21 else ("Krea-2-Turbo" if is_krea2 else "FLUX 3 Klein")
            )
            if self.native_rgba and not is_qwen21:
                raise ValueError(
                    f"原生 RGBA 透明直出仅支持 Qwen-Image 2.1；{label} 请使用 remove_background"
                )
            if 0 < self.variation_strength < 100:
                raise ValueError(f"{label} 暂不支持中间 SLERP 随机度，请选择 0% 或 100%")
            if is_krea2:
                if self.reference_asset_ids or self.match_ref_size:
                    raise ValueError(
                        "Krea-2-Turbo (Diffusers 版) 当前仅支持文生图，"
                        "参考图与遮罩编辑待 Tela #223 合入正式版后开放"
                    )
                if self.canvas_asset_id or self.mask_asset_id or self.facefix or self.denoise < 1.0:
                    raise ValueError(
                        "Krea-2-Turbo (Diffusers 版) 当前仅支持文生图，"
                        "遮罩局部重绘待 Tela #223 合入正式版后开放"
                    )
                if self.steps is not None and not (4 <= self.steps <= 20):
                    raise ValueError("Krea-2-Turbo 步数范围 4～20（默认 8 步）")
            else:
                if self.canvas_asset_id or self.mask_asset_id or self.facefix or self.denoise < 1.0:
                    raise ValueError(
                        f"{label} 采用无遮罩指令编辑，请直接上传参考图（reference_asset_ids），"
                        "勿传 canvas/mask/facefix"
                    )
                if self.match_ref_size and not self.reference_asset_ids:
                    raise ValueError("跟随首图尺寸需要先上传至少 1 张参考图")
                if self.steps is not None and not (4 <= self.steps <= 50):
                    raise ValueError(f"{label} 步数范围 4～50")
            if not (self.match_ref_size and self.reference_asset_ids):
                if not (512 <= self.width <= 2048 and 512 <= self.height <= 2048):
                    raise ValueError(f"{label} 单边尺寸范围 512～2048 px")
                dim_step = 32 if is_qwen21 else 16
                if self.width % dim_step != 0 or self.height % dim_step != 0:
                    raise ValueError(f"{label} 宽高必须为 {dim_step} 的倍数")
            return self

        # MiniMax H3-Image (INT8 / INT4 W4A8)：支持 0~8 张 <Picture 1..8> 与 canvas/mask/facefix
        if self.native_rgba:
            raise ValueError(
                "原生 RGBA 透明直出仅支持 Qwen-Image 2.1；H3-Image 请使用 remove_background"
            )
        if self.match_ref_size:
            raise ValueError("跟随首图尺寸仅适用于 Ideogram 4.6 / Qwen-Image 2.1 / FLUX 3 Klein")
        if (self.mask_asset_id or self.denoise < 1.0) and not self.canvas_asset_id:
            raise ValueError("使用遮罩或去噪强度 < 1.0 时必须提供底图 canvas_asset_id")
        if self.facefix and not (self.canvas_asset_id and self.mask_asset_id):
            raise ValueError("开启 FaceFix 必须同时提供底图 canvas_asset_id 与遮罩 mask_asset_id")
        if self.steps is not None and self.steps != 6:
            raise ValueError("MiniMax H3-Image 固定使用 6 步 PDD 调度")
        if not self.canvas_asset_id:
            if self.width % 32 != 0 or self.height % 32 != 0:
                raise ValueError("MiniMax H3-Image 宽高必须为 32 的倍数")
            pixels = self.width * self.height
            if pixels > 3552 * 4736:
                raise ValueError("Tela H3-Image 最大支持 16.82 MP")
            if pixels < IMAGE_SPARK_MIN_PIXELS and recipe.attention == "spark":
                raise ValueError("图像不足 17 个稀疏块，请使用 Dense 或增大尺寸")
        return self


class TelaVideoRequest(TelaNoise):
    """Tela 视频生成（t2v / fl2va / ref2va / remake Viggle 角色换人与编辑 + Dynamic Prompts）。"""

    prompt: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=16000),
        Field(
            description=(
                _DYNAMIC_PROMPT_FIELD_DOC
                + " Ref2VA 模式可用 <Picture 1..8>、<Video 1..4>、<Audio 1..4> 指向对应参考素材。"
            ),
            examples=[
                "电影级镜头缓缓推进，{黄金巨龙|机械机甲}在{暴雨都市|星际空间}中起飞，史诗级配乐",
                "<Picture 1> 中的角色沿 <Video 1> 的运镜转身微笑，配合 <Audio 1> 的节奏",
            ],
        ),
    ]
    dynamic_prompts: bool = Field(
        default=True,
        description=_DYNAMIC_PROMPTS_TOGGLE_DOC,
    )
    dynamic_prompt_mode: Literal["random", "combinatorial"] = Field(
        default="random",
        description=_DYNAMIC_PROMPT_MODE_DOC,
    )
    mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] = Field(
        default="t2v",
        description=(
            "视频创作模式：t2v（文生视频）、fl2va（首尾帧图生）、ref2va（多图与视频参考）、"
            "remake（Viggle 角色换人/编辑）、extend（视音频无缝续写）、dub（无损视频 AI 配音）。"
        ),
    )
    recipe: VideoRecipe | None = Field(
        default=None,
        description=(
            "可选 Tela 配方；省略时按 mode 自动选择默认配方"
            "（t2v/fl2va=π-H3 1.5，ref2va=AnyFlow 2.0 Ref2VA，remake=Viggle Swap INT4）。"
        ),
    )
    remake_pins: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "仅 remake 模式可选：锚点帧列表（逗号分隔的非负整数帧号如 '0' 或 '12,190'，"
            "或 'none' 禁用自动锚点；省略时由引擎自动选择首尾锚点）。"
        ),
    )
    width: int | None = Field(default=None, ge=256, le=1920, multiple_of=16, strict=True)
    height: int | None = Field(default=None, ge=256, le=1920, multiple_of=16, strict=True)
    resolution: Literal["480p", "720p"] | None = Field(
        default=None,
        description=(
            "可选快捷分辨率标签（未传 width/height 时生效："
            "H3 720p=1280×768；Wan 2.2 720p=1280×720）。"
        ),
    )
    duration_sec: float = Field(
        default=5.0,
        ge=2.0,
        le=15.0,
        description="视频时长（Tela H3：3～15 秒；Wan 2.2 A14B：2～6 秒，16fps）。",
    )
    negative_prompt: str = Field(
        default="",
        max_length=2000,
        description="仅 Wan 2.2 原生 CFG 精绘模式生效：负向提示词。",
    )
    guidance_scale: float | None = Field(
        default=None,
        ge=1.0,
        le=12.0,
        description=(
            "仅 Wan 2.2 原生 CFG 精绘模式生效：高噪阶段引导强度（默认 4.0；LightX2V 固定 1.0）。"
        ),
    )
    guidance_scale_2: float | None = Field(
        default=None,
        ge=1.0,
        le=12.0,
        description=(
            "仅 Wan 2.2 原生 CFG 精绘模式生效：低噪阶段引导强度（默认 3.0；LightX2V 固定 1.0）。"
        ),
    )
    generate_audio: bool = Field(default=True, description="是否同步生成 32kHz 立体声音轨。")
    audio_mode: Literal["auto", "generate", "forced", "none"] = Field(
        default="auto",
        description=(
            "音轨策略：auto（单段含声参考视频默认保留原声，其余按 generate_audio 决定）、"
            "generate、forced、none。"
        ),
    )
    first_frame_asset_id: str | None = Field(
        default=None,
        description="仅 fl2va 模式：必填首帧图片 asset_id。",
    )
    last_frame_asset_id: str | None = Field(
        default=None,
        description="仅 fl2va 模式：可选尾帧图片 asset_id（传入与首帧相同 ID 可生成无缝循环）。",
    )
    reference_image_asset_ids: tuple[str, ...] = Field(
        default=(),
        max_length=8,
        description="仅 ref2va 模式：最多 8 张参考图片 asset_id（提示词用 <Picture 1..8> 引用）。",
    )
    reference_video_asset_ids: tuple[str, ...] = Field(
        default=(),
        max_length=4,
        description="仅 ref2va 模式：最多 4 段参考视频 asset_id（提示词用 <Video 1..4> 引用）。",
    )
    reference_audio_asset_ids: tuple[str, ...] = Field(
        default=(),
        max_length=4,
        description="仅 ref2va 模式：最多 4 段参考音频 asset_id（提示词用 <Audio 1..4> 引用）。",
    )
    extend_video_asset_id: str | None = Field(
        default=None,
        description="仅 extend 模式：必填待续写的源视频 asset_id（--extend）。",
    )
    extend_anchor: Literal["tail", "head"] = Field(
        default="tail",
        description="仅 extend 模式：衔接位置 tail（从结尾往后续写）或 head（向前补写）。",
    )
    extend_soft: bool = Field(
        default=True,
        description="仅 extend 模式：是否启用平滑衔接边界（:soft）。",
    )
    dub_video_asset_id: str | None = Field(
        default=None,
        description="仅 dub 模式：必填待配音的源视频 asset_id（--dub，无损保留原视频流）。",
    )
    canvas_video_asset_id: str | None = Field(
        default=None,
        description="可选（t2v / ref2va）：视频局部重绘或 FaceFix 底视频 asset_id（--canvas）。",
    )
    mask_asset_id: str | None = Field(
        default=None,
        description="可选（配合 canvas_video_asset_id）：视频重绘遮罩 PNG/MP4 asset_id（--mask）。",
    )
    denoise: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="可选（配合 canvas_video_asset_id）：视频重绘去噪强度（0 < d <= 1.0）。",
    )
    mask_feather: int = Field(
        default=8,
        ge=0,
        le=64,
        strict=True,
        description="遮罩边缘羽化像素半径（0～64，默认 8）。",
    )
    mask_invert: bool = Field(
        default=False,
        description="是否反选遮罩区域（:invert）。",
    )
    facefix: bool = Field(
        default=False,
        description="是否开启视频 FaceFix 高精局部裁切修复（需同时提供 canvas_video 与 mask）。",
    )
    steps: int | None = Field(
        default=None,
        ge=1,
        le=50,
        strict=True,
        description="可选步数覆盖（留空使用配方默认步数；Tela H3 上限 32，Wan 2.2 原生上限 50）。",
    )
    count: int = Field(default=1, ge=1, le=4, strict=True, description="单次批量生成条数（1～4）。")

    @property
    def resolved_recipe(self) -> VideoRecipe:
        if self.recipe is not None:
            return self.recipe
        if self.mode == "remake":
            return VIGGLE_SWAP_DEFAULT
        return REF2VA_DEFAULT if self.mode == "ref2va" else DEFAULT_TELA

    @property
    def resolved_size(self) -> tuple[int, int]:
        if self.width is not None and self.height is not None:
            return self.width, self.height
        recipe = self.resolved_recipe
        if is_diffusers_video_model(recipe.model):
            res = self.resolution or "480p"
            return (1280, 720) if res == "720p" else (832, 480)
        res = self.resolution or "720p"
        return (1280, 768) if res == "720p" else (832, 480)

    @property
    def resolved_steps(self) -> int:
        return self.steps if self.steps is not None else self.resolved_recipe.steps

    @model_validator(mode="after")
    def validate_tela(self) -> TelaVideoRequest:
        self.validate_seeds(self.count)
        if (self.width is None) != (self.height is None):
            raise ValueError("width 与 height 必须同时指定或同时省略")
        recipe = self.resolved_recipe
        if recipe not in ALL_VIDEO_SUPPORTED:
            raise ValueError("仅支持兼容的视频配方组合")

        if is_diffusers_video_model(recipe.model):
            if 0 < self.variation_strength < 100:
                raise ValueError("Wan 2.2 暂不支持中间 SLERP 随机度，请选择 0% 或 100%")
            if not (2.0 <= self.duration_sec <= 6.0):
                raise ValueError("Wan 2.2 A14B 单条视频时长范围 2～6 秒（16fps，防 L4 爆显存）")
            if (
                self.width is not None
                and self.height is not None
                and not (480 <= self.width <= 1280 and 480 <= self.height <= 1280)
            ):
                raise ValueError("Wan 2.2 A14B 单边分辨率范围 480～1280 px")
            if (
                self.reference_image_asset_ids
                or self.reference_video_asset_ids
                or self.reference_audio_asset_ids
                or self.canvas_video_asset_id
                or self.mask_asset_id
                or self.facefix
                or self.extend_video_asset_id
                or self.dub_video_asset_id
            ):
                raise ValueError("Wan 2.2 仅支持文生视频 (t2v) 与首尾帧图生视频 (fl2va)")
            if recipe in WAN22_T2V_SUPPORTED:
                if self.mode != "t2v":
                    raise ValueError("Wan 2.2 T2V 配方仅适用于文生视频 (t2v) 模式")
                if self.first_frame_asset_id or self.last_frame_asset_id:
                    raise ValueError("Wan 2.2 T2V 模式不支持首尾帧，请切换至 Wan 2.2 I2V")
            elif recipe in WAN22_I2V_SUPPORTED:
                if self.mode != "fl2va":
                    raise ValueError("Wan 2.2 I2V 配方仅适用于首尾帧图生视频 (fl2va) 模式")
                if not self.first_frame_asset_id:
                    raise ValueError("Wan 2.2 I2V 模式必须提供首帧图片 (first_frame_asset_id)")
            if recipe.sampler != "wan-native":
                if self.steps is not None and not (4 <= self.steps <= 16):
                    raise ValueError("Wan 2.2 LightX2V 蒸馏加速模式步数范围 4～16")
            else:
                if self.steps is not None and not (8 <= self.steps <= 50):
                    raise ValueError("Wan 2.2 原生 CFG 精绘模式步数范围 8～50")
            if "\x00" in self.prompt or "\x00" in self.negative_prompt:
                raise ValueError("提示词不支持空字符")
            return self

        if self.duration_sec < 3.0:
            raise ValueError("Tela H3 视频时长至少 3 秒")
        if self.steps is not None and self.steps > 32:
            raise ValueError("Tela H3 视频步数上限为 32")
        if (
            self.width is not None
            and self.height is not None
            and (self.width % 32 != 0 or self.height % 32 != 0)
        ):
            raise ValueError("Tela H3 视频宽高必须为 32 的倍数")
        if (
            self.negative_prompt.strip()
            or self.guidance_scale is not None
            or self.guidance_scale_2 is not None
        ):
            raise ValueError("负向提示词与 CFG 引导强度仅适用于 Wan 2.2 原生精绘模式")

        if self.mode == "extend":
            if recipe not in (*SUPPORTED, *REF2VA_SUPPORTED):
                raise ValueError("视频续写模式请使用标准 H3 视频或 Ref2VA 配方")
            if recipe.decoder == "dwd":
                raise ValueError("视频续写模式不支持 DWD 免解码，请切换为 Video VAE（高质量档）")
            if not self.extend_video_asset_id:
                raise ValueError("视频续写模式必须上传待续写的源视频（extend_video_asset_id）")
            if (
                self.canvas_video_asset_id
                or self.mask_asset_id
                or self.facefix
                or self.dub_video_asset_id
            ):
                raise ValueError("视频续写模式不能与局部重绘或配音参数混用")
        elif self.mode == "dub":
            if recipe not in (*SUPPORTED, *REF2VA_SUPPORTED):
                raise ValueError("无损配音模式请使用标准 H3 视频或 Ref2VA 配方")
            if recipe.decoder == "dwd":
                raise ValueError("无损配音模式不支持 DWD 免解码，请切换为 Video VAE")
            if not self.dub_video_asset_id:
                raise ValueError("无损配音模式必须上传待配音的源视频（dub_video_asset_id）")
            if (
                self.canvas_video_asset_id
                or self.mask_asset_id
                or self.facefix
                or self.extend_video_asset_id
            ):
                raise ValueError("无损配音模式不能与局部重绘或续写参数混用")
        elif self.mode == "remake":
            if recipe not in VIGGLE_SUPPORTED:
                raise ValueError(
                    "Viggle 角色换人/编辑模式必须使用 Viggle Remake 配方（Swap 或 Edit）"
                )
            if self.first_frame_asset_id or self.last_frame_asset_id:
                raise ValueError("Viggle 角色换人/编辑模式不支持首尾帧槽位")
            if self.reference_audio_asset_ids:
                raise ValueError("Viggle 角色换人/编辑模式默认保留源视频音轨，不支持独立音频槽位")
            if len(self.reference_video_asset_ids) != 1:
                raise ValueError("Viggle 角色换人/编辑模式必须且仅能上传 1 段驱动源视频")
            if not (1 <= len(self.reference_image_asset_ids) <= 4):
                raise ValueError("Viggle 角色换人/编辑模式需要上传 1～4 张新角色/场景参考图")
            if self.remake_pins is not None and self.remake_pins.strip():
                tokens = [t.strip().lower() for t in self.remake_pins.split(",") if t.strip()]
                if not tokens:
                    raise ValueError("remake_pins 格式无效")
                for tok in tokens:
                    if tok in ("none", "off", "-", "x"):
                        continue
                    if not tok.isdigit():
                        raise ValueError(
                            f"remake_pins 包含无效帧号 '{tok}'（请填写逗号分隔的非负整数或 'none'）"
                        )
        elif self.mode == "t2v":
            if recipe not in SUPPORTED:
                raise ValueError("文生视频模式请使用标准 H3 视频配方（非 Ref2VA）")
            if (
                self.first_frame_asset_id
                or self.last_frame_asset_id
                or self.reference_image_asset_ids
                or self.reference_video_asset_ids
                or self.reference_audio_asset_ids
            ):
                raise ValueError("文生视频模式不支持附带参考素材，请切换至对应模式")
            if self.audio_mode == "forced":
                raise ValueError("保留原声（forced）仅适用于含参考视频或参考音频的 Ref2VA 模式")
            if (self.mask_asset_id or self.denoise < 1.0) and not self.canvas_video_asset_id:
                raise ValueError("使用遮罩或去噪强度 < 1.0 时必须提供底视频 canvas_video_asset_id")
            if self.facefix and not (self.canvas_video_asset_id and self.mask_asset_id):
                raise ValueError("开启 FaceFix 必须同时提供底视频 canvas_video_asset_id 与遮罩")
            if self.canvas_video_asset_id and recipe.decoder == "dwd":
                raise ValueError("视频局部重绘不支持 DWD 免解码，请切换为 Video VAE")
        elif self.mode == "fl2va":
            if recipe not in SUPPORTED:
                raise ValueError("首尾帧图生模式请使用标准 FL2VA 配方（π-H3 1.5 / AnyFlow 2.0）")
            if recipe.decoder == "dwd":
                raise ValueError("首尾帧图生模式不支持 DWD 免解码，请切换为 Video VAE（高质量档）")
            if not self.first_frame_asset_id:
                raise ValueError("首尾帧图生模式必须提供首帧图片")
            if (
                self.reference_image_asset_ids
                or self.reference_video_asset_ids
                or self.reference_audio_asset_ids
            ):
                raise ValueError(
                    "首尾帧图生模式仅支持首帧/尾帧，多图、视频与音频参考请切换至 Ref2VA 模式"
                )
            if self.audio_mode == "forced":
                raise ValueError("首尾帧图生模式不支持保留原声（forced）")
        else:  # ref2va
            if recipe not in REF2VA_SUPPORTED:
                raise ValueError(
                    "多图与视频参考模式必须使用 Ref2VA 配方（AnyFlow 2.0 / Pika Flex）"
                )
            if self.first_frame_asset_id or self.last_frame_asset_id:
                raise ValueError("多图与视频参考模式不支持首尾帧槽位，请使用参考图槽位")
            if (
                not self.reference_image_asset_ids
                and not self.reference_video_asset_ids
                and not self.reference_audio_asset_ids
                and not self.canvas_video_asset_id
            ):
                raise ValueError(
                    "多图与视频参考模式至少需要 1 张参考图、1 段参考视频、1 段参考音频或底视频"
                )
            if (self.mask_asset_id or self.denoise < 1.0) and not self.canvas_video_asset_id:
                raise ValueError("使用遮罩或去噪强度 < 1.0 时必须提供底视频 canvas_video_asset_id")
            if self.facefix and not (self.canvas_video_asset_id and self.mask_asset_id):
                raise ValueError("开启 FaceFix 必须同时提供底视频 canvas_video_asset_id 与遮罩")
            can_force_audio = (
                len(self.reference_video_asset_ids) == 1
                and len(self.reference_audio_asset_ids) == 0
            ) or (
                len(self.reference_video_asset_ids) == 0
                and len(self.reference_audio_asset_ids) == 1
            )
            if self.audio_mode == "forced" and not can_force_audio:
                raise ValueError("保留原声（forced）仅在单独附带 1 段参考视频或 1 段参考音频时可用")

        if "\x00" in self.prompt:
            raise ValueError("提示词不支持空字符")
        return self


class ArtifactToAssetRequest(BaseModel):
    """将已有任务的产物或参考素材零上传登记为输入参考素材（支持从视频抽取首帧或尾帧）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(..., min_length=1, description="源产物或参考素材所属任务 ID。")
    filename: str = Field(
        ..., min_length=1, description="源文件名（如 output.png、output.mp4 或 first_frame.png）。"
    )
    source: Literal["artifact", "reference"] = Field(
        default="artifact",
        description="文件来源：artifact（任务输出产物）或 reference（任务归档的参考输入素材）。",
    )
    extract_frame: Literal["none", "first", "last"] = Field(
        default="none",
        description="若源文件是视频，可设为 first 或 last 自动抽帧为 PNG。",
    )


class PromptLlmConfigUpdateRequest(BaseModel):
    """保存全局共享的外接提示词润色模型配置（后端持久化）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, description="是否启用外接模型润色。")
    base_url: str = Field(default="", max_length=500, description="OpenAI 兼容接口 Base URL。")
    api_key: str | None = Field(default=None, max_length=500, description="外接模型 API Key。")
    clear_api_key: bool = Field(default=False, description="为 true 时清空后端已保存的 API Key。")
    model: str = Field(default="", max_length=200, description="模型名称（可留空自动探测）。")
    follow_input_language: bool | None = Field(
        default=None,
        description="是否跟随用户输入语言输出描述正文。",
    )
    timeout_s: float = Field(default=30.0, ge=5.0, le=120.0, description="请求超时时间（秒）。")


class PromptLlmModelsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)


class PromptLlmModelsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    models: tuple[str, ...] = Field(description="可用模型 ID 列表。")


class PromptLlmTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=200)


class PromptLlmTestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool = Field(description="是否连通成功。")
    model: str = Field(description="实际测试使用的模型名称。")
    latency_ms: int = Field(description="往返耗时（毫秒）。")
    message: str = Field(description="测试结果中文说明。")


class PromptEnhanceVisualItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(..., min_length=1, max_length=120, description="素材槽位标签。")
    data_url: str = Field(
        ..., min_length=16, max_length=2_000_000, description="data:image/*;base64 缩略图。"
    )


class PromptEnhanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str = Field(..., min_length=1, max_length=4000, description="待润色的原始提示词。")
    mode: Literal["image_t2i", "image_edit", "video_gen", "video_edit"] = Field(
        default="image_t2i", description="目标创作大类。"
    )
    language: Literal["auto", "zh", "en"] = Field(default="auto", description="输出语言偏好。")
    feature_id: FeatureId | None = Field(default=None, description="当前工作台选中的功能 ID。")
    target_model: str = Field(
        default="",
        max_length=120,
        description="目标生成模型名称（省略时按功能与创作模式自动推导）。",
    )
    video_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None = Field(
        default=None,
        description="视频创作子模式（t2v / fl2va / ref2va / remake / extend / dub）。",
    )
    width: int | None = Field(default=None, ge=64, le=8192, description="目标画幅宽度（像素）。")
    height: int | None = Field(default=None, ge=64, le=8192, description="目标画幅高度（像素）。")
    duration_sec: int | None = Field(default=None, ge=1, le=60, description="目标视频时长（秒）。")
    steps: int | None = Field(default=None, ge=1, le=64, description="目标推理步数。")
    generate_audio: bool | None = Field(default=None, description="是否开启同步立体声音效。")
    audio_mode: Literal["auto", "generate", "forced", "none"] | None = Field(
        default=None,
        description="音轨策略（auto / generate / forced / none）。",
    )
    has_first_frame: bool = Field(default=False, description="是否已上传首帧参考图。")
    has_last_frame: bool = Field(default=False, description="是否已上传尾帧参考图。")
    ref_image_count: int = Field(default=0, ge=0, le=8, description="已上传的参考图片数量。")
    ref_video_count: int = Field(default=0, ge=0, le=4, description="已上传的参考视频数量。")
    ref_audio_count: int = Field(default=0, ge=0, le=4, description="已上传的参考音频数量。")
    remove_background: bool = Field(default=False, description="是否开启透明通道自动抠图。")
    native_rgba: bool = Field(
        default=False, description="是否开启 Qwen-Image 2.1 原生 RGBA 透明直出。"
    )
    has_canvas: bool = Field(default=False, description="是否已上传局部重绘/图生图底图 (Canvas)。")
    has_mask: bool = Field(default=False, description="是否已涂抹遮罩进行局部重绘 (Inpainting)。")
    denoise: float | None = Field(default=None, gt=0.0, le=1.0, description="局部重绘去噪强度。")
    facefix: bool = Field(default=False, description="是否开启 FaceFix 局部高清精修。")
    recipe: dict[str, Any] | None = Field(
        default=None,
        description="当前选中的 Tela 模型配方字典。",
    )
    existing_negative_prompt: str = Field(default="", max_length=2000)
    visual_inputs: tuple[PromptEnhanceVisualItem, ...] = Field(default=(), max_length=4)


class PromptEnhanceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original_prompt: str
    enhanced_prompt: str
    negative_prompt: str = ""
    used_model: bool
    model_name: str | None = None
    scene_id: str = ""
    scene_label: str = ""
    note: str


class JobArtifactsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    artifacts: tuple[ArtifactMeta, ...]


class ArtifactSearchItem(BaseModel):
    """扁平产物筛选条目（直接包含生成开始 Unix 秒级时间戳、任务 ID 与媒体类型）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    owner_id: str | None = None
    feature_id: FeatureId
    media_type: Literal["image", "video"]
    prompt_preview: str = ""
    generated_at: float = Field(description="产物生成开始时间的 Unix 秒级时间戳。")
    finished_at: float | None = Field(default=None, description="任务结束 Unix 秒级时间戳。")
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    download_url: str
    thumbnail_url: str | None = None


class ArtifactSearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    viewer_role: Literal["user", "admin"]
    viewer_user_id: str | None = None
    total: int = Field(ge=0)
    items: tuple[ArtifactSearchItem, ...] = ()


class JobOwnerSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: str
    label: str
    job_count: int = Field(ge=0)
    latest_at: datetime


class JobListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    viewer_role: Literal["user", "admin"]
    viewer_user_id: str | None = None
    admin_secret_invalid: bool = False
    total: int = Field(ge=0)
    jobs: tuple[JobProgressSnapshot, ...] = ()
    owners: tuple[JobOwnerSummary, ...] = ()


class RemoveBackgroundRequest(BaseModel):
    """对历史图片产物执行按需 ONNX 透明通道抠图。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal["ben2", "birefnet"] = Field(
        default="ben2",
        description="透明通道抠图引擎：ben2（默认极速）或 birefnet（复杂发丝/半透明边缘更精细）。",
    )


class InterpolateVideoRequest(BaseModel):
    """对历史视频产物执行零 PyTorch ONNX GPU 2× 补帧（RIFE 4.25 Lite，24fps → 48fps）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    factor: Literal[2] = Field(
        default=2,
        description="插帧倍率（当前固定支持 2×，将 24fps 视频补帧为 48fps 并无损保留音轨）。",
    )


class UpscaleArtifactRequest(BaseModel):
    """对历史图片或视频产物执行原生 Tela 独立超分（SeedVR2 3B/7B INT8 ×2 / RelayVSR ×2/×4）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: Literal["seedvr2_3b", "seedvr2_7b", "relayvsr_x2", "relayvsr_x4"] = Field(
        default="seedvr2_3b",
        description=(
            "超分引擎：seedvr2_3b（默认 2× 细节重绘 3.2G）、seedvr2_7b（2× 锐利细节 7.8G）、"
            "relayvsr_x2（2× 极速视频超分）、relayvsr_x4（4× 极致放大 4.8G）。"
        ),
    )
    color_fix: Literal["lab", "wavelet", "adain", "off"] = Field(
        default="lab",
        description=(
            "SeedVR2 色彩一致性校正模式（lab / wavelet / adain / off，RelayVSR 自动忽略）。"
        ),
    )


class BatchDeleteJobsRequest(BaseModel):
    """批量真删除历史任务及其磁盘产物。job_ids 省略时清空当前权限范围内所有已结束任务。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_ids: tuple[str, ...] | None = Field(
        default=None,
        max_length=500,
        description="待删除的 job_id 列表；省略或为 null 时清空当前权限范围下全部已结束任务。",
    )
    owner_id: str | None = Field(
        default=None,
        description="仅管理员清空全部时生效：限定仅清空指定用户 ID（或 __legacy__）的产物。",
    )


class BatchDeleteJobsResponse(BaseModel):
    """批量真删除任务结果汇总。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    deleted_ids: list[str]
    skipped_running_ids: list[str]
    denied_or_missing_ids: list[str]
    deleted_count: int
    message: str


__all__ = [
    "ArtifactMeta",
    "ArtifactToAssetRequest",
    "AssetRecord",
    "BatchDeleteJobsRequest",
    "BatchDeleteJobsResponse",
    "InterpolateVideoRequest",
    "JobArtifactsResponse",
    "JobListResponse",
    "JobOwnerSummary",
    "JobProgressSnapshot",
    "PromptEnhanceRequest",
    "PromptEnhanceResponse",
    "PromptEnhanceVisualItem",
    "PromptLlmConfigPublic",
    "PromptLlmConfigUpdateRequest",
    "PromptLlmModelsRequest",
    "PromptLlmModelsResponse",
    "PromptLlmTestRequest",
    "PromptLlmTestResponse",
    "RemoveBackgroundRequest",
    "ServerActivitySnapshot",
    "SystemStatusResponse",
    "TelaImageRequest",
    "TelaNoise",
    "TelaReleaseRequest",
    "TelaReleaseResponse",
    "TelaVideoRequest",
    "UpscaleArtifactRequest",
]
