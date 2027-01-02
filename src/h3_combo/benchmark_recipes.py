"""纯 Tela 引擎可执行配方目录。API 与工作台只使用这里列出的受验组合。"""

from __future__ import annotations

from itertools import product
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TelaAttention = Literal["dense", "spark", "spark-full"]

# H3-Image 每个视觉 token 覆盖 32×32 像素，Spark 至少需要 17 个 64-token 块。
IMAGE_SPARK_MIN_PIXELS = 17 * 64 * 32 * 32
# 极速档按 Tela 原生 12,288 行阈值选择大图路径。自定义仍可在 2K 对照 Spark。
IMAGE_FAST_LARGE_PIXELS = 12_288 * 32 * 32


DIFFUSERS_IMAGE_MODELS: tuple[str, ...] = (
    "qwen-image-2.1-turbo",
    "flux-3-klein",
    "krea-2-turbo",
)
DIFFUSERS_VIDEO_MODELS: tuple[str, ...] = (
    "wan2.2-t2v-a14b",
    "wan2.2-i2v-a14b",
)
DIFFUSERS_REF_EDIT_MODELS: tuple[str, ...] = (
    "qwen-image-2.1-turbo",
    "flux-3-klein",
)


def is_diffusers_image_model(model: str) -> bool:
    return model in DIFFUSERS_IMAGE_MODELS


def is_diffusers_video_model(model: str) -> bool:
    return model in DIFFUSERS_VIDEO_MODELS


def is_diffusers_model(model: str) -> bool:
    return model in DIFFUSERS_IMAGE_MODELS or model in DIFFUSERS_VIDEO_MODELS


def diffusers_model_supports_references(model: str) -> bool:
    return model in DIFFUSERS_REF_EDIT_MODELS


class ImageRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal[
        "tela-image",
        "tela-image-w4a8",
        "ideogram-4.6",
        "qwen-image-2.1-turbo",
        "flux-3-klein",
        "krea-2-turbo",
    ] = "tela-image"
    encoder: Literal[
        "text-w4a8",
        "qwen3vl-8b-int8",
        "qwen3vl-8b-sdnq4",
        "qwen3vl-4b-sdnq4",
    ] = "text-w4a8"
    attention: Literal["dense", "spark"] = "dense"
    spectral: Literal["off", "on"] = "off"
    decoder: Literal[
        "h3-image-fp16",
        "ostris-vae",
        "flux2-vae",
        "qwen21-vae",
        "flux3-vae",
        "krea2-vae",
    ] = "h3-image-fp16"
    canvas: Literal["native", "min-4mp"] = "native"
    cleanup: Literal["raw", "flat"] = "raw"
    steps: int = Field(default=6, ge=4, le=50)
    snapback: Literal["on", "off"] = "on"

    @model_validator(mode="after")
    def _validate_family(self) -> ImageRecipe:
        if self.model == "ideogram-4.6":
            if self.encoder != "qwen3vl-8b-int8":
                raise ValueError("Ideogram 4.6 必须使用 Qwen3-VL 8B INT8 编码器。")
            if self.decoder != "flux2-vae":
                raise ValueError("Ideogram 4.6 必须使用 Flux.2 32-ch VAE。")
            if self.attention != "dense" or self.spectral != "off":
                raise ValueError("Ideogram 4.6 使用内置 WHT256 FP8 注意力，不支持 Spark/Spectral。")
            if self.canvas != "native" or self.cleanup != "raw":
                raise ValueError("Ideogram 4.6 仅支持按输出尺寸原生生成且无需平坦区降噪。")
        elif self.model == "qwen-image-2.1-turbo":
            if self.encoder != "qwen3vl-8b-sdnq4":
                raise ValueError("Qwen-Image 2.1 Turbo 必须使用 Qwen3-VL 8B SDNQ 4-bit 编码器。")
            if self.decoder != "qwen21-vae":
                raise ValueError("Qwen-Image 2.1 Turbo 必须使用 Qwen-Image 2.1 Texture-Fix VAE。")
            if self.attention != "dense" or self.spectral != "off":
                raise ValueError("Qwen-Image 2.1 Turbo 不支持 Tela Spark/Spectral 选项。")
            if self.canvas != "native" or self.cleanup != "raw":
                raise ValueError("Qwen-Image 2.1 Turbo 仅支持按输出尺寸原生生成。")
            if not (4 <= self.steps <= 50):
                raise ValueError("Qwen-Image 2.1 步数范围 4～50（Turbo 默认 8 步）。")
        elif self.model == "flux-3-klein":
            if self.encoder != "qwen3vl-4b-sdnq4":
                raise ValueError("FLUX 3 Image Klein 必须使用 Qwen3-VL 4B SDNQ 4-bit 编码器。")
            if self.decoder != "flux3-vae":
                raise ValueError("FLUX 3 Image Klein 必须使用 FLUX.3/2 32-ch VAE。")
            if self.attention != "dense" or self.spectral != "off":
                raise ValueError("FLUX 3 Image Klein 不支持 Tela Spark/Spectral 选项。")
            if self.canvas != "native" or self.cleanup != "raw":
                raise ValueError("FLUX 3 Image Klein 仅支持按输出尺寸原生生成。")
            if not (4 <= self.steps <= 50):
                raise ValueError("FLUX 3 Image Klein 步数范围 4～50（蒸馏默认 16 步）。")
        elif self.model == "krea-2-turbo":
            if self.encoder != "qwen3vl-8b-sdnq4":
                raise ValueError("Krea-2-Turbo 必须使用 Qwen3-VL 8B SDNQ 4-bit 编码器。")
            if self.decoder != "krea2-vae":
                raise ValueError("Krea-2-Turbo 必须使用 Krea 2 VAE。")
            if self.attention != "dense" or self.spectral != "off":
                raise ValueError("Krea-2-Turbo 不支持 Tela Spark/Spectral 选项。")
            if self.canvas != "native" or self.cleanup != "raw":
                raise ValueError("Krea-2-Turbo 仅支持按输出尺寸原生生成。")
            if not (4 <= self.steps <= 20):
                raise ValueError("Krea-2-Turbo 步数范围 4～20（蒸馏默认 8 步）。")
        else:
            if self.encoder != "text-w4a8":
                raise ValueError("H3-Image 仅支持 32B W4A8 文本编码器。")
            if self.decoder not in ("h3-image-fp16", "ostris-vae"):
                raise ValueError("H3-Image 仅支持 H3 原版 FP16 或 Ostris 2D Image VAE 解码器。")
            if self.steps != 6:
                raise ValueError("H3-Image 固定使用 6 步 PDD 调度。")
        return self

    @property
    def label(self) -> str:
        if self.model == "ideogram-4.6":
            return f"Ideogram 4.6 INT8 · {self.steps} 步"
        if self.model == "qwen-image-2.1-turbo":
            return f"Qwen-Image 2.1 Turbo 4-bit (Diffusers) · {self.steps} 步"
        if self.model == "flux-3-klein":
            return f"FLUX 3 Image Klein 4-bit (Diffusers) · {self.steps} 步"
        if self.model == "krea-2-turbo":
            return f"Krea-2-Turbo 4-bit (Diffusers) · {self.steps} 步"
        parts: list[str] = [self.model, self.encoder, self.attention, self.spectral, self.decoder]
        if self.canvas != "native":
            parts.append(self.canvas)
        if self.cleanup != "raw":
            parts.append(self.cleanup)
        return " · ".join(LABELS[v] for v in parts)


IMAGE_QUALITY = ImageRecipe(decoder="h3-image-fp16", canvas="min-4mp", cleanup="flat")
IMAGE_BALANCED = ImageRecipe(decoder="h3-image-fp16")
IMAGE_FAST = ImageRecipe(decoder="h3-image-fp16", spectral="on")
IMAGE_FAST_LARGE = ImageRecipe(decoder="h3-image-fp16", attention="spark", spectral="on")
IMAGE_INT4_QUALITY = ImageRecipe(
    model="tela-image-w4a8", decoder="h3-image-fp16", canvas="min-4mp", cleanup="flat"
)
IMAGE_INT4_BALANCED = ImageRecipe(model="tela-image-w4a8", decoder="h3-image-fp16")
IDEOGRAM_DEFAULT = ImageRecipe(
    model="ideogram-4.6",
    encoder="qwen3vl-8b-int8",
    attention="dense",
    spectral="off",
    decoder="flux2-vae",
    canvas="native",
    cleanup="raw",
    steps=12,
    snapback="on",
)
QWEN_IMAGE_21_TURBO_DEFAULT = ImageRecipe(
    model="qwen-image-2.1-turbo",
    encoder="qwen3vl-8b-sdnq4",
    attention="dense",
    spectral="off",
    decoder="qwen21-vae",
    canvas="native",
    cleanup="raw",
    steps=8,
    snapback="off",
)
FLUX3_KLEIN_DEFAULT = ImageRecipe(
    model="flux-3-klein",
    encoder="qwen3vl-4b-sdnq4",
    attention="dense",
    spectral="off",
    decoder="flux3-vae",
    canvas="native",
    cleanup="raw",
    steps=16,
    snapback="off",
)
KREA2_TURBO_DEFAULT = ImageRecipe(
    model="krea-2-turbo",
    encoder="qwen3vl-8b-sdnq4",
    attention="dense",
    spectral="off",
    decoder="krea2-vae",
    canvas="native",
    cleanup="raw",
    steps=8,
    snapback="off",
)


class VideoRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal[
        "tela-int8",
        "tela-w4a8",
        "tela-ref2va-int8",
        "tela-ref2va-w4a8",
        "tela-ref2va-singularity-v3",
        "tela-viggle-swap-w4a8",
        "tela-viggle-edit-w4a8",
        "wan2.2-t2v-a14b",
        "wan2.2-i2v-a14b",
    ]
    encoder: Literal["text-w4a8", "umt5-xxl"] = "text-w4a8"
    sampler: Literal[
        "piflow2",
        "piflow4",
        "anyflow4",
        "anyflow6",
        "pika6",
        "viggle6",
        "wan-lightning4",
        "wan-lightning8",
        "wan-native",
    ]
    attention: TelaAttention
    spectral: Literal["off", "on"]
    decoder: Literal["vae-fp16", "vae-int8", "dwd", "wan22-vae"]
    refiner: Literal["auto", "host"] = "auto"

    @property
    def steps(self) -> int:
        return {
            "piflow2": 2,
            "piflow4": 4,
            "anyflow4": 4,
            "anyflow6": 6,
            "pika6": 6,
            "viggle6": 6,
            "wan-lightning4": 4,
            "wan-lightning8": 8,
            "wan-native": 28,
        }[self.sampler]

    @property
    def label(self) -> str:
        if is_diffusers_video_model(self.model):
            return f"{LABELS[self.model]} · {LABELS[self.sampler]}"
        return " · ".join(LABELS[v] for v in self.model_dump().values())


LABELS: dict[str, str] = {
    "tela-image": "Tela H3-Image INT8",
    "tela-image-w4a8": "Tela H3-Image W4A8 (轻量)",
    "ideogram-4.6": "Ideogram 4.6 INT8",
    "qwen-image-2.1-turbo": "Qwen-Image 2.1 Turbo (SDNQ 4-bit · 10.7G)",
    "flux-3-klein": "FLUX 3 Image Klein (SDNQ 4-bit · 6.2G)",
    "krea-2-turbo": "Krea-2-Turbo (SDNQ 4-bit · 10.2G)",
    "tela-int8": "Tela INT8",
    "tela-w4a8": "Tela W4A8",
    "tela-ref2va-int8": "Ref2VA INT8",
    "tela-ref2va-w4a8": "Ref2VA W4A8 (轻量)",
    "tela-ref2va-singularity-v3": "Singularity V3 (电影动感)",
    "tela-viggle-swap-w4a8": "Viggle 角色替换 INT4",
    "tela-viggle-edit-w4a8": "Viggle 视频编辑 INT4",
    "wan2.2-t2v-a14b": "Wan 2.2 T2V A14B (4-bit)",
    "wan2.2-i2v-a14b": "Wan 2.2 I2V A14B (4-bit)",
    "text-w4a8": "32B W4A8",
    "umt5-xxl": "UMT5-XXL",
    "qwen3vl-8b-int8": "Qwen3-VL 8B INT8",
    "qwen3vl-8b-sdnq4": "Qwen3-VL 8B SDNQ 4-bit",
    "qwen3vl-4b-sdnq4": "Qwen3-VL 4B SDNQ 4-bit",
    "piflow2": "π-H3 1.5 · 2 步",
    "piflow4": "π-H3 1.5 · 4 步",
    "anyflow4": "AnyFlow 2.0 · 4 步",
    "anyflow6": "AnyFlow 2.0 · 6 步",
    "pika6": "Pika Flex · 6 步",
    "viggle6": "Viggle Remake · 6 步",
    "wan-lightning4": "LightX2V · 4 步极速",
    "wan-lightning8": "LightX2V · 8 步高质",
    "wan-native": "原生 CFG 精绘",
    "h3-image-fp16": "H3 原版 FP16",
    "ostris-vae": "Ostris 2D VAE (推荐)",
    "flux2-vae": "Flux.2 32ch VAE",
    "qwen21-vae": "Qwen-Image 2.1 Texture-Fix VAE",
    "flux3-vae": "FLUX.3 32ch VAE",
    "krea2-vae": "Krea 2 VAE",
    "wan22-vae": "Wan 2.2 3D VAE",
    "native": "按输出尺寸生成",
    "flat": "平坦区降噪",
    "raw": "关闭降噪",
    "min-4mp": "4 MP 超采缩小",
    "auto": "自动",
    "host": "主机内存",
    "spark": "Spark",
    "spark-full": "Spark 全程稀疏",
    "dense": "Dense",
    "on": "Spectral",
    "off": "原分辨率",
    "dwd": "DWD 免解码",
    "vae-int8": "VAE INT8",
    "vae-fp16": "VAE FP16",
}


def _supported() -> tuple[VideoRecipe, ...]:
    variants: list[VideoRecipe] = []
    for model, encoder, sampler, attention, spectral, decoder, refiner in product(
        ("tela-int8", "tela-w4a8"),
        ("text-w4a8",),
        ("piflow2", "piflow4", "anyflow4", "anyflow6"),
        ("dense", "spark", "spark-full"),
        ("off", "on"),
        ("vae-fp16", "vae-int8", "dwd"),
        ("auto", "host"),
    ):
        # pi-H3 1.5 (piflow2/piflow4) 含 DiT 权重覆写层，仅支持 INT8 :fold，禁止绑定 W4A8。
        if model == "tela-w4a8" and sampler in ("piflow2", "piflow4"):
            continue
        # DWD 仅用于 pi-H3 1.5 的 2/4 步；非 pi-H3 采样器不能选 DWD。
        if decoder == "dwd" and sampler not in ("piflow2", "piflow4"):
            continue
        # spark-full（warmup=0, topk=0.2）开放给 2/4 步蒸馏采样器（piflow2 / piflow4 / anyflow4）。
        if attention == "spark-full" and sampler not in ("piflow2", "piflow4", "anyflow4"):
            continue
        if decoder == "dwd":
            if model != "tela-int8" or refiner != "auto":
                continue
            if attention == "spark-full" and sampler != "piflow2":
                continue
            if spectral == "on" and attention != "spark-full":
                continue
        variants.append(
            VideoRecipe.model_validate(
                dict(
                    model=model,
                    encoder=encoder,
                    sampler=sampler,
                    attention=attention,
                    spectral=spectral,
                    decoder=decoder,
                    refiner=refiner,
                )
            )
        )
    return tuple(variants)


# 默认主力视频组合：pi-H3 1.5 双模式（VAE FP16 / DWD）+ AnyFlow 对照
QUALITY_TELA = VideoRecipe(
    model="tela-int8",
    encoder="text-w4a8",
    sampler="piflow4",
    attention="dense",
    spectral="off",
    decoder="vae-fp16",
)

QUALITY_INT4_TELA = VideoRecipe(
    model="tela-w4a8",
    encoder="text-w4a8",
    sampler="anyflow4",
    attention="dense",
    spectral="off",
    decoder="vae-fp16",
)

BALANCED_TELA = VideoRecipe(
    model="tela-int8",
    encoder="text-w4a8",
    sampler="piflow4",
    attention="dense",
    spectral="off",
    decoder="dwd",
)

FAST_TELA = VideoRecipe(
    model="tela-int8",
    encoder="text-w4a8",
    sampler="piflow2",
    attention="spark-full",
    spectral="on",
    decoder="dwd",
)

ANYFLOW_TELA = VideoRecipe(
    model="tela-int8",
    encoder="text-w4a8",
    sampler="anyflow4",
    attention="dense",
    spectral="off",
    decoder="vae-fp16",
)


def _ref2va_supported() -> tuple[VideoRecipe, ...]:
    variants: list[VideoRecipe] = []
    for model, encoder, sampler, attention, spectral, decoder, refiner in product(
        ("tela-ref2va-int8", "tela-ref2va-w4a8", "tela-ref2va-singularity-v3"),
        ("text-w4a8",),
        ("anyflow4", "pika6"),
        ("spark", "dense", "spark-full"),
        ("off", "on"),
        ("vae-fp16", "vae-int8"),
        ("auto", "host"),
    ):
        variants.append(
            VideoRecipe.model_validate(
                dict(
                    model=model,
                    encoder=encoder,
                    sampler=sampler,
                    attention=attention,
                    spectral=spectral,
                    decoder=decoder,
                    refiner=refiner,
                )
            )
        )
    return tuple(variants)


# Ref2VA 多图 + 视频参考主力组合：AnyFlow 2.0 4 步（默认）+ Singularity INT4 轻量 + Pika Flex 6 步
REF2VA_DEFAULT = VideoRecipe(
    model="tela-ref2va-int8",
    encoder="text-w4a8",
    sampler="anyflow4",
    attention="spark",
    spectral="off",
    decoder="vae-fp16",
)

REF2VA_FAST = VideoRecipe(
    model="tela-ref2va-w4a8",
    encoder="text-w4a8",
    sampler="anyflow4",
    attention="spark",
    spectral="off",
    decoder="vae-int8",
)

REF2VA_PIKA = VideoRecipe(
    model="tela-ref2va-int8",
    encoder="text-w4a8",
    sampler="pika6",
    attention="spark",
    spectral="off",
    decoder="vae-fp16",
)

REF2VA_SINGULARITY_V3 = VideoRecipe(
    model="tela-ref2va-singularity-v3",
    encoder="text-w4a8",
    sampler="anyflow4",
    attention="spark",
    spectral="off",
    decoder="vae-fp16",
)


def _viggle_supported() -> tuple[VideoRecipe, ...]:
    variants: list[VideoRecipe] = []
    for model, encoder, attention, decoder, refiner in product(
        ("tela-viggle-swap-w4a8", "tela-viggle-edit-w4a8"),
        ("text-w4a8",),
        ("spark", "dense"),
        ("vae-fp16", "vae-int8"),
        ("auto", "host"),
    ):
        variants.append(
            VideoRecipe.model_validate(
                dict(
                    model=model,
                    encoder=encoder,
                    sampler="viggle6",
                    attention=attention,
                    spectral="off",
                    decoder=decoder,
                    refiner=refiner,
                )
            )
        )
    return tuple(variants)


VIGGLE_SWAP_DEFAULT = VideoRecipe(
    model="tela-viggle-swap-w4a8",
    encoder="text-w4a8",
    sampler="viggle6",
    attention="spark",
    spectral="off",
    decoder="vae-fp16",
)

VIGGLE_EDIT_DEFAULT = VideoRecipe(
    model="tela-viggle-edit-w4a8",
    encoder="text-w4a8",
    sampler="viggle6",
    attention="spark",
    spectral="off",
    decoder="vae-fp16",
)

WAN22_T2V_LIGHTNING4 = VideoRecipe(
    model="wan2.2-t2v-a14b",
    encoder="umt5-xxl",
    sampler="wan-lightning4",
    attention="dense",
    spectral="off",
    decoder="wan22-vae",
)
WAN22_T2V_LIGHTNING8 = VideoRecipe(
    model="wan2.2-t2v-a14b",
    encoder="umt5-xxl",
    sampler="wan-lightning8",
    attention="dense",
    spectral="off",
    decoder="wan22-vae",
)
WAN22_T2V_NATIVE = VideoRecipe(
    model="wan2.2-t2v-a14b",
    encoder="umt5-xxl",
    sampler="wan-native",
    attention="dense",
    spectral="off",
    decoder="wan22-vae",
)
WAN22_I2V_LIGHTNING4 = VideoRecipe(
    model="wan2.2-i2v-a14b",
    encoder="umt5-xxl",
    sampler="wan-lightning4",
    attention="dense",
    spectral="off",
    decoder="wan22-vae",
)
WAN22_I2V_LIGHTNING8 = VideoRecipe(
    model="wan2.2-i2v-a14b",
    encoder="umt5-xxl",
    sampler="wan-lightning8",
    attention="dense",
    spectral="off",
    decoder="wan22-vae",
)
WAN22_I2V_NATIVE = VideoRecipe(
    model="wan2.2-i2v-a14b",
    encoder="umt5-xxl",
    sampler="wan-native",
    attention="dense",
    spectral="off",
    decoder="wan22-vae",
)

WAN22_T2V_SUPPORTED: tuple[VideoRecipe, ...] = (
    WAN22_T2V_LIGHTNING4,
    WAN22_T2V_LIGHTNING8,
    WAN22_T2V_NATIVE,
)
WAN22_I2V_SUPPORTED: tuple[VideoRecipe, ...] = (
    WAN22_I2V_LIGHTNING4,
    WAN22_I2V_LIGHTNING8,
    WAN22_I2V_NATIVE,
)
WAN22_SUPPORTED: tuple[VideoRecipe, ...] = (*WAN22_T2V_SUPPORTED, *WAN22_I2V_SUPPORTED)

REF2VA_SUPPORTED = _ref2va_supported()
VIGGLE_SUPPORTED = _viggle_supported()

DEFAULT_TELA = QUALITY_TELA
SUPPORTED = _supported()
ALL_VIDEO_SUPPORTED = (*SUPPORTED, *REF2VA_SUPPORTED, *VIGGLE_SUPPORTED, *WAN22_SUPPORTED)


class RecipeCatalog(BaseModel):
    image_fast: ImageRecipe = IMAGE_FAST
    image_fast_large: ImageRecipe = IMAGE_FAST_LARGE
    image_quality: ImageRecipe = IMAGE_QUALITY
    image_balanced: ImageRecipe = IMAGE_BALANCED
    image_int4_quality: ImageRecipe = IMAGE_INT4_QUALITY
    image_int4_balanced: ImageRecipe = IMAGE_INT4_BALANCED
    image_ideogram: ImageRecipe = IDEOGRAM_DEFAULT
    image_qwen_image_21_turbo: ImageRecipe = QWEN_IMAGE_21_TURBO_DEFAULT
    image_flux3_klein: ImageRecipe = FLUX3_KLEIN_DEFAULT
    image_krea2_turbo: ImageRecipe = KREA2_TURBO_DEFAULT
    image_spark_min_pixels: int = IMAGE_SPARK_MIN_PIXELS
    image_fast_large_pixels: int = IMAGE_FAST_LARGE_PIXELS
    default_tela: VideoRecipe = DEFAULT_TELA
    quality_tela: VideoRecipe = QUALITY_TELA
    quality_int4_tela: VideoRecipe = QUALITY_INT4_TELA
    balanced_tela: VideoRecipe = BALANCED_TELA
    fast_tela: VideoRecipe = FAST_TELA
    anyflow_tela: VideoRecipe = ANYFLOW_TELA
    ref2va_default: VideoRecipe = REF2VA_DEFAULT
    ref2va_fast: VideoRecipe = REF2VA_FAST
    ref2va_pika: VideoRecipe = REF2VA_PIKA
    ref2va_singularity_v3: VideoRecipe = REF2VA_SINGULARITY_V3
    viggle_swap_default: VideoRecipe = VIGGLE_SWAP_DEFAULT
    viggle_edit_default: VideoRecipe = VIGGLE_EDIT_DEFAULT
    wan22_t2v_default: VideoRecipe = WAN22_T2V_LIGHTNING4
    wan22_t2v_quality: VideoRecipe = WAN22_T2V_LIGHTNING8
    wan22_t2v_native: VideoRecipe = WAN22_T2V_NATIVE
    wan22_i2v_default: VideoRecipe = WAN22_I2V_LIGHTNING4
    wan22_i2v_quality: VideoRecipe = WAN22_I2V_LIGHTNING8
    wan22_i2v_native: VideoRecipe = WAN22_I2V_NATIVE
    choices: tuple[VideoRecipe, ...] = Field(default_factory=lambda: SUPPORTED)
    ref2va_choices: tuple[VideoRecipe, ...] = Field(default_factory=lambda: REF2VA_SUPPORTED)
    viggle_choices: tuple[VideoRecipe, ...] = Field(default_factory=lambda: VIGGLE_SUPPORTED)
    wan22_choices: tuple[VideoRecipe, ...] = Field(default_factory=lambda: WAN22_SUPPORTED)
    labels: dict[str, str] = LABELS
    sources: dict[str, str] = {
        "Tela 0.6.3 · 量化/采样/稀疏注意力": "https://github.com/sfumato-ai/tela/blob/v0.6.3/README.md#benchmarks",
        "Ideogram 4.6 dev (9.3B INT8)": "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy",
        "Ostris 2D Image VAE (免 Token)": "https://huggingface.co/ostris/ostris_h3_image_vae",
        "Qwen-Image 2.1 Turbo (SDNQ 4-bit · 文生+多图编辑)": "https://huggingface.co/SamuelTallet/Qwen-Image-2.1-Turbo-SDNQ-4bit-dynamic-hadamard256",
        "FLUX 3 Image Klein (SDNQ 4-bit · 6.2G 文生+多图编辑)": "https://huggingface.co/OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit",
        "Krea-2-Turbo (SDNQ 4-bit · 10.2G 8 步写实文生图)": "https://huggingface.co/OzzyGT/Krea_2_Turbo_sdnq_dynamic_4bit",
        "Wan 2.2 T2V A14B (SDNQ 4-bit · MoE 旗舰文生视频)": "https://huggingface.co/Disty0/Wan2.2-T2V-A14B-SDNQ-uint4-svd-r32",
        "Wan 2.2 I2V A14B (SDNQ 4-bit · MoE 旗舰首尾帧图生视频)": "https://huggingface.co/Disty0/Wan2.2-I2V-A14B-SDNQ-uint4-svd-r32",
        "LightX2V Wan 2.2 Lightning (4 步蒸馏加速 LoRA)": "https://huggingface.co/lightx2v/Wan2.2-Lightning",
        "MiniMax-H3 INT4 (W4A8 全家桶)": "https://huggingface.co/sfumato-ai/MiniMax-H3-INT4",
        "π-H3 1.5 (DWD & Video VAE)": "https://huggingface.co/Lakonik/pi-H3",
        "AnyFlow 2.0 (T2VA / Ref2VA)": "https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors",
        "Singularity Ref2VA W4A8 (v1.3 INT4)": "https://huggingface.co/sfumato-ai/MiniMax-H3-Singularity",
        "Singularity V3 (电影动感 Ref2VA)": "https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3",
        "Viggle Remake INT4 (角色换人/编辑)": "https://huggingface.co/sfumato-ai/Viggle-Remake-INT4",
        "Pika Flex Ref2VA (6 步)": "https://huggingface.co/Comfy-Org/MiniMax-H3",
        "Spectral 叠加 Spark": "https://github.com/sfumato-ai/tela/blob/v0.6.3/README.md#spectral-tracing---spectral",
        "RelayVSR ×2 / ×4": "https://huggingface.co/Comfy-Org/RelayVSR",
        "SeedVR2 3B / 7B Sharp ×2": "https://huggingface.co/Comfy-Org/SeedVR2",
        "RIFE 4.25 Lite ONNX (2× 插帧)": "https://huggingface.co/t9749/rife-4.25-lite-onnx",
    }
