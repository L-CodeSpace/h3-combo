"""视频对比可选择的阶段。API 与工作台只使用这里列出的可执行组合。"""

from __future__ import annotations

from itertools import combinations, product
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_RECIPES = 8
TelaAttention = Literal["dense", "spark", "spark-full"]

# H3-Image 每个视觉 token 覆盖 32×32 像素，Spark 至少需要 17 个 64-token 块。
IMAGE_SPARK_MIN_PIXELS = 17 * 64 * 32 * 32
# 极速档按 Tela 原生 12,288 行阈值选择大图路径。自定义仍可在 2K 对照 Spark。
IMAGE_FAST_LARGE_PIXELS = 12_288 * 32 * 32


class ImageRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal["tela-image"] = "tela-image"
    encoder: Literal["text-w4a8", "text-int8"] = "text-w4a8"
    attention: Literal["dense", "spark"] = "dense"
    spectral: Literal["off", "on"] = "off"
    decoder: Literal["ostris", "h3-image-fp16"] = "ostris"
    canvas: Literal["native", "min-4mp"] = "native"
    cleanup: Literal["raw", "flat"] = "raw"

    @property
    def label(self) -> str:
        return " · ".join(LABELS[v] for v in self.model_dump().values())


IMAGE_QUALITY = ImageRecipe(decoder="h3-image-fp16", canvas="min-4mp", cleanup="flat")
IMAGE_BALANCED = ImageRecipe(decoder="h3-image-fp16")
IMAGE_FAST = ImageRecipe(decoder="h3-image-fp16", spectral="on")
IMAGE_FAST_LARGE = ImageRecipe(decoder="h3-image-fp16", attention="spark", spectral="on")


class VideoRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal["tela-int8", "tela-w4a8", "hyperflow"]
    encoder: Literal["text-w4a8", "text-int8", "8b_clipproj", "4b_clipproj"]
    sampler: Literal["anyflow4", "anyflow6", "turbo4", "piflow2", "piflow4", "flash4", "flash6"]
    attention: TelaAttention | Literal["auto"]
    spectral: Literal["off", "on"]
    decoder: Literal["vae-int8", "vae-fp16", "dwd", "light_12l", "sol_24l", "stock_36l"]
    refiner: Literal["auto", "host"] = "auto"
    upscaler: Literal["none", "relayvsr-x2"] = "none"

    def validate_resolution(self, resolution: str) -> None:
        if self.upscaler == "relayvsr-x2" and resolution != "720p":
            raise ValueError("RelayVSR ×2 需要 720p 输出（640×384 → 1280×768）")

    @property
    def steps(self) -> int:
        return {
            "anyflow4": 4,
            "anyflow6": 6,
            "turbo4": 4,
            "piflow2": 2,
            "piflow4": 4,
            "flash4": 4,
            "flash6": 6,
        }[self.sampler]

    @property
    def label(self) -> str:
        return " · ".join(LABELS[v] for v in self.model_dump().values())


LABELS = {
    "tela-image": "Tela H3-Image INT8",
    "hyperflow": "HyperFlow 14B",
    "tela-int8": "Tela INT8",
    "tela-w4a8": "Tela W4A8",
    "8b_clipproj": "ClipProj 8B",
    "4b_clipproj": "ClipProj 4B",
    "text-w4a8": "32B W4A8",
    "text-int8": "32B INT8",
    "flash4": "Flash 4 步",
    "flash6": "Flash 6 步",
    "turbo4": "Turbo 4 步",
    "anyflow4": "AnyFlow 4 步",
    "anyflow6": "AnyFlow 6 步",
    "piflow2": "π-Flow 2 步",
    "piflow4": "π-Flow 4 步",
    "ostris": "Ostris FP16",
    "h3-image-fp16": "H3 原版 FP16",
    "native": "按输出尺寸生成",
    "flat": "平坦区降噪",
    "raw": "关闭降噪",
    "min-4mp": "小图按 4 MP 生成后缩小",
    "auto": "自动",
    "host": "主机内存",
    "spark": "Spark",
    "spark-full": "Spark 全程稀疏",
    "dense": "Dense",
    "on": "Spectral",
    "off": "原分辨率",
    "dwd": "DWD 直出",
    "none": "不超分",
    "relayvsr-x2": "RelayVSR ×2",
    "vae-int8": "VAE INT8",
    "vae-fp16": "VAE FP16",
    "stock_36l": "原版 36 层",
    "sol_24l": "Sol 24 层",
    "light_12l": "Light 12 层",
}


# 保持选项与引擎的真实约束一致。按前序阶段筛选后序选项，禁止任意原生参数或路径。
def _supported() -> tuple[VideoRecipe, ...]:
    variants = []
    for model, encoder, sampler, attention, spectral, decoder, refiner in product(
        ("tela-int8", "tela-w4a8"),
        ("text-w4a8", "text-int8"),
        ("anyflow4", "anyflow6", "turbo4", "piflow2", "piflow4"),
        ("spark", "dense", "spark-full"),
        ("off", "on"),
        ("vae-int8", "vae-fp16", "dwd"),
        ("auto", "host"),
    ):
        if (sampler in ("piflow2", "piflow4")) != (decoder == "dwd"):
            continue
        if attention == "spark-full" and sampler != "piflow2":
            continue
        if sampler in ("piflow2", "piflow4"):
            if model != "tela-int8" or refiner != "auto":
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
    for encoder, sampler, decoder in product(
        ("8b_clipproj", "4b_clipproj"), ("flash6", "flash4"), ("light_12l", "sol_24l", "stock_36l")
    ):
        variants.append(
            VideoRecipe.model_validate(
                dict(
                    model="hyperflow",
                    encoder=encoder,
                    sampler=sampler,
                    attention="auto",
                    spectral="off",
                    decoder=decoder,
                )
            )
        )
    return tuple(variants)


QUALITY_TELA = VideoRecipe(
    model="tela-int8",
    encoder="text-w4a8",
    sampler="anyflow4",
    attention="dense",
    spectral="off",
    decoder="vae-fp16",
)

FAST_TELA = VideoRecipe(
    model="tela-int8",
    encoder="text-w4a8",
    sampler="piflow2",
    attention="spark-full",
    spectral="on",
    decoder="dwd",
)

BALANCED_TELA = VideoRecipe(
    model="tela-int8",
    encoder="text-w4a8",
    sampler="piflow4",
    attention="dense",
    spectral="off",
    decoder="dwd",
)
DEFAULT_TELA = QUALITY_TELA
SUPPORTED = (*_supported(), FAST_TELA.model_copy(update={"upscaler": "relayvsr-x2"}))


class RecipeCatalog(BaseModel):
    image_fast: ImageRecipe = IMAGE_FAST
    image_fast_large: ImageRecipe = IMAGE_FAST_LARGE
    image_quality: ImageRecipe = IMAGE_QUALITY
    image_balanced: ImageRecipe = IMAGE_BALANCED
    image_spark_min_pixels: int = IMAGE_SPARK_MIN_PIXELS
    image_fast_large_pixels: int = IMAGE_FAST_LARGE_PIXELS
    default_tela: VideoRecipe = DEFAULT_TELA
    fast_tela: VideoRecipe = FAST_TELA
    quality_tela: VideoRecipe = QUALITY_TELA
    balanced_tela: VideoRecipe = BALANCED_TELA
    choices: tuple[VideoRecipe, ...] = Field(default_factory=lambda: SUPPORTED)
    labels: dict[str, str] = LABELS
    max_groups: int = MAX_RECIPES
    sources: dict[str, str] = {
        "Tela · 量化、采样和稀疏注意力": "https://github.com/sfumato-ai/tela/blob/v0.6.1/README.md#benchmarks",
        "Spectral 叠加 Spark": "https://github.com/sfumato-ai/tela/blob/v0.6.1/README.md#spectral-tracing---spectral",
        "Refiner 驻留": "https://github.com/sfumato-ai/tela/pull/372",
        "HyperFlow": "https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash",
        "ClipProj": "https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3",
        "LightVAE": "https://github.com/ModelTC/LightVAE",
        "Sol VAE": "https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE",
        "VAE 精度对照": "https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE",
        "π-Flow": "https://huggingface.co/Lakonik/pi-H3",
        "RelayVSR ×2": "https://huggingface.co/Comfy-Org/RelayVSR",
        "π-H3 两步全程 Spark": "https://github.com/Lakonik/ComfyUI-piFlow/blob/main/workflows/pi-H3-1_5-DWD.json",
        "Turbo": "https://huggingface.co/lightx2v/Minimax-h3-Turbo",
    }


def recipe_ids(count: int) -> tuple[str, ...]:
    return tuple(f"V{i + 1:02}" for i in range(count))


def stacking_results(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """首组作基线，只对两个单变量和相应的双变量组比较同轮生成时间。"""
    if not groups or not groups[0]["passed"]:
        return []
    base = groups[0]["recipe"]
    measured = {}
    for group in groups:
        if not group["passed"]:
            continue
        rows = group["results"]
        if any(
            r["metrics"].get("cache_hit") or r["metrics"].get("prompt_cache_hits") for r in rows
        ):
            continue
        changes = frozenset((k, v) for k, v in group["recipe"].items() if v != base[k])
        measured[changes] = (group["case"], sum(r["metrics"]["elapsed_s"] for r in rows))
    control = measured.get(frozenset())
    if not control or control[1] <= 0:
        return []
    results = []
    for x, y in combinations((k for k in measured if len(k) == 1), 2):
        combined = measured.get(x | y)
        if not combined:
            continue
        a, b = measured[x], measured[y]
        fastest = min(a[1], b[1])
        if fastest <= 0:
            continue
        results.append(
            dict(
                base=control[0],
                singles=[a[0], b[0]],
                case=combined[0],
                vs_base_pct=round(100 * (1 - combined[1] / control[1]), 2),
                vs_best_single_pct=round(100 * (1 - combined[1] / fastest), 2),
            )
        )
    return results
