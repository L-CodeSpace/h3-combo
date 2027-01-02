"""统一模型与权重注册表（Single Source of Truth）。

将全项目 12 个可切换模型的元数据（槽位 ID、引擎类型、默认配方、权重包 ID、
Diffusers HF 仓库 ID、显存/内存估算与门控标志）集中声明于一处，供以下模块共同派生：
- `scheduler/model_residency.py`（`GET /system/models` 显存/内存/硬盘驻留面板）
- `tela_assets.py`（`GET /system/weights` 权重缓存检查与后台预下载）
- `scheduler/eta.py`（`POST /system/queue/estimate` 缺失权重体积与耗时预估）
- `pipelines/diffusers_bridge.py`（隔离 Diffusers 子进程规格）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from h3_combo.benchmark_recipes import (
    FAST_TELA,
    FLUX3_KLEIN_DEFAULT,
    IDEOGRAM_DEFAULT,
    IMAGE_INT4_QUALITY,
    IMAGE_QUALITY,
    KREA2_TURBO_DEFAULT,
    QUALITY_INT4_TELA,
    QUALITY_TELA,
    QWEN_IMAGE_21_TURBO_DEFAULT,
    REF2VA_DEFAULT,
    REF2VA_FAST,
    REF2VA_SINGULARITY_V3,
    VIGGLE_SWAP_DEFAULT,
    WAN22_I2V_LIGHTNING4,
    WAN22_T2V_LIGHTNING4,
    ImageRecipe,
    VideoRecipe,
)

Recipe = ImageRecipe | VideoRecipe
VideoModeLiteral = Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"]

DEFAULT_QWEN_IMAGE_21_REPO = "SamuelTallet/Qwen-Image-2.1-Turbo-SDNQ-4bit-dynamic-hadamard256"
DEFAULT_FLUX3_KLEIN_REPO = "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit"
DEFAULT_KREA2_REPO = "OzzyGT/Krea_2_Turbo_sdnq_dynamic_4bit"
DEFAULT_WAN22_T2V_REPO = "Disty0/Wan2.2-T2V-A14B-SDNQ-uint4-svd-r32"
DEFAULT_WAN22_I2V_REPO = "Disty0/Wan2.2-I2V-A14B-SDNQ-uint4-svd-r32"
DEFAULT_WAN22_LIGHTNING_REPO = "lightx2v/Wan2.2-Lightning"


@dataclass(frozen=True, slots=True)
class ModelRegistryEntry:
    """单个可切换模型的权威元数据定义。"""

    slot_id: str
    name: str
    short_label: str
    category: Literal["image", "video"]
    tab: Literal["image_tela", "tela"]
    video_mode: VideoModeLiteral | None
    engine: Literal["tela", "diffusers"]
    recipe: Recipe
    bundle_id: str
    description: str = ""
    hf_repo_id: str | None = None
    pipeline_class: str | None = None
    approx_disk_gib: float = 0.0
    estimated_vram_gib: float = 0.0
    estimated_ram_gib: float = 0.0
    gated: bool = False
    supports_references: bool = True
    max_references: int = 8
    ram_cacheable: bool = True


MODEL_REGISTRY: tuple[ModelRegistryEntry, ...] = (
    ModelRegistryEntry(
        slot_id="h3_image",
        name="MiniMax H3-Image",
        short_label="H3-Image",
        category="image",
        tab="image_tela",
        video_mode=None,
        engine="tela",
        recipe=IMAGE_QUALITY,
        bundle_id="h3_image",
        description="H3-Image INT8 全能生图/融合/局部重绘（最高 16.82 MP）",
        approx_disk_gib=21.0,
        estimated_vram_gib=20.0,
        estimated_ram_gib=21.0,
    ),
    ModelRegistryEntry(
        slot_id="h3_image_int4",
        name="MiniMax H3-Image · INT4 轻量",
        short_label="H3-Image INT4",
        category="image",
        tab="image_tela",
        video_mode=None,
        engine="tela",
        recipe=IMAGE_INT4_QUALITY,
        bundle_id="h3_image_int4",
        description="H3-Image W4A8 轻量秒切主干（10.97 GiB，支持 1–8 图参考与遮罩重绘）",
        approx_disk_gib=11.0,
        estimated_vram_gib=13.1,
        estimated_ram_gib=12.5,
    ),
    ModelRegistryEntry(
        slot_id="ideogram_46",
        name="Ideogram 4.6 dev",
        short_label="Ideogram 4.6",
        category="image",
        tab="image_tela",
        video_mode=None,
        engine="tela",
        recipe=IDEOGRAM_DEFAULT,
        bundle_id="ideogram_46",
        description="9.3B INT8 精准海报排版 + 1–4 图 --snapback + 遮罩重绘（门控，需 HF_TOKEN）",
        approx_disk_gib=18.0,
        estimated_vram_gib=18.5,
        estimated_ram_gib=18.5,
        gated=True,
        max_references=4,
    ),
    ModelRegistryEntry(
        slot_id="flux3_klein",
        name="FLUX 3 Klein · 4-bit 6.2G 修图",
        short_label="FLUX 3 Klein",
        category="image",
        tab="image_tela",
        video_mode=None,
        engine="diffusers",
        recipe=FLUX3_KLEIN_DEFAULT,
        bundle_id="flux3_klein",
        description=(
            "SDNQ 4-bit 轻量常驻内存模型（免 HF_TOKEN · 6.19 GiB · 峰值显存 8.5 GiB），"
            "16 步 FBCache 加速摄影生图 + 1–8 张参考图无遮罩编辑（image 1..8）+ 实时草图预览"
        ),
        hf_repo_id=DEFAULT_FLUX3_KLEIN_REPO,
        pipeline_class="ModularPipeline",
        approx_disk_gib=6.19,
        estimated_vram_gib=8.6,
        estimated_ram_gib=6.5,
    ),
    ModelRegistryEntry(
        slot_id="qwen_image_21_turbo",
        name="Qwen-Image 2.1 · 4-bit 10.7G 编辑",
        short_label="Qwen-Image 2.1",
        category="image",
        tab="image_tela",
        video_mode=None,
        engine="diffusers",
        recipe=QWEN_IMAGE_21_TURBO_DEFAULT,
        bundle_id="qwen_image_21_turbo",
        description=(
            "SDNQ 4-bit 8 步 Turbo 模型（免 HF_TOKEN · 10.74 GiB · 64ch RGBA VAE），"
            "原生 RGBA 透明直出 + 强中英文排版 + 1–8 图编辑（多图 <image1..8>）+ 实时草图预览"
        ),
        hf_repo_id=DEFAULT_QWEN_IMAGE_21_REPO,
        pipeline_class="QwenImage21Pipeline",
        approx_disk_gib=10.74,
        estimated_vram_gib=17.5,
        estimated_ram_gib=11.0,
    ),
    ModelRegistryEntry(
        slot_id="krea2_turbo",
        name="Krea-2-Turbo · 4-bit 10.2G 写实文生",
        short_label="Krea-2-Turbo",
        category="image",
        tab="image_tela",
        video_mode=None,
        engine="diffusers",
        recipe=KREA2_TURBO_DEFAULT,
        bundle_id="krea2_turbo",
        description=(
            "SDNQ 4-bit 8 步蒸馏写实摄影模型（免 HF_TOKEN · 10.18 GiB · Qwen3-VL 多层融合），"
            "支持内存热停泊秒切、Prompt 缓存与实时草图预览"
            "（Diffusers 版仅文生图，待 Tela #223 开放修图）"
        ),
        hf_repo_id=DEFAULT_KREA2_REPO,
        pipeline_class="Krea2Pipeline",
        approx_disk_gib=10.18,
        estimated_vram_gib=13.5,
        estimated_ram_gib=10.5,
        supports_references=False,
        max_references=0,
        ram_cacheable=True,
    ),
    ModelRegistryEntry(
        slot_id="pih3_vae",
        name="π-H3 1.5 · 4步 VAE",
        short_label="π-H3 1.5 4步",
        category="video",
        tab="tela",
        video_mode="t2v",
        engine="tela",
        recipe=QUALITY_TELA,
        bundle_id="pih3_vae",
        approx_disk_gib=25.0,
        estimated_vram_gib=21.0,
        estimated_ram_gib=22.0,
    ),
    ModelRegistryEntry(
        slot_id="pih3_int4",
        name="AnyFlow 2.0 · INT4 轻量",
        short_label="AnyFlow INT4",
        category="video",
        tab="tela",
        video_mode="t2v",
        engine="tela",
        recipe=QUALITY_INT4_TELA,
        bundle_id="pih3_int4",
        approx_disk_gib=16.0,
        estimated_vram_gib=14.0,
        estimated_ram_gib=14.0,
    ),
    ModelRegistryEntry(
        slot_id="pih3_dwd",
        name="π-H3 1.5 · 2步极速 DWD",
        short_label="π-H3 DWD 2步",
        category="video",
        tab="tela",
        video_mode="t2v",
        engine="tela",
        recipe=FAST_TELA,
        bundle_id="pih3_dwd",
        approx_disk_gib=20.0,
        estimated_vram_gib=19.0,
        estimated_ram_gib=20.0,
    ),
    ModelRegistryEntry(
        slot_id="ref2va_int8",
        name="Ref2VA · 多图视频参考",
        short_label="Ref2VA INT8",
        category="video",
        tab="tela",
        video_mode="ref2va",
        engine="tela",
        recipe=REF2VA_DEFAULT,
        bundle_id="ref2va",
        approx_disk_gib=25.0,
        estimated_vram_gib=21.0,
        estimated_ram_gib=22.0,
    ),
    ModelRegistryEntry(
        slot_id="ref2va_singularity_v3",
        name="Ref2VA · Singularity V3 动感",
        short_label="Singularity V3",
        category="video",
        tab="tela",
        video_mode="ref2va",
        engine="tela",
        recipe=REF2VA_SINGULARITY_V3,
        bundle_id="ref2va_singularity_v3",
        approx_disk_gib=25.0,
        estimated_vram_gib=21.0,
        estimated_ram_gib=22.0,
    ),
    ModelRegistryEntry(
        slot_id="ref2va_w4a8",
        name="Ref2VA · INT4 轻量极速",
        short_label="Ref2VA INT4",
        category="video",
        tab="tela",
        video_mode="ref2va",
        engine="tela",
        recipe=REF2VA_FAST,
        bundle_id="ref2va_int4",
        approx_disk_gib=16.0,
        estimated_vram_gib=14.0,
        estimated_ram_gib=14.0,
    ),
    ModelRegistryEntry(
        slot_id="viggle_swap_int4",
        name="Viggle Remake · 角色换人 INT4",
        short_label="Viggle 换人",
        category="video",
        tab="tela",
        video_mode="remake",
        engine="tela",
        recipe=VIGGLE_SWAP_DEFAULT,
        bundle_id="viggle_remake_int4",
        approx_disk_gib=16.0,
        estimated_vram_gib=14.0,
        estimated_ram_gib=14.0,
        max_references=4,
    ),
    ModelRegistryEntry(
        slot_id="wan22_i2v_a14b",
        name="Wan 2.2 I2V A14B · 4-bit 旗舰图生",
        short_label="Wan 2.2 I2V",
        category="video",
        tab="tela",
        video_mode="fl2va",
        engine="diffusers",
        recipe=WAN22_I2V_LIGHTNING4,
        bundle_id="wan22_i2v_a14b",
        description=(
            "阿里 Wan 2.2 A14B 双阶段 MoE 首尾帧图生视频（SDNQ 4-bit · 免 HF_TOKEN · "
            "23.55 GiB），默认 LightX2V 4/8 步加速，支持原生 CFG、16fps 无声直出"
            "（可一键 Tela 无损配音/RIFE 32fps）"
        ),
        hf_repo_id=DEFAULT_WAN22_I2V_REPO,
        pipeline_class="WanImageToVideoPipeline",
        approx_disk_gib=23.55,
        estimated_vram_gib=14.0,
        estimated_ram_gib=21.0,
        supports_references=False,
        max_references=0,
        ram_cacheable=False,
    ),
    ModelRegistryEntry(
        slot_id="wan22_t2v_a14b",
        name="Wan 2.2 T2V A14B · 4-bit 旗舰文生",
        short_label="Wan 2.2 T2V",
        category="video",
        tab="tela",
        video_mode="t2v",
        engine="diffusers",
        recipe=WAN22_T2V_LIGHTNING4,
        bundle_id="wan22_t2v_a14b",
        description=(
            "阿里 Wan 2.2 A14B 双阶段 MoE 电影级文生视频（SDNQ 4-bit · 免 HF_TOKEN · 23.55 GiB），"
            "默认 LightX2V 4/8 步加速，支持原生 CFG 与负向提示词（可一键 Tela 无损配音/RIFE 32fps）"
        ),
        hf_repo_id=DEFAULT_WAN22_T2V_REPO,
        pipeline_class="WanPipeline",
        approx_disk_gib=23.55,
        estimated_vram_gib=14.0,
        estimated_ram_gib=21.0,
        supports_references=False,
        max_references=0,
        ram_cacheable=False,
    ),
)

MODEL_REGISTRY_BY_SLOT: dict[str, ModelRegistryEntry] = {
    entry.slot_id: entry for entry in MODEL_REGISTRY
}
MODEL_REGISTRY_BY_MODEL_ID: dict[str, ModelRegistryEntry] = {
    entry.recipe.model: entry for entry in MODEL_REGISTRY
}
DIFFUSERS_REGISTRY_ENTRIES: tuple[ModelRegistryEntry, ...] = tuple(
    entry for entry in MODEL_REGISTRY if entry.engine == "diffusers"
)


def slot_id_for_recipe(recipe: Recipe) -> str:
    """将任意图像或视频配方归一化到 `MODEL_REGISTRY` 中的唯一槽位 ID。"""
    if isinstance(recipe, ImageRecipe):
        hit = MODEL_REGISTRY_BY_MODEL_ID.get(recipe.model)
        return hit.slot_id if hit is not None else "h3_image"
    if recipe.model == "wan2.2-i2v-a14b":
        return "wan22_i2v_a14b"
    if recipe.model == "wan2.2-t2v-a14b":
        return "wan22_t2v_a14b"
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


def bundle_id_for_recipe(recipe: Recipe) -> str:
    """返回该配方对应的主权重包 ID（统一覆盖 Tela 与 Diffusers 模型）。"""
    slot = slot_id_for_recipe(recipe)
    return MODEL_REGISTRY_BY_SLOT[slot].bundle_id
