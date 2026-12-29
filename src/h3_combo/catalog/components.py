from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ComponentId(StrEnum):
    """MiniMax H3 全家桶所有共享底座与任务专用权重模块的唯一标识。"""

    H3_TEXT_ENCODER = "h3_text_encoder"
    H3_VIDEO_VAE = "h3_video_vae"
    H3_IMAGE_VAE = "h3_image_vae"
    H3_IMAGE_DIT_33B = "h3_image_dit_33b"
    H3_FLASH_FL2VA_14B = "h3_flash_fl2va_14b"
    H3_FLASH_REF2VA_14B = "h3_flash_ref2va_14b"
    H3_PRUNED_FL2VA_20B = "h3_pruned_fl2va_20b"
    H3_PRUNED_REF2VA_20B = "h3_pruned_ref2va_20b"
    H3_PRO_FL2VA_33B = "h3_pro_fl2va_33b"
    H3_PRO_REF2VA_33B = "h3_pro_ref2va_33b"
    H3_VIGGLE_ANIMATE_20B = "h3_viggle_animate_20b"
    H3_VIGGLE_REMAKE_20B = "h3_viggle_remake_20b"
    # Qwen-Image 2.1 家族（标准版与 Turbo 8 步版 100% 共享编码器与原生 RGBA VAE）
    QWEN_IMAGE_21_TEXT_ENCODER = "qwen_image_21_text_encoder"
    QWEN_IMAGE_21_VAE = "qwen_image_21_vae"
    QWEN_IMAGE_21_DIT_7B = "qwen_image_21_dit_7b"
    QWEN_IMAGE_21_TURBO_DIT_7B = "qwen_image_21_turbo_dit_7b"
    # FLUX.3 Image Klein 家族（5.6B 轻量坐标框精准排版/编辑）
    FLUX3_KLEIN_TEXT_ENCODER = "flux3_klein_text_encoder"
    FLUX3_KLEIN_VAE = "flux3_klein_vae"
    FLUX3_KLEIN_DIT_5B = "flux3_klein_dit_5b"
    # Wan 2.2 A14B MoE 家族（双专家 14B 激活 / 27B 总参，Comfy-Org 预量化 FP8-Scaled）
    WAN22_TEXT_ENCODER = "wan22_text_encoder"
    WAN22_VAE = "wan22_vae"
    WAN22_T2V_HIGH_14B = "wan22_t2v_high_14b"
    WAN22_T2V_LOW_14B = "wan22_t2v_low_14b"
    WAN22_I2V_HIGH_14B = "wan22_i2v_high_14b"
    WAN22_I2V_LOW_14B = "wan22_i2v_low_14b"


class ComponentKind(StrEnum):
    """组件在三阶段推理流水线中的职责类型。"""

    TEXT_ENCODER = "text_encoder"
    VIDEO_VAE = "video_vae"
    IMAGE_VAE = "image_vae"
    DIT_IMAGE = "dit_image"
    DIT_VIDEO = "dit_video"


class StorageTier(StrEnum):
    """模型权重所处的存储层级。"""

    VRAM = "VRAM"
    RAM = "RAM"
    OFFLOAD_STREAM = "OFFLOAD_STREAM"
    DISK = "DISK"


class QuantMode(StrEnum):
    """权重精度与量化格式。"""

    INT8_CONVROT = "int8_convrot"
    INT8_WO = "int8_weight_only"
    FP8_WO = "fp8_weight_only"
    BF16 = "bf16"


class ComponentSpec(BaseModel):
    """单个底层组件的静态元信息、预量化权重来源与各精度体积估算。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: ComponentId
    display_name: str
    kind: ComponentKind
    repo_id: str
    subfolder: str | None
    default_tier: StorageTier
    default_quant: QuantMode
    size_gb_by_quant: dict[QuantMode, float]
    download_gb_by_quant: dict[QuantMode, float] = Field(default_factory=dict)
    weight_file: str | None = None
    weight_file_by_quant: dict[QuantMode, str] = Field(default_factory=dict)
    config_repo_id: str | None = None
    config_subfolder: str | None = None
    is_prequantized: bool = False
    hardware_fallback_repo_id: str | None = None
    hardware_fallback_subfolder: str | None = None
    hardware_fallback_download_gb: float | None = None
    hardware_fallback_min_vram_gb: float | None = None
    pinned: bool = False
    ephemeral: bool = False
    offload_vram_window_gb: float = 0.0
    description: str


class ResolvedComponentSource(BaseModel):
    """结合当前 GPU 架构、量化模式与用户覆写配置解析出的最终权重拉取来源。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repo_id: str
    subfolder: str | None = None
    weight_file: str | None = None
    config_repo_id: str | None = None
    config_subfolder: str | None = None
    is_prequantized: bool = False
    effective_quant: QuantMode
    download_gb: float
    overridden: bool = False


COMPONENTS: dict[ComponentId, ComponentSpec] = {
    ComponentId.H3_TEXT_ENCODER: ComponentSpec(
        id=ComponentId.H3_TEXT_ENCODER,
        display_name="Qwen3-VL 32B 共享文本编码器（预量化性价比源）",
        kind=ComponentKind.TEXT_ENCODER,
        repo_id="Qwen/Qwen3-VL-32B-Instruct-FP8",
        subfolder=None,
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 18.0,
            QuantMode.INT8_WO: 20.0,
            QuantMode.BF16: 62.0,
        },
        download_gb_by_quant={
            QuantMode.FP8_WO: 33.1,
            QuantMode.INT8_WO: 30.1,
            QuantMode.BF16: 62.1,
        },
        is_prequantized=True,
        hardware_fallback_repo_id="unsloth/Qwen3-VL-32B-Instruct-unsloth-bnb-4bit",
        hardware_fallback_subfolder=None,
        hardware_fallback_download_gb=24.0,
        hardware_fallback_min_vram_gb=38.0,
        pinned=True,
        offload_vram_window_gb=4.0,
        description=(
            "MiniMax-H3 视频家族与 H3-Image 图像家族 100% 共享。"
            "SM89+ FP8 显卡（L4/4090/H100）直拉 Qwen 官方 FP8（33.1 GB，L4/4090 自动启用"
            "51层裁剪 + Partial BlockSwap 双槽显存常驻加速）；"
            "A100（40G/80G 无原生 FP8）自动拉取 Unsloth 4-bit NF4（约 24 GB）。"
        ),
    ),
    ComponentId.H3_VIDEO_VAE: ComponentSpec(
        id=ComponentId.H3_VIDEO_VAE,
        display_name="MiniMax-H3 视频 + 立体声音频 VAE",
        kind=ComponentKind.VIDEO_VAE,
        repo_id="MiniMaxAI/MiniMax-H3",
        subfolder="vae",
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 5.5,
            QuantMode.INT8_WO: 3.5,
            QuantMode.FP8_WO: 3.5,
        },
        download_gb_by_quant={
            QuantMode.BF16: 9.7,
            QuantMode.INT8_WO: 9.7,
            QuantMode.FP8_WO: 9.7,
        },
        pinned=False,
        offload_vram_window_gb=3.0,
        description=(
            "所有 H3 视频变体（Flash 14B、Pruned 20B 与 Pro 33B）共享的编解码器，"
            "负责解码 24fps 视频画面与原生 32kHz 立体声音轨。"
        ),
    ),
    ComponentId.H3_IMAGE_VAE: ComponentSpec(
        id=ComponentId.H3_IMAGE_VAE,
        display_name="MiniMax-H3-Image 专用图像 VAE",
        kind=ComponentKind.IMAGE_VAE,
        repo_id="MiniMaxAI/MiniMax-H3-Image",
        subfolder="vae_diffusers",
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 4.0,
            QuantMode.INT8_WO: 2.8,
            QuantMode.FP8_WO: 2.8,
        },
        download_gb_by_quant={
            QuantMode.BF16: 2.2,
            QuantMode.INT8_WO: 2.2,
            QuantMode.FP8_WO: 2.2,
        },
        pinned=False,
        offload_vram_window_gb=2.5,
        description=(
            "H3-Image 文生图与多图参考编辑共享的独立 16 倍空间下采样图像 VAE"
            "（AutoencoderKLMiniMaxH3Image，实际下载 2.2 GB）。"
        ),
    ),
    ComponentId.H3_IMAGE_DIT_33B: ComponentSpec(
        id=ComponentId.H3_IMAGE_DIT_33B,
        display_name="MiniMax-H3-Image 预量化图像主干 DiT（Unsloth INT8-ConvRot）",
        kind=ComponentKind.DIT_IMAGE,
        repo_id="unsloth/MiniMax-H3-Image-FP8",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 33.0,
            QuantMode.INT8_CONVROT: 33.0,
            QuantMode.FP8_WO: 32.0,
            QuantMode.BF16: 64.0,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 18.9,
            QuantMode.INT8_CONVROT: 18.9,
            QuantMode.FP8_WO: 18.9,
            QuantMode.BF16: 61.7,
        },
        weight_file="MiniMax-H3-Image-INT8-ConvRot.safetensors",
        weight_file_by_quant={
            QuantMode.INT8_WO: "MiniMax-H3-Image-INT8-ConvRot.safetensors",
            QuantMode.INT8_CONVROT: "MiniMax-H3-Image-INT8-ConvRot.safetensors",
            QuantMode.FP8_WO: "MiniMax-H3-Image-FP8.safetensors",
        },
        config_repo_id="MiniMaxAI/MiniMax-H3-Image",
        config_subfolder="transformer_diffusers",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=12.0,
        description=(
            "Unsloth 预量化 TorchAO 图像主干（18.9 GB，较原版 61.7 GB 直降 70%），"
            "默认 INT8-ConvRot 全卡通用且 LPIPS 仅 0.140，原生支持最高 4K 与 16 图编辑。"
        ),
    ),
    ComponentId.H3_FLASH_FL2VA_14B: ComponentSpec(
        id=ComponentId.H3_FLASH_FL2VA_14B,
        display_name="HyperFlow H3 Flash 14B FL2VA（INT8 ConvRot）",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="VideoRebirthAI/hyperflow-h3-flash",
        subfolder="fl2va_int8_convrot",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_CONVROT,
        size_gb_by_quant={
            QuantMode.INT8_CONVROT: 14.5,
            QuantMode.INT8_WO: 15.0,
            QuantMode.FP8_WO: 14.5,
            QuantMode.BF16: 27.5,
        },
        download_gb_by_quant={
            QuantMode.INT8_CONVROT: 14.8,
            QuantMode.INT8_WO: 14.8,
            QuantMode.FP8_WO: 14.8,
            QuantMode.BF16: 25.6,
        },
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=8.0,
        description=(
            "13.7B 少步蒸馏极速模型（4-8 步，CFG=1.0），预量化 W8A8 INT8 ConvRot 仅 14.8 GB，"
            "支持文生视频、图生视频与首尾帧插值，同步生成立体声音轨。"
        ),
    ),
    ComponentId.H3_FLASH_REF2VA_14B: ComponentSpec(
        id=ComponentId.H3_FLASH_REF2VA_14B,
        display_name="HyperFlow H3 Flash 14B Ref2VA（INT8 ConvRot）",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="VideoRebirthAI/hyperflow-h3-flash",
        subfolder="ref2va_int8_convrot",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_CONVROT,
        size_gb_by_quant={
            QuantMode.INT8_CONVROT: 14.8,
            QuantMode.INT8_WO: 15.2,
            QuantMode.FP8_WO: 14.8,
            QuantMode.BF16: 28.0,
        },
        download_gb_by_quant={
            QuantMode.INT8_CONVROT: 15.2,
            QuantMode.INT8_WO: 15.2,
            QuantMode.FP8_WO: 15.2,
            QuantMode.BF16: 26.0,
        },
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=8.0,
        description=(
            "13.9B 少步蒸馏多参考模型（4-8 步，CFG=1.0），预量化 W8A8 INT8 ConvRot 仅 15.2 GB，"
            "支持参考图/参考视频/参考音频驱动的视频生成与指令编辑。"
        ),
    ),
    ComponentId.H3_PRO_FL2VA_33B: ComponentSpec(
        id=ComponentId.H3_PRO_FL2VA_33B,
        display_name="MiniMax-H3 33B 旗舰版 FL2VA 主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="MiniMaxAI/MiniMax-H3",
        subfolder="transformer",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 33.0,
            QuantMode.FP8_WO: 32.0,
            QuantMode.BF16: 62.0,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 61.7,
            QuantMode.FP8_WO: 61.7,
            QuantMode.BF16: 61.7,
        },
        pinned=False,
        offload_vram_window_gb=14.0,
        description=("33B 满血电影级视频+立体声生成主干（20-30 步），支持文生、图生与首尾帧控制。"),
    ),
    ComponentId.H3_PRO_REF2VA_33B: ComponentSpec(
        id=ComponentId.H3_PRO_REF2VA_33B,
        display_name="MiniMax-H3 33B 旗舰版 Ref2VA 主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="MiniMaxAI/MiniMax-H3",
        subfolder="transformer_ref",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 33.0,
            QuantMode.FP8_WO: 32.0,
            QuantMode.BF16: 62.0,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 61.7,
            QuantMode.FP8_WO: 61.7,
            QuantMode.BF16: 61.7,
        },
        pinned=False,
        ephemeral=True,
        offload_vram_window_gb=14.0,
        description=(
            "33B 满血全能多参考视频生成与 V2V 编辑主干（最多 9 图 + 3 视频 + 音频参考），"
            "默认用完即焚。"
        ),
    ),
    ComponentId.H3_PRUNED_FL2VA_20B: ComponentSpec(
        id=ComponentId.H3_PRUNED_FL2VA_20B,
        display_name="FL2VA Pruned 20B 剪枝均衡主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="multimodalart/MiniMax-H3-Pruned",
        subfolder="transformer",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 20.5,
            QuantMode.FP8_WO: 20.0,
            QuantMode.BF16: 40.2,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 40.2,
            QuantMode.FP8_WO: 40.2,
            QuantMode.BF16: 40.2,
        },
        pinned=False,
        offload_vram_window_gb=10.0,
        description=(
            "官方 Diffusers 格式 AdaLN 剪枝 20B 视频主干（40.2 GB，比 33B 省 21.5 GB 下载），"
            "无损兼容全系 H3 LoRA，40GB 显卡日常主力。"
        ),
    ),
    ComponentId.H3_PRUNED_REF2VA_20B: ComponentSpec(
        id=ComponentId.H3_PRUNED_REF2VA_20B,
        display_name="Ref2VA Pruned 20B 剪枝多参考主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="multimodalart/MiniMax-H3-Pruned",
        subfolder="transformer_ref",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 20.5,
            QuantMode.FP8_WO: 20.0,
            QuantMode.BF16: 40.2,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 40.2,
            QuantMode.FP8_WO: 40.2,
            QuantMode.BF16: 40.2,
        },
        pinned=False,
        offload_vram_window_gb=10.0,
        description=(
            "官方 Diffusers 格式 AdaLN 剪枝 20B 多参考与视频编辑主干，兼顾人物一致性与显存效率。"
        ),
    ),
    ComponentId.H3_VIGGLE_ANIMATE_20B: ComponentSpec(
        id=ComponentId.H3_VIGGLE_ANIMATE_20B,
        display_name="Viggle Animate Pruned 20B 角色换人主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="Viggle/Viggle-Animate",
        subfolder="transformer",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 20.5,
            QuantMode.FP8_WO: 20.0,
            QuantMode.BF16: 40.0,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 61.7,
            QuantMode.FP8_WO: 61.7,
            QuantMode.BF16: 61.7,
        },
        pinned=False,
        offload_vram_window_gb=10.0,
        description="基于 H3 Ref2VA 的 DMD 少步角色替换主干，免骨架、免文字即可无缝替换视频主角。",
    ),
    ComponentId.H3_VIGGLE_REMAKE_20B: ComponentSpec(
        id=ComponentId.H3_VIGGLE_REMAKE_20B,
        display_name="Viggle Remake Pruned 20B 全景重拍主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="multimodalart/MiniMax-H3-Pruned",
        subfolder="transformer_ref",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 20.5,
            QuantMode.FP8_WO: 20.0,
            QuantMode.BF16: 40.2,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 40.2,
            QuantMode.FP8_WO: 40.2,
            QuantMode.BF16: 40.2,
        },
        pinned=False,
        offload_vram_window_gb=10.0,
        description=(
            "基于 20B 剪枝 Ref2VA 底座并自动叠加 Viggle/Viggle-Remake edit LoRA（2.5 GB），"
            "保留原动作与镜头，替换角色/道具/天气/背景。"
        ),
    ),
    ComponentId.QWEN_IMAGE_21_TEXT_ENCODER: ComponentSpec(
        id=ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
        display_name="Qwen-Image 2.1 共享视觉语言编码器（Unsloth FP8）",
        kind=ComponentKind.TEXT_ENCODER,
        repo_id="unsloth/Qwen-Image-2.1-FP8",
        subfolder=None,
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 9.0,
            QuantMode.INT8_WO: 9.0,
            QuantMode.BF16: 16.5,
        },
        download_gb_by_quant={
            QuantMode.FP8_WO: 8.8,
            QuantMode.INT8_WO: 8.7,
            QuantMode.BF16: 16.3,
        },
        weight_file="Qwen-Image-2.1-text_encoder-FP8.safetensors",
        weight_file_by_quant={
            QuantMode.FP8_WO: "Qwen-Image-2.1-text_encoder-FP8.safetensors",
            QuantMode.INT8_WO: "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors",
            QuantMode.INT8_CONVROT: "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors",
        },
        config_repo_id="unsloth/Qwen-Image-2.1-Turbo-FP8",
        config_subfolder="text_encoder",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=3.0,
        description=(
            "Qwen-Image 2.1 标准版与 2.1 Turbo 8 步加速版 100% 共享的免门禁预量化编码器（8.8 GB），"
            "支持联合编码提示词与最多 10 张参考图。"
        ),
    ),
    ComponentId.QWEN_IMAGE_21_VAE: ComponentSpec(
        id=ComponentId.QWEN_IMAGE_21_VAE,
        display_name="Qwen-Image 2.1 原生 RGBA 透明通道 VAE",
        kind=ComponentKind.IMAGE_VAE,
        repo_id="unsloth/Qwen-Image-2.1-Turbo-FP8",
        subfolder="vae",
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 1.2,
            QuantMode.INT8_WO: 0.9,
            QuantMode.FP8_WO: 0.9,
        },
        download_gb_by_quant={
            QuantMode.BF16: 0.6,
            QuantMode.INT8_WO: 0.6,
            QuantMode.FP8_WO: 0.6,
        },
        pinned=False,
        offload_vram_window_gb=1.2,
        description=(
            "64 通道 16 倍下采样原生 RGBA 图像编解码器（仅 0.6 GB），标准版与 Turbo 版共享，"
            "支持直接输出带 Alpha 透明通道的 PNG 贴纸与抠图图层。"
        ),
    ),
    ComponentId.QWEN_IMAGE_21_DIT_7B: ComponentSpec(
        id=ComponentId.QWEN_IMAGE_21_DIT_7B,
        display_name="Qwen-Image 2.1 7B 单流图像主干（Unsloth 预量化）",
        kind=ComponentKind.DIT_IMAGE,
        repo_id="unsloth/Qwen-Image-2.1-FP8",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 7.5,
            QuantMode.INT8_CONVROT: 7.5,
            QuantMode.FP8_WO: 7.2,
            QuantMode.BF16: 14.0,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 6.8,
            QuantMode.INT8_CONVROT: 6.8,
            QuantMode.FP8_WO: 6.6,
            QuantMode.BF16: 13.3,
        },
        weight_file="Qwen-Image-2.1-INT8.safetensors",
        weight_file_by_quant={
            QuantMode.INT8_WO: "Qwen-Image-2.1-INT8.safetensors",
            QuantMode.INT8_CONVROT: "Qwen-Image-2.1-INT8-ConvRot.safetensors",
            QuantMode.FP8_WO: "Qwen-Image-2.1-FP8.safetensors",
        },
        config_repo_id="unsloth/Qwen-Image-2.1-Turbo-FP8",
        config_subfolder="transformer",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=4.5,
        description=(
            "7B 32 层单流 Flow Matching 预量化主干（仅 6.8 GB，免门禁，LPIPS 仅 0.064），"
            "擅长精准中英文排版、透明通道直出与最多 10 图指令编辑。"
        ),
    ),
    ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B: ComponentSpec(
        id=ComponentId.QWEN_IMAGE_21_TURBO_DIT_7B,
        display_name="Qwen-Image 2.1 Turbo 7B 极速主干（Unsloth 预量化 · 8 步）",
        kind=ComponentKind.DIT_IMAGE,
        repo_id="unsloth/Qwen-Image-2.1-Turbo-FP8",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 7.5,
            QuantMode.INT8_CONVROT: 7.5,
            QuantMode.FP8_WO: 7.2,
            QuantMode.BF16: 14.0,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 6.8,
            QuantMode.INT8_CONVROT: 6.8,
            QuantMode.FP8_WO: 6.6,
            QuantMode.BF16: 13.3,
        },
        weight_file="Qwen-Image-2.1-Turbo-INT8.safetensors",
        weight_file_by_quant={
            QuantMode.INT8_WO: "Qwen-Image-2.1-Turbo-INT8.safetensors",
            QuantMode.INT8_CONVROT: "Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors",
            QuantMode.FP8_WO: "Qwen-Image-2.1-Turbo-FP8.safetensors",
        },
        config_repo_id="unsloth/Qwen-Image-2.1-Turbo-FP8",
        config_subfolder="transformer",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=4.5,
        description=(
            "Qwen-Image 2.1 官方 8 步加速版预量化主干（仅 6.8 GB，免门禁），"
            "100% 复用标准版编码器与 RGBA VAE，兼具极速生图/修图与原生透明通道能力。"
        ),
    ),
    ComponentId.FLUX3_KLEIN_TEXT_ENCODER: ComponentSpec(
        id=ComponentId.FLUX3_KLEIN_TEXT_ENCODER,
        display_name="FLUX.3 Klein 文本编码器（Unsloth FP8 · 免门禁）",
        kind=ComponentKind.TEXT_ENCODER,
        repo_id="unsloth/flux-3-image-klein-FP8",
        subfolder=None,
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 5.5,
            QuantMode.INT8_WO: 5.5,
            QuantMode.BF16: 8.5,
        },
        download_gb_by_quant={
            QuantMode.FP8_WO: 5.2,
            QuantMode.INT8_WO: 4.9,
            QuantMode.BF16: 8.3,
        },
        weight_file="flux-3-image-klein-text_encoder-FP8.safetensors",
        weight_file_by_quant={
            QuantMode.FP8_WO: "flux-3-image-klein-text_encoder-FP8.safetensors",
            QuantMode.INT8_WO: "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
            QuantMode.INT8_CONVROT: "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
        },
        config_repo_id="unsloth/flux-3-image-klein-FP8",
        config_subfolder="text_encoder",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=2.5,
        description=(
            "FLUX.3 Image Klein 专用 Qwen3-VL-4B 预量化多模态编码器（5.2 GB，免门禁），"
            "原生理解 0–1000 坐标框布局结构。"
        ),
    ),
    ComponentId.FLUX3_KLEIN_VAE: ComponentSpec(
        id=ComponentId.FLUX3_KLEIN_VAE,
        display_name="FLUX.3 Image Klein 图像 VAE（免门禁）",
        kind=ComponentKind.IMAGE_VAE,
        repo_id="unsloth/flux-3-image-klein-FP8",
        subfolder="vae",
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 1.0,
            QuantMode.INT8_WO: 0.8,
            QuantMode.FP8_WO: 0.8,
        },
        download_gb_by_quant={
            QuantMode.BF16: 0.3,
            QuantMode.INT8_WO: 0.3,
            QuantMode.FP8_WO: 0.3,
        },
        pinned=False,
        offload_vram_window_gb=1.0,
        description="FLUX.3 Image Klein 轻量图像编解码器（仅 0.3 GB，免门禁）。",
    ),
    ComponentId.FLUX3_KLEIN_DIT_5B: ComponentSpec(
        id=ComponentId.FLUX3_KLEIN_DIT_5B,
        display_name="FLUX.3 Image Klein 5.6B 极速主干（Unsloth 预量化 · 16 步）",
        kind=ComponentKind.DIT_IMAGE,
        repo_id="unsloth/flux-3-image-klein-FP8",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 6.0,
            QuantMode.INT8_CONVROT: 6.0,
            QuantMode.FP8_WO: 5.8,
            QuantMode.BF16: 11.5,
        },
        download_gb_by_quant={
            QuantMode.INT8_WO: 6.0,
            QuantMode.INT8_CONVROT: 6.0,
            QuantMode.FP8_WO: 6.0,
            QuantMode.BF16: 10.3,
        },
        weight_file="flux-3-image-klein-INT8.safetensors",
        weight_file_by_quant={
            QuantMode.INT8_WO: "flux-3-image-klein-INT8.safetensors",
            QuantMode.INT8_CONVROT: "flux-3-image-klein-INT8-ConvRot.safetensors",
            QuantMode.FP8_WO: "flux-3-image-klein-FP8.safetensors",
        },
        config_repo_id="unsloth/flux-3-image-klein-FP8",
        config_subfolder="transformer",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=4.0,
        description=(
            "Black Forest Labs 5.6B 预量化图像生成与编辑主干（仅 6.0 GB，免门禁，LPIPS 0.035），"
            "原生支持 0–1000 坐标框精准排版、改/移/删局部编辑与最多 10 图参考合成。"
        ),
    ),
    # ------------------------------------------------------------------
    # Wan 2.2 A14B MoE 视频生成家族（T2V 与 I2V 100% 共享 UMT5-XXL 与 Wan 2.1 VAE）
    # ------------------------------------------------------------------
    ComponentId.WAN22_TEXT_ENCODER: ComponentSpec(
        id=ComponentId.WAN22_TEXT_ENCODER,
        display_name="Wan 2.2 共享文本编码器（UMT5-XXL）",
        kind=ComponentKind.TEXT_ENCODER,
        repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        subfolder="text_encoder",
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 11.4,
            QuantMode.FP8_WO: 11.4,
            QuantMode.INT8_WO: 11.4,
        },
        download_gb_by_quant={
            QuantMode.BF16: 11.4,
            QuantMode.FP8_WO: 11.4,
            QuantMode.INT8_WO: 11.4,
        },
        is_prequantized=True,
        pinned=False,
        description=(
            "Wan 2.2 T2V / I2V 共享的 UMT5-XXL 多语种文本编码器（11.4 GB，原生中英文理解）。"
        ),
    ),
    ComponentId.WAN22_VAE: ComponentSpec(
        id=ComponentId.WAN22_VAE,
        display_name="Wan 2.2 共享视频 VAE（Wan 2.1 VAE）",
        kind=ComponentKind.VIDEO_VAE,
        repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        subfolder="vae",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 0.5,
            QuantMode.FP8_WO: 0.5,
            QuantMode.INT8_WO: 0.5,
        },
        download_gb_by_quant={
            QuantMode.BF16: 0.5,
            QuantMode.FP8_WO: 0.5,
            QuantMode.INT8_WO: 0.5,
        },
        is_prequantized=True,
        pinned=False,
        description="Wan 2.2 A14B 专用的 16fps 3D 因果视频编解码器（0.5 GB，T2V / I2V 共享）。",
    ),
    ComponentId.WAN22_T2V_HIGH_14B: ComponentSpec(
        id=ComponentId.WAN22_T2V_HIGH_14B,
        display_name="Wan 2.2 T2V 高噪专家 14B（Comfy-Org FP8）",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 28.6,
        },
        download_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 57.2,
        },
        weight_file="split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
        config_repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        config_subfolder="transformer",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=4.0,
        description=(
            "Wan 2.2 T2V A14B MoE 高噪阶段专家（Comfy-Org 预量化 FP8-Scaled，仅 14.3 GB）。"
        ),
    ),
    ComponentId.WAN22_T2V_LOW_14B: ComponentSpec(
        id=ComponentId.WAN22_T2V_LOW_14B,
        display_name="Wan 2.2 T2V 低噪专家 14B（Comfy-Org FP8）",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        subfolder=None,
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 28.6,
        },
        download_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 57.2,
        },
        weight_file="split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
        config_repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        config_subfolder="transformer_2",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=4.0,
        description=(
            "Wan 2.2 T2V A14B MoE 低噪精修专家（14.3 GB FP8，常驻内存与高噪专家轮流上卡）。"
        ),
    ),
    ComponentId.WAN22_I2V_HIGH_14B: ComponentSpec(
        id=ComponentId.WAN22_I2V_HIGH_14B,
        display_name="Wan 2.2 I2V 高噪专家 14B（Comfy-Org FP8）",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 28.6,
        },
        download_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 57.2,
        },
        weight_file="split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        config_repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        config_subfolder="transformer",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=4.0,
        description="Wan 2.2 I2V A14B MoE 图生/首尾帧高噪专家（Comfy-Org 预量化 FP8，14.3 GB）。",
    ),
    ComponentId.WAN22_I2V_LOW_14B: ComponentSpec(
        id=ComponentId.WAN22_I2V_LOW_14B,
        display_name="Wan 2.2 I2V 低噪专家 14B（Comfy-Org FP8）",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        subfolder=None,
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 28.6,
        },
        download_gb_by_quant={
            QuantMode.FP8_WO: 14.3,
            QuantMode.INT8_WO: 14.3,
            QuantMode.BF16: 57.2,
        },
        weight_file="split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        config_repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        config_subfolder="transformer_2",
        is_prequantized=True,
        pinned=False,
        offload_vram_window_gb=4.0,
        description="Wan 2.2 I2V A14B MoE 图生/首尾帧低噪精修专家（14.3 GB FP8，支持长视频续写）。",
    ),
}


def get_component_size_gb(spec: ComponentSpec, quant: QuantMode | None = None) -> float:
    """按指定量化精度估算该组件的显存/内存占用（单位：GB）。"""
    target_quant = quant or spec.default_quant
    if target_quant in spec.size_gb_by_quant:
        return spec.size_gb_by_quant[target_quant]
    return spec.size_gb_by_quant[spec.default_quant]


def should_use_hardware_fallback(
    spec: ComponentSpec,
    *,
    effective_quant: QuantMode,
    supports_fp8: bool = True,
    total_vram_gb: float | None = None,
    supports_bnb_4bit: bool = True,
) -> bool:
    """判断组件是否应按硬件显存与 FP8 算力自动切换到 4-bit 回退仓库。

    分流策略：
    - SM89+ 原生 FP8 显卡（L4 22G / RTX 4090 24G / H100·H200·B200 80G+）：
      直走 Qwen 官方 FP8（规避 transformers v5 Issue #43032 的 bnb-4bit 显存膨胀），
      并在 22–24 GB 卡上通过 51 层裁剪 + Partial BlockSwap 吃满显存极速编码；
    - A100 40G·80G（无原生 FP8 且显存 >= 38 GB）：自动切换 Unsloth 4-bit NF4；
    - T4 16G 等过小显存（`< 38 GB`）或缺少 `bitsandbytes`：回退 FP8 + 低显存卸载防 OOM。
    """
    if (
        effective_quant == QuantMode.BF16
        or spec.hardware_fallback_repo_id is None
        or not supports_bnb_4bit
    ):
        return False
    if (
        total_vram_gb is not None
        and spec.hardware_fallback_min_vram_gb is not None
        and total_vram_gb < spec.hardware_fallback_min_vram_gb
    ):
        return False
    return not supports_fp8


def get_component_download_gb(
    spec: ComponentSpec,
    quant: QuantMode | None = None,
    *,
    supports_fp8: bool = True,
    total_vram_gb: float | None = None,
    supports_bnb_4bit: bool = True,
) -> float:
    """返回指定组件在磁盘上实际需要下载的体积估算（单位：GB）。"""
    target_quant = quant or spec.default_quant
    if (
        should_use_hardware_fallback(
            spec,
            effective_quant=target_quant,
            supports_fp8=supports_fp8,
            total_vram_gb=total_vram_gb,
            supports_bnb_4bit=supports_bnb_4bit,
        )
        and spec.hardware_fallback_download_gb is not None
    ):
        return spec.hardware_fallback_download_gb
    if spec.download_gb_by_quant:
        if target_quant in spec.download_gb_by_quant:
            return spec.download_gb_by_quant[target_quant]
        if spec.default_quant in spec.download_gb_by_quant:
            return spec.download_gb_by_quant[spec.default_quant]
    return get_component_size_gb(spec, target_quant)


def _parse_override_spec(
    raw_override: str,
    default_subfolder: str | None,
) -> tuple[str, str | None, str | None]:
    """解析 H3_COMPONENT_REPO_OVERRIDES 值。

    支持 'org/repo'、'org/repo::sub' 或 'org/repo::file.safetensors'。
    """
    cleaned = raw_override.strip()
    if "::" not in cleaned:
        return cleaned, default_subfolder, None
    repo_part, target_part = cleaned.split("::", 1)
    repo_id = repo_part.strip()
    target = target_part.strip().lstrip("/")
    if not target:
        return repo_id, None, None
    if target.endswith((".safetensors", ".gguf", ".bin", ".pt")):
        return repo_id, None, target
    return repo_id, target, None


def resolve_component_source(
    spec: ComponentSpec,
    *,
    quant: QuantMode | None = None,
    supports_fp8: bool = True,
    total_vram_gb: float | None = None,
    supports_bnb_4bit: bool = True,
    repo_overrides: Mapping[str, str] | None = None,
) -> ResolvedComponentSource:
    """结合量化模式、显卡显存与 FP8 支持度、用户自定义仓库覆写，解析最终下载/加载源。"""
    effective_quant = quant or spec.default_quant
    if effective_quant == QuantMode.FP8_WO and not supports_fp8:
        effective_quant = QuantMode.INT8_WO

    # 1. 优先响应用户通过 H3_COMPONENT_REPO_OVERRIDES 指定的社区无审查/自定义权重源
    if repo_overrides and spec.id.value in repo_overrides:
        override_val = repo_overrides[spec.id.value].strip()
        if override_val:
            ov_repo, ov_sub, ov_file = _parse_override_spec(override_val, spec.subfolder)
            dl_gb = get_component_download_gb(
                spec,
                effective_quant,
                supports_fp8=supports_fp8,
                total_vram_gb=total_vram_gb,
                supports_bnb_4bit=supports_bnb_4bit,
            )
            return ResolvedComponentSource(
                repo_id=ov_repo,
                subfolder=ov_sub,
                weight_file=ov_file,
                config_repo_id=spec.config_repo_id or spec.repo_id,
                config_subfolder=spec.config_subfolder or spec.subfolder,
                is_prequantized=bool(ov_file) or spec.is_prequantized,
                effective_quant=effective_quant,
                download_gb=dl_gb,
                overridden=True,
            )

    # 2. 硬件自适应分流（如 L4/4090/A100 40G·80G 文本编码器自动切换 Unsloth 4-bit NF4）
    if (
        should_use_hardware_fallback(
            spec,
            effective_quant=effective_quant,
            supports_fp8=supports_fp8,
            total_vram_gb=total_vram_gb,
            supports_bnb_4bit=supports_bnb_4bit,
        )
        and spec.hardware_fallback_repo_id is not None
    ):
        return ResolvedComponentSource(
            repo_id=spec.hardware_fallback_repo_id,
            subfolder=spec.hardware_fallback_subfolder,
            weight_file=None,
            config_repo_id=None,
            config_subfolder=None,
            is_prequantized=True,
            effective_quant=effective_quant,
            download_gb=get_component_download_gb(
                spec,
                effective_quant,
                supports_fp8=supports_fp8,
                total_vram_gb=total_vram_gb,
                supports_bnb_4bit=supports_bnb_4bit,
            ),
            overridden=False,
        )

    if spec.id == ComponentId.H3_TEXT_ENCODER and effective_quant == QuantMode.BF16:
        return ResolvedComponentSource(
            repo_id="Qwen/Qwen3-VL-32B-Instruct",
            subfolder=None,
            weight_file=None,
            config_repo_id=None,
            config_subfolder=None,
            is_prequantized=False,
            effective_quant=effective_quant,
            download_gb=spec.download_gb_by_quant[effective_quant],
            overridden=False,
        )

    # 3. 若用户显式选择 BF16 原版且配置了 config_repo_id（如原版目录），回落标准目录加载
    if effective_quant == QuantMode.BF16 and spec.weight_file is not None and spec.config_repo_id:
        return ResolvedComponentSource(
            repo_id=spec.config_repo_id,
            subfolder=spec.config_subfolder,
            weight_file=None,
            config_repo_id=None,
            config_subfolder=None,
            is_prequantized=False,
            effective_quant=effective_quant,
            download_gb=get_component_download_gb(
                spec,
                effective_quant,
                supports_fp8=supports_fp8,
                total_vram_gb=total_vram_gb,
                supports_bnb_4bit=supports_bnb_4bit,
            ),
            overridden=False,
        )

    # 4. 常规路径：若定义了按量化精度的单文件映射则精确匹配单文件
    chosen_file = spec.weight_file_by_quant.get(effective_quant, spec.weight_file)
    return ResolvedComponentSource(
        repo_id=spec.repo_id,
        subfolder=None if chosen_file else spec.subfolder,
        weight_file=chosen_file,
        config_repo_id=spec.config_repo_id if chosen_file else None,
        config_subfolder=spec.config_subfolder if chosen_file else None,
        is_prequantized=spec.is_prequantized,
        effective_quant=effective_quant,
        download_gb=get_component_download_gb(
            spec,
            effective_quant,
            supports_fp8=supports_fp8,
            total_vram_gb=total_vram_gb,
            supports_bnb_4bit=supports_bnb_4bit,
        ),
        overridden=False,
    )
