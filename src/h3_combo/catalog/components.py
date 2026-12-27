from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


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
    H3_CONTROLNET_UNION_VIDEO = "h3_controlnet_union_video"
    H3_CONTROLNET_UNION_IMAGE = "h3_controlnet_union_image"
    H3_VIGGLE_ANIMATE_20B = "h3_viggle_animate_20b"
    H3_VIGGLE_REMAKE_20B = "h3_viggle_remake_20b"


class ComponentKind(StrEnum):
    """组件在三阶段推理流水线中的职责类型。"""

    TEXT_ENCODER = "text_encoder"
    VIDEO_VAE = "video_vae"
    IMAGE_VAE = "image_vae"
    DIT_IMAGE = "dit_image"
    DIT_VIDEO = "dit_video"
    CONTROLNET = "controlnet"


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
    """单个 H3 底层组件的静态元信息与各精度体积估算。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: ComponentId
    display_name: str
    kind: ComponentKind
    repo_id: str
    subfolder: str | None
    default_tier: StorageTier
    default_quant: QuantMode
    size_gb_by_quant: dict[QuantMode, float]
    pinned: bool = False
    ephemeral: bool = False
    offload_vram_window_gb: float = 0.0
    description: str


COMPONENTS: dict[ComponentId, ComponentSpec] = {
    ComponentId.H3_TEXT_ENCODER: ComponentSpec(
        id=ComponentId.H3_TEXT_ENCODER,
        display_name="Qwen3-VL 32B 共享文本编码器（第 50 层特征）",
        kind=ComponentKind.TEXT_ENCODER,
        repo_id="MiniMaxAI/MiniMax-H3",
        subfolder="text_encoder",
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.FP8_WO,
        size_gb_by_quant={
            QuantMode.FP8_WO: 18.0,
            QuantMode.INT8_WO: 20.0,
            QuantMode.BF16: 62.0,
        },
        pinned=True,
        offload_vram_window_gb=4.0,
        description=(
            "MiniMax-H3 视频家族（FL2VA/Ref2VA/Flash）与 MiniMax-H3-Image 图像家族 100% 共享。"
            "默认 Pinned 常驻内存，仅在阶段 1 文本编码时临时移入显存。"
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
        pinned=False,
        offload_vram_window_gb=3.0,
        description=(
            "所有 H3 视频变体（Flash 14B 与 Pro 33B）共享的编解码器，"
            "在阶段 3 负责解码 24fps 视频画面与原生 32kHz 立体声音轨。"
        ),
    ),
    ComponentId.H3_IMAGE_VAE: ComponentSpec(
        id=ComponentId.H3_IMAGE_VAE,
        display_name="MiniMax-H3-Image 专用图像 VAE",
        kind=ComponentKind.IMAGE_VAE,
        repo_id="MiniMaxAI/MiniMax-H3-Image",
        subfolder="vae",
        default_tier=StorageTier.RAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 4.0,
            QuantMode.INT8_WO: 2.8,
            QuantMode.FP8_WO: 2.8,
        },
        pinned=False,
        offload_vram_window_gb=2.5,
        description=(
            "H3-Image 文生图与多图参考编辑共享的独立 16 倍空间下采样图像 VAE"
            "（AutoencoderKLMiniMaxH3Image）。"
        ),
    ),
    ComponentId.H3_IMAGE_DIT_33B: ComponentSpec(
        id=ComponentId.H3_IMAGE_DIT_33B,
        display_name="MiniMax-H3-Image 33B 图像主干 DiT",
        kind=ComponentKind.DIT_IMAGE,
        repo_id="MiniMaxAI/MiniMax-H3-Image",
        subfolder="transformer",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 33.0,
            QuantMode.FP8_WO: 32.0,
            QuantMode.BF16: 64.0,
        },
        pinned=False,
        offload_vram_window_gb=12.0,
        description=(
            "33B 图像去噪主干，原生支持最高 4K（16MP）文生图以及最多 16 张参考图"
            "（<Picture 1>..<Picture 16>）指令编辑。"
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
        pinned=False,
        offload_vram_window_gb=8.0,
        description=(
            "13.7B 少步蒸馏极速模型（4-8 步，CFG=1.0），支持文生视频、图生视频与首尾帧插值，"
            "同步生成立体声音轨。"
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
        pinned=False,
        offload_vram_window_gb=8.0,
        description=(
            "13.9B 少步蒸馏多参考模型（4-8 步，CFG=1.0），支持参考图/参考视频/参考音频"
            "驱动的视频生成与指令编辑。"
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
        repo_id="DeepBeepMeep/MiniMax-H3",
        subfolder="fl2va_pruned_20b",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 20.5,
            QuantMode.FP8_WO: 20.0,
            QuantMode.BF16: 40.0,
        },
        pinned=False,
        offload_vram_window_gb=10.0,
        description="20B 剪枝均衡版视频生成主干，画质接近 33B 旗舰且显存更省，40GB 显卡日常主力。",
    ),
    ComponentId.H3_PRUNED_REF2VA_20B: ComponentSpec(
        id=ComponentId.H3_PRUNED_REF2VA_20B,
        display_name="Ref2VA Pruned 20B 剪枝多参考主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="DeepBeepMeep/MiniMax-H3",
        subfolder="ref2va_pruned_20b",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 20.5,
            QuantMode.FP8_WO: 20.0,
            QuantMode.BF16: 40.0,
        },
        pinned=False,
        offload_vram_window_gb=10.0,
        description="20B 剪枝多参考与视频编辑主干，兼顾人物一致性、声音控制与显存效率。",
    ),
    ComponentId.H3_CONTROLNET_UNION_VIDEO: ComponentSpec(
        id=ComponentId.H3_CONTROLNET_UNION_VIDEO,
        display_name="ControlNet-Union 视频结构控制分支",
        kind=ComponentKind.CONTROLNET,
        repo_id="alibaba-pai/MiniMax-H3-Fun-Controlnet-Union",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 2.0,
            QuantMode.INT8_WO: 1.5,
            QuantMode.FP8_WO: 1.5,
        },
        pinned=False,
        offload_vram_window_gb=1.5,
        description=(
            "轻量统一控制分支，叠加在 FL2VA 20B/33B 上支持 Canny 线稿、Depth 景深、"
            "Pose 骨架、HED 软边缘与视频局部重绘。"
        ),
    ),
    ComponentId.H3_CONTROLNET_UNION_IMAGE: ComponentSpec(
        id=ComponentId.H3_CONTROLNET_UNION_IMAGE,
        display_name="ControlNet-Union 图像结构控制分支",
        kind=ComponentKind.CONTROLNET,
        repo_id="akhaliq/MiniMax-H3-Image-Fun-Controlnet-Union-2.0",
        subfolder=None,
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.BF16,
        size_gb_by_quant={
            QuantMode.BF16: 2.0,
            QuantMode.INT8_WO: 1.5,
            QuantMode.FP8_WO: 1.5,
        },
        pinned=False,
        offload_vram_window_gb=1.5,
        description="轻量图像统一控制分支，叠加在 H3-Image 33B 上支持线稿/景深/骨架/局部重绘。",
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
        pinned=False,
        offload_vram_window_gb=10.0,
        description="基于 H3 Ref2VA 的 DMD 少步角色替换主干，免骨架、免文字即可无缝替换视频主角。",
    ),
    ComponentId.H3_VIGGLE_REMAKE_20B: ComponentSpec(
        id=ComponentId.H3_VIGGLE_REMAKE_20B,
        display_name="Viggle Remake Pruned 20B 全景重拍主干",
        kind=ComponentKind.DIT_VIDEO,
        repo_id="Viggle/Viggle-Remake",
        subfolder="transformer",
        default_tier=StorageTier.VRAM,
        default_quant=QuantMode.INT8_WO,
        size_gb_by_quant={
            QuantMode.INT8_WO: 20.5,
            QuantMode.FP8_WO: 20.0,
            QuantMode.BF16: 40.0,
        },
        pinned=False,
        offload_vram_window_gb=10.0,
        description=(
            "基于 H3 Ref2VA 的全景视频重拍主干，保留原动作与镜头，替换角色/道具/天气/背景。"
        ),
    ),
}


def get_component_spec(component_id: ComponentId) -> ComponentSpec:
    """获取指定组件的不可变规格定义。"""
    return COMPONENTS[component_id]


def get_component_size_gb(spec: ComponentSpec, quant: QuantMode | None = None) -> float:
    """按指定量化精度估算该组件的显存/内存占用（单位：GB）。"""
    target_quant = quant or spec.default_quant
    if target_quant in spec.size_gb_by_quant:
        return spec.size_gb_by_quant[target_quant]
    return spec.size_gb_by_quant[spec.default_quant]
