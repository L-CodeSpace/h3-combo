from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.catalog import QuantMode


class AttentionBackend(StrEnum):
    """可选的注意力计算后端（默认优先零编译预编译 Hub 内核）。"""

    AUTO = "auto"
    SAGE_BLACKWELL_HUB = "sage_blackwell_hub"
    SAGE_HUB = "sage_hub"
    FLASH4_HUB = "flash_4_hub"
    FLASH3_HUB = "_flash_3_hub"
    FLASH2_HUB = "flash_hub"
    SAGE = "sage"
    FLASH2 = "flash"
    NATIVE_SDPA = "native"


class OffloadEngine(StrEnum):
    """显存换页与异步卸载策略。"""

    AUTO = "auto"
    NONE_RESIDENT = "none_resident"
    PARTIAL_BLOCK_SWAP = "partial_block_swap"
    MMGP = "mmgp"
    DIFFUSERS_GROUP_STREAM = "diffusers_group_stream"
    DIFFUSERS_AUTO_CPU = "diffusers_auto_cpu"


class CacheStrategy(StrEnum):
    """残差特征跳步缓存策略（仅适用于 20-30 步完整版模型）。"""

    NONE = "none"
    TAYLOR_SEER = "taylor_seer"
    FIRST_BLOCK_CACHE = "first_block_cache"
    MAG_CACHE = "mag_cache"


class CompileMode(StrEnum):
    """安全的 torch.compile 图编译模式。"""

    OFF = "off"
    REGIONAL_DEFAULT = "regional_default"
    DEFAULT = "default"
    SAFE_NO_CUDAGRAPHS = "max-autotune-no-cudagraphs"
    REDUCE_OVERHEAD = "reduce-overhead"


class H3TextEncoderMode(StrEnum):
    """MiniMax-H3 家族文本/多模态编码器模式（支持 ClipProj 轻量化共享）。"""

    AUTO = "auto"
    CLIPPROJ_8B = "8b_clipproj"
    CLIPPROJ_4B = "4b_clipproj"
    FULL_32B = "32b_full"


class H3VideoVaeMode(StrEnum):
    """MiniMax-H3 视频 VAE 解码器档位（均零 C++ 依赖且支持 SM89 FP8 加速）。"""

    AUTO = "auto"
    FAST_8L = "fast_8l"
    LIGHT_12L = "light_12l"
    SOL_24L = "sol_24l"
    STOCK_36L = "stock_36l"


class AccelerationConfig(BaseModel):
    """用户可热更新的 CUDA 加速配置项。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attention_backend: AttentionBackend = Field(
        default=AttentionBackend.AUTO,
        description=(
            "注意力内核：auto 优先选用零编译预编译 Hub 内核"
            "（sage_blackwell_hub / sage_hub / flash_4_hub / _flash_3_hub / flash_hub）。"
        ),
    )
    text_encoder_quant: QuantMode = Field(
        default=QuantMode.FP8_WO,
        description="共享 32B Qwen3-VL 文本编码器量化精度（FP8 相比 BF16 约省 44 GB 内存）。",
    )
    h3_text_encoder_mode: H3TextEncoderMode = Field(
        default=H3TextEncoderMode.AUTO,
        description=(
            "H3 家族文本编码器模式：auto 在 <64 GB 内存或 <36 GB 显存设备自动启用 "
            "8B ClipProj（复用 8.8 GB Qwen3-VL-8B + 604 MB 投影层，常驻内存免 60s 重载 DiT），"
            "在 A100/H100 80G 上默认使用 32B 原版旗舰编码器。"
        ),
    )
    dit_quant: QuantMode = Field(
        default=QuantMode.INT8_WO,
        description="33B DiT 主干量化精度（Flash 14B 原生使用 W8A8 INT8 ConvRot）。",
    )
    offload_engine: OffloadEngine = Field(
        default=OffloadEngine.AUTO,
        description=(
            "显存换页引擎：none_resident（0 换页）/"
            " partial_block_swap（前 M 块常驻+尾部双流预取，零 D2H）"
            " / diffusers_group_stream / diffusers_auto_cpu。"
        ),
    )
    cache_strategy: CacheStrategy = Field(
        default=CacheStrategy.NONE,
        description="残差跳步缓存策略（对 4-8 步 Flash 蒸馏模型自动禁用护栏）。",
    )
    cache_threshold: float = Field(
        default=0.08,
        ge=0.01,
        le=0.35,
        description="FirstBlockCache / MagCache 的残差变化跳过阈值。",
    )
    compile_mode: CompileMode = Field(
        default=CompileMode.REGIONAL_DEFAULT,
        description=(
            "torch.compile 模式：regional_default 对全显存 DiT 区域编译单个重复块"
            "（~10s 冷启提速 1.3-1.5x），动态换页时自动关闭防重编译。"
        ),
    )
    enable_tf32: bool = Field(
        default=True,
        description="在 Ampere/Ada/Hopper GPU 上开启 TF32 矩阵核与 cuDNN benchmark。",
    )
    enable_tiled_vae: bool = Field(
        default=True,
        description="开启 Tiled VAE 分块解码，防止高分辨率或长视频解码爆显存。",
    )
    use_light_vae: bool = Field(
        default=False,
        description=(
            "开启快速 H3 视频 VAE 解码（配合 h3_video_vae_mode：默认 light_12l "
            "12 层 Apache-2.0 解码器，亦可选 fast_8l 8 层极速或 sol_24l 24 层高清）。"
        ),
    )
    h3_video_vae_mode: H3VideoVaeMode = Field(
        default=H3VideoVaeMode.AUTO,
        description=(
            "H3 视频 VAE 解码器档位：auto（跟随 use_light_vae 开关，开启时默认 light_12l）/"
            " fast_8l（FastH3 8层极速，1.02 GB）/"
            " light_12l（LightVAE-Lite 12层均衡，Apache-2.0）/"
            " sol_24l（Sol-H3-VAE 24层高清 45.4 dB）/"
            " stock_36l（原版 36 层）。"
        ),
    )
    enable_prompt_cache: bool = Field(
        default=True,
        description=(
            "开启跨请求提示词 Embedding LRU 缓存（换种子/批量抽卡/长视频续写跳过重复文本编码）。"
        ),
    )
    enable_late_cfg_skip: bool = Field(
        default=True,
        description=(
            "开启去噪末段 20% 步 CFG-Zero* 跳过（多步非蒸馏模型提速约 15%-20%，画质几乎无损）。"
        ),
    )


class ResolvedAccelerationPlan(BaseModel):
    """经过硬件探测与安全护栏修正后的实际生效加速方案。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attention_backend: AttentionBackend = Field(description="实际生效的 Attention 后端。")
    text_encoder_quant: QuantMode = Field(description="实际生效的文本编码器量化精度。")
    h3_text_encoder_mode: H3TextEncoderMode = Field(
        default=H3TextEncoderMode.FULL_32B,
        description="实际生效的 H3 家族文本编码器模式（8b_clipproj / 4b_clipproj / 32b_full）。",
    )
    dit_quant: QuantMode = Field(description="实际生效的主干 DiT 量化精度。")
    offload_engine: OffloadEngine = Field(description="实际生效的显存换页引擎。")
    cache_strategy: CacheStrategy = Field(description="实际生效的跳步缓存策略。")
    cache_threshold: float = Field(description="实际生效的缓存阈值。")
    compile_mode: CompileMode = Field(description="实际生效的 torch.compile 编译模式。")
    enable_tf32: bool = Field(description="是否启用 TF32 与 cuDNN benchmark。")
    enable_tiled_vae: bool = Field(description="是否启用 Tiled VAE 分块解码。")
    use_light_vae: bool = Field(default=False, description="是否启用 LightVAE 极速视频解码。")
    h3_video_vae_mode: H3VideoVaeMode = Field(
        default=H3VideoVaeMode.STOCK_36L,
        description=(
            "实际生效的 H3 视频 VAE 解码器档位（fast_8l / light_12l / sol_24l / stock_36l）。"
        ),
    )
    enable_prompt_cache: bool = Field(
        default=True, description="是否启用跨请求提示词 Embedding 缓存。"
    )
    enable_late_cfg_skip: bool = Field(
        default=True, description="是否启用末段去噪步 CFG 跳过优化。"
    )
    available_attention_backends: tuple[AttentionBackend, ...] = Field(
        description="当前硬件与环境探测到的全部可用 Attention 后端。"
    )
    guardrail_notes: tuple[str, ...] = Field(description="自动触发的安全护栏与回退说明列表。")
