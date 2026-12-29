from h3_combo.acceleration.attention import (
    apply_attention_backend,
    probe_available_attention_backends,
    resolve_attention_backend,
)
from h3_combo.acceleration.block_swap import (
    PartialBlockSwapPlan,
    apply_partial_block_swap,
    compute_dynamic_vram_reserve_gb,
    compute_partial_block_swap_plan,
    find_transformer_blocks,
    remove_partial_block_swap,
)
from h3_combo.acceleration.cache_compile import (
    apply_cache_and_compile,
    configure_cuda_global_flags,
    resolve_acceleration_plan,
    resolve_cache_strategy,
    resolve_compile_mode,
    resolve_h3_text_encoder_mode,
    resolve_h3_video_vae_mode,
    unwrap_compiled_modules,
)
from h3_combo.acceleration.chunked_ffn import (
    apply_chunked_feed_forward,
    apply_hyperflow_flash_optimizations,
    configure_smart_tiled_vae,
    remove_chunked_feed_forward,
)
from h3_combo.acceleration.config import (
    AccelerationConfig,
    AttentionBackend,
    CacheStrategy,
    CompileMode,
    H3TextEncoderMode,
    H3VideoVaeMode,
    OffloadEngine,
    ResolvedAccelerationPlan,
)
from h3_combo.acceleration.offload import (
    apply_offload_engine,
    resolve_offload_engine,
)
from h3_combo.acceleration.quantization import build_quantization_config, resolve_quant_mode
from h3_combo.acceleration.taylor_cache import (
    apply_mag_residual_cache,
    apply_taylor_residual_cache,
    get_taylor_cache_stats,
    remove_taylor_cache,
    reset_taylor_cache,
)

__all__ = [
    "AccelerationConfig",
    "AttentionBackend",
    "CacheStrategy",
    "CompileMode",
    "H3TextEncoderMode",
    "H3VideoVaeMode",
    "OffloadEngine",
    "PartialBlockSwapPlan",
    "ResolvedAccelerationPlan",
    "apply_attention_backend",
    "apply_cache_and_compile",
    "apply_chunked_feed_forward",
    "apply_hyperflow_flash_optimizations",
    "apply_mag_residual_cache",
    "apply_offload_engine",
    "apply_partial_block_swap",
    "apply_taylor_residual_cache",
    "build_quantization_config",
    "compute_dynamic_vram_reserve_gb",
    "compute_partial_block_swap_plan",
    "configure_cuda_global_flags",
    "configure_smart_tiled_vae",
    "find_transformer_blocks",
    "get_taylor_cache_stats",
    "probe_available_attention_backends",
    "remove_chunked_feed_forward",
    "remove_partial_block_swap",
    "remove_taylor_cache",
    "reset_taylor_cache",
    "resolve_acceleration_plan",
    "resolve_attention_backend",
    "resolve_cache_strategy",
    "resolve_compile_mode",
    "resolve_h3_text_encoder_mode",
    "resolve_h3_video_vae_mode",
    "resolve_offload_engine",
    "resolve_quant_mode",
    "unwrap_compiled_modules",
]
