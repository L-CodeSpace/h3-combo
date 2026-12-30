type EngineMode = "auto" | "cuda" | "mock";

type HardwareTier =
  | "L4_24G"
  | "A100_40G"
  | "A100_80G"
  | "H100_80G"
  | "CUSTOM_CUDA"
  | "MOCK_DEV";

export type ComponentId =
  | "h3_text_encoder"
  | "h3_video_vae"
  | "h3_image_vae"
  | "h3_image_dit_33b"
  | "h3_flash_fl2va_14b"
  | "h3_flash_ref2va_14b"
  | "h3_pruned_fl2va_20b"
  | "h3_pruned_ref2va_20b"
  | "h3_pro_fl2va_33b"
  | "h3_pro_ref2va_33b"
  | "h3_viggle_animate_20b"
  | "h3_viggle_remake_20b"
  | "qwen_image_21_text_encoder"
  | "qwen_image_21_vae"
  | "qwen_image_21_dit_7b"
  | "qwen_image_21_turbo_dit_7b"
  | "flux3_klein_text_encoder"
  | "flux3_klein_vae"
  | "flux3_klein_dit_5b"
  | "wan22_text_encoder"
  | "wan22_vae"
  | "wan22_t2v_high_14b"
  | "wan22_t2v_low_14b"
  | "wan22_i2v_high_14b"
  | "wan22_i2v_low_14b";

export type FeatureId =
  | "image_t2i"
  | "image_edit"
  | "image_qwen_21"
  | "image_qwen_21_turbo"
  | "image_flux3_klein"
  | "video_flash_fl2va"
  | "video_pruned_fl2va"
  | "video_pro_fl2va"
  | "video_wan22_t2v_a14b"
  | "video_wan22_i2v_a14b"
  | "video_flash_ref2va"
  | "video_pruned_ref2va"
  | "video_pro_ref2va"
  | "video_viggle_animate"
  | "video_viggle_remake";

export type FeatureModality = "image" | "video";

export type FeatureCategory =
  | "video_gen"
  | "video_wan"
  | "video_edit"
  | "video_viggle"
  | "image_omni"
  | "image_qwen"
  | "image_flux3";

export type QwenLayerMode =
  | "none"
  | "rgba_generate"
  | "extract_subject"
  | "poster_text";

export type BBoxAction = "place" | "edit" | "move" | "remove";

export interface BBoxRegionSpec {
  id: string;
  action: BBoxAction;
  bbox: [number, number, number, number];
  source_bbox?: [number, number, number, number] | null;
  description: string;
  ref_image_index?: number | null;
}

export type VideoGenModelId =
  | "video_flash_fl2va"
  | "video_pruned_fl2va"
  | "video_pro_fl2va"
  | "video_wan22_t2v_a14b"
  | "video_wan22_i2v_a14b";

export type VideoEditModelId =
  | "video_flash_ref2va"
  | "video_pruned_ref2va"
  | "video_pro_ref2va"
  | "video_viggle_animate"
  | "video_viggle_remake";

export type VideoModelId = VideoGenModelId | VideoEditModelId;

export type ImageModelId =
  | "image_t2i"
  | "image_qwen_21"
  | "image_qwen_21_turbo"
  | "image_flux3_klein";

export type QualityPreset = "480p" | "720p" | "1080p" | "1k" | "2k" | "4k";

export type StorageTier = "VRAM" | "RAM" | "OFFLOAD_STREAM" | "DISK";

export type QuantMode =
  | "int8_convrot"
  | "int8_weight_only"
  | "fp8_weight_only"
  | "bf16";

export type FeatureLifecycleState =
  | "UNLOADED"
  | "LOADING"
  | "LOADED_RAM"
  | "LOADED_VRAM"
  | "DRAINING";

export type ActivityPhase =
  | "idle"
  | "downloading"
  | "loading"
  | "moving"
  | "inferencing"
  | "unloading"
  | "error";

export type ActivityEventLevel = "info" | "success" | "warning" | "error";

interface LoaderActivity {
  phase: ActivityPhase;
  feature_id: FeatureId | null;
  component_id: ComponentId | null;
  component_name: string | null;
  filename: string | null;
  progress: number;
  downloaded_gb: number | null;
  total_gb: number | null;
  speed_mb_s: number | null;
  eta_seconds: number | null;
  target_tier: StorageTier | null;
  queued_loads: FeatureId[];
  message: string;
  updated_at: string;
}

interface InferenceActivity {
  job_id: string;
  feature_id: FeatureId;
  feature_name: string;
  prompt_preview: string;
  stage: string;
  started_at?: string | null;
  detail?: string;
  stage_progress?: number | null;
  step: number;
  total_steps: number;
  progress: number;
  execution_tier: StorageTier | null;
  message: string;
  updated_at: string;
}

interface ActivityEvent {
  event_id: string;
  timestamp: string;
  level: ActivityEventLevel;
  phase: ActivityPhase;
  message: string;
  feature_id: FeatureId | null;
  component_id: ComponentId | null;
  job_id: string | null;
}

export interface ServerActivitySnapshot {
  overall_phase: ActivityPhase;
  headline: string;
  primary_progress: number | null;
  loader: LoaderActivity | null;
  prefetch?: LoaderActivity | null;
  inference: InferenceActivity | null;
  last_error: string | null;
  recent_events: ActivityEvent[];
  updated_at: string;
}

type FeatureReadinessKind =
  | "READY_NOW"
  | "LOADING"
  | "PREFETCHING"
  | "SWITCH_FAST"
  | "NEEDS_DOWNLOAD"
  | "DRAINING";

export interface PrefetchStatus {
  active: boolean;
  feature_id: FeatureId | null;
  feature_name: string | null;
  component_id: ComponentId | null;
  component_name: string | null;
  progress: number;
  downloaded_gb: number;
  total_gb: number;
  speed_mb_s: number | null;
  eta_seconds: number | null;
  message: string;
  last_error: string | null;
  updated_at: string;
}

export interface FeatureReadinessItem {
  feature_id: FeatureId;
  display_name: string;
  modality: FeatureModality;
  category: FeatureCategory;
  use_case: string;
  speed_hint: string;
  recommended_for: string;
  state: FeatureLifecycleState;
  readiness: FeatureReadinessKind;
  can_use_immediately: boolean;
  is_downloaded: boolean;
  is_downloading: boolean;
  download_progress: number | null;
  missing_download_gb: number;
  estimated_load_seconds: number;
  evict_summary: string | null;
  headline: string;
  short_badge: string;
  requires_confirmation: boolean;
  pending_jobs: number;
  running_jobs: number;
  supports_editing: boolean;
  native_min_duration_sec?: number;
  native_max_duration_sec?: number;
  native_fps?: number;
  supports_long_video?: boolean;
  supports_audio?: boolean;
  supported?: boolean;
  unsupported_reason?: string | null;
  benchmark_spec?: string;
  benchmark_base_seconds?: number;
  offload_penalty_pct?: number;
  estimated_gen_seconds?: number;
  gen_estimate_label?: string;
  upgrade_recommended?: boolean;
  upgrade_hint?: string | null;
}

export interface FeaturesReadinessSnapshot {
  ready_now_count: number;
  total_count: number;
  prefetch: PrefetchStatus;
  features: FeatureReadinessItem[];
}

export type AttentionBackend =
  | "auto"
  | "sage_blackwell_hub"
  | "sage_hub"
  | "flash_4_hub"
  | "_flash_3_hub"
  | "flash_hub"
  | "native";

export type OffloadEngine =
  | "auto"
  | "none_resident"
  | "partial_block_swap"
  | "diffusers_group_stream"
  | "diffusers_auto_cpu";

export type CacheStrategy = "none" | "taylor_seer" | "mag_cache";

export type CompileMode = "off" | "regional_default";

export type H3TextEncoderMode =
  | "auto"
  | "8b_clipproj"
  | "4b_clipproj"
  | "32b_full";

export type H3VideoVaeMode =
  | "light_12l"
  | "fast_8l"
  | "sol_24l"
  | "stock_36l";

export type JobStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export type JobStage =
  | "queued"
  | "benchmark"
  | "tela"
  | "encode"
  | "denoise"
  | "decode"
  | "mux"
  | "done"
  | "failed"
  | "cancelled";

type PriorityTier = "VRAM_PRIORITY" | "RAM_WARM";

interface HardwareProfile {
  cuda_available: boolean;
  effective_engine: EngineMode;
  device_name: string;
  sm_major: number;
  sm_minor: number;
  total_vram_gb: number;
  usable_vram_gb: number;
  total_ram_gb: number;
  usable_ram_gb: number;
  supports_bf16: boolean;
  supports_fp8: boolean;
  cpu_count: number;
  hardware_tier: HardwareTier;
  recommended_features: string[];
}

export interface LiveMemoryTelemetry {
  vram_allocated_gb: number;
  vram_reserved_gb: number;
  ram_used_gb: number;
  ram_available_gb: number;
}

interface QueueSummary {
  tela_resident: boolean;
  tela_idle_s: number;
  tela_idle_remaining_s: number | null;
  total_queued: number;
  vram_priority_queued: number;
  ram_warm_queued: number;
  running_feature: FeatureId | null;
  queued_by_feature: Partial<Record<FeatureId, number>>;
}

export interface SystemStatusResponse {
  hardware: HardwareProfile;
  memory: LiveMemoryTelemetry;
  queue: QueueSummary;
  activity?: ServerActivitySnapshot;
}

interface ComponentUsage {
  component_id: ComponentId;
  display_name: string;
  effective_tier: StorageTier;
  quant_mode: QuantMode;
  size_gb: number;
  vram_gb: number;
  ram_gb: number;
  ref_count: number;
  pinned: boolean;
  shared_by_features: FeatureId[];
}

interface BudgetCalculation {
  features: FeatureId[];
  quality_preset: QualityPreset;
  video_duration_sec: number;
  static_vram_gb: number;
  peak_activation_vram_gb: number;
  total_vram_gb: number;
  vram_limit_gb: number;
  vram_overflow_gb: number;
  static_ram_gb: number;
  ram_limit_gb: number;
  ram_overflow_gb: number;
  saved_by_sharing_gb: number;
  shared_components: ComponentId[];
  fits: boolean;
  components: ComponentUsage[];
  suggestions: string[];
}

export interface FeatureRuntimeInfo {
  feature_id: FeatureId;
  display_name: string;
  modality: FeatureModality;
  state: FeatureLifecycleState;
  primary_component: ComponentId;
  primary_tier: StorageTier;
  pending_jobs: number;
  running_jobs: number;
  last_used_at?: string | null;
  idle_seconds?: number | null;
  ephemeral: boolean;
  supports_editing: boolean;
}

export interface BudgetSnapshot {
  budget: BudgetCalculation;
  features: FeatureRuntimeInfo[];
}

export interface DryRunResult {
  target_feature: FeatureId;
  allowed: boolean;
  delta_vram_gb: number;
  delta_ram_gb: number;
  current: BudgetCalculation;
  projected: BudgetCalculation;
  reason: string;
}

export interface UnloadResult {
  feature_id: FeatureId;
  state: FeatureLifecycleState;
  remaining_jobs: number;
  released_components: ComponentId[];
  message: string;
}

export interface ComponentTierResponse {
  component_id: ComponentId;
  tier: StorageTier;
  quant_mode: QuantMode;
  pinned: boolean;
}

export interface AccelerationConfig {
  attention_backend: AttentionBackend;
  text_encoder_quant: QuantMode;
  h3_text_encoder_mode: H3TextEncoderMode;
  dit_quant: QuantMode;
  offload_engine: OffloadEngine;
  cache_strategy: CacheStrategy;
  cache_threshold: number;
  compile_mode: CompileMode;
  h3_video_vae_mode: H3VideoVaeMode;
  enable_prompt_cache: boolean;
  enable_late_cfg_skip: boolean;
}

interface ResolvedAccelerationPlan {
  attention_backend: AttentionBackend;
  text_encoder_quant: QuantMode;
  h3_text_encoder_mode: H3TextEncoderMode;
  dit_quant: QuantMode;
  offload_engine: OffloadEngine;
  cache_strategy: CacheStrategy;
  cache_threshold: number;
  compile_mode: CompileMode;
  h3_video_vae_mode: H3VideoVaeMode;
  enable_prompt_cache: boolean;
  enable_late_cfg_skip: boolean;
  available_attention_backends: AttentionBackend[];
  guardrail_notes: string[];
}

export interface AccelerationStatusResponse {
  config: AccelerationConfig;
  resolved_flash_vram: ResolvedAccelerationPlan;
  resolved_pro_vram: ResolvedAccelerationPlan;
  resolved_pro_offload: ResolvedAccelerationPlan;
}

export interface AssetRecord {
  asset_id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
}

export interface ArtifactMeta {
  filename: string;
  content_type: string;
  size_bytes: number;
  sha256: string;
  download_url: string;
}

type JobPriority = "HIGH" | "NORMAL" | "LOW";

export type RecipeField = "model" | "encoder" | "sampler" | "attention" | "spectral" | "decoder" | "refiner" | "upscaler";
export type VideoRecipe = Record<RecipeField, string>;
export interface ImageRecipe {
  model: "tela-image";
  decoder: "ostris" | "h3-image-fp16";
  canvas: "native" | "min-4mp";
  cleanup: "raw" | "flat";
  encoder: "text-w4a8" | "text-int8";
  attention: "dense" | "spark";
  spectral: "off" | "on";
}
export interface RecipeCatalog {
  image_fast: ImageRecipe;
  image_fast_large: ImageRecipe;
  image_quality: ImageRecipe;
  image_balanced: ImageRecipe;
  image_spark_min_pixels: number;
  image_fast_large_pixels: number;
  default_tela: VideoRecipe;
  fast_tela: VideoRecipe;
  quality_tela: VideoRecipe;
  balanced_tela: VideoRecipe;
  choices: VideoRecipe[];
  labels: Record<string, string>;
  max_groups: number;
  sources: Record<string, string>;
}
export interface ComparisonPayload {
  resolution: "480p" | "720p";
  combinations: VideoRecipe[];
  runs: number;
  prompts?: string[];
}

export interface InferenceMetrics {
  cache_hit?: boolean;
  engine_reused?: boolean;
  session_run?: number;
  load_s?: number;
  elapsed_s?: number;
  total_s?: number;
  tela_peak_gib?: number;
  stage_wall_s?: Record<string, number>;
  summary?: {
    case: string;
    name: string;
    passed: boolean;
    load_s: number | null;
    first_encode_s: number | null;
    first_dit_s: number | null;
    first_decode_s: number | null;
    first_mux_s: number | null;
    first_s: number | null;
    warm_median_s: number | null;
    release_s: number | null;
    total_s: number | null;
    device_peak_gib: number | null;
  }[];
  stacking?: {
    base: string;
    singles: string[];
    case: string;
    vs_base_pct: number;
    vs_best_single_pct: number;
  }[];
  combinations?: VideoRecipe[];
  resolution?: "480p" | "720p";
  attention_requested?: string;
  attention_planned?: string;
  attention?: string | null;
  attention_low_noise?: string;
  attention_notes?: string[];
  attention_low_noise_notes?: string[];
  attention_processors?: Record<string, number>;
  attention_low_noise_processors?: Record<string, number>;
  dit_handle_reused?: boolean;
  dit_prepare_s?: Record<string, number>;
  [segment: `segment_${number}`]: InferenceMetrics | undefined;
}

export interface JobProgressSnapshot {
  metrics?: InferenceMetrics;
  job_id: string;
  owner_id?: string | null;
  feature_id: FeatureId;
  prompt_preview?: string;
  params_summary?: Record<string, unknown>;
  status: JobStatus;
  stage: JobStage;
  step: number;
  total_steps: number;
  progress: number;
  message: string;
  queue_position: number | null;
  priority_tier: PriorityTier;
  job_priority?: JobPriority;
  is_long_video?: boolean;
  segment_durations?: number[];
  completed_segments?: number;
  current_segment?: number;
  total_segments?: number;
  execution_tier: StorageTier | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  step_duration_s?: number | null;
  eta_seconds?: number | null;
  thumbnail_url?: string | null;
  artifacts: ArtifactMeta[];
  error: string | null;
}

export type WorkbenchTab = "video" | "image" | "tela" | "image_tela";

export type ArtifactReuseTarget =
  | "image-edit"
  | "video-edit"
  | "video-first-frame"
  | "video-last-frame"
  | "video-last-frame-continue"
  | "video-viggle-animate"
  | "video-viggle-remake";

export interface StoredJobParams {
  tab: WorkbenchTab;
  tela_recipe?: VideoRecipe;
  image_recipe?: ImageRecipe;
  model_variant?: string;
  negative_prompt?: string;
  style_preset?: string;
  transparent_background?: boolean;
  qwen_layer_mode?: QwenLayerMode;
  poster_text?: string;
  bounding_boxes?: BBoxRegionSpec[];
  width?: number;
  height?: number;
  duration_sec?: number;
  steps?: number | null;
  guidance_scale?: number | null;
  creativity?: number;
  generate_audio?: boolean;
  seed?: number;
  variation_strength?: number;
  variation_seed?: number;
  quality_preset?: QualityPreset;
}

export interface CachedArtifactSummary {
  filename: string;
  content_type: string;
  size_bytes: number;
  download_url: string;
  thumbnail_data_url?: string;
}

export interface JobOwnerSummary {
  owner_id: string;
  label: string;
  job_count: number;
  latest_at: string;
}

export interface JobListResponse {
  viewer_role: "user" | "admin";
  viewer_user_id: string | null;
  admin_secret_invalid: boolean;
  total: number;
  jobs: JobProgressSnapshot[];
  owners: JobOwnerSummary[];
}

export interface StoredJobEntry {
  job_id: string;
  owner_id?: string | null;
  feature_id: string;
  prompt: string;
  source: "local" | "manual" | "server";
  saved_at: string;
  params?: StoredJobParams;
  artifacts?: CachedArtifactSummary[];
}

export type JobCacheEntry =
  | { kind: "snapshot"; snapshot: JobProgressSnapshot }
  | { kind: "error"; message: string };

export interface LoraAdapterSpec {
  repo_or_path: string;
  weight_name?: string | null;
  scale: number;
}

export interface LoraPresetInfo {
  id: string;
  name: string;
  category: "camera" | "turbo" | "style";
  repo_or_path: string;
  weight_name: string | null;
  default_scale: number;
  description: string;
  modality: "video" | "image" | "both";
}

export interface ImageGeneratePayload {
  model_variant?: FeatureId | null;
  prompt: string;
  negative_prompt?: string;
  style_preset?: string | null;
  transparent_background?: boolean;
  qwen_layer_mode?: QwenLayerMode;
  poster_text?: string;
  bounding_boxes?: BBoxRegionSpec[];
  mask_image_asset_id?: string | null;
  loras?: LoraAdapterSpec[];
  width: number;
  height: number;
  steps: number;
  guidance_scale: number;
  creativity?: number;
  seed: number;
  quality_preset: QualityPreset;
}

export interface ImageEditPayload {
  model_variant?: FeatureId | null;
  prompt: string;
  negative_prompt?: string;
  style_preset?: string | null;
  transparent_background?: boolean;
  qwen_layer_mode?: QwenLayerMode;
  poster_text?: string;
  bounding_boxes?: BBoxRegionSpec[];
  reference_asset_ids: string[];
  mask_image_asset_id?: string | null;
  loras?: LoraAdapterSpec[];
  width: number;
  height: number;
  steps: number;
  guidance_scale: number;
  creativity?: number;
  seed: number;
  quality_preset: QualityPreset;
}

export interface VideoGeneratePayload {
  model_variant: VideoGenModelId;
  prompt: string;
  negative_prompt?: string;
  first_frame_asset_id: string | null;
  last_frame_asset_id: string | null;
  loras?: LoraAdapterSpec[];
  width: number;
  height: number;
  duration_sec: number;
  steps: number | null;
  guidance_scale: number | null;
  creativity?: number;
  generate_audio: boolean;
  wan_lightning?: boolean;
  seed: number;
  quality_preset: QualityPreset;
}

export interface VideoEditPayload {
  model_variant: VideoEditModelId;
  prompt: string;
  negative_prompt?: string;
  reference_image_asset_ids: string[];
  reference_video_asset_ids: string[];
  reference_audio_asset_ids: string[];
  lip_sync_mode?: boolean;
  loras?: LoraAdapterSpec[];
  width: number;
  height: number;
  duration_sec: number;
  steps: number | null;
  guidance_scale: number | null;
  creativity?: number;
  generate_audio: boolean;
  wan_lightning?: boolean;
  seed: number;
  quality_preset: QualityPreset;
}

export interface VideoUpscalePayload {
  source_job_id: string;
  filename: string;
  target_variant: "video_pruned_fl2va" | "video_pro_fl2va";
  prompt?: string;
  target_width?: number;
  target_height?: number;
  denoise_strength?: number;
  duration_sec?: number;
  steps?: number | null;
  seed?: number;
  generate_audio?: boolean;
  quality_preset?: QualityPreset;
}

export type PromptEnhanceMode =
  | "image_t2i"
  | "image_edit"
  | "video_gen"
  | "video_edit";

export interface PromptLlmConfigPublic {
  enabled: boolean;
  configured: boolean;
  base_url: string;
  model: string;
  follow_input_language: boolean;
  has_api_key: boolean;
  api_key_masked: string;
  timeout_s: number;
  skills_override_dir: string;
  updated_at: string | null;
}

export interface PromptLlmConfigUpdatePayload {
  enabled: boolean;
  base_url: string;
  api_key?: string | null;
  clear_api_key?: boolean;
  model: string;
  follow_input_language?: boolean;
  timeout_s?: number;
}

export interface PromptLlmModelsResponse {
  models: string[];
}

export interface PromptLlmTestResponse {
  ok: boolean;
  model: string;
  latency_ms: number;
  message: string;
}

export interface PromptEnhanceVisualItem {
  label: string;
  data_url: string;
}

export interface PromptEnhancePayload {
  prompt: string;
  mode: PromptEnhanceMode;
  language?: "auto" | "zh" | "en";
  feature_id?: FeatureId | null;
  width?: number | null;
  height?: number | null;
  duration_sec?: number | null;
  generate_audio?: boolean | null;
  has_first_frame?: boolean;
  has_last_frame?: boolean;
  has_mask?: boolean;
  ref_image_count?: number;
  ref_video_count?: number;
  ref_audio_count?: number;
  existing_negative_prompt?: string;
  visual_inputs?: PromptEnhanceVisualItem[];
}

export interface PromptEnhanceResponse {
  original_prompt: string;
  enhanced_prompt: string;
  negative_prompt: string;
  used_model: boolean;
  model_name?: string | null;
  scene_id: string;
  scene_label: string;
  skills_used: string[];
  note: string;
}

export interface LogEntry {
  line: number;
  timestamp: string;
  level: string;
  logger_name: string;
  message: string;
  raw: string;
}

export interface LogQueryResponse {
  log_file: string;
  total_lines: number;
  start_line: number;
  end_line: number;
  has_more_before: boolean;
  has_more_after: boolean;
  entries: LogEntry[];
}

export type SmartActionKind =
  | "LOAD_TO_VRAM"
  | "LOAD_TO_OFFLOAD"
  | "PROMOTE_TO_VRAM"
  | "UNLOAD_TO_DISK"
  | "DRAIN_AND_UNLOAD";

interface SmartLoadAction {
  kind: SmartActionKind;
  feature_id: FeatureId;
  feature_name: string;
  component_id: ComponentId;
  from_tier: StorageTier;
  to_tier: StorageTier;
  vram_delta_gb: number;
  ram_delta_gb: number;
  idle_seconds: number | null;
  has_active_jobs: boolean;
  reason: string;
}

interface LoadedFeatureUsage {
  feature_id: FeatureId;
  display_name: string;
  state: FeatureLifecycleState;
  primary_component: ComponentId;
  primary_tier: StorageTier;
  vram_gb: number;
  ram_gb: number;
  pending_jobs: number;
  running_jobs: number;
  last_used_at: string | null;
  idle_seconds: number | null;
  planned_action: SmartActionKind | null;
}

export interface SmartLoadContext {
  quality_preset: QualityPreset;
  video_duration_sec: number;
}

export interface SmartLoadPlan {
  target_feature: FeatureId;
  target_feature_name: string;
  resolved_target_tier: StorageTier;
  already_ready: boolean;
  can_coexist: boolean;
  requires_confirmation: boolean;
  requires_drain_wait: boolean;
  executable: boolean;
  summary: string;
  loaded_features: LoadedFeatureUsage[];
  actions: SmartLoadAction[];
  before_budget: BudgetCalculation;
  after_budget: BudgetCalculation;
  warnings: string[];
}

export interface SmartLoadExecuteResponse {
  feature: FeatureRuntimeInfo;
  plan: SmartLoadPlan;
  async_loading: boolean;
}

export interface MaintenanceDemoteAllResponse {
  demoted_components: ComponentId[];
  skipped_busy_components: ComponentId[];
  message: string;
}

export interface MaintenanceUnloadIdleResponse {
  unloaded_features: FeatureId[];
  released_components: ComponentId[];
  skipped_features: FeatureId[];
  message: string;
}

export interface BudgetExceededDetail {
  message: string;
  vram_required_gb?: number;
  vram_limit_gb?: number;
  ram_required_gb?: number;
  ram_limit_gb?: number;
  suggestions?: string[];
}
