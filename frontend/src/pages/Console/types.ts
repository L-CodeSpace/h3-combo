export type EngineMode = "auto" | "cuda" | "mock";

export type HardwareTier =
  | "L4_24G"
  | "A100_40G"
  | "A100_80G"
  | "H100_80G"
  | "CUSTOM_CUDA"
  | "MOCK_DEV";

export type FeatureId = "video_tela" | "image_t2i" | "image_ideogram";

export type QualityPreset = "480p" | "720p" | "1080p" | "1k" | "2k" | "4k";

export type ActivityPhase =
  | "idle"
  | "downloading"
  | "loading"
  | "inferencing"
  | "error";

export type ActivityEventLevel = "info" | "success" | "warning" | "error";

export interface InferenceActivity {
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
  message: string;
  updated_at: string;
}

export interface ActivityEvent {
  event_id: string;
  timestamp: string;
  level: ActivityEventLevel;
  phase: ActivityPhase;
  message: string;
  feature_id: FeatureId | null;
  job_id: string | null;
}

export interface ServerActivitySnapshot {
  overall_phase: ActivityPhase;
  headline: string;
  primary_progress: number | null;
  inference: InferenceActivity | null;
  last_error: string | null;
  recent_events: ActivityEvent[];
  updated_at: string;
}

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
  | "done"
  | "failed"
  | "cancelled";

export interface HardwareProfile {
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
  ram_total_gb?: number;
  ram_used_gb: number;
  ram_cached_gb?: number;
  ram_free_gb?: number;
  ram_available_gb: number;
}

export interface ResidentModelInfo {
  tab: WorkbenchTab;
  model_id: string;
  short_label: string;
  detail_label: string;
  video_mode?: VideoCreationMode | null;
  recipe: Record<string, unknown>;
}

export type ResidencyTier =
  | "vram"
  | "ram"
  | "hybrid"
  | "disk"
  | "not_downloaded";

export interface ModelWeightComponent {
  name: string;
  role: string;
  size_gib: number;
  cached_on_disk: boolean;
  ram_pct: number;
}

export interface ModelResidencyItem {
  id: string;
  name: string;
  short_label: string;
  detail_label: string;
  category: "image" | "video";
  tab: WorkbenchTab;
  video_mode?: VideoCreationMode | null;
  model_id: string;
  tier: ResidencyTier;
  state_label: string;
  is_resident_vram: boolean;
  is_parked_ram: boolean;
  can_prewarm?: boolean;
  can_evict?: boolean;
  parked_ram_gib?: number;
  ram_cached_pct: number;
  disk_only_pct: number;
  ram_cached_gib: number;
  disk_only_gib: number;
  missing_gib: number;
  total_gib: number;
  estimated_switch_seconds: number;
  switch_label: string;
  transition: string;
  recipe: Record<string, unknown>;
  components: ModelWeightComponent[];
}

export interface ModelPrewarmStatus {
  active: boolean;
  source: "auto" | "manual" | null;
  model_id: string | null;
  model_label: string | null;
  current_file: string | null;
  files_done: number;
  files_total: number;
  bytes_done: number;
  bytes_total: number;
  progress: number | null;
  speed_mib_s: number | null;
  message: string;
  last_error: string | null;
}

export interface ModelResidencyResponse {
  page_cache_probe_supported: boolean;
  models_ram_cached_gib?: number;
  parked_pool_count?: number;
  parked_pool_ram_gib?: number;
  prewarm?: ModelPrewarmStatus;
  models: ModelResidencyItem[];
}

export interface QueueSummary {
  tela_resident: boolean;
  tela_parked?: boolean;
  tela_idle_s: number;
  tela_idle_remaining_s: number | null;
  resident_model?: ResidentModelInfo | null;
  total_queued: number;
  running_feature: FeatureId | null;
  queued_by_feature: Partial<Record<FeatureId, number>>;
  estimated_queue_remaining_seconds?: number | null;
}

export interface SystemStatusResponse {
  hardware: HardwareProfile;
  memory: LiveMemoryTelemetry;
  queue: QueueSummary;
  activity?: ServerActivitySnapshot;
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
  generated_at?: number | null;
}

export type ReferenceRole =
  | "first_frame"
  | "last_frame"
  | "image"
  | "video"
  | "audio";

export interface ReferenceInputMeta {
  role: ReferenceRole;
  label: string;
  filename: string;
  original_filename?: string;
  content_type: string;
  size_bytes: number;
  download_url: string;
  thumbnail_url?: string | null;
}

export interface LightboxMediaItem {
  filename: string;
  content_type: string;
  size_bytes: number;
  download_url: string;
  sha256?: string;
  title_label?: string;
  generated_at?: number | null;
}

export type RecipeField =
  | "model"
  | "encoder"
  | "sampler"
  | "attention"
  | "spectral"
  | "decoder"
  | "refiner"
  | "upscaler";

export type VideoRecipe = Record<RecipeField, string>;

export interface ImageRecipe {
  model: "tela-image" | "tela-image-w4a8" | "ideogram-4.6";
  encoder: "text-w4a8" | "text-int8" | "qwen3vl-8b-int8";
  attention: "dense" | "spark";
  spectral: "off" | "on";
  decoder: "ostris" | "h3-image-fp16" | "flux2-vae";
  canvas: "native" | "min-4mp";
  cleanup: "raw" | "flat";
  steps: 6 | 12;
  snapback: "on" | "off";
}

export type VideoCreationMode = "t2v" | "fl2va" | "ref2va" | "remake";

export type VideoAudioMode = "auto" | "generate" | "forced" | "none";

export type UpscaleEngineId =
  | "seedvr2_3b"
  | "seedvr2_7b"
  | "relayvsr_x2"
  | "relayvsr_x4";

export type UpscaleColorFix = "lab" | "wavelet" | "adain" | "off";

export interface RecipeCatalog {
  image_fast: ImageRecipe;
  image_fast_large: ImageRecipe;
  image_quality: ImageRecipe;
  image_balanced: ImageRecipe;
  image_int4_quality?: ImageRecipe;
  image_int4_balanced?: ImageRecipe;
  image_ideogram: ImageRecipe;
  image_spark_min_pixels: number;
  image_fast_large_pixels: number;
  default_tela: VideoRecipe;
  quality_tela: VideoRecipe;
  quality_relay_tela?: VideoRecipe;
  quality_int4_tela?: VideoRecipe;
  balanced_tela: VideoRecipe;
  fast_tela: VideoRecipe;
  anyflow_tela: VideoRecipe;
  ref2va_default: VideoRecipe;
  ref2va_fast?: VideoRecipe;
  ref2va_singularity_v3?: VideoRecipe;
  ref2va_pika: VideoRecipe;
  viggle_swap_default?: VideoRecipe;
  viggle_edit_default?: VideoRecipe;
  choices: VideoRecipe[];
  ref2va_choices: VideoRecipe[];
  viggle_choices?: VideoRecipe[];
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

export type MattingModelId = "ben2" | "birefnet";

export interface InferenceMetrics {
  engine?: string;
  cache_hit?: boolean;
  engine_reused?: boolean;
  resumed_from_park?: boolean;
  session_run?: number;
  spawn_s?: number;
  load_s?: number;
  reconfigure_s?: number;
  elapsed_s?: number;
  total_s?: number;
  tela_peak_gib?: number;
  matting_model?: MattingModelId;
  matting_s?: number;
  matting_provider?: string;
  rife_s?: number;
  rife_provider?: string;
  rife_fps?: number;
  rife_frames?: number;
  upscale_engine?: UpscaleEngineId;
  upscale_scale?: number;
  upscale_s?: number;
  upscale_size?: number[];
  upscale_provider?: string;
  diagnostics?: string[];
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
  created_at: string;
  started_at: string | null;
  started_at_ts?: number | null;
  finished_at: string | null;
  step_duration_s?: number | null;
  eta_seconds?: number | null;
  queue_wait_seconds?: number | null;
  estimated_load_seconds?: number | null;
  missing_weights_gib?: number | null;
  thumbnail_url?: string | null;
  preview_data_url?: string | null;
  artifacts: ArtifactMeta[];
  references?: ReferenceInputMeta[];
  error: string | null;
}

export type WorkbenchTab = "tela" | "image_tela";

export type ArtifactReuseTarget =
  | "ideogram-ref"
  | "ideogram-ref-frame"
  | "video-first-frame"
  | "video-last-frame"
  | "video-ref-image"
  | "video-ref-video";

export type HdRefineTier = "2k" | "4k" | "720p_vae" | "720p_relay";

export type DynamicPromptMode = "random" | "combinatorial";

export interface StoredJobParams {
  tab: WorkbenchTab;
  video_mode?: VideoCreationMode;
  audio_mode?: VideoAudioMode;
  tela_recipe?: VideoRecipe;
  image_recipe?: ImageRecipe;
  width?: number;
  height?: number;
  duration_sec?: number;
  steps?: number | null;
  generate_audio?: boolean;
  match_ref_size?: boolean;
  remove_background?: boolean;
  matting_model?: MattingModelId;
  ref_count?: number;
  ref_video_count?: number;
  ref_audio_count?: number;
  has_first_frame?: boolean;
  has_last_frame?: boolean;
  remake_pins?: string | null;
  seed?: number;
  variation_strength?: number;
  variation_seed?: number;
  quality_preset?: QualityPreset;
  dynamic_prompts?: boolean;
  dynamic_prompt_mode?: DynamicPromptMode;
  dynamic_prompt_template?: string;
}

export interface CachedArtifactSummary {
  filename: string;
  content_type: string;
  size_bytes: number;
  download_url: string;
  generated_at?: number | null;
  thumbnail_data_url?: string;
}

export interface ServerJobFilterParams {
  q?: string;
  job_id?: string;
  modality?: "all" | "image" | "video";
  started_after?: number | null;
  started_before?: number | null;
}

export interface ArtifactSearchItem {
  job_id: string;
  owner_id: string | null;
  feature_id: FeatureId;
  media_type: "image" | "video";
  prompt_preview: string;
  generated_at: number;
  finished_at: number | null;
  filename: string;
  content_type: string;
  size_bytes: number;
  sha256: string;
  download_url: string;
  thumbnail_url: string | null;
}

export interface ArtifactSearchResponse {
  viewer_role: "user" | "admin";
  viewer_user_id: string | null;
  total: number;
  items: ArtifactSearchItem[];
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
  references?: ReferenceInputMeta[];
}

export type JobCacheEntry =
  | { kind: "snapshot"; snapshot: JobProgressSnapshot }
  | { kind: "error"; message: string };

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
  target_model?: string | null;
  video_mode?: VideoCreationMode | null;
  width?: number | null;
  height?: number | null;
  duration_sec?: number | null;
  steps?: number | null;
  generate_audio?: boolean | null;
  audio_mode?: VideoAudioMode | null;
  has_first_frame?: boolean | null;
  has_last_frame?: boolean | null;
  ref_image_count?: number;
  ref_video_count?: number;
  ref_audio_count?: number;
  remove_background?: boolean;
  recipe?: Record<string, unknown> | null;
  existing_negative_prompt?: string;
  visual_inputs?: PromptEnhanceVisualItem[];
}

export interface PromptEnhanceResponse {
  original_prompt: string;
  enhanced_prompt: string;
  negative_prompt: string;
  used_model: boolean;
  model_name: string | null;
  scene_id: string;
  scene_label: string;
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

export type TelaWeightBundleId =
  | "pih3_vae"
  | "pih3_int4"
  | "ref2va"
  | "ref2va_int4"
  | "ref2va_singularity_v3"
  | "viggle_remake_int4"
  | "pih3_dwd"
  | "h3_image"
  | "h3_image_int4"
  | "ideogram_46"
  | "upscaler_seedvr2_3b"
  | "upscaler_seedvr2_7b"
  | "upscaler_relayvsr_x4"
  | "matting_ben2"
  | "matting_birefnet"
  | "rife_v425";

export interface TelaWeightBundleStatus {
  bundle_id: TelaWeightBundleId;
  name: string;
  description: string;
  category: "video" | "image";
  gated: boolean;
  total_files: number;
  cached_files: number;
  total_gib: number;
  cached_gib: number;
  missing_gib: number;
  ready: boolean;
}

export interface TelaWeightsStatusResponse {
  hf_token_configured: boolean;
  downloading: boolean;
  active_bundle_id: string | null;
  message: string;
  progress: number | null;
  last_error: string | null;
  bundles: TelaWeightBundleStatus[];
}

export interface BatchDeleteJobsResponse {
  deleted_ids: string[];
  skipped_running_ids: string[];
  denied_or_missing_ids: string[];
  deleted_count: number;
  message: string;
}

export interface LiveQueueItem {
  job_id: string;
  feature_id: FeatureId;
  display_name: string;
  prompt_preview: string;
  status: JobStatus;
  queue_position: number | null;
  queue_wait_seconds: number | null;
  estimated_load_seconds: number | null;
  eta_seconds: number | null;
  missing_weights_gib: number | null;
  owner_id: string | null;
  is_mine: boolean;
  can_cancel: boolean;
}

export interface LiveQueueResponse {
  estimated_queue_remaining_seconds: number | null;
  running: LiveQueueItem | null;
  queued: LiveQueueItem[];
}

export interface QueueEstimateRequest {
  tab: WorkbenchTab;
  recipe?: Record<string, unknown> | null;
  video_mode?: VideoCreationMode | null;
  width: number;
  height: number;
  duration_sec?: number;
  steps?: number | null;
  count?: number;
  remove_background?: boolean;
  matting_model?: MattingModelId;
}

export interface QueueEstimateResponse {
  will_switch_model: boolean;
  transition: string;
  queue_position: number;
  queue_wait_seconds: number;
  estimated_load_seconds: number;
  estimated_infer_seconds: number;
  eta_seconds: number;
  missing_weights_gib: number | null;
  summary: string;
}

export interface BatchMattingProcessedItem {
  job_id: string;
  source_filename: string;
  transparent_filename: string;
  download_url: string;
  elapsed_s: number;
}

export interface BatchMattingSkippedItem {
  job_id: string;
  reason: string;
}

export interface BatchMattingResponse {
  processed: BatchMattingProcessedItem[];
  skipped: BatchMattingSkippedItem[];
  processed_count: number;
  message: string;
}

export interface BatchFl2vaRequest {
  job_ids: string[];
  prompt: string;
  dynamic_prompts?: boolean;
  dynamic_prompt_mode?: DynamicPromptMode;
  loop_same_frame?: boolean;
  resolution?: "480p" | "720p";
  match_image_aspect?: boolean;
  width?: number | null;
  height?: number | null;
  duration_sec?: number;
  generate_audio?: boolean;
  audio_mode?: VideoAudioMode;
  seed?: number;
  recipe?: VideoRecipe | null;
  use_original_when_transparent?: boolean;
}

export interface BatchFl2vaResponse {
  submitted: JobProgressSnapshot[];
  skipped: BatchMattingSkippedItem[];
  submitted_count: number;
  message: string;
}
