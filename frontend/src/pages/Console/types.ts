import type {
  ActivityEventLevel,
  ActivityPhase,
  ArtifactMeta,
  AssetRecord,
  BatchFl2vaResponse,
  HardwareProfile,
  ImageRecipe,
  JobListResponse,
  JobOwnerSummary,
  JobProgressSnapshot,
  JobStage,
  JobStatus,
  LiveMemoryTelemetry,
  LiveQueueResponse,
  LogEntry,
  ModelResidencyItem,
  ModelResidencyResponse,
  PromptEnhanceVisualItem,
  PromptLlmConfigPublic,
  PromptLlmConfigUpdateRequest,
  QueueEstimateResponse,
  QueueItemView,
  RecipeCatalog,
  ReferenceInputMeta,
  ResidentModelInfo,
  ServerActivitySnapshot,
  SystemStatusResponse,
  TelaWeightPrefetchRequest,
  TelaWeightsStatusResponse,
  VideoRecipe,
} from "@/api/generated/schemas";

// 所有后端 HTTP 契约 DTO 统一由 OpenAPI 生成的 SDK schemas 派生，杜绝前后端类型双轨。
export type {
  ActivityEventLevel,
  ActivityPhase,
  ArtifactMeta,
  AssetRecord,
  BatchFl2vaResponse,
  HardwareProfile,
  ImageRecipe,
  JobListResponse,
  JobOwnerSummary,
  JobProgressSnapshot,
  JobStage,
  JobStatus,
  LiveMemoryTelemetry,
  LiveQueueResponse,
  LogEntry,
  ModelResidencyItem,
  ModelResidencyResponse,
  PromptEnhanceVisualItem,
  PromptLlmConfigPublic,
  QueueEstimateResponse,
  RecipeCatalog,
  ReferenceInputMeta,
  ResidentModelInfo,
  ServerActivitySnapshot,
  SystemStatusResponse,
  TelaWeightsStatusResponse,
  VideoRecipe,
};

export type LiveQueueItem = QueueItemView;
export type PromptLlmConfigUpdatePayload = PromptLlmConfigUpdateRequest;
export type ResidencyTier = ModelResidencyItem["tier"];
export type TelaWeightBundleId = TelaWeightPrefetchRequest["bundle_id"];

// 以下为纯前端工作台 / 本地存储 / UI 展示状态类型
export type QualityPreset = "480p" | "720p" | "1080p" | "1k" | "2k" | "4k";

export type RecipeField =
  | "model"
  | "encoder"
  | "sampler"
  | "attention"
  | "spectral"
  | "decoder"
  | "refiner";

export type VideoCreationMode =
  | "t2v"
  | "fl2va"
  | "ref2va"
  | "remake"
  | "extend"
  | "dub";

export type VideoAudioMode = "auto" | "generate" | "forced" | "none";

export type UpscaleEngineId =
  | "seedvr2_3b"
  | "seedvr2_7b"
  | "relayvsr_x2"
  | "relayvsr_x4";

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

export type WorkbenchTab = "tela" | "image_tela";

export type ArtifactReuseTarget =
  | "ideogram-ref"
  | "ideogram-ref-frame"
  | "image-canvas-inpaint"
  | "video-first-frame"
  | "wan22-i2v"
  | "video-last-frame"
  | "video-ref-image"
  | "video-ref-video"
  | "video-extend"
  | "video-dub";

export type HdRefineTier = "2k" | "4k" | "720p_vae";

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
  native_rgba?: boolean;
  remove_background?: boolean;
  matting_model?: MattingModelId;
  ref_count?: number;
  ref_video_count?: number;
  ref_audio_count?: number;
  has_first_frame?: boolean;
  has_last_frame?: boolean;
  has_canvas?: boolean;
  has_mask?: boolean;
  denoise?: number;
  facefix?: boolean;
  extend_anchor?: "tail" | "head";
  remake_pins?: string | null;
  negative_prompt?: string;
  guidance_scale?: number;
  guidance_scale_2?: number;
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
