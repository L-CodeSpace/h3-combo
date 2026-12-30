import type {
  AccelerationConfig,
  AccelerationStatusResponse,
  AssetRecord,
  BudgetExceededDetail,
  BudgetSnapshot,
  ComparisonPayload,
  RecipeCatalog,
  ImageRecipe,
  ComponentId,
  ComponentTierResponse,
  DryRunResult,
  FeatureId,
  FeatureRuntimeInfo,
  FeaturesReadinessSnapshot,
  ImageEditPayload,
  ImageGeneratePayload,
  JobListResponse,
  JobProgressSnapshot,
  LogQueryResponse,
  LoraPresetInfo,
  MaintenanceDemoteAllResponse,
  MaintenanceUnloadIdleResponse,
  PrefetchStatus,
  PromptEnhancePayload,
  PromptEnhanceResponse,
  PromptLlmConfigPublic,
  PromptLlmConfigUpdatePayload,
  PromptLlmModelsResponse,
  PromptLlmTestResponse,
  QualityPreset,
  ServerActivitySnapshot,
  SmartLoadExecuteResponse,
  SmartLoadContext,
  SmartLoadPlan,
  StorageTier,
  SystemStatusResponse,
  UnloadResult,
  VideoEditPayload,
  VideoGeneratePayload,
  VideoRecipe,
  VideoUpscalePayload,
} from "../types";
import { getAdminSecret, getOrInitUserId } from "./clientIdentity";

export class ApiError extends Error {
  readonly status: number;
  readonly suggestions: string[];

  constructor(message: string, status: number, suggestions: string[] = []) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.suggestions = suggestions;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function sanitizeErrorText(status: number, raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return `请求失败（HTTP ${status}）`;
  const lower = trimmed.toLowerCase();
  const looksLikeHtml =
    lower.startsWith("<!doctype") ||
    lower.startsWith("<html") ||
    (lower.includes("<head") && lower.includes("<body"));
  if (looksLikeHtml) {
    if (lower.includes("no interface is running")) {
      return "后端服务已断开或正在重启，请检查 Colab 运行状态后刷新重试";
    }
    if (status === 502 || status === 503 || status === 504) {
      return `反向代理暂时无响应（HTTP ${status}），请稍后重试`;
    }
    if (status === 404) {
      return "后端接口暂不可达（HTTP 404），请确认服务正在运行";
    }
    return `网关返回异常页面（HTTP ${status}），请稍后重试`;
  }
  return trimmed.length > 220 ? `${trimmed.slice(0, 220)}…` : trimmed;
}

function parseBudgetDetail(
  detail: unknown,
  status: number
): {
  message: string;
  suggestions: string[];
} {
  if (typeof detail === "string" && detail.trim()) {
    return { message: sanitizeErrorText(status, detail), suggestions: [] };
  }
  if (isRecord(detail)) {
    const typed = detail as Partial<BudgetExceededDetail>;
    const msg =
      typeof typed.message === "string" && typed.message.trim()
        ? sanitizeErrorText(status, typed.message)
        : sanitizeErrorText(status, JSON.stringify(detail));
    const suggestions = Array.isArray(typed.suggestions)
      ? typed.suggestions.filter((s): s is string => typeof s === "string")
      : [];
    return { message: msg, suggestions };
  }
  return { message: `请求失败（HTTP ${status}）`, suggestions: [] };
}

async function apiRequest<T>(
  url: string,
  init?: RequestInit
): Promise<{ status: number; data: T }> {
  const headers = new Headers(init?.headers);
  const userId = await getOrInitUserId();
  if (userId && !headers.has("X-H3-User-Id")) {
    headers.set("X-H3-User-Id", userId);
  }
  const adminSecret = getAdminSecret();
  if (adminSecret && !headers.has("X-H3-Admin-Secret")) {
    headers.set("X-H3-Admin-Secret", adminSecret);
  }

  const resp = await fetch(url, { ...init, headers });
  const text = await resp.text();
  let parsed: unknown = null;
  let parseFailed = false;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parseFailed = true;
      parsed = { detail: text };
    }
  }

  if (!resp.ok) {
    const detail = isRecord(parsed) ? parsed.detail : undefined;
    const { message, suggestions } = parseBudgetDetail(detail, resp.status);
    throw new ApiError(
      message || `HTTP ${resp.status}`,
      resp.status,
      suggestions
    );
  }

  if (parseFailed) {
    throw new ApiError(
      `接口 ${url} 返回非 JSON 响应（请检查开发代理或后端路由）`,
      resp.status
    );
  }

  return { status: resp.status, data: parsed as T };
}

export async function getRecipeCatalog(): Promise<RecipeCatalog> {
  return (await apiRequest<RecipeCatalog>("/benchmarks/options")).data;
}

export async function submitTelaImages(payload: {
  prompt: string;
  variation_seed?: number;
  variation_strength?: number;
  width: number;
  height: number;
  seed: number;
  count: number;
  recipe: ImageRecipe;
}): Promise<JobProgressSnapshot[]> {
  return (await apiRequest<JobProgressSnapshot[]>("/jobs/image/tela", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })).data;
}

export async function submitTelaVideo(payload: {
  prompt: string;
  variation_seed?: number;
  variation_strength?: number;
  seed: number;
  recipe: VideoRecipe;
  resolution: ComparisonPayload["resolution"];
}): Promise<JobProgressSnapshot> {
  return (await apiRequest<JobProgressSnapshot>("/jobs/video/tela", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })).data;
}

export async function releaseTela() {
  return (await apiRequest<{ released: boolean }>("/models/tela/unload", { method: "POST" })).data;
}

export async function submitComparison(payload: ComparisonPayload): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>("/jobs/benchmark", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile: "custom", ...payload }),
  });
  return data;
}

export async function getSystemStatus(): Promise<SystemStatusResponse> {
  const { data } = await apiRequest<SystemStatusResponse>("/system/status");
  return data;
}

export async function querySystemLogs(params?: {
  start_line?: number;
  end_line?: number;
  after_line?: number;
  tail?: number;
  level?: string;
  search?: string;
}): Promise<LogQueryResponse> {
  const qs = new URLSearchParams();
  if (params?.start_line !== undefined) {
    qs.set("start_line", String(params.start_line));
  }
  if (params?.end_line !== undefined) {
    qs.set("end_line", String(params.end_line));
  }
  if (params?.after_line !== undefined) {
    qs.set("after_line", String(params.after_line));
  }
  if (params?.tail !== undefined) {
    qs.set("tail", String(params.tail));
  }
  if (params?.level && params.level !== "ALL") {
    qs.set("level", params.level);
  }
  if (params?.search?.trim()) {
    qs.set("search", params.search.trim());
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const { data } = await apiRequest<LogQueryResponse>(`/system/logs${suffix}`);
  return data;
}

export async function getModelsBudget(): Promise<BudgetSnapshot> {
  const { data } = await apiRequest<BudgetSnapshot>("/models/budget");
  return data;
}

export async function getModelsReadiness(): Promise<FeaturesReadinessSnapshot> {
  const { data } = await apiRequest<FeaturesReadinessSnapshot>(
    "/models/readiness"
  );
  return data;
}

export async function prefetchFeatureWeights(
  featureId: FeatureId
): Promise<{ status: number; data: PrefetchStatus }> {
  return apiRequest<PrefetchStatus>(
    `/models/features/${encodeURIComponent(featureId)}/prefetch`,
    { method: "POST" }
  );
}

export async function updateQualityContext(
  qualityPreset: QualityPreset,
  videoDurationSec: number
): Promise<BudgetSnapshot> {
  const { data } = await apiRequest<BudgetSnapshot>("/models/budget/quality", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      quality_preset: qualityPreset,
      video_duration_sec: videoDurationSec,
    }),
  });
  return data;
}

export async function dryRunModelLoad(
  featureId: FeatureId,
  targetTier: StorageTier
): Promise<DryRunResult> {
  const { data } = await apiRequest<DryRunResult>("/models/budget/dry-run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      feature_id: featureId,
      target_tier: targetTier,
    }),
  });
  return data;
}

export async function planSmartModelLoad(
  featureId: FeatureId,
  context?: SmartLoadContext
): Promise<SmartLoadPlan> {
  const { data } = await apiRequest<SmartLoadPlan>("/models/smart-load/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ feature_id: featureId, ...context }),
  });
  return data;
}

export async function executeSmartModelLoad(
  featureId: FeatureId,
  context?: SmartLoadContext
): Promise<{ status: number; data: SmartLoadExecuteResponse }> {
  return apiRequest<SmartLoadExecuteResponse>("/models/smart-load/execute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ feature_id: featureId, ...context }),
  });
}

export async function loadFeature(
  featureId: FeatureId,
  targetTier: StorageTier
): Promise<{ status: number; data: FeatureRuntimeInfo }> {
  return apiRequest<FeatureRuntimeInfo>(
    `/models/features/${encodeURIComponent(featureId)}/load`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_tier: targetTier }),
    }
  );
}

export async function unloadFeature(
  featureId: FeatureId,
  releasePinned = false
): Promise<{ status: number; data: UnloadResult }> {
  return apiRequest<UnloadResult>(
    `/models/features/${encodeURIComponent(featureId)}/unload`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ release_pinned: releasePinned }),
    }
  );
}

export async function demoteAllIdleVramToRam(): Promise<MaintenanceDemoteAllResponse> {
  const { data } = await apiRequest<MaintenanceDemoteAllResponse>(
    "/models/maintenance/demote-all-vram",
    { method: "POST" }
  );
  return data;
}

export async function unloadAllIdleFeatures(
  releasePinned = false
): Promise<MaintenanceUnloadIdleResponse> {
  const { data } = await apiRequest<MaintenanceUnloadIdleResponse>(
    "/models/maintenance/unload-idle",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ release_pinned: releasePinned }),
    }
  );
  return data;
}

export async function setComponentTier(
  componentId: ComponentId,
  targetTier: StorageTier
): Promise<ComponentTierResponse> {
  const { data } = await apiRequest<ComponentTierResponse>(
    `/models/components/${encodeURIComponent(componentId)}/tier`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_tier: targetTier }),
    }
  );
  return data;
}

export async function getAccelerationConfig(): Promise<AccelerationStatusResponse> {
  const { data } = await apiRequest<AccelerationStatusResponse>(
    "/acceleration"
  );
  return data;
}

export async function updateAccelerationConfig(
  config: AccelerationConfig
): Promise<AccelerationStatusResponse> {
  const { data } = await apiRequest<AccelerationStatusResponse>(
    "/acceleration",
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }
  );
  return data;
}

export async function uploadReferenceAsset(file: File): Promise<AssetRecord> {
  const fd = new FormData();
  fd.append("file", file);
  const { data } = await apiRequest<AssetRecord>("/assets/upload", {
    method: "POST",
    body: fd,
  });
  return data;
}

export async function uploadLoraFile(file: File): Promise<AssetRecord> {
  const fd = new FormData();
  fd.append("file", file);
  const { data } = await apiRequest<AssetRecord>("/assets/upload-lora", {
    method: "POST",
    body: fd,
  });
  return data;
}

export async function getLoraPresets(): Promise<LoraPresetInfo[]> {
  const { data } = await apiRequest<LoraPresetInfo[]>("/loras/presets");
  return data;
}

export async function createAssetFromArtifact(
  jobId: string,
  filename: string,
  extractFrame: "none" | "first" | "last" = "none"
): Promise<AssetRecord> {
  const { data } = await apiRequest<AssetRecord>("/assets/from-artifact", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      job_id: jobId,
      filename,
      extract_frame: extractFrame,
    }),
  });
  return data;
}

export async function getPromptLlmConfig(): Promise<PromptLlmConfigPublic> {
  const { data } = await apiRequest<PromptLlmConfigPublic>(
    "/prompts/llm-config"
  );
  return data;
}

export async function updatePromptLlmConfig(
  payload: PromptLlmConfigUpdatePayload
): Promise<PromptLlmConfigPublic> {
  const { data } = await apiRequest<PromptLlmConfigPublic>(
    "/prompts/llm-config",
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function listPromptLlmModels(params?: {
  base_url?: string;
  api_key?: string;
}): Promise<PromptLlmModelsResponse> {
  const { data } = await apiRequest<PromptLlmModelsResponse>(
    "/prompts/llm-config/models",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        base_url: params?.base_url?.trim() || null,
        api_key: params?.api_key?.trim() || null,
      }),
    }
  );
  return data;
}

export async function testPromptLlmConfig(params?: {
  base_url?: string;
  api_key?: string;
  model?: string;
}): Promise<PromptLlmTestResponse> {
  const { data } = await apiRequest<PromptLlmTestResponse>(
    "/prompts/llm-config/test",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        base_url: params?.base_url?.trim() || null,
        api_key: params?.api_key?.trim() || null,
        model: params?.model?.trim() || null,
      }),
    }
  );
  return data;
}

export async function enhancePrompt(
  payload: PromptEnhancePayload
): Promise<PromptEnhanceResponse> {
  const { data } = await apiRequest<PromptEnhanceResponse>("/prompts/enhance", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return data;
}

export async function submitImageGenerate(
  payload: ImageGeneratePayload
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>(
    "/jobs/image/generate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function submitImageEdit(
  payload: ImageEditPayload
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>("/jobs/image/edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return data;
}

export async function submitVideoGenerate(
  payload: VideoGeneratePayload
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>(
    "/jobs/video/generate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function submitVideoEdit(
  payload: VideoEditPayload
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>("/jobs/video/edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return data;
}

export async function submitVideoUpscale(
  payload: VideoUpscalePayload
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>(
    "/jobs/video/upscale",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function listServerJobs(params?: {
  limit?: number;
  offset?: number;
  owner_id?: string | null;
  modality?: "all" | "image" | "video";
}): Promise<JobListResponse> {
  const qs = new URLSearchParams();
  if (params?.limit !== undefined) {
    qs.set("limit", String(params.limit));
  }
  if (params?.offset !== undefined) {
    qs.set("offset", String(params.offset));
  }
  if (params?.owner_id && params.owner_id.trim()) {
    qs.set("owner_id", params.owner_id.trim());
  }
  if (params?.modality && params.modality !== "all") {
    qs.set("modality", params.modality);
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const { data } = await apiRequest<JobListResponse>(`/jobs${suffix}`);
  return data;
}

export async function getJobProgress(
  jobId: string
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>(
    `/jobs/${encodeURIComponent(jobId)}`
  );
  return data;
}

export async function cancelJob(jobId: string): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>(
    `/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" }
  );
  return data;
}

function isJobProgressSnapshot(value: unknown): value is JobProgressSnapshot {
  return (
    isRecord(value) &&
    typeof value.job_id === "string" &&
    typeof value.status === "string" &&
    typeof value.stage === "string"
  );
}

function isActivitySnapshot(value: unknown): value is ServerActivitySnapshot {
  return (
    isRecord(value) &&
    typeof value.overall_phase === "string" &&
    typeof value.headline === "string" &&
    Array.isArray(value.recent_events)
  );
}

export function subscribeActivityEvents(
  onUpdate: (snapshot: ServerActivitySnapshot) => void
): () => void {
  const es = new EventSource("/system/activity/events");
  let closed = false;

  const close = () => {
    if (closed) return;
    closed = true;
    es.close();
  };

  es.addEventListener("activity", (evt) => {
    if (!(evt instanceof MessageEvent) || typeof evt.data !== "string") return;
    try {
      const parsed: unknown = JSON.parse(evt.data);
      if (isActivitySnapshot(parsed)) {
        onUpdate(parsed);
      }
    } catch {
      // 忽略异常 SSE 帧
    }
  });

  return close;
}

export function subscribeJobEvents(
  jobId: string,
  onProgress: (snapshot: JobProgressSnapshot) => void,
  onDone: () => void
): () => void {
  const es = new EventSource(`/jobs/${encodeURIComponent(jobId)}/events`);
  let closed = false;

  const close = () => {
    if (closed) return;
    closed = true;
    es.close();
  };

  es.addEventListener("progress", (evt) => {
    if (!(evt instanceof MessageEvent) || typeof evt.data !== "string") return;
    try {
      const parsed: unknown = JSON.parse(evt.data);
      if (!isJobProgressSnapshot(parsed)) return;
      onProgress(parsed);
      if (
        parsed.status === "completed" ||
        parsed.status === "failed" ||
        parsed.status === "cancelled"
      ) {
        close();
        onDone();
      }
    } catch {
      // 忽略异常 SSE 帧
    }
  });

  es.onerror = () => {
    close();
  };

  return close;
}
