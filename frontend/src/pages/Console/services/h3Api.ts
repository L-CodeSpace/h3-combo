import type {
  ArtifactSearchResponse,
  AssetRecord,
  BatchDeleteJobsResponse,
  BatchFl2vaRequest,
  BatchFl2vaResponse,
  BatchMattingResponse,
  ComparisonPayload,
  DynamicPromptMode,
  ImageRecipe,
  JobListResponse,
  JobProgressSnapshot,
  LiveQueueResponse,
  LogQueryResponse,
  MattingModelId,
  ModelResidencyResponse,
  PromptEnhancePayload,
  PromptEnhanceResponse,
  PromptLlmConfigPublic,
  PromptLlmConfigUpdatePayload,
  PromptLlmModelsResponse,
  PromptLlmTestResponse,
  QueueEstimateRequest,
  QueueEstimateResponse,
  RecipeCatalog,
  ReferenceInputMeta,
  ServerActivitySnapshot,
  SystemStatusResponse,
  TelaWeightBundleId,
  TelaWeightsStatusResponse,
  VideoAudioMode,
  VideoCreationMode,
  VideoRecipe,
} from "../types";
import { getAdminSecret, getOrInitUserId } from "./clientIdentity";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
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
  return trimmed.length > 260 ? `${trimmed.slice(0, 260)}…` : trimmed;
}

function extractDetail(detail: unknown, status: number): string {
  if (typeof detail === "string" && detail.trim()) {
    return sanitizeErrorText(status, detail);
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (isRecord(first) && typeof first.msg === "string") {
      return sanitizeErrorText(status, first.msg);
    }
  }
  if (isRecord(detail) && typeof detail.message === "string") {
    return sanitizeErrorText(status, detail.message);
  }
  return `请求失败（HTTP ${status}）`;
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
    throw new ApiError(extractDetail(detail, resp.status), resp.status);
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
  width: number;
  height: number;
  count: number;
  steps?: number | null;
  reference_asset_ids?: string[];
  match_ref_size?: boolean;
  remove_background?: boolean;
  matting_model?: MattingModelId;
  seed: number;
  variation_seed?: number;
  variation_strength?: number;
  dynamic_prompts?: boolean;
  dynamic_prompt_mode?: DynamicPromptMode;
  recipe: ImageRecipe;
}): Promise<JobProgressSnapshot[]> {
  return (
    await apiRequest<JobProgressSnapshot[]>("/jobs/image/tela", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  ).data;
}

export async function submitTelaVideo(payload: {
  prompt: string;
  mode?: VideoCreationMode;
  recipe: VideoRecipe;
  width: number;
  height: number;
  duration_sec: number;
  generate_audio: boolean;
  audio_mode?: VideoAudioMode;
  first_frame_asset_id?: string | null;
  last_frame_asset_id?: string | null;
  reference_image_asset_ids?: string[];
  reference_video_asset_ids?: string[];
  reference_audio_asset_ids?: string[];
  steps?: number | null;
  count: number;
  seed: number;
  variation_seed?: number;
  variation_strength?: number;
  dynamic_prompts?: boolean;
  dynamic_prompt_mode?: DynamicPromptMode;
}): Promise<JobProgressSnapshot[]> {
  return (
    await apiRequest<JobProgressSnapshot[]>("/jobs/video/tela", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  ).data;
}

export async function releaseTela(
  mode: "vram" | "full" = "vram"
): Promise<{
  released: boolean;
  parked: boolean;
  mode: "vram" | "full";
  unload_s: number;
  message: string;
}> {
  return (
    await apiRequest<{
      released: boolean;
      parked: boolean;
      mode: "vram" | "full";
      unload_s: number;
      message: string;
    }>("/system/tela/release", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    })
  ).data;
}

export async function submitComparison(
  payload: ComparisonPayload
): Promise<JobProgressSnapshot> {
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

export async function getModelResidency(): Promise<ModelResidencyResponse> {
  const { data } = await apiRequest<ModelResidencyResponse>("/system/models");
  return data;
}

export async function prewarmModelToRam(
  modelId: string
): Promise<ModelResidencyResponse> {
  const { data } = await apiRequest<ModelResidencyResponse>(
    `/system/models/${encodeURIComponent(modelId)}/prewarm`,
    { method: "POST" }
  );
  return data;
}

export async function cancelModelPrewarm(): Promise<ModelResidencyResponse> {
  const { data } = await apiRequest<ModelResidencyResponse>(
    "/system/models/prewarm/cancel",
    { method: "POST" }
  );
  return data;
}

export async function fetchLiveQueue(): Promise<LiveQueueResponse> {
  const { data } = await apiRequest<LiveQueueResponse>("/system/queue");
  return data;
}

export async function estimateSubmission(
  payload: QueueEstimateRequest
): Promise<QueueEstimateResponse> {
  const { data } = await apiRequest<QueueEstimateResponse>(
    "/system/queue/estimate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function getTelaWeightsStatus(): Promise<TelaWeightsStatusResponse> {
  const { data } = await apiRequest<TelaWeightsStatusResponse>("/system/weights");
  return data;
}

export async function prefetchTelaWeights(
  bundleId: TelaWeightBundleId
): Promise<TelaWeightsStatusResponse> {
  const { data } = await apiRequest<TelaWeightsStatusResponse>(
    "/system/weights/prefetch",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ bundle_id: bundleId }),
    }
  );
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

export async function uploadReferenceAsset(file: File): Promise<AssetRecord> {
  const fd = new FormData();
  fd.append("file", file);
  const { data } = await apiRequest<AssetRecord>("/assets/upload", {
    method: "POST",
    body: fd,
  });
  return data;
}

export async function createAssetFromArtifact(
  jobId: string,
  filename: string,
  extractFrame: "none" | "first" | "last" = "none",
  source: "artifact" | "reference" = "artifact"
): Promise<AssetRecord> {
  const { data } = await apiRequest<AssetRecord>("/assets/from-artifact", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      job_id: jobId,
      filename,
      source,
      extract_frame: extractFrame,
    }),
  });
  return data;
}

export async function fetchJobReferenceAsFile(
  ref: ReferenceInputMeta
): Promise<File> {
  const headers = new Headers();
  const userId = await getOrInitUserId();
  if (userId) {
    headers.set("X-H3-User-Id", userId);
  }
  const adminSecret = getAdminSecret();
  if (adminSecret) {
    headers.set("X-H3-Admin-Secret", adminSecret);
  }
  const resp = await fetch(ref.download_url, { headers });
  if (!resp.ok) {
    throw new Error(`获取参考素材失败 (${resp.status})`);
  }
  const blob = await resp.blob();
  const displayName = ref.original_filename?.trim() || ref.filename;
  const mime =
    ref.content_type ||
    blob.type ||
    resp.headers.get("content-type") ||
    "application/octet-stream";
  return new File([blob], displayName, { type: mime });
}

export async function fetchAssetAsFile(
  assetId: string,
  filename: string,
  contentType?: string
): Promise<File> {
  const headers = new Headers();
  const userId = await getOrInitUserId();
  if (userId) {
    headers.set("X-H3-User-Id", userId);
  }
  const adminSecret = getAdminSecret();
  if (adminSecret) {
    headers.set("X-H3-Admin-Secret", adminSecret);
  }
  const resp = await fetch(`/assets/${encodeURIComponent(assetId)}`, {
    headers,
  });
  if (!resp.ok) {
    const raw = await resp.text();
    throw new ApiError(sanitizeErrorText(resp.status, raw), resp.status);
  }
  const blob = await resp.blob();
  const resolvedType =
    contentType?.trim() ||
    (blob.type && blob.type !== "application/octet-stream" ? blob.type : "") ||
    "image/png";
  return new File([blob], filename || `${assetId}.png`, {
    type: resolvedType,
  });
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

export async function listServerJobs(params?: {
  limit?: number;
  offset?: number;
  owner_id?: string | null;
  job_id?: string | null;
  modality?: "all" | "image" | "video";
  started_after?: number | null;
  started_before?: number | null;
  q?: string | null;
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
  if (params?.job_id && params.job_id.trim()) {
    qs.set("job_id", params.job_id.trim());
  }
  if (params?.modality && params.modality !== "all") {
    qs.set("modality", params.modality);
  }
  if (
    typeof params?.started_after === "number" &&
    Number.isFinite(params.started_after)
  ) {
    qs.set("started_after", String(params.started_after));
  }
  if (
    typeof params?.started_before === "number" &&
    Number.isFinite(params.started_before)
  ) {
    qs.set("started_before", String(params.started_before));
  }
  if (params?.q && params.q.trim()) {
    qs.set("q", params.q.trim());
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const { data } = await apiRequest<JobListResponse>(`/jobs${suffix}`);
  return data;
}

export async function searchServerArtifacts(params?: {
  limit?: number;
  offset?: number;
  job_id?: string | null;
  media_type?: "all" | "image" | "video";
  started_after?: number | null;
  started_before?: number | null;
  owner_id?: string | null;
  q?: string | null;
}): Promise<ArtifactSearchResponse> {
  const qs = new URLSearchParams();
  if (params?.limit !== undefined) qs.set("limit", String(params.limit));
  if (params?.offset !== undefined) qs.set("offset", String(params.offset));
  if (params?.job_id && params.job_id.trim()) {
    qs.set("job_id", params.job_id.trim());
  }
  if (params?.media_type && params.media_type !== "all") {
    qs.set("media_type", params.media_type);
  }
  if (
    typeof params?.started_after === "number" &&
    Number.isFinite(params.started_after)
  ) {
    qs.set("started_after", String(params.started_after));
  }
  if (
    typeof params?.started_before === "number" &&
    Number.isFinite(params.started_before)
  ) {
    qs.set("started_before", String(params.started_before));
  }
  if (params?.owner_id && params.owner_id.trim()) {
    qs.set("owner_id", params.owner_id.trim());
  }
  if (params?.q && params.q.trim()) {
    qs.set("q", params.q.trim());
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const { data } = await apiRequest<ArtifactSearchResponse>(
    `/artifacts${suffix}`
  );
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

export async function deleteServerJob(jobId: string): Promise<void> {
  await apiRequest<null>(`/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
}

export async function batchDeleteServerJobs(payload: {
  job_ids?: string[] | null;
  owner_id?: string | null;
}): Promise<BatchDeleteJobsResponse> {
  const { data } = await apiRequest<BatchDeleteJobsResponse>(
    "/jobs/batch-delete",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function removeArtifactBackground(
  jobId: string,
  filename: string,
  model: MattingModelId = "ben2"
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>(
    `/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(filename)}/remove-background`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    }
  );
  return data;
}

export async function interpolateVideoArtifact(
  jobId: string,
  filename: string,
  factor: 2 = 2
): Promise<JobProgressSnapshot> {
  const { data } = await apiRequest<JobProgressSnapshot>(
    `/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(filename)}/interpolate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ factor }),
    }
  );
  return data;
}

function parseContentDispositionFilename(
  header: string | null
): string | null {
  if (!header) return null;
  const utf8Match = header.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8Match?.[1]) {
    try {
      return decodeURIComponent(utf8Match[1].trim());
    } catch {
      // fall through
    }
  }
  const plainMatch = header.match(/filename="?([^";]+)"?/i);
  return plainMatch?.[1]?.trim() || null;
}

export async function downloadBatchZip(
  jobIds: string[],
  includeTransparentOnly = false
): Promise<{ filename: string; sizeBytes: number }> {
  const headers = new Headers({ "Content-Type": "application/json" });
  const userId = await getOrInitUserId();
  if (userId) {
    headers.set("X-H3-User-Id", userId);
  }
  const adminSecret = getAdminSecret();
  if (adminSecret) {
    headers.set("X-H3-Admin-Secret", adminSecret);
  }

  const resp = await fetch("/jobs/batch-zip", {
    method: "POST",
    headers,
    body: JSON.stringify({
      job_ids: jobIds,
      include_transparent_only: includeTransparentOnly,
    }),
  });

  if (!resp.ok) {
    const raw = await resp.text();
    let parsed: unknown = null;
    try {
      parsed = JSON.parse(raw);
    } catch {
      parsed = { detail: raw };
    }
    const detail = isRecord(parsed) ? parsed.detail : undefined;
    throw new ApiError(extractDetail(detail, resp.status), resp.status);
  }

  const blob = await resp.blob();
  const fallbackName = `h3-batch-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.zip`;
  const filename =
    parseContentDispositionFilename(resp.headers.get("content-disposition")) ??
    fallbackName;

  const objectUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = filename;
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    link.remove();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
  }

  return { filename, sizeBytes: blob.size };
}

export async function batchRemoveBackground(
  jobIds: string[],
  mattingModel: MattingModelId = "ben2"
): Promise<BatchMattingResponse> {
  const { data } = await apiRequest<BatchMattingResponse>(
    "/jobs/batch-remove-background",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job_ids: jobIds,
        matting_model: mattingModel,
      }),
    }
  );
  return data;
}

export async function submitBatchFl2va(
  payload: BatchFl2vaRequest
): Promise<BatchFl2vaResponse> {
  const { data } = await apiRequest<BatchFl2vaResponse>("/jobs/batch-fl2va", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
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
