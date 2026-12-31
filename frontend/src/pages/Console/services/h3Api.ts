import { HTTPError, type ResponsePromise } from "ky";
import { apiClient } from "@/api/client";
import * as sdk from "@/api/generated/operations";
import type * as sdkSchemas from "@/api/generated/schemas";
import type {
  AssetRecord,
  BatchDeleteJobsResponse,
  BatchFl2vaRequest,
  BatchFl2vaResponse,
  BatchMattingResponse,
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
  UpscaleColorFix,
  UpscaleEngineId,
  VideoAudioMode,
  VideoCreationMode,
  VideoRecipe,
} from "../types";

export {
  streamJobProgressEvents,
  streamServerActivityEvents,
} from "@/api/generated/operations";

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

async function toApiError(err: unknown): Promise<ApiError> {
  if (err instanceof ApiError) {
    return err;
  }
  if (err instanceof HTTPError) {
    const status = err.response.status;
    let parsed: unknown = err.data;
    if (typeof parsed === "string") {
      try {
        parsed = JSON.parse(parsed);
      } catch {
        parsed = { detail: parsed };
      }
    } else if (parsed === undefined && !err.response.bodyUsed) {
      let raw = "";
      try {
        raw = await err.response.text();
      } catch {
        raw = "";
      }
      if (raw) {
        try {
          parsed = JSON.parse(raw);
        } catch {
          parsed = { detail: raw };
        }
      }
    }
    const detail = isRecord(parsed) ? parsed.detail : undefined;
    return new ApiError(extractDetail(detail, status), status);
  }
  if (err instanceof Error) {
    return new ApiError(err.message, 0);
  }
  return new ApiError("网络请求失败", 0);
}

async function unwrapResponse(
  promise: ResponsePromise<unknown>
): Promise<Response> {
  try {
    return await promise;
  } catch (err) {
    throw await toApiError(err);
  }
}

async function unwrapJson<T>(
  promise: ResponsePromise<unknown>,
  endpointLabel: string
): Promise<T> {
  const resp = await unwrapResponse(promise);
  const text = await resp.text();
  if (!text) {
    return null as T;
  }
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(
      `接口 ${endpointLabel} 返回非 JSON 响应（请检查开发代理或后端路由）`,
      resp.status
    );
  }
}

function toSdkVideoRecipe(recipe: VideoRecipe): sdkSchemas.VideoRecipe {
  return {
    model: recipe.model as sdkSchemas.VideoRecipe["model"],
    encoder: recipe.encoder as sdkSchemas.VideoRecipe["encoder"],
    sampler: recipe.sampler as sdkSchemas.VideoRecipe["sampler"],
    attention: recipe.attention as sdkSchemas.VideoRecipe["attention"],
    spectral: recipe.spectral as sdkSchemas.VideoRecipe["spectral"],
    decoder: recipe.decoder as sdkSchemas.VideoRecipe["decoder"],
    refiner: recipe.refiner as sdkSchemas.VideoRecipe["refiner"],
  };
}

export async function getRecipeCatalog(): Promise<RecipeCatalog> {
  return unwrapJson<RecipeCatalog>(
    sdk.listBenchmarkOptions(),
    "/benchmarks/options"
  );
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
  return unwrapJson<JobProgressSnapshot[]>(
    sdk.submitTelaImages({ body: payload }),
    "/jobs/image/tela"
  );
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
  remake_pins?: string | null;
  steps?: number | null;
  count: number;
  seed: number;
  variation_seed?: number;
  variation_strength?: number;
  dynamic_prompts?: boolean;
  dynamic_prompt_mode?: DynamicPromptMode;
}): Promise<JobProgressSnapshot[]> {
  return unwrapJson<JobProgressSnapshot[]>(
    sdk.submitTelaVideo({
      body: {
        ...payload,
        recipe: toSdkVideoRecipe(payload.recipe),
      },
    }),
    "/jobs/video/tela"
  );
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
  return unwrapJson(
    sdk.releaseTelaSession({ body: { mode } }),
    "/system/tela/release"
  );
}

export async function getSystemStatus(): Promise<SystemStatusResponse> {
  return unwrapJson<SystemStatusResponse>(
    sdk.getSystemStatus(),
    "/system/status"
  );
}

export async function getModelResidency(): Promise<ModelResidencyResponse> {
  return unwrapJson<ModelResidencyResponse>(
    sdk.listModelResidency(),
    "/system/models"
  );
}

export async function prewarmModelToRam(
  modelId: string
): Promise<ModelResidencyResponse> {
  return unwrapJson<ModelResidencyResponse>(
    sdk.prewarmModelToRam({ path: { model_id: modelId } }),
    `/system/models/${modelId}/prewarm`
  );
}

export async function evictParkedModel(
  modelId: string
): Promise<ModelResidencyResponse> {
  return unwrapJson<ModelResidencyResponse>(
    sdk.evictParkedModel({ path: { model_id: modelId } }),
    `/system/models/${modelId}/evict`
  );
}

export async function cancelModelPrewarm(): Promise<ModelResidencyResponse> {
  return unwrapJson<ModelResidencyResponse>(
    sdk.cancelModelPrewarm(),
    "/system/models/prewarm/cancel"
  );
}

export async function fetchLiveQueue(): Promise<LiveQueueResponse> {
  return unwrapJson<LiveQueueResponse>(sdk.getLiveQueue(), "/system/queue");
}

export async function estimateSubmission(
  payload: QueueEstimateRequest
): Promise<QueueEstimateResponse> {
  return unwrapJson<QueueEstimateResponse>(
    sdk.estimateSubmission({ body: payload }),
    "/system/queue/estimate"
  );
}

export async function getTelaWeightsStatus(): Promise<TelaWeightsStatusResponse> {
  return unwrapJson<TelaWeightsStatusResponse>(
    sdk.getTelaWeightsStatus(),
    "/system/weights"
  );
}

export async function prefetchTelaWeights(
  bundleId: TelaWeightBundleId
): Promise<TelaWeightsStatusResponse> {
  return unwrapJson<TelaWeightsStatusResponse>(
    sdk.prefetchTelaWeights({ body: { bundle_id: bundleId } }),
    "/system/weights/prefetch"
  );
}

export async function querySystemLogs(params?: {
  start_line?: number;
  end_line?: number;
  after_line?: number;
  tail?: number;
  level?: string;
  search?: string;
}): Promise<LogQueryResponse> {
  const query: NonNullable<sdk.QuerySystemLogsArgs["query"]> = {};
  if (params?.start_line !== undefined) query.start_line = params.start_line;
  if (params?.end_line !== undefined) query.end_line = params.end_line;
  if (params?.after_line !== undefined) query.after_line = params.after_line;
  if (params?.tail !== undefined) query.tail = params.tail;
  if (params?.level && params.level !== "ALL") query.level = params.level;
  if (params?.search?.trim()) query.search = params.search.trim();
  return unwrapJson<LogQueryResponse>(
    sdk.querySystemLogs({ query }),
    "/system/logs"
  );
}

export async function uploadReferenceAsset(file: File): Promise<AssetRecord> {
  return unwrapJson<AssetRecord>(
    sdk.uploadReferenceAsset({ body: { file } }),
    "/assets/upload"
  );
}

export async function createAssetFromArtifact(
  jobId: string,
  filename: string,
  extractFrame: "none" | "first" | "last" = "none",
  source: "artifact" | "reference" = "artifact"
): Promise<AssetRecord> {
  return unwrapJson<AssetRecord>(
    sdk.createAssetFromArtifact({
      body: {
        job_id: jobId,
        filename,
        source,
        extract_frame: extractFrame,
      },
    }),
    "/assets/from-artifact"
  );
}

const JOB_REF_URL_RE = /^\/jobs\/([^/]+)\/references\/([^/?#]+)$/;

export async function fetchJobReferenceAsFile(
  ref: ReferenceInputMeta
): Promise<File> {
  const matched = JOB_REF_URL_RE.exec(ref.download_url);
  const resp = await unwrapResponse(
    matched?.[1] && matched[2]
      ? sdk.downloadJobReference({
          path: {
            job_id: decodeURIComponent(matched[1]),
            filename: decodeURIComponent(matched[2]),
          },
        })
      : apiClient.get(ref.download_url)
  );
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
  const resp = await unwrapResponse(
    sdk.getReferenceAsset({ path: { asset_id: assetId } })
  );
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
  return unwrapJson<PromptLlmConfigPublic>(
    sdk.getPromptLlmConfig(),
    "/prompts/llm-config"
  );
}

export async function updatePromptLlmConfig(
  payload: PromptLlmConfigUpdatePayload
): Promise<PromptLlmConfigPublic> {
  return unwrapJson<PromptLlmConfigPublic>(
    sdk.updatePromptLlmConfig({ body: payload }),
    "/prompts/llm-config"
  );
}

export async function listPromptLlmModels(params?: {
  base_url?: string;
  api_key?: string;
}): Promise<PromptLlmModelsResponse> {
  return unwrapJson<PromptLlmModelsResponse>(
    sdk.listPromptLlmModels({
      body: {
        base_url: params?.base_url?.trim() || null,
        api_key: params?.api_key?.trim() || null,
      },
    }),
    "/prompts/llm-config/models"
  );
}

export async function testPromptLlmConfig(params?: {
  base_url?: string;
  api_key?: string;
  model?: string;
}): Promise<PromptLlmTestResponse> {
  return unwrapJson<PromptLlmTestResponse>(
    sdk.testPromptLlmConfig({
      body: {
        base_url: params?.base_url?.trim() || null,
        api_key: params?.api_key?.trim() || null,
        model: params?.model?.trim() || null,
      },
    }),
    "/prompts/llm-config/test"
  );
}

export async function enhancePrompt(
  payload: PromptEnhancePayload
): Promise<PromptEnhanceResponse> {
  const { target_model, has_first_frame, has_last_frame, ...rest } = payload;
  const body: sdkSchemas.PromptEnhanceRequest = {
    ...rest,
    ...(typeof target_model === "string" ? { target_model } : {}),
    ...(typeof has_first_frame === "boolean" ? { has_first_frame } : {}),
    ...(typeof has_last_frame === "boolean" ? { has_last_frame } : {}),
  };
  return unwrapJson<PromptEnhanceResponse>(
    sdk.enhancePrompt({ body }),
    "/prompts/enhance"
  );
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
  const query: NonNullable<sdk.ListJobsArgs["query"]> = {};
  if (params?.limit !== undefined) query.limit = params.limit;
  if (params?.offset !== undefined) query.offset = params.offset;
  if (params?.owner_id?.trim()) query.owner_id = params.owner_id.trim();
  if (params?.job_id?.trim()) query.job_id = params.job_id.trim();
  if (params?.modality && params.modality !== "all") {
    query.modality = params.modality;
  }
  if (
    typeof params?.started_after === "number" &&
    Number.isFinite(params.started_after)
  ) {
    query.started_after = String(params.started_after);
  }
  if (
    typeof params?.started_before === "number" &&
    Number.isFinite(params.started_before)
  ) {
    query.started_before = String(params.started_before);
  }
  if (params?.q?.trim()) query.q = params.q.trim();
  return unwrapJson<JobListResponse>(sdk.listJobs({ query }), "/jobs");
}

export async function getJobProgress(
  jobId: string
): Promise<JobProgressSnapshot> {
  return unwrapJson<JobProgressSnapshot>(
    sdk.getJobProgress({ path: { job_id: jobId } }),
    `/jobs/${jobId}`
  );
}

export async function cancelJob(jobId: string): Promise<JobProgressSnapshot> {
  return unwrapJson<JobProgressSnapshot>(
    sdk.cancelJob({ path: { job_id: jobId } }),
    `/jobs/${jobId}/cancel`
  );
}

export async function deleteServerJob(jobId: string): Promise<void> {
  await unwrapResponse(sdk.deleteJob({ path: { job_id: jobId } }));
}

export async function batchDeleteServerJobs(payload: {
  job_ids?: string[] | null;
  owner_id?: string | null;
}): Promise<BatchDeleteJobsResponse> {
  return unwrapJson<BatchDeleteJobsResponse>(
    sdk.batchDeleteJobs({ body: payload }),
    "/jobs/batch-delete"
  );
}

export async function removeArtifactBackground(
  jobId: string,
  filename: string,
  model: MattingModelId = "ben2"
): Promise<JobProgressSnapshot> {
  return unwrapJson<JobProgressSnapshot>(
    sdk.removeArtifactBackground({
      path: { job_id: jobId, filename },
      body: { model },
    }),
    `/jobs/${jobId}/artifacts/${filename}/remove-background`
  );
}

export async function interpolateVideoArtifact(
  jobId: string,
  filename: string,
  factor: 2 = 2
): Promise<JobProgressSnapshot> {
  return unwrapJson<JobProgressSnapshot>(
    sdk.interpolateVideoArtifact({
      path: { job_id: jobId, filename },
      body: { factor },
    }),
    `/jobs/${jobId}/artifacts/${filename}/interpolate`
  );
}

export async function upscaleJobArtifact(
  jobId: string,
  filename: string,
  engine: UpscaleEngineId = "seedvr2_3b",
  colorFix: UpscaleColorFix = "lab"
): Promise<JobProgressSnapshot> {
  return unwrapJson<JobProgressSnapshot>(
    sdk.upscaleJobArtifact({
      path: { job_id: jobId, filename },
      body: { engine, color_fix: colorFix },
    }),
    `/jobs/${jobId}/artifacts/${filename}/upscale`
  );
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
  const resp = await unwrapResponse(
    sdk.batchDownloadJobsZip({
      body: {
        job_ids: jobIds,
        include_transparent_only: includeTransparentOnly,
      },
    })
  );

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
  return unwrapJson<BatchMattingResponse>(
    sdk.batchRemoveBackground({
      body: {
        job_ids: jobIds,
        matting_model: mattingModel,
      },
    }),
    "/jobs/batch-remove-background"
  );
}

export async function submitBatchFl2va(
  payload: BatchFl2vaRequest
): Promise<BatchFl2vaResponse> {
  return unwrapJson<BatchFl2vaResponse>(
    sdk.batchSubmitFl2va({
      body: {
        ...payload,
        recipe: payload.recipe ? toSdkVideoRecipe(payload.recipe) : null,
      },
    }),
    "/jobs/batch-fl2va"
  );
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

/**
 * 消费普通 Ky 请求函数返回的原始 ResponsePromise，按标准 SSE (text/event-stream) 帧格式逐事件回调。
 * 自动享受项目级 Ky beforeRequest 中间件（注入 X-H3-User-Id / X-H3-Admin-Secret）。
 */
async function consumeSseResponse(
  responsePromise: ResponsePromise<unknown>,
  onEvent: (eventName: string, data: string) => void,
  signal: AbortSignal
): Promise<void> {
  const response = await responsePromise;
  if (!response.body) {
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let eventName = "message";
  let dataLines: string[] = [];

  const dispatch = () => {
    if (dataLines.length === 0) {
      eventName = "message";
      return;
    }
    const payload = dataLines.join("\n");
    const name = eventName || "message";
    eventName = "message";
    dataLines = [];
    onEvent(name, payload);
  };

  const processLine = (rawLine: string) => {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (line === "") {
      dispatch();
      return;
    }
    if (line.startsWith(":")) {
      return;
    }
    const colonIdx = line.indexOf(":");
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      eventName = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
  };

  try {
    while (!signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (signal.aborted) break;
        processLine(line);
      }
    }
    if (!signal.aborted) {
      buffer += decoder.decode();
      if (buffer.length > 0) {
        for (const line of buffer.split("\n")) {
          processLine(line);
        }
      }
      dispatch();
    }
  } finally {
    try {
      await reader.cancel();
    } catch {
      // ignore cancel errors on aborted streams
    }
    reader.releaseLock();
  }
}

export function subscribeActivityEvents(
  onUpdate: (snapshot: ServerActivitySnapshot) => void
): () => void {
  let closed = false;
  let controller: AbortController | null = null;
  let reconnectTimer: number | null = null;
  let backoffMs = 1500;

  const close = () => {
    if (closed) return;
    closed = true;
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    controller?.abort();
    controller = null;
  };

  const connect = () => {
    if (closed) return;
    const ac = new AbortController();
    controller = ac;

    const responsePromise = sdk.streamServerActivityEvents({
      signal: ac.signal,
      timeout: false,
      retry: 0,
      headers: { Accept: "text/event-stream" },
    });

    void consumeSseResponse(
      responsePromise,
      (eventName, data) => {
        if (closed) return;
        backoffMs = 1500;
        if (eventName !== "activity" && eventName !== "message") return;
        try {
          const parsed: unknown = JSON.parse(data);
          if (isActivitySnapshot(parsed)) {
            onUpdate(parsed);
          }
        } catch {
          // 忽略异常 SSE 帧
        }
      },
      ac.signal
    )
      .catch(() => {
        // 连接断开后按退避间隔自动重连
      })
      .finally(() => {
        if (controller === ac) {
          controller = null;
        }
        if (!closed) {
          const delay = backoffMs;
          backoffMs = Math.min(backoffMs * 2, 10_000);
          reconnectTimer = window.setTimeout(() => {
            reconnectTimer = null;
            connect();
          }, delay);
        }
      });
  };

  connect();
  return close;
}

export function subscribeJobEvents(
  jobId: string,
  onProgress: (snapshot: JobProgressSnapshot) => void,
  onDone: () => void
): () => void {
  let closed = false;
  const controller = new AbortController();

  const close = () => {
    if (closed) return;
    closed = true;
    controller.abort();
  };

  const responsePromise = sdk.streamJobProgressEvents(
    { path: { job_id: jobId } },
    {
      signal: controller.signal,
      timeout: false,
      retry: 0,
      headers: { Accept: "text/event-stream" },
    }
  );

  void consumeSseResponse(
    responsePromise,
    (eventName, data) => {
      if (closed) return;
      if (eventName !== "progress" && eventName !== "message") return;
      try {
        const parsed: unknown = JSON.parse(data);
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
    },
    controller.signal
  ).catch(() => {
    close();
  });

  return close;
}
