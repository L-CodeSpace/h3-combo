import type { ResponsePromise } from "ky";
import { apiClient } from "@/api/client";
import {
  batchDownloadJobsZip,
  downloadJobReference,
  getReferenceAsset,
  streamJobProgressEvents,
  streamServerActivityEvents,
} from "@/api/generated/operations";
import type {
  JobProgressSnapshot,
  ReferenceInputMeta,
  ServerActivitySnapshot,
} from "../types";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

const JOB_REF_URL_RE = /^\/jobs\/([^/]+)\/references\/([^/?#]+)$/;

export async function fetchJobReferenceAsFile(
  ref: ReferenceInputMeta
): Promise<File> {
  const matched = JOB_REF_URL_RE.exec(ref.download_url);
  const resp = await (matched?.[1] && matched[2]
    ? downloadJobReference({
        path: {
          job_id: decodeURIComponent(matched[1]),
          filename: decodeURIComponent(matched[2]),
        },
      })
    : apiClient.get(ref.download_url));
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
  const resp = await getReferenceAsset({ path: { asset_id: assetId } });
  const blob = await resp.blob();
  const resolvedType =
    contentType?.trim() ||
    (blob.type && blob.type !== "application/octet-stream" ? blob.type : "") ||
    "image/png";
  return new File([blob], filename || `${assetId}.png`, {
    type: resolvedType,
  });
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
  const resp = await batchDownloadJobsZip({
    body: {
      job_ids: jobIds,
      include_transparent_only: includeTransparentOnly,
    },
  });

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
 * 自动享受项目级 Ky beforeRequest / beforeError 中间件（注入 X-H3-User-Id / X-H3-Admin-Secret）。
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

    const responsePromise = streamServerActivityEvents({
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

  const responsePromise = streamJobProgressEvents(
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
