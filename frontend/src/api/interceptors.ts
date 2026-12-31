// 本文件由消费项目拥有，仅在缺失时初始化；请在此配置认证头注入、签名、错误映射与可观测性 Hooks。
// 禁止在 hooks 中静默解包 JSON envelope 的同时保留原始生成的返回类型。
import { HTTPError, type Hooks } from 'ky';
import {
  getAdminSecret,
  getOrInitUserId,
} from '@/pages/Console/services/clientIdentity';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function sanitizeErrorText(status: number, raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return `请求失败（HTTP ${status}）`;
  const lower = trimmed.toLowerCase();
  const looksLikeHtml =
    lower.startsWith('<!doctype') ||
    lower.startsWith('<html') ||
    (lower.includes('<head') && lower.includes('<body'));
  if (looksLikeHtml) {
    if (lower.includes('no interface is running')) {
      return '后端服务已断开或正在重启，请检查 Colab 运行状态后刷新重试';
    }
    if (status === 502 || status === 503 || status === 504) {
      return `反向代理暂时无响应（HTTP ${status}），请稍后重试`;
    }
    if (status === 404) {
      return '后端接口暂不可达（HTTP 404），请确认服务正在运行';
    }
    return `网关返回异常页面（HTTP ${status}），请稍后重试`;
  }
  return trimmed.length > 260 ? `${trimmed.slice(0, 260)}…` : trimmed;
}

function extractDetail(detail: unknown, status: number): string {
  if (typeof detail === 'string' && detail.trim()) {
    return sanitizeErrorText(status, detail);
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (isRecord(first) && typeof first.msg === 'string') {
      return sanitizeErrorText(status, first.msg);
    }
  }
  if (isRecord(detail) && typeof detail.message === 'string') {
    return sanitizeErrorText(status, detail.message);
  }
  return `请求失败（HTTP ${status}）`;
}

function formatHttpErrorMessage(error: HTTPError): string {
  const status = error.response.status;
  let parsed: unknown = error.data;
  if (typeof parsed === 'string') {
    try {
      parsed = JSON.parse(parsed);
    } catch {
      parsed = { detail: parsed };
    }
  }
  const detail = isRecord(parsed) ? parsed.detail : undefined;
  return extractDetail(detail, status);
}

/**
 * 项目自定义 Ky 请求中间件：
 * - beforeRequest：统一为所有经由 SDK（含普通 JSON/Multipart、二进制下载与 SSE 流式请求）发出的请求
 *   自动注入用户身份头 `X-H3-User-Id` 与管理员密钥头 `X-H3-Admin-Secret`。
 * - beforeError：统一解析 FastAPI `detail` 与反代 HTML 网关错误页，写入 `HTTPError.message`。
 */
export const interceptors: Hooks = {
  beforeRequest: [
    async ({ request }) => {
      const userId = await getOrInitUserId();
      if (userId && !request.headers.has('X-H3-User-Id')) {
        request.headers.set('X-H3-User-Id', userId);
      }
      const adminSecret = getAdminSecret();
      if (adminSecret && !request.headers.has('X-H3-Admin-Secret')) {
        request.headers.set('X-H3-Admin-Secret', adminSecret);
      }
    },
  ],
  beforeError: [
    ({ error }) => {
      if (error instanceof HTTPError) {
        error.message = formatHttpErrorMessage(error);
      }
      return error;
    },
  ],
};
