// 本文件由消费项目拥有，仅在缺失时初始化；请在此配置认证头注入、签名、错误映射与可观测性 Hooks。
// 禁止在 hooks 中静默解包 JSON envelope 的同时保留原始生成的返回类型。
import type { Hooks } from 'ky';
import {
  getAdminSecret,
  getOrInitUserId,
} from '@/pages/Console/services/clientIdentity';

/**
 * 项目自定义 Ky 请求中间件：
 * 统一为所有经由 SDK（含普通 JSON/Multipart、二进制下载与 SSE 流式请求）发出的请求
 * 自动注入用户身份头 `X-H3-User-Id` 与管理员密钥头 `X-H3-Admin-Secret`。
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
};
