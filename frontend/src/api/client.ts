// 本文件由消费项目拥有，生成器仅在文件缺失时初始化一次，重新生成不会覆盖。
// 在此维护共享的 apiConfig、全局服务器地址/变量以及基于 Ky 的 HTTP 客户端实例。
import ky from 'ky';
import { interceptors } from './interceptors';

/** API 客户端运行期地址与多服务器变量配置。 */
export interface ApiConfig {
  /** 可选全局端点覆盖（会统一替换所有服务器）；多服务器场景建议优先使用 serverUrls。 */
  baseUrl?: string;
  /** OpenAPI 服务器模板变量（如 token、env）。 */
  serverVariables: Record<string, string>;
  /** 按服务器名称（OpenAPI 3.2 name）或完整模板 URL 分别覆盖基础地址。 */
  serverUrls: Record<string, string>;
}

export const apiConfig: ApiConfig = {
  serverVariables: {},
  serverUrls: {},
};

/**
 * 供生成请求运行时调用的共享 Ky 实例；认证、重试与拦截逻辑位于 interceptors。
 * 长耗时同步 GPU/后处理接口与 SSE 流式连接需要持久连接，默认不设硬超时（可按单次请求覆盖）。
 */
export const apiClient = ky.create({
  retry: 0,
  timeout: false,
  hooks: interceptors,
});
