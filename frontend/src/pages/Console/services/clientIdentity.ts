export const USER_ID_STORAGE_KEY = "h3_combo_user_id";
export const ADMIN_SECRET_STORAGE_KEY = "h3_combo_admin_secret";

const VALID_USER_ID_RE = /^[A-Za-z0-9_-]{6,64}$/;

let cachedUserId: string | null = null;
let initPromise: Promise<string> | null = null;

function readStorageItem(key: string): string | null {
  try {
    const val = window.localStorage.getItem(key);
    return typeof val === "string" && val.trim() ? val.trim() : null;
  } catch {
    return null;
  }
}

function writeStorageItem(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // 隐私模式或存储受限时降级为当前会话内存态
  }
}

function readValidStoredUserId(): string | null {
  const raw = readStorageItem(USER_ID_STORAGE_KEY);
  if (raw && VALID_USER_ID_RE.test(raw)) {
    return raw;
  }
  return null;
}

function collectWebglFingerprint(): string {
  try {
    const canvas = document.createElement("canvas");
    const gl =
      canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
    if (!gl || !("getParameter" in gl)) return "";
    const webgl = gl as WebGLRenderingContext;
    const ext = webgl.getExtension("WEBGL_debug_renderer_info");
    if (ext) {
      const vendor = String(
        webgl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? ""
      );
      const renderer = String(
        webgl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? ""
      );
      return `${vendor}|${renderer}`;
    }
    return String(webgl.getParameter(webgl.RENDERER) ?? "");
  } catch {
    return "";
  }
}

function collectCanvasFingerprint(): string {
  try {
    const canvas = document.createElement("canvas");
    canvas.width = 220;
    canvas.height = 48;
    const ctx = canvas.getContext("2d");
    if (!ctx) return "";
    ctx.textBaseline = "top";
    ctx.font = "14px 'Arial', 'Noto Sans SC', sans-serif";
    ctx.fillStyle = "#f2f4f8";
    ctx.fillRect(0, 0, 220, 48);
    ctx.fillStyle = "#1d4ed8";
    ctx.fillText("H3-Combo FP v1 · 创作台", 8, 6);
    ctx.fillStyle = "rgba(16, 185, 129, 0.72)";
    ctx.beginPath();
    ctx.arc(192, 24, 14, 0, Math.PI * 2);
    ctx.fill();
    return canvas.toDataURL("image/png");
  } catch {
    return "";
  }
}

function collectFingerprintSignals(): string {
  const nav = navigator as Navigator & {
    deviceMemory?: number;
    userAgentData?: { platform?: string };
  };
  let tz = "";
  try {
    tz = Intl.DateTimeFormat().resolvedOptions().timeZone ?? "";
  } catch {
    tz = "";
  }
  const parts = [
    nav.userAgent ?? "",
    nav.language ?? "",
    Array.isArray(nav.languages) ? nav.languages.join(",") : "",
    nav.userAgentData?.platform ?? nav.platform ?? "",
    String(nav.hardwareConcurrency ?? ""),
    String(nav.deviceMemory ?? ""),
    `${window.screen?.width ?? 0}x${window.screen?.height ?? 0}x${window.screen?.colorDepth ?? 0}`,
    String(window.devicePixelRatio ?? 1),
    tz,
    collectWebglFingerprint(),
    collectCanvasFingerprint(),
  ];
  return parts.join("||");
}

/** 确定性 64 位（双 32 位 FNV-1a）兜底哈希，兼容无 crypto.subtle 的 HTTP 局域网环境。 */
function fallbackHexHash64(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + ((i & 0xff) << 1);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const hex1 = (h1 >>> 0).toString(16).padStart(8, "0");
  const hex2 = (h2 >>> 0).toString(16).padStart(8, "0");
  return `${hex1}${hex2}`;
}

async function hashSignalsToId(signals: string): Promise<string> {
  try {
    if (
      typeof window !== "undefined" &&
      window.crypto?.subtle &&
      typeof TextEncoder !== "undefined"
    ) {
      const encoded = new TextEncoder().encode(signals);
      const digest = await window.crypto.subtle.digest("SHA-256", encoded);
      const bytes = new Uint8Array(digest).slice(0, 8);
      const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join(
        ""
      );
      return `fp_${hex}`;
    }
  } catch {
    // 回退至纯 JS 确定性哈希
  }
  return `fp_${fallbackHexHash64(signals)}`;
}

/**
 * 获取当前用户 ID：
 * 1) 绝对优先沿用 localStorage 中已有的旧 ID（确保换硬件/升级浏览器不丢失旧身份）；
 * 2) 首次访问无本地 ID 时按浏览器指纹计算确定性 fp_<16位哈希> 并落盘。
 */
export async function getOrInitUserId(): Promise<string> {
  const stored = readValidStoredUserId();
  if (stored) {
    cachedUserId = stored;
    return stored;
  }
  if (cachedUserId) {
    return cachedUserId;
  }
  if (!initPromise) {
    initPromise = (async () => {
      const recheck = readValidStoredUserId();
      if (recheck) {
        cachedUserId = recheck;
        return recheck;
      }
      const signals = collectFingerprintSignals();
      const generated = await hashSignalsToId(signals);
      cachedUserId = generated;
      writeStorageItem(USER_ID_STORAGE_KEY, generated);
      return generated;
    })().finally(() => {
      initPromise = null;
    });
  }
  return initPromise;
}

/** 同步读取当前已知用户 ID（优先读取 localStorage 最新值）。 */
export function getCachedUserId(): string | null {
  const stored = readValidStoredUserId();
  if (stored) {
    cachedUserId = stored;
    return stored;
  }
  return cachedUserId;
}

/** 每次动态读取控制台注入的管理员密钥（localStorage.setItem("h3_combo_admin_secret", "...")）。 */
export function getAdminSecret(): string | null {
  return readStorageItem(ADMIN_SECRET_STORAGE_KEY);
}
