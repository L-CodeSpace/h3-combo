export const USER_ID_OVERRIDE_STORAGE_KEY = "h3_combo_user_id_override";
export const ADMIN_SECRET_STORAGE_KEY = "h3_combo_admin_secret";
export const ADMIN_SECRET_CHANGED_EVENT = "h3-admin-secret-changed";

const VALID_USER_ID_RE = /^[A-Za-z0-9_-]{6,64}$/;

let cachedFingerprint: string | null = null;
let fingerprintPromise: Promise<string> | null = null;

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

function removeStorageItem(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // ignore storage errors
  }
}

export function isValidUserId(raw: string): boolean {
  return VALID_USER_ID_RE.test(raw.trim());
}

function readCustomUserId(): string | null {
  const raw = readStorageItem(USER_ID_OVERRIDE_STORAGE_KEY);
  if (raw && VALID_USER_ID_RE.test(raw)) {
    return raw;
  }
  return null;
}

export function isUsingCustomUserId(): boolean {
  return readCustomUserId() !== null;
}

function detectBrowserFamily(ua: string): string {
  const lower = ua.toLowerCase();
  if (lower.includes("edg/") || lower.includes("edgios") || lower.includes("edga")) {
    return "edge";
  }
  if (lower.includes("opr/") || lower.includes("opera")) {
    return "opera";
  }
  if (lower.includes("firefox/") || lower.includes("fxios")) {
    return "firefox";
  }
  if (lower.includes("chrome/") || lower.includes("crios")) {
    return "chromium";
  }
  if (lower.includes("safari/")) {
    return "safari";
  }
  return "other";
}

function detectOsFamily(platformRaw: string, ua: string): string {
  const combined = `${platformRaw} ${ua}`.toLowerCase();
  if (combined.includes("iphone") || combined.includes("ipad") || combined.includes("ios")) {
    return "ios";
  }
  if (combined.includes("android")) {
    return "android";
  }
  if (combined.includes("win")) {
    return "windows";
  }
  if (combined.includes("mac")) {
    return "macos";
  }
  if (combined.includes("cros")) {
    return "chromeos";
  }
  if (combined.includes("linux")) {
    return "linux";
  }
  return "other";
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
    ctx.fillText("H3-Combo FP v2 · 创作台", 8, 6);
    ctx.fillStyle = "rgba(16, 185, 129, 0.72)";
    ctx.beginPath();
    ctx.arc(192, 24, 14, 0, Math.PI * 2);
    ctx.fill();
    return canvas.toDataURL("image/png");
  } catch {
    return "";
  }
}

/**
 * 收集跨域名稳定的浏览器特征信号：
 * 刻意剔除页面缩放（devicePixelRatio）、外接屏分辨率（screen.width/height）
 * 与浏览器小版本号，避免每次跳转到新 gradio.live 域名时因缩放/升级导致指纹漂移。
 */
function collectStableFingerprintSignals(): string {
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
  const ua = nav.userAgent ?? "";
  const platformRaw = nav.userAgentData?.platform ?? nav.platform ?? "";
  const primaryLang = (nav.language ?? "").split("-")[0]?.toLowerCase() ?? "";

  const parts = [
    "h3-fp-v2",
    detectOsFamily(platformRaw, ua),
    detectBrowserFamily(ua),
    primaryLang,
    String(nav.hardwareConcurrency ?? ""),
    String(nav.deviceMemory ?? ""),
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

/** 计算当前浏览器的稳定确定性指纹 ID（不读写覆盖项）。 */
export async function getBrowserFingerprint(): Promise<string> {
  if (cachedFingerprint) {
    return cachedFingerprint;
  }
  if (!fingerprintPromise) {
    fingerprintPromise = (async () => {
      const signals = collectStableFingerprintSignals();
      const generated = await hashSignalsToId(signals);
      cachedFingerprint = generated;
      return generated;
    })().finally(() => {
      fingerprintPromise = null;
    });
  }
  return fingerprintPromise;
}

/**
 * 获取当前生效的用户身份 ID：
 * 1) 若用户手动输入过恢复 ID，优先使用该覆盖 ID；
 * 2) 否则实时返回跨域名稳定的浏览器指纹 fp_<16位哈希>。
 */
export async function getOrInitUserId(): Promise<string> {
  const custom = readCustomUserId();
  if (custom) {
    return custom;
  }
  return getBrowserFingerprint();
}

/** 手动指定要恢复/查看的指纹 ID（用于换浏览器、无痕模式或找回旧版指纹产物）。 */
export function setCustomUserId(raw: string): string {
  const trimmed = raw.trim();
  if (!VALID_USER_ID_RE.test(trimmed)) {
    throw new Error("身份 ID 格式无效，需为 6–64 位字母、数字、下划线或短横线。");
  }
  writeStorageItem(USER_ID_OVERRIDE_STORAGE_KEY, trimmed);
  return trimmed;
}

/** 清除手动覆盖，恢复为当前浏览器的自动稳定指纹。 */
export async function resetToBrowserFingerprint(): Promise<string> {
  removeStorageItem(USER_ID_OVERRIDE_STORAGE_KEY);
  return getBrowserFingerprint();
}

/** 每次动态读取管理员密钥（由更新弹窗或控制台注入 localStorage）。 */
export function getAdminSecret(): string | null {
  return readStorageItem(ADMIN_SECRET_STORAGE_KEY);
}

/** 保存或清除管理员密钥，并通知同标签页内的监听组件立即刷新权限态。 */
export function setAdminSecret(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) {
    removeStorageItem(ADMIN_SECRET_STORAGE_KEY);
  } else {
    writeStorageItem(ADMIN_SECRET_STORAGE_KEY, trimmed);
  }
  try {
    window.dispatchEvent(new CustomEvent(ADMIN_SECRET_CHANGED_EVENT));
  } catch {
    // ignore event dispatch errors
  }
  return trimmed || null;
}

export function clearAdminSecret(): void {
  setAdminSecret("");
}
