import type {
  ActivityPhase,
  JobStage,
  JobStatus,
  QualityPreset,
} from "./types";

export const DIMENSION_STEP = 32;
export const IDEOGRAM_DIMENSION_STEP = 16;
export const IMAGE_DIM_MIN = 256;
export const IMAGE_DIM_MAX = 4736;
export const IDEOGRAM_DIM_MAX = 4096;
export const VIDEO_DIM_MIN = 256;
export const VIDEO_DIM_MAX = 1920;
export const IMAGE_NATIVE_MAX_PIXELS = 16_820_000;

export const VIDEO_RESOLUTION_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "832x480", label: "832×480 (16:9 · 480p)" },
  { value: "480x832", label: "480×832 (9:16 · 480p)" },
  { value: "1280x768", label: "1280×768 (16:9 · 720p)" },
  { value: "768x1280", label: "768×1280 (9:16 · 720p)" },
  { value: "1024x1024", label: "1024×1024 (1:1)" },
  { value: "1440x1440", label: "1440×1440 (1:1)" },
  { value: "1920x1088", label: "1920×1088 (16:9 · 1080p)" },
  { value: "1920x832", label: "1920×832 (21:9)" },
];

export const IMAGE_RESOLUTION_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "1024x1024", label: "1024×1024 (1:1)" },
  { value: "1344x768", label: "1344×768 (16:9)" },
  { value: "768x1344", label: "768×1344 (9:16)" },
  { value: "1536x640", label: "1536×640 (21:9)" },
  { value: "2048x2048", label: "2048×2048 (1:1 · 2K)" },
  { value: "2560x1440", label: "2560×1440 (16:9 · 2K)" },
  { value: "3552x4736", label: "3552×4736 (3:4 · 4K)" },
  { value: "4096x4096", label: "4096×4096 (1:1 · 4K)" },
];

export const IDEOGRAM_RESOLUTION_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "1024x1024", label: "1024×1024 (1:1)" },
  { value: "1344x768", label: "1344×768 (16:9)" },
  { value: "768x1344", label: "768×1344 (9:16)" },
  { value: "1152x896", label: "1152×896 (4:3)" },
  { value: "896x1152", label: "896×1152 (3:4)" },
  { value: "1536x640", label: "1536×640 (21:9)" },
  { value: "2048x2048", label: "2048×2048 (1:1 · 2K)" },
  { value: "2560x1440", label: "2560×1440 (16:9 · 2K)" },
];

export const WAN22_RESOLUTION_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "832x480", label: "832×480 (16:9 · 480p 推荐)" },
  { value: "480x832", label: "480×832 (9:16 · 480p 竖屏)" },
  { value: "1280x720", label: "1280×720 (16:9 · 720p 高清)" },
  { value: "720x1280", label: "720×1280 (9:16 · 720p 竖屏)" },
  { value: "960x544", label: "960×544 (16:9 · 540p 均衡)" },
  { value: "544x960", label: "544×960 (9:16 · 540p 竖屏)" },
  { value: "768x768", label: "768×768 (1:1 · 方屏)" },
];

export const WAN22_ASPECT_SHORTCUTS: ReadonlyArray<{
  label: string;
  value: string;
}> = [
  { label: "480p 16:9", value: "832x480" },
  { label: "720p 16:9", value: "1280x720" },
  { label: "9:16", value: "480x832" },
  { label: "1:1", value: "768x768" },
];

export const VIDEO_ASPECT_SHORTCUTS: ReadonlyArray<{
  label: string;
  value: string;
}> = [
  { label: "16:9", value: "1280x768" },
  { label: "9:16", value: "768x1280" },
  { label: "1:1", value: "1024x1024" },
  { label: "21:9", value: "1920x832" },
];

export const IMAGE_ASPECT_SHORTCUTS: ReadonlyArray<{
  label: string;
  value: string;
}> = [
  { label: "1:1", value: "1024x1024" },
  { label: "16:9", value: "1344x768" },
  { label: "9:16", value: "768x1344" },
  { label: "21:9", value: "1536x640" },
];

export const FEATURE_CREATOR_LABELS: Record<string, string> = {
  video_tela: "Tela 视频 · π-H3 1.5",
  video_diffusers: "Wan 2.2 A14B 视频",
  image_t2i: "Tela H3-Image",
  image_ideogram: "Ideogram 4.6 dev",
  image_diffusers: "Diffusers 扩展生图",
};

export const ACTIVITY_PHASE_LABELS: Record<ActivityPhase, string> = {
  idle: "就绪",
  downloading: "下载权重中",
  loading: "装载引擎中",
  inferencing: "正在创作中",
  error: "出现异常",
};

export const JOB_STATUS_LABELS: Record<JobStatus, string> = {
  queued: "排队中",
  running: "创作中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

export const JOB_STAGE_LABELS: Record<JobStage, string> = {
  tela: "Tela 推理",
  queued: "等待开始",
  done: "成片已就绪",
  failed: "创作中断",
  cancelled: "已取消",
};

export function findLabel<T extends string>(
  options: ReadonlyArray<{ value: T; label: string }>,
  value: T | string
): string {
  return options.find((item) => item.value === value)?.label ?? String(value);
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "-";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function snapToStep(
  value: number,
  step: number,
  min: number,
  max: number
): number {
  const clamped = Math.min(max, Math.max(min, value));
  const snapped = Math.round(clamped / step) * step;
  return Math.min(max, Math.max(min, snapped));
}

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.round(a));
  let y = Math.abs(Math.round(b));
  while (y !== 0) {
    const t = y;
    y = x % y;
    x = t;
  }
  return x || 1;
}

export function formatAspectRatio(width: number, height: number): string {
  const d = gcd(width, height);
  const rw = Math.round(width / d);
  const rh = Math.round(height / d);
  if (rw <= 21 && rh <= 21) {
    return `${rw}:${rh}`;
  }
  const ratio = width / Math.max(height, 1);
  if (ratio >= 1) {
    return `${ratio.toFixed(2)}:1`;
  }
  return `1:${(1 / ratio).toFixed(2)}`;
}

export function inferImageQualityPreset(
  width: number,
  height: number
): QualityPreset {
  const pixels = width * height;
  const longSide = Math.max(width, height);
  if (pixels >= 9_000_000 || longSide >= 3072) return "4k";
  if (pixels >= 2_500_000 || longSide >= 1600) return "2k";
  return "1k";
}

export function inferVideoQualityPreset(
  width: number,
  height: number
): QualityPreset {
  const pixels = width * height;
  const longSide = Math.max(width, height);
  if (pixels >= 1_400_000 || longSide >= 1440) return "1080p";
  if (pixels >= 600_000 || longSide >= 1024) return "720p";
  return "480p";
}

export function parseResolution(value: string): {
  width: number;
  height: number;
} {
  const parts = value.split("x");
  const width = Number.parseInt(parts[0] ?? "1024", 10);
  const height = Number.parseInt(parts[1] ?? "1024", 10);
  return {
    width: Number.isFinite(width) && width > 0 ? width : 1024,
    height: Number.isFinite(height) && height > 0 ? height : 1024,
  };
}

export function buildArtifactDownloadUrl(url: string): string {
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}download=1`;
}
