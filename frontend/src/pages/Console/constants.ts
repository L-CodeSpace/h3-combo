import type {
  ActivityPhase,
  AttentionBackend,
  CacheStrategy,
  CompileMode,
  FeatureCategory,
  FeatureLifecycleState,
  H3TextEncoderMode,
  H3VideoVaeMode,
  ImageModelId,
  JobStage,
  JobStatus,
  OffloadEngine,
  QualityPreset,
  QuantMode,
  QwenLayerMode,
  StorageTier,
  VideoModelId,
} from "./types";

export const QUALITY_PRESET_OPTIONS: ReadonlyArray<{
  value: QualityPreset;
  label: string;
}> = [
  { value: "480p", label: "480p" },
  { value: "720p", label: "720p" },
  { value: "1080p", label: "1080p" },
  { value: "1k", label: "1K" },
  { value: "2k", label: "2K" },
  { value: "4k", label: "4K" },
];

export const VIDEO_DURATION_BUDGET_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "5", label: "5s" },
  { value: "10", label: "10s" },
  { value: "15", label: "15s" },
];

export const ATTENTION_OPTIONS: ReadonlyArray<{
  value: AttentionBackend;
  label: string;
}> = [
  { value: "auto", label: "auto" },
  { value: "sage_hub", label: "sage_hub" },
  { value: "sage_blackwell_hub", label: "sage_blackwell_hub" },
  { value: "flash_4_hub", label: "flash_4_hub" },
  { value: "_flash_3_hub", label: "_flash_3_hub" },
  { value: "flash_hub", label: "flash_hub" },
  { value: "native", label: "native (SDPA)" },
];

export const OFFLOAD_OPTIONS: ReadonlyArray<{
  value: OffloadEngine;
  label: string;
}> = [
  { value: "auto", label: "auto (推荐 · 按显存自动选 Partial BlockSwap)" },
  { value: "none_resident", label: "none_resident (全显存常驻)" },
  { value: "partial_block_swap", label: "partial_block_swap (前块常驻+零 D2H 双流换页)" },
  { value: "diffusers_group_stream", label: "diffusers_group_stream" },
  { value: "diffusers_auto_cpu", label: "diffusers_auto_cpu" },
];

export const DIT_QUANT_OPTIONS: ReadonlyArray<{
  value: QuantMode;
  label: string;
}> = [
  { value: "int8_weight_only", label: "int8_weight_only" },
  { value: "fp8_weight_only", label: "fp8_weight_only" },
  { value: "bf16", label: "bf16" },
];

export const TEXT_ENCODER_QUANT_OPTIONS: ReadonlyArray<{
  value: QuantMode;
  label: string;
}> = [
  { value: "fp8_weight_only", label: "fp8_weight_only (18 GB)" },
  { value: "int8_weight_only", label: "int8_weight_only (20 GB)" },
  { value: "bf16", label: "bf16 (62 GB)" },
];

export const H3_TEXT_ENCODER_MODE_OPTIONS: ReadonlyArray<{
  value: H3TextEncoderMode;
  label: string;
}> = [
  { value: "auto", label: "自动（L4/24G 用 8B ClipProj · 80G 用 32B）" },
  { value: "8b_clipproj", label: "8B ClipProj 均衡（复用 Qwen 8B · ~35s 出图）" },
  { value: "4b_clipproj", label: "4B ClipProj 极速（仅 5 GB · 最省内存）" },
  { value: "32b_full", label: "32B 原版旗舰（精度最高 · 低内存需重载）" },
];

export const H3_VIDEO_VAE_MODE_OPTIONS: ReadonlyArray<{
  value: H3VideoVaeMode;
  label: string;
}> = [
  { value: "auto", label: "自动（开启快速 VAE 时默认 12 层均衡）" },
  { value: "fast_8l", label: "FastH3 8 层极速（1.02 GB · 4.5× 省层 · SM89 FP8）" },
  { value: "light_12l", label: "LightVAE 12 层均衡（Apache-2.0 · 3× 省层 · SM89 FP8）" },
  { value: "sol_24l", label: "Sol-H3 24 层高清（45.4 dB 无损 · SM89 FP8 + 零 D2H）" },
  { value: "stock_36l", label: "原版 36 层标准 VAE（不替换）" },
];

export const CACHE_OPTIONS: ReadonlyArray<{
  value: CacheStrategy;
  label: string;
}> = [
  { value: "none", label: "关闭" },
  { value: "taylor_seer", label: "taylor_seer (泰勒残差预测)" },
  { value: "first_block_cache", label: "first_block_cache" },
  { value: "mag_cache", label: "mag_cache" },
];

export const COMPILE_OPTIONS: ReadonlyArray<{
  value: CompileMode;
  label: string;
}> = [
  { value: "regional_default", label: "regional_default (区域编译 · 推荐)" },
  { value: "off", label: "关闭" },
  { value: "default", label: "default (全图快速融合)" },
  {
    value: "max-autotune-no-cudagraphs",
    label: "max-autotune-no-cudagraphs",
  },
  { value: "reduce-overhead", label: "reduce-overhead" },
];

export const DIMENSION_STEP = 32;
export const IMAGE_DIM_MIN = 256;
export const IMAGE_DIM_MAX = 4736;
export const VIDEO_DIM_MIN = 256;
export const VIDEO_DIM_MAX = 1920;
export const IMAGE_NATIVE_MAX_PIXELS = 16_800_000;

export const VIDEO_RESOLUTION_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "832x480", label: "832×480 (16:9)" },
  { value: "480x832", label: "480×832 (9:16)" },
  { value: "1280x768", label: "1280×768 (16:9)" },
  { value: "768x1280", label: "768×1280 (9:16)" },
  { value: "1024x1024", label: "1024×1024 (1:1)" },
  { value: "1440x1440", label: "1440×1440 (1:1)" },
  { value: "1920x1088", label: "1920×1088 (16:9)" },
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
  { value: "2048x2048", label: "2048×2048 (1:1)" },
  { value: "2560x1440", label: "2560×1440 (16:9)" },
  { value: "3552x4736", label: "3552×4736 (3:4)" },
  { value: "4096x4096", label: "4096×4096 (1:1)" },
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

export const BATCH_COUNT_OPTIONS: ReadonlyArray<number> = [1, 2, 3, 4];

export const FEATURE_CREATOR_LABELS: Record<string, string> = {
  image_t2i: "H3 高清生图",
  image_edit: "H3 多图修图",
  image_qwen_21: "Qwen 2.1",
  image_qwen_21_turbo: "Qwen 2.1 Turbo",
  image_flux3_klein: "FLUX.3 Klein",
  video_flash_fl2va: "H3 极速视频 14B",
  video_pruned_fl2va: "H3 均衡视频 20B",
  video_pro_fl2va: "H3 电影旗舰 33B",
  video_wan22_t2v_a14b: "Wan 2.2 T2V A14B",
  video_wan22_i2v_a14b: "Wan 2.2 I2V A14B",
  video_flash_ref2va: "H3 视频编辑 14B",
  video_pruned_ref2va: "H3 视频编辑 20B",
  video_pro_ref2va: "H3 视频编辑 33B",
  video_viggle_animate: "H3 Viggle 换角",
  video_viggle_remake: "H3 Viggle 重拍",
};

export const CATEGORY_LABELS: Record<FeatureCategory, string> = {
  video_gen: "H3 通用视频（文字 / 首尾帧）",
  video_wan: "Wan 2.2 A14B（阿里通义 MoE · 16fps）",
  video_edit: "H3 多参考编辑（图 / 视频 / 音频融合）",
  video_viggle: "H3 换角与重拍（Viggle）",
  image_omni: "H3-Image 33B（全能生图与多图修图）",
  image_qwen: "Qwen-Image 2.1（原生透明通道 & 文字排版）",
  image_flux3: "FLUX.3 Image Klein（0–1000 坐标框精准排版/编辑）",
};

export const IMAGE_STYLE_PRESETS: ReadonlyArray<{
  label: string;
  value: string;
}> = [
  { label: "电影实拍", value: "电影级 35mm 实拍质感，自然体积光与胶片色阶" },
  { label: "电商白底", value: "商业棚拍产品摄影，柔光箱布光，干净纯净质感" },
  { label: "极简插画", value: "现代极简扁平矢量插画，干净色彩层次与清晰线条" },
  { label: "赛博霓虹", value: "赛博朋克霓虹夜景，湿润反光与高对比光影氛围" },
  { label: "建筑摄影", value: "高端建筑杂志摄影，横平竖直透视与自然光影结构" },
  { label: "水墨国风", value: "新中式水墨工笔意境，留白构图与宣纸宣染质感" },
];

export const QWEN_LAYER_MODE_OPTIONS: ReadonlyArray<{
  value: QwenLayerMode;
  label: string;
  hint: string;
}> = [
  { value: "none", label: "常规生图/修图", hint: "标准全彩不透明画幅" },
  {
    value: "rgba_generate",
    label: "透明底直出",
    hint: "原生 RGBA 透明通道 PNG，适合贴纸、Logo 与 UI 素材",
  },
  {
    value: "extract_subject",
    label: "主体一键抠图",
    hint: "上传普通照片直接提取透明背景主体图层",
  },
  {
    value: "poster_text",
    label: "精准文字海报",
    hint: "强化中英文标题与标语的高清晰度排版渲染",
  },
];

export interface ModelCatalogEntry<T extends string = string> {
  id: T;
  name: string;
  category: FeatureCategory;
  speedHint: string;
  useCase: string;
  defaultSteps: number;
  defaultCfg?: number;
  isDistilled: boolean;
}

export const VIDEO_MODEL_CATALOG: ReadonlyArray<ModelCatalogEntry<VideoModelId>> =
  [
    {
      id: "video_flash_fl2va",
      name: "H3 FL2VA HyperFlow Flash 14B",
      category: "video_gen",
      speedHint: "极速 · 6步",
      useCase: "4–8 步极速出片，适合文字/首尾帧快速试画面与批量抽卡",
      defaultSteps: 6,
      isDistilled: true,
    },
    {
      id: "video_pruned_fl2va",
      name: "H3 FL2VA Pruned 20B",
      category: "video_gen",
      speedHint: "均衡 · 20步",
      useCase: "画质接近旗舰且显存更省，文生/首尾帧日常主力首选",
      defaultSteps: 20,
      isDistilled: false,
    },
    {
      id: "video_pro_fl2va",
      name: "H3 FL2VA 33B",
      category: "video_gen",
      speedHint: "旗舰 · 28步",
      useCase: "33B 满血电影级画质与物理动态，适合最终成片与首尾帧大片",
      defaultSteps: 28,
      isDistilled: false,
    },
    {
      id: "video_wan22_t2v_a14b",
      name: "Wan 2.2 T2V A14B（文生视频 · MoE）",
      category: "video_wan",
      speedHint: "MoE · 4/40步",
      useCase: "阿里通义万相 2.2 双专家文生视频，超过 5s 自动按原生 5s 切段续写至 60s",
      defaultSteps: 40,
      defaultCfg: 3.5,
      isDistilled: false,
    },
    {
      id: "video_wan22_i2v_a14b",
      name: "Wan 2.2 I2V A14B（图生/首尾帧 · MoE）",
      category: "video_wan",
      speedHint: "MoE · 4/40步",
      useCase: "通义万相 2.2 双专家图生/首尾帧视频，超过 5s 自动按原生 5s 切段续写",
      defaultSteps: 40,
      defaultCfg: 3.5,
      isDistilled: false,
    },
    {
      id: "video_flash_ref2va",
      name: "H3 Ref2VA HyperFlow Flash 14B",
      category: "video_edit",
      speedHint: "极速 · 6步",
      useCase: "极速多参考改片：用人物图、动作视频与音频 6 步快速融合编辑",
      defaultSteps: 6,
      isDistilled: true,
    },
    {
      id: "video_pruned_ref2va",
      name: "H3 Ref2VA Pruned 20B",
      category: "video_edit",
      speedHint: "均衡 · 20步",
      useCase: "均衡多参考改片：高主体一致性、保留参考人物与声音且更省显存",
      defaultSteps: 20,
      isDistilled: false,
    },
    {
      id: "video_pro_ref2va",
      name: "H3 Ref2VA 33B",
      category: "video_edit",
      speedHint: "旗舰 · 28步",
      useCase: "旗舰多参考改片：33B 电影级多图/多视频/音频综合重制",
      defaultSteps: 28,
      isDistilled: false,
    },
    {
      id: "video_viggle_animate",
      name: "H3 Viggle Animate Pruned 20B",
      category: "video_viggle",
      speedHint: "极速换角 · 6步",
      useCase: "角色一键换人：传原动作视频 + 新角色图，免骨架、免文字无缝换角",
      defaultSteps: 6,
      isDistilled: true,
    },
    {
      id: "video_viggle_remake",
      name: "H3 Viggle Remake Pruned 20B",
      category: "video_viggle",
      speedHint: "极速重拍 · 6步",
      useCase: "视频全景重拍：保留原动作与镜头，替换角色、道具、天气或整片背景",
      defaultSteps: 6,
      isDistilled: true,
    },
  ];

export const IMAGE_MODEL_CATALOG: ReadonlyArray<ModelCatalogEntry<ImageModelId>> =
  [
    {
      id: "image_t2i",
      name: "H3-Image 33B（生图 & 多图修图）",
      category: "image_omni",
      speedHint: "旗舰 · 6步",
      useCase: "不传图直接出最高 4K 大图；上传 1–16 张参考图自动进入多图修图",
      defaultSteps: 6,
      defaultCfg: 1.0,
      isDistilled: true,
    },
    {
      id: "image_qwen_21_turbo",
      name: "Qwen-Image 2.1 Turbo（7B 极速）",
      category: "image_qwen",
      speedHint: "极速 · 8步",
      useCase: "8 步秒出透明底 PNG 贴纸/图标、一键抠图与中英文文字海报（支持 10 图修图）",
      defaultSteps: 8,
      defaultCfg: 1.0,
      isDistilled: true,
    },
    {
      id: "image_qwen_21",
      name: "Qwen-Image 2.1（7B 高精细）",
      category: "image_qwen",
      speedHint: "高精细 · 40步",
      useCase: "40 步高精细出图，原生 RGBA 透明通道、顶级中英文海报排版与 10 图融合",
      defaultSteps: 40,
      defaultCfg: 4.0,
      isDistilled: false,
    },
    {
      id: "image_flux3_klein",
      name: "FLUX.3 Image Klein（5.6B）",
      category: "image_flux3",
      speedHint: "轻快 · 16步",
      useCase: "5.6B 超省显存 16 步出片，原生支持 0–1000 坐标框精准排版、改/移/删局部编辑",
      defaultSteps: 16,
      defaultCfg: 1.0,
      isDistilled: true,
    },
  ];

export const ACTIVITY_PHASE_LABELS: Record<ActivityPhase, string> = {
  idle: "就绪",
  downloading: "下载模型中",
  loading: "准备模型中",
  moving: "切换模型中",
  inferencing: "正在创作中",
  unloading: "释放空间中",
  error: "出现异常",
};

export const LIFECYCLE_LABELS: Record<FeatureLifecycleState, string> = {
  LOADED_VRAM: "VRAM 常驻",
  LOADED_RAM: "RAM 热待命",
  LOADING: "后台加载中",
  DRAINING: "排空卸载中",
  UNLOADED: "未加载",
};

export const TIER_LABELS: Record<StorageTier, string> = {
  VRAM: "VRAM 显存",
  RAM: "RAM 内存",
  OFFLOAD_STREAM: "异步换页",
  DISK: "磁盘",
};

export const JOB_STATUS_LABELS: Record<JobStatus, string> = {
  queued: "排队中",
  running: "创作中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

export const JOB_STAGE_LABELS: Record<JobStage, string> = {
  queued: "等待开始",
  encode: "理解画面与素材",
  denoise: "正在绘制画面",
  decode: "精修成片画质",
  mux: "合成音画成片",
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
