import {
  Ban,
  CalendarClock,
  Check,
  ChevronDown,
  Clapperboard,
  Clock,
  Copy,
  Eraser,
  FastForward,
  FileAudio,
  FileVideo,
  Film,
  Globe,
  Image as ImageIcon,
  Loader2,
  Maximize2,
  Paintbrush,
  Play,
  SlidersHorizontal,
  Sparkles,
  User,
  Volume2,
  Wand2,
} from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { JOB_STAGE_LABELS, formatBytes } from "../constants";
import {
  buildVersionedMediaUrl,
  ensureCachedMediaUrl,
  lookupCachedMediaUrl,
  peekCachedMediaUrl,
} from "../services/mediaCache";
import type {
  ArtifactMeta,
  ArtifactReuseTarget,
  CachedArtifactSummary,
  InferenceMetrics,
  JobProgressSnapshot,
  JobStatus,
  LightboxMediaItem,
  MattingModelId,
  ReferenceInputMeta,
  StoredJobParams,
  UpscaleEngineId,
} from "../types";

export function JobBackendDetails({
  metrics: rawMetrics,
}: {
  metrics?: InferenceMetrics | Record<string, unknown>;
}) {
  const metrics = rawMetrics as InferenceMetrics | undefined;
  if (!metrics) return null;
  if (metrics.engine_reused != null) {
    const stages = metrics.stage_wall_s;
    const time = (n?: number) => (n == null ? "—" : n.toFixed(1) + "s");
    return (
      <details className="text-xs text-muted-foreground">
        <summary className="cursor-pointer">
          Tela · {metrics.engine_reused ? "已复用引擎" : "新装载"} · 第{" "}
          {metrics.session_run} 条 · 生成 {time(metrics.elapsed_s)}
        </summary>
        <p>
          装载 {time(metrics.load_s)} · 文本 {time(stages?.encode)}
          {metrics.cache_hit && "（命中缓存）"} · DiT {time(stages?.dit)} · 解码{" "}
          {time(stages?.decode)} ·{" "}
          {stages?.save != null
            ? "保存 " + time(stages.save)
            : "封装 " + time(stages?.mux)}
        </p>
        <p>
          执行合计 {time(metrics.total_s)}
          {metrics.resumed_from_park && " · 内存热恢复"}
          {metrics.matting_s != null &&
            ` · 抠图 ${time(metrics.matting_s)}${metrics.matting_model ? ` (${metrics.matting_model.toUpperCase()})` : ""}`}
          {metrics.rife_s != null &&
            ` · 插帧 ${time(metrics.rife_s)}${metrics.rife_fps ? ` (${metrics.rife_fps}fps)` : ""}`}
          {metrics.upscale_s != null &&
            ` · 超分 ${time(metrics.upscale_s)}${metrics.upscale_scale ? ` (${metrics.upscale_scale}×${metrics.upscale_size?.length === 2 ? ` ${metrics.upscale_size[0]}×${metrics.upscale_size[1]}` : ""})` : ""}`}
          {metrics.tela_peak_gib != null &&
            ` · 引擎峰值 ${metrics.tela_peak_gib.toFixed(2)} GiB`}
          {metrics.diagnostics &&
            metrics.diagnostics.length > 0 &&
            ` · 诊断: ${metrics.diagnostics.join(", ")}`}
        </p>
      </details>
    );
  }
  return null;
}

const CHECKERBOARD_STYLE: React.CSSProperties = {
  backgroundColor: "var(--muted)",
  backgroundImage:
    "conic-gradient(rgba(148,163,184,0.26) 90deg, transparent 90deg 180deg, rgba(148,163,184,0.26) 180deg 270deg, transparent 270deg)",
  backgroundSize: "14px 14px",
};

export function statusBadgeClass(status: JobStatus): string {
  switch (status) {
    case "completed":
      return "border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300";
    case "running":
    case "queued":
      return "border-amber-500/35 bg-amber-500/12 text-amber-700 dark:text-amber-300";
    case "failed":
    case "cancelled":
      return "border-destructive/40 bg-destructive/12 text-destructive";
  }
}

export function formatJobElapsed(
  startedAt: string | null,
  finishedAt: string | null,
  createdAt?: string
): string | null {
  if (!finishedAt) return null;
  const startRaw = startedAt ?? createdAt ?? null;
  if (!startRaw) return null;
  const startMs = Date.parse(startRaw);
  const endMs = Date.parse(finishedAt);
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs) || endMs < startMs) {
    return null;
  }
  const totalSec = (endMs - startMs) / 1000;
  if (totalSec < 0.1) return "< 0.1 秒";
  if (totalSec < 60) return `${totalSec.toFixed(1)} 秒`;
  const mins = Math.floor(totalSec / 60);
  const remSec = Math.round(totalSec % 60);
  if (remSec === 60) return `${mins + 1} 分`;
  if (remSec === 0) return `${mins} 分`;
  return `${mins} 分 ${remSec} 秒`;
}

const RECIPE_VALUE_LABELS: Record<string, string> = {
  "tela-int8": "Tela INT8 (19.5G)",
  "tela-w4a8": "Tela W4A8 INT4 (11.0G)",
  "tela-ref2va-int8": "Ref2VA INT8 (19.5G)",
  "tela-ref2va-w4a8": "Ref2VA W4A8 INT4 (11.0G)",
  "tela-ref2va-singularity-v3": "Singularity V3 INT8",
  "tela-viggle-swap-w4a8": "Viggle Swap INT4",
  "tela-viggle-edit-w4a8": "Viggle Edit INT4",
  "wan2.2-t2v-a14b": "Wan 2.2 T2V A14B (4-bit)",
  "wan2.2-i2v-a14b": "Wan 2.2 I2V A14B (4-bit)",
  "flux-3-klein": "FLUX 3 Klein (SDNQ 4-bit)",
  "qwen-image-2.1-turbo": "Qwen-Image 2.1 Turbo (4-bit)",
  "krea-2-turbo": "Krea-2-Turbo (SDNQ 4-bit)",
  "ideogram-4.6": "Ideogram 4.6 dev (INT8)",
  piflow2: "π-H3 1.5 · 2 步",
  piflow4: "π-H3 1.5 · 4 步",
  anyflow4: "AnyFlow 2.0 · 4 步",
  anyflow6: "AnyFlow 2.0 · 6 步",
  base25: "未蒸馏原版 · 25 步 (Euler)",
  pika6: "Pika Flex · 6 步",
  viggle6: "Viggle Remake · 6 步",
  "wan-lightning4": "LightX2V · 4 步",
  "wan-lightning8": "LightX2V · 8 步",
  "wan-native": "原生 CFG 精绘",
  dense: "Dense 稠密",
  spark: "Spark 稀疏",
  "spark-full": "Spark 全程稀疏",
  off: "原分辨率",
  on: "Spectral",
  "vae-fp16": "VAE FP16 (5.2G)",
  "vae-int8": "VAE INT8 (2.6G)",
  dwd: "DWD 免解码",
  "wan22-vae": "Wan 2.2 3D VAE",
  "flux3-vae": "FLUX.3 32ch VAE",
  "qwen21-vae": "Qwen 2.1 Texture-Fix VAE",
  "krea2-vae": "Krea 2 VAE",
  "flux2-vae": "Flux.2 32ch VAE",
  auto: "自动",
  host: "主机内存",
  "text-w4a8": "Qwen3-VL 32B W4A8",
  "umt5-xxl": "UMT5-XXL",
  "qwen3vl-8b-int8": "Qwen3-VL 8B INT8",
  "qwen3vl-8b-sdnq4": "Qwen3-VL 8B 4-bit",
  "qwen3vl-4b-sdnq4": "Qwen3-VL 4B 4-bit",
};

const VIDEO_MODE_LABELS: Record<string, string> = {
  t2v: "文生视频 (T2V)",
  fl2va: "首尾帧图生 (FL2VA)",
  ref2va: "多模态参考 (Ref2VA)",
  remake: "Viggle 换人/编辑",
  extend: "视音频续写 (Extend)",
  dub: "无损 AI 配音 (Dub)",
};

function labelForRecipeToken(raw: unknown): string | null {
  if (typeof raw !== "string" || !raw.trim()) return null;
  const token = raw.trim();
  return RECIPE_VALUE_LABELS[token] ?? token;
}

function readNumField(
  primary: unknown,
  fallback: unknown
): number | undefined {
  if (typeof primary === "number" && Number.isFinite(primary)) return primary;
  if (typeof fallback === "number" && Number.isFinite(fallback))
    return fallback;
  return undefined;
}

function readStrField(
  primary: unknown,
  fallback: unknown
): string | undefined {
  if (typeof primary === "string" && primary.trim()) return primary.trim();
  if (typeof fallback === "string" && fallback.trim()) return fallback.trim();
  return undefined;
}

function readBoolField(
  primary: unknown,
  fallback: unknown
): boolean | undefined {
  if (typeof primary === "boolean") return primary;
  if (typeof fallback === "boolean") return fallback;
  return undefined;
}

function formatSec(val: unknown): string | null {
  if (typeof val !== "number" || !Number.isFinite(val)) return null;
  return `${val.toFixed(1)}s`;
}

export function JobDetailedParamsCollapsible({
  params,
  paramsSummary,
  metrics: rawMetrics,
  references,
  prompt,
  onPreviewArtifact,
}: {
  params?: StoredJobParams;
  paramsSummary?: Record<string, unknown> | null;
  metrics?: InferenceMetrics | Record<string, unknown>;
  references?: ReferenceInputMeta[];
  prompt?: string;
  onPreviewArtifact?: (item: LightboxMediaItem) => void;
}) {
  const [copiedParams, setCopiedParams] = useState(false);

  const summaryObj =
    paramsSummary && typeof paramsSummary === "object" ? paramsSummary : {};
  const recipeRaw =
    (summaryObj.tela_recipe && typeof summaryObj.tela_recipe === "object"
      ? (summaryObj.tela_recipe as Record<string, unknown>)
      : null) ??
    (params?.image_recipe as Record<string, unknown> | undefined) ??
    (params?.tela_recipe as Record<string, unknown> | undefined) ??
    null;

  const modelId = readStrField(recipeRaw?.model, undefined);
  const samplerId = readStrField(recipeRaw?.sampler, undefined);
  const attentionId = readStrField(recipeRaw?.attention, undefined);
  const decoderId = readStrField(recipeRaw?.decoder, undefined);
  const spectralId = readStrField(recipeRaw?.spectral, undefined);
  const refinerId = readStrField(recipeRaw?.refiner, undefined);
  const encoderId = readStrField(recipeRaw?.encoder, undefined);
  const snapbackId = readStrField(recipeRaw?.snapback, undefined);

  const mode = readStrField(params?.video_mode, summaryObj.mode);
  const width = readNumField(params?.width, summaryObj.width);
  const height = readNumField(params?.height, summaryObj.height);
  const matchRefSize = readBoolField(
    params?.match_ref_size,
    summaryObj.match_ref_size
  );
  const durationSec = readNumField(
    params?.duration_sec,
    summaryObj.duration_sec
  );
  const steps = readNumField(params?.steps, summaryObj.steps);
  const guidanceScale = readNumField(
    params?.guidance_scale,
    summaryObj.guidance_scale
  );
  const guidanceScale2 = readNumField(
    params?.guidance_scale_2,
    summaryObj.guidance_scale_2
  );
  const negativePrompt = readStrField(
    params?.negative_prompt,
    summaryObj.negative_prompt
  );
  const seed = readNumField(params?.seed, summaryObj.seed);
  const variationStrength = readNumField(
    params?.variation_strength,
    summaryObj.variation_strength
  );
  const variationSeed = readNumField(
    params?.variation_seed,
    summaryObj.variation_seed
  );
  const audioMode = readStrField(params?.audio_mode, summaryObj.audio_mode);
  const generateAudio = readBoolField(
    params?.generate_audio,
    summaryObj.generate_audio
  );
  const hasCanvas = readBoolField(params?.has_canvas, summaryObj.has_canvas);
  const hasMask = readBoolField(params?.has_mask, summaryObj.has_mask);
  const denoise = readNumField(params?.denoise, summaryObj.denoise);
  const maskFeather = readNumField(undefined, summaryObj.mask_feather);
  const maskInvert = readBoolField(undefined, summaryObj.mask_invert);
  const facefix = readBoolField(params?.facefix, summaryObj.facefix);
  const nativeRgba = readBoolField(params?.native_rgba, summaryObj.native_rgba);
  const removeBg = readBoolField(
    params?.remove_background,
    summaryObj.remove_background
  );
  const mattingModel = readStrField(
    params?.matting_model,
    summaryObj.matting_model
  );
  const extendAnchor = readStrField(
    params?.extend_anchor,
    summaryObj.extend_anchor
  );
  const extendSoft = readBoolField(undefined, summaryObj.extend_soft);
  const remakePins = readStrField(params?.remake_pins, summaryObj.remake_pins);
  const refCount = readNumField(params?.ref_count, summaryObj.ref_count);
  const refVideoCount = readNumField(
    params?.ref_video_count,
    summaryObj.ref_video_count
  );
  const refAudioCount = readNumField(
    params?.ref_audio_count,
    summaryObj.ref_audio_count
  );
  const dynamicTpl = readStrField(
    params?.dynamic_prompt_template,
    summaryObj.dynamic_prompt_template
  );
  const dynamicMode = readStrField(
    params?.dynamic_prompt_mode,
    summaryObj.dynamic_prompt_mode
  );

  const isTelaVideo = Boolean(
    modelId &&
      (modelId.startsWith("tela-") ||
        samplerId === "piflow2" ||
        samplerId === "piflow4" ||
        samplerId === "anyflow4" ||
        samplerId === "anyflow6" ||
        samplerId === "base25" ||
        samplerId === "pika6" ||
        samplerId === "viggle6")
  );

  const rows: Array<{ label: string; value: string }> = [];
  const pushRow = (label: string, value: string | null | undefined) => {
    if (value && value.trim()) rows.push({ label, value: value.trim() });
  };

  if (modelId) {
    pushRow("模型主干", labelForRecipeToken(modelId));
  }
  if (mode) {
    const modeText =
      mode === "fl2va"
        ? readBoolField(params?.has_last_frame, summaryObj.has_last_frame)
          ? "首尾帧图生 (FL2VA)"
          : "首帧图生 (FL2VA)"
        : (VIDEO_MODE_LABELS[mode] ?? mode);
    pushRow("模式", modeText);
  }
  if (samplerId) {
    pushRow("采样与步数", labelForRecipeToken(samplerId));
  }
  if (attentionId && isTelaVideo) {
    pushRow("注意力", labelForRecipeToken(attentionId));
  }
  if (decoderId) {
    pushRow(isTelaVideo ? "视频解码" : "VAE 解码", labelForRecipeToken(decoderId));
  }
  if (spectralId && isTelaVideo) {
    pushRow("分辨率策略", labelForRecipeToken(spectralId));
  }
  if (refinerId && isTelaVideo) {
    pushRow("精炼器驻留", labelForRecipeToken(refinerId));
  }
  if (encoderId) {
    pushRow("文本编码器", labelForRecipeToken(encoderId));
  }
  if (snapbackId && modelId === "ideogram-4.6") {
    pushRow("Snapback", snapbackId === "on" ? "开启" : "关闭");
  }

  if (matchRefSize) {
    pushRow("画幅尺寸", "跟随首张参考图");
  } else if (width && height) {
    pushRow("画幅尺寸", `${width}×${height}`);
  }
  if (durationSec != null) {
    pushRow("视频时长", `${durationSec}s`);
  }
  if (steps != null) {
    pushRow("推理步数", `${steps} 步`);
  }
  if (guidanceScale != null) {
    if (guidanceScale2 != null) {
      pushRow(
        "CFG 引导",
        `高噪 ${guidanceScale} / 低噪 ${guidanceScale2}`
      );
    } else if (samplerId === "base25") {
      pushRow(
        "CFG 引导",
        guidanceScale > 1.0
          ? `${guidanceScale}（双路 CFG）`
          : "1.0（单路裸跑）"
      );
    } else {
      pushRow("CFG 引导", `${guidanceScale}`);
    }
  }
  if (seed != null) {
    const varSuffix =
      variationStrength && variationSeed != null
        ? ` · 随机 ${variationStrength}% (${variationSeed})`
        : variationStrength === 0
          ? " · 锁定"
          : "";
    pushRow("随机种子", `${seed}${varSuffix}`);
  }
  if (audioMode === "forced") {
    pushRow("音轨策略", "强制保留原声");
  } else if (audioMode === "none" || generateAudio === false) {
    pushRow("音轨策略", "静音");
  } else if (audioMode === "generate" || generateAudio === true) {
    pushRow("音轨策略", "32kHz 立体声");
  }

  if (hasCanvas) {
    const parts: string[] = [hasMask ? "遮罩重绘" : "图生图"];
    if (denoise != null && denoise < 0.999) {
      parts.push(`去噪 ${denoise.toFixed(2)}`);
    }
    if (hasMask && maskFeather != null) {
      parts.push(`羽化 ${maskFeather}px`);
    }
    if (hasMask && maskInvert) {
      parts.push("反选");
    }
    if (facefix) {
      parts.push("FaceFix");
    }
    pushRow("重绘设置", parts.join(" · "));
  }
  if (mode === "extend") {
    const extParts = [extendAnchor === "head" ? "向前补写 (head)" : "向后续写 (tail)"];
    if (extendSoft === true) extParts.push("平滑边界 (:soft)");
    pushRow("续写锚点", extParts.join(" · "));
  }
  if (remakePins) {
    pushRow("Remake 锚点", remakePins);
  }
  if (nativeRgba) {
    pushRow("透明直出", "原生 64ch RGBA");
  }
  if (removeBg) {
    pushRow(
      "自动抠图",
      `ONNX ${(mattingModel ?? "ben2") === "birefnet" ? "BiRefNet" : "BEN2"}`
    );
  }
  if (
    (refCount && refCount > 0) ||
    (refVideoCount && refVideoCount > 0) ||
    (refAudioCount && refAudioCount > 0)
  ) {
    const refParts: string[] = [];
    if (refCount && refCount > 0) refParts.push(`${refCount} 图`);
    if (refVideoCount && refVideoCount > 0) refParts.push(`${refVideoCount} 视频`);
    if (refAudioCount && refAudioCount > 0) refParts.push(`${refAudioCount} 音频`);
    pushRow("参考素材", refParts.join(" · "));
  }
  if (dynamicTpl) {
    pushRow(
      "动态提示词",
      dynamicMode === "combinatorial" ? "穷举组合模式" : "随机抽样模式"
    );
  }

  // 解析引擎执行与性能实测指标（兼容 Tela 与 Diffusers / Wan 2.2）
  const m =
    rawMetrics && typeof rawMetrics === "object"
      ? (rawMetrics as Record<string, unknown>)
      : null;
  const stageWall =
    m?.stage_wall_s && typeof m.stage_wall_s === "object"
      ? (m.stage_wall_s as Record<string, unknown>)
      : null;
  const diagnostics = Array.isArray(m?.diagnostics)
    ? m.diagnostics.filter((x): x is string => typeof x === "string" && !!x)
    : [];

  const perfItems: string[] = [];
  if (m) {
    const isDiffusers = m.engine === "diffusers_subprocess";
    const isTela = m.engine === "tela" || m.engine_reused != null;
    if (isTela) {
      perfItems.push(
        m.resumed_from_park
          ? "内存热恢复"
          : m.engine_reused
            ? "引擎复用"
            : "首次装载"
      );
      if (formatSec(m.load_s)) perfItems.push(`装载 ${formatSec(m.load_s)}`);
      if (formatSec(stageWall?.encode)) {
        perfItems.push(
          `编码 ${formatSec(stageWall?.encode)}${m.cache_hit ? "(缓存)" : ""}`
        );
      }
      if (formatSec(stageWall?.dit))
        perfItems.push(`DiT ${formatSec(stageWall?.dit)}`);
      if (formatSec(stageWall?.decode))
        perfItems.push(`解码 ${formatSec(stageWall?.decode)}`);
      if (formatSec(stageWall?.mux))
        perfItems.push(`封装 ${formatSec(stageWall?.mux)}`);
      else if (formatSec(stageWall?.save))
        perfItems.push(`保存 ${formatSec(stageWall?.save)}`);
      if (typeof m.tela_peak_gib === "number") {
        perfItems.push(`峰值显存 ${m.tela_peak_gib.toFixed(2)} GiB`);
      }
    } else if (isDiffusers) {
      perfItems.push("Diffusers 4-bit");
      if (m.resumed_from_park) perfItems.push("内存热恢复");
      if (formatSec(m.load_s)) perfItems.push(`载入 ${formatSec(m.load_s)}`);
      if (formatSec(m.elapsed_s))
        perfItems.push(`推理 ${formatSec(m.elapsed_s)}`);
      if (m.cache_hit) perfItems.push("文本缓存命中");
      if (typeof m.vram_peak_gb === "number" && m.vram_peak_gb > 0) {
        perfItems.push(`峰值显存 ${m.vram_peak_gb.toFixed(2)} GB`);
      }
    }
    if (formatSec(m.matting_s)) {
      const mm =
        typeof m.matting_model === "string"
          ? ` (${m.matting_model.toUpperCase()})`
          : "";
      perfItems.push(`抠图 ${formatSec(m.matting_s)}${mm}`);
    }
    if (formatSec(m.rife_s)) {
      const fps = typeof m.rife_fps === "number" ? ` (${m.rife_fps}fps)` : "";
      perfItems.push(`插帧 ${formatSec(m.rife_s)}${fps}`);
    }
    if (formatSec(m.upscale_s)) {
      const sc =
        typeof m.upscale_scale === "number" ? ` (${m.upscale_scale}×)` : "";
      perfItems.push(`超分 ${formatSec(m.upscale_s)}${sc}`);
    }
  }

  const hasReferences = Boolean(references && references.length > 0);
  if (
    rows.length === 0 &&
    !negativePrompt &&
    perfItems.length === 0 &&
    diagnostics.length === 0 &&
    !hasReferences
  ) {
    return null;
  }

  // 折叠态 1 行速览（突出 A/B 测试最关键的差异参数）
  const summaryParts: string[] = [];
  if (width && height) summaryParts.push(`${width}×${height}`);
  if (durationSec != null) summaryParts.push(`${durationSec}s`);
  if (steps != null) summaryParts.push(`${steps}步`);
  if (decoderId && isTelaVideo) {
    summaryParts.push(
      decoderId === "vae-fp16"
        ? "VAE FP16"
        : decoderId === "vae-int8"
          ? "VAE INT8"
          : "DWD"
    );
  }
  if (attentionId && isTelaVideo) {
    summaryParts.push(
      attentionId === "dense"
        ? "Dense"
        : attentionId === "spark-full"
          ? "Spark全程"
          : "Spark"
    );
  }
  if (guidanceScale != null && guidanceScale > 1.0) {
    summaryParts.push(`CFG ${guidanceScale}`);
  }
  if (nativeRgba) summaryParts.push("原生RGBA");
  if (seed != null) summaryParts.push(`Seed ${seed}`);
  if (hasReferences && references) {
    summaryParts.push(`参考×${references.length}`);
  }

  const handleCopyAllParams = async (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const lines: string[] = [];
    if (prompt?.trim()) lines.push(`提示词: ${prompt.trim()}`);
    if (negativePrompt) lines.push(`负向提示词: ${negativePrompt}`);
    for (const row of rows) {
      lines.push(`${row.label}: ${row.value}`);
    }
    if (perfItems.length > 0) {
      lines.push(`性能实测: ${perfItems.join(" · ")}`);
    }
    if (diagnostics.length > 0) {
      lines.push(`诊断: ${diagnostics.join(", ")}`);
    }
    const text = lines.join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopiedParams(true);
      toast.success("已复制完整生成参数，可直接用于对比记录");
      window.setTimeout(() => setCopiedParams(false), 1600);
    } catch {
      toast.info(text.slice(0, 200));
    }
  };

  return (
    <details className="group rounded-lg border border-border/65 bg-background/70 text-[11px]">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 px-2 py-1.5 select-none [&::-webkit-details-marker]:hidden">
        <SlidersHorizontal className="size-3 shrink-0 text-primary/80" />
        <span className="shrink-0 font-medium text-foreground/90">
          详细参数
        </span>
        {summaryParts.length > 0 && (
          <span className="min-w-0 flex-1 truncate font-mono text-[10px] text-muted-foreground tabular-nums">
            {summaryParts.join(" · ")}
          </span>
        )}
        <button
          type="button"
          onClick={(e) => void handleCopyAllParams(e)}
          title="复制全部详细参数（方便对比不同参数差异）"
          aria-label="复制全部详细参数"
          className="inline-flex size-5 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          {copiedParams ? (
            <Check className="size-3 text-emerald-500" />
          ) : (
            <Copy className="size-2.5" />
          )}
        </button>
        <ChevronDown className="size-3 shrink-0 text-muted-foreground transition-transform duration-150 group-open:rotate-180" />
      </summary>

      <div className="space-y-2 border-t border-border/60 px-2.5 py-2">
        {rows.length > 0 && (
          <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
            {rows.map((row) => (
              <div
                key={row.label}
                className="flex min-w-0 flex-col border-b border-border/35 pb-1 last:border-b-0"
              >
                <dt className="text-[10px] text-muted-foreground">
                  {row.label}
                </dt>
                <dd
                  title={row.value}
                  className="truncate font-mono text-[10.5px] font-medium text-foreground/90 tabular-nums"
                >
                  {row.value}
                </dd>
              </div>
            ))}
          </dl>
        )}

        {negativePrompt && (
          <div className="space-y-0.5 rounded-md border border-border/50 bg-muted/25 px-2 py-1">
            <div className="text-[10px] font-medium text-muted-foreground">
              负向提示词 (Negative)
            </div>
            <p className="break-words text-[10.5px] leading-relaxed text-foreground/85">
              {negativePrompt}
            </p>
          </div>
        )}

        {dynamicTpl && (
          <div className="space-y-0.5 rounded-md border border-border/50 bg-muted/25 px-2 py-1">
            <div className="text-[10px] font-medium text-muted-foreground">
              动态提示词模板
            </div>
            <p className="line-clamp-3 break-words font-mono text-[10px] text-foreground/80">
              {dynamicTpl}
            </p>
          </div>
        )}

        {hasReferences && onPreviewArtifact && (
          <JobReferenceStrip
            references={references}
            onPreview={onPreviewArtifact}
          />
        )}

        {(perfItems.length > 0 || diagnostics.length > 0) && (
          <div className="space-y-1 border-t border-border/50 pt-1.5 text-[10px] text-muted-foreground">
            {perfItems.length > 0 && (
              <div className="font-mono leading-relaxed tabular-nums">
                {perfItems.join(" · ")}
              </div>
            )}
            {diagnostics.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {diagnostics.map((tag) => (
                  <span
                    key={tag}
                    className="rounded border border-border/60 bg-muted/40 px-1.5 py-0.5 font-mono text-[9.5px]"
                  >
                    {tag}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </details>
  );
}

export function JobExtraActionsCollapsible({
  jobId,
  artifact,
  summary,
  compact,
  onAddArtifactRef,
  onRemoveBackground,
  mattingBusyModel,
  onInterpolateVideo,
  rifeBusy,
  onUpscaleArtifact,
  upscaleBusyEngine,
  canHdRefineVideo,
  onHdRefineVideo,
}: {
  jobId: string;
  artifact: ArtifactMeta;
  summary: CachedArtifactSummary;
  compact: boolean;
  onAddArtifactRef?: (
    jobId: string,
    artifact: CachedArtifactSummary,
    target: ArtifactReuseTarget
  ) => Promise<void>;
  onRemoveBackground?: (model: MattingModelId) => Promise<void>;
  mattingBusyModel?: MattingModelId | null;
  onInterpolateVideo?: () => Promise<void>;
  rifeBusy?: boolean;
  onUpscaleArtifact?: (engine: UpscaleEngineId) => Promise<void>;
  upscaleBusyEngine?: UpscaleEngineId | null;
  canHdRefineVideo?: boolean;
  onHdRefineVideo?: () => void;
}) {
  const isImage = artifact.content_type.startsWith("image/");
  const isVideo = artifact.content_type.startsWith("video/");
  const hasAnyAction = Boolean(
    (isImage || isVideo) &&
      (onAddArtifactRef ||
        onRemoveBackground ||
        onInterpolateVideo ||
        onUpscaleArtifact ||
        (canHdRefineVideo && onHdRefineVideo))
  );
  if (!hasAnyAction) return null;

  const isBusy = Boolean(
    mattingBusyModel != null || rifeBusy || upscaleBusyEngine != null
  );
  const hint = isImage
    ? "去背景 · 超分 · 图生视频 · 修图/重绘"
    : "48fps 插帧 · 超分 · 续写 · 配音";

  return (
    <details className="group rounded-lg border border-border/65 bg-background/70 text-[11px]">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 px-2 py-1.5 select-none [&::-webkit-details-marker]:hidden">
        {isBusy ? (
          <Loader2 className="size-3 shrink-0 animate-spin text-primary" />
        ) : (
          <Wand2 className="size-3 shrink-0 text-primary/80" />
        )}
        <span className="shrink-0 font-medium text-foreground/90">
          附加功能
        </span>
        <span className="min-w-0 flex-1 truncate text-[10px] text-muted-foreground">
          {isBusy ? "正在处理中…" : hint}
        </span>
        <ChevronDown className="size-3 shrink-0 text-muted-foreground transition-transform duration-150 group-open:rotate-180" />
      </summary>
      <div className="space-y-1.5 border-t border-border/60 px-2 py-2">
        <JobReuseActions
          jobId={jobId}
          artifact={artifact}
          summary={summary}
          compact={compact}
          onAddArtifactRef={onAddArtifactRef}
          onRemoveBackground={onRemoveBackground}
          mattingBusyModel={mattingBusyModel}
          onInterpolateVideo={onInterpolateVideo}
          rifeBusy={rifeBusy}
          onUpscaleArtifact={onUpscaleArtifact}
          upscaleBusyEngine={upscaleBusyEngine}
        />
        {canHdRefineVideo && onHdRefineVideo && (
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={onHdRefineVideo}
            title="保持相同 Seed 与提示词，升级为 720p · 4 步 Video VAE FP16 高清重拍"
            className="h-6 gap-1 border-primary/40 bg-primary/8 px-2 text-[11px] text-primary hover:bg-primary/15"
          >
            <Sparkles className="size-3" />
            720p VAE 高清精拍
          </Button>
        )}
      </div>
    </details>
  );
}

export function ParameterChips({ params }: { params?: StoredJobParams }) {
  if (!params) return null;
  const chips: string[] = [];
  if (params.video_mode === "fl2va") {
    chips.push(params.has_last_frame ? "首尾帧图生" : "首帧图生");
  } else if (params.video_mode === "ref2va") {
    chips.push("Ref2VA 参考");
  } else if (params.video_mode === "remake") {
    chips.push("Viggle 换人/编辑");
  } else if (params.video_mode === "extend") {
    chips.push(params.extend_anchor === "head" ? "开头续写" : "视频续写");
  } else if (params.video_mode === "dub") {
    chips.push("无损配音");
  }
  if (params.has_canvas) {
    chips.push(params.has_mask ? "遮罩重绘" : "图生图");
  }
  if (params.facefix) {
    chips.push("FaceFix");
  }
  if (typeof params.denoise === "number" && params.denoise < 0.999) {
    chips.push(`去噪 ${params.denoise.toFixed(2)}`);
  }
  if (params.remake_pins) {
    chips.push(`Pins ${params.remake_pins}`);
  }
  if (params.match_ref_size) {
    chips.push("跟随首图尺寸");
  } else if (params.width && params.height) {
    chips.push(`${params.width}×${params.height}`);
  }
  if (typeof params.duration_sec === "number") {
    chips.push(`${params.duration_sec}s`);
  }
  if (params.audio_mode === "forced") {
    chips.push("保留原声");
  } else if (typeof params.generate_audio === "boolean") {
    chips.push(params.generate_audio ? "立体声" : "静音");
  }
  if (typeof params.steps === "number") {
    chips.push(`Steps ${params.steps}`);
  }
  if (typeof params.guidance_scale === "number" && params.guidance_scale > 1.0) {
    chips.push(`CFG ${params.guidance_scale}`);
  }
  if (params.native_rgba) {
    chips.push("原生 RGBA");
  }
  if (params.remove_background) {
    chips.push(
      `透明 PNG · ${(params.matting_model ?? "ben2") === "birefnet" ? "BiRefNet" : "BEN2"}`
    );
  }
  if (typeof params.ref_count === "number" && params.ref_count > 0) {
    chips.push(`${params.ref_count} 张参考图`);
  }
  if (typeof params.ref_video_count === "number" && params.ref_video_count > 0) {
    chips.push(`${params.ref_video_count} 段参考视频`);
  }
  if (typeof params.ref_audio_count === "number" && params.ref_audio_count > 0) {
    chips.push(`${params.ref_audio_count} 段参考音频`);
  }
  if (typeof params.seed === "number") {
    chips.push(`Seed ${params.seed}`);
  }
  if (params.variation_strength && params.variation_seed != null) {
    chips.push(
      `随机 ${params.variation_strength}% · 变化种子 ${params.variation_seed}`
    );
  }
  if (params.dynamic_prompt_template) {
    chips.push("动态提示词");
  }
  if (chips.length === 0) return null;

  return (
    <div className="flex flex-wrap items-center gap-1">
      {chips.map((label) => (
        <span
          key={label}
          className="inline-flex rounded border border-border/70 bg-background/80 px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground tabular-nums"
        >
          {label}
        </span>
      ))}
    </div>
  );
}

function shortRefBadgeLabel(ref: ReferenceInputMeta): string {
  if (ref.role === "first_frame") return "首帧";
  if (ref.role === "last_frame") return "尾帧";
  if (ref.role === "canvas") return "底图";
  if (ref.role === "mask") return "遮罩";
  if (ref.role === "extend_video") return "续写源";
  if (ref.role === "dub_video") return "配音源";
  const m = /^<(Picture|Video|Audio)\s+(\d+)>$/.exec(ref.label);
  if (m) {
    const idx = m[2];
    if (m[1] === "Picture") return `图${idx}`;
    if (m[1] === "Video") return `视频${idx}`;
    return `音频${idx}`;
  }
  return ref.label;
}

export function JobReferenceStrip({
  references,
  onPreview,
}: {
  references?: ReferenceInputMeta[];
  onPreview: (item: LightboxMediaItem) => void;
}) {
  if (!references || references.length === 0) return null;

  const openRef = (ref: ReferenceInputMeta) => {
    onPreview({
      filename: ref.original_filename?.trim() || ref.filename,
      content_type: ref.content_type,
      size_bytes: ref.size_bytes,
      download_url: ref.download_url,
      title_label: ref.label,
    });
  };

  return (
    <div className="space-y-1 rounded-lg border border-border/60 bg-background/60 p-1.5">
      <div className="flex items-center justify-between px-0.5 text-[10px] font-medium text-muted-foreground">
        <span>参考素材 ({references.length})</span>
        <span className="text-[9px] font-normal opacity-80">点击预览原件</span>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        {references.map((ref) => {
          const badge = shortRefBadgeLabel(ref);
          const isImage = ref.content_type.startsWith("image/");
          const isVideo = ref.content_type.startsWith("video/");
          const displayName = ref.original_filename?.trim() || ref.filename;
          const tip = `${ref.label} · ${displayName} (${formatBytes(ref.size_bytes)})`;

          if (isImage) {
            return (
              <button
                key={`${ref.role}-${ref.filename}`}
                type="button"
                onClick={() => openRef(ref)}
                title={tip}
                className="group relative h-9 w-9 shrink-0 overflow-hidden rounded-md border border-border/80 bg-muted transition-all hover:border-primary hover:ring-1 hover:ring-primary/40"
                style={CHECKERBOARD_STYLE}
              >
                <img
                  src={ref.download_url}
                  alt={tip}
                  loading="lazy"
                  className="h-full w-full object-cover transition-transform duration-150 group-hover:scale-105"
                />
                <span className="absolute right-0 bottom-0 left-0 bg-black/68 px-0.5 py-[1px] text-center text-[9px] leading-tight font-medium text-white">
                  {badge}
                </span>
              </button>
            );
          }

          if (isVideo) {
            return (
              <button
                key={`${ref.role}-${ref.filename}`}
                type="button"
                onClick={() => openRef(ref)}
                title={tip}
                className="group relative flex h-9 w-12 shrink-0 items-center justify-center overflow-hidden rounded-md border border-border/80 bg-black/85 transition-all hover:border-primary hover:ring-1 hover:ring-primary/40"
              >
                {ref.thumbnail_url ? (
                  <img
                    src={ref.thumbnail_url}
                    alt={tip}
                    loading="lazy"
                    className="h-full w-full object-cover opacity-85 transition-transform duration-150 group-hover:scale-105"
                  />
                ) : (
                  <FileVideo className="size-4 text-primary/80" />
                )}
                <span className="absolute top-0.5 right-0.5 flex size-3.5 items-center justify-center rounded-full bg-black/75 text-white">
                  <Play className="ml-[1px] size-2 fill-current" />
                </span>
                <span className="absolute right-0 bottom-0 left-0 bg-black/70 px-0.5 py-[1px] text-center text-[9px] leading-tight font-medium text-white">
                  {badge}
                </span>
              </button>
            );
          }

          return (
            <button
              key={`${ref.role}-${ref.filename}`}
              type="button"
              onClick={() => openRef(ref)}
              title={tip}
              className="inline-flex h-7 max-w-[140px] items-center gap-1 rounded-md border border-amber-500/35 bg-amber-500/10 px-2 text-[10px] font-medium text-amber-700 transition-colors hover:bg-amber-500/20 dark:text-amber-300"
            >
              <FileAudio className="size-3 shrink-0" />
              <span className="shrink-0">{badge}</span>
              <span className="truncate font-normal opacity-80">
                {displayName}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function formatLocalizedTimestamp(
  unixSec?: number | null,
  fallbackIso?: string | null
): { short: string; full: string } | null {
  let ms: number | null = null;
  if (typeof unixSec === "number" && Number.isFinite(unixSec) && unixSec > 0) {
    ms = unixSec >= 1e11 ? unixSec : unixSec * 1000;
  } else if (fallbackIso) {
    const parsed = Date.parse(fallbackIso);
    if (Number.isFinite(parsed)) ms = parsed;
  }
  if (ms === null) return null;

  const date = new Date(ms);
  const now = new Date();
  const sameYear = date.getFullYear() === now.getFullYear();
  const sameDay =
    sameYear &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();

  let short: string;
  let full: string;
  try {
    short = new Intl.DateTimeFormat(
      undefined,
      sameDay
        ? { hour: "2-digit", minute: "2-digit", hour12: false }
        : sameYear
          ? {
              month: "2-digit",
              day: "2-digit",
              hour: "2-digit",
              minute: "2-digit",
              hour12: false,
            }
          : {
              year: "numeric",
              month: "2-digit",
              day: "2-digit",
              hour: "2-digit",
              minute: "2-digit",
              hour12: false,
            }
    ).format(date);

    full = new Intl.DateTimeFormat(undefined, {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
      timeZoneName: "short",
    }).format(date);
  } catch {
    short = date.toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    });
    full = date.toLocaleString();
  }

  return { short, full };
}

export function JobGeneratedTimeBadge({
  startedAtTs,
  fallbackIso,
}: {
  startedAtTs?: number | null;
  fallbackIso?: string | null;
}) {
  const formatted = formatLocalizedTimestamp(startedAtTs, fallbackIso);
  if (!formatted) return null;
  return (
    <span
      title={`开始生成时间（本地时区）：${formatted.full}`}
      className="inline-flex h-5 items-center gap-1 rounded-full border border-border/70 bg-muted/40 px-2 text-[10px] font-normal text-muted-foreground tabular-nums"
    >
      <CalendarClock className="size-2.5 shrink-0" />
      <span>{formatted.short}</span>
    </span>
  );
}

export function OwnerBadge({
  showOwnerBadge,
  effectiveOwnerId,
  viewerUserId,
}: {
  showOwnerBadge: boolean;
  effectiveOwnerId: string | null;
  viewerUserId: string | null;
}) {
  if (!effectiveOwnerId) {
    return (
      <Badge
        variant="outline"
        title="未标记用户归属，所有访客均可直接查看、复用与删除"
        className="h-5 gap-1 border-sky-500/35 bg-sky-500/10 text-[10px] font-medium text-sky-700 dark:text-sky-300"
      >
        <Globe className="size-2.5" />
        公开
      </Badge>
    );
  }
  if (!showOwnerBadge) return null;
  const isSelf = Boolean(viewerUserId && effectiveOwnerId === viewerUserId);
  const shortId =
    effectiveOwnerId.length > 12
      ? `${effectiveOwnerId.slice(0, 12)}…`
      : effectiveOwnerId;
  return (
    <Badge
      variant="outline"
      title={`归属用户 ID：${effectiveOwnerId}`}
      className={cn(
        "h-5 gap-1 font-mono text-[10px] font-medium",
        isSelf
          ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
          : "border-violet-500/35 bg-violet-500/10 text-violet-700 dark:text-violet-300"
      )}
    >
      <User className="size-2.5" />
      {isSelf ? "本人" : shortId}
    </Badge>
  );
}

export function JobMediaBox({
  artifact,
  aspectClass,
  isPlaying,
  coverThumbUrl,
  onStartPlay,
  onPreviewArtifact,
}: {
  artifact: ArtifactMeta;
  aspectClass: string;
  isPlaying: boolean;
  coverThumbUrl: string | null;
  onStartPlay: (filename: string) => void;
  onPreviewArtifact: (artifact: ArtifactMeta) => void;
}) {
  const isImage = artifact.content_type.startsWith("image/");
  const isVideo = artifact.content_type.startsWith("video/");
  const versionedUrl = buildVersionedMediaUrl(
    artifact.download_url,
    artifact.sha256
  );

  const [cachedBlobUrl, setCachedBlobUrl] = useState<string | null>(() =>
    isVideo ? peekCachedMediaUrl(artifact.download_url, artifact.sha256) : null
  );
  const [isCachingVideo, setIsCachingVideo] = useState(false);

  useEffect(() => {
    if (!isVideo) {
      setCachedBlobUrl(null);
      return;
    }
    const immediate = peekCachedMediaUrl(
      artifact.download_url,
      artifact.sha256
    );
    if (immediate) {
      setCachedBlobUrl(immediate);
      return;
    }
    let active = true;
    void lookupCachedMediaUrl(artifact.download_url, artifact.sha256).then(
      (hit) => {
        if (active && hit) {
          setCachedBlobUrl(hit);
        }
      }
    );
    return () => {
      active = false;
    };
  }, [isVideo, artifact.download_url, artifact.sha256]);

  const handleCoverPlayClick = async () => {
    if (cachedBlobUrl) {
      onStartPlay(artifact.filename);
      return;
    }
    setIsCachingVideo(true);
    try {
      const resolved = await ensureCachedMediaUrl(
        artifact.download_url,
        artifact.sha256
      );
      if (resolved.startsWith("blob:")) {
        setCachedBlobUrl(resolved);
      }
    } finally {
      setIsCachingVideo(false);
      onStartPlay(artifact.filename);
    }
  };

  const handleNativeVideoPlay = () => {
    if (cachedBlobUrl || isCachingVideo) return;
    setIsCachingVideo(true);
    void ensureCachedMediaUrl(artifact.download_url, artifact.sha256)
      .then((resolved) => {
        if (resolved.startsWith("blob:")) {
          setCachedBlobUrl(resolved);
        }
      })
      .finally(() => {
        setIsCachingVideo(false);
      });
  };

  const videoSrc = cachedBlobUrl ?? versionedUrl;
  const isLocallyCached = Boolean(cachedBlobUrl);

  return (
    <div
      style={isImage ? CHECKERBOARD_STYLE : undefined}
      className={cn(
        "group relative flex w-full items-center justify-center overflow-hidden bg-black/90",
        aspectClass
      )}
    >
      {isImage ? (
        <>
          <img
            src={versionedUrl}
            alt={artifact.filename}
            loading="lazy"
            onClick={() => onPreviewArtifact(artifact)}
            className="h-full w-full cursor-zoom-in object-contain transition-transform duration-200 group-hover:scale-[1.015]"
          />
          <button
            type="button"
            onClick={() => onPreviewArtifact(artifact)}
            aria-label={`放大预览 ${artifact.filename}`}
            className="absolute right-2 bottom-2 inline-flex items-center gap-1 rounded-md bg-black/65 px-2 py-1 text-[11px] font-medium text-white opacity-90 backdrop-blur-xs transition-opacity hover:bg-black/80 hover:opacity-100"
          >
            <Maximize2 className="size-3" />
            <span>预览</span>
          </button>
        </>
      ) : isVideo ? (
        !isPlaying && coverThumbUrl ? (
          <button
            type="button"
            disabled={isCachingVideo}
            onClick={() => void handleCoverPlayClick()}
            aria-label={`点击播放并缓存 ${artifact.filename}`}
            className="relative h-full w-full"
          >
            <img
              src={coverThumbUrl}
              alt={`${artifact.filename} 封面缩略图`}
              loading="lazy"
              className="h-full w-full object-contain"
            />
            {isLocallyCached && (
              <span className="absolute top-2 left-2 rounded-full bg-emerald-600/85 px-2 py-0.5 text-[10px] font-medium text-white backdrop-blur-xs">
                已缓存
              </span>
            )}
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-black/35 transition-colors hover:bg-black/20">
              <span className="flex size-10 items-center justify-center rounded-full bg-primary/90 text-primary-foreground shadow-md">
                {isCachingVideo ? (
                  <Loader2 className="size-4 animate-spin" />
                ) : (
                  <Play className="ml-0.5 size-4 fill-current" />
                )}
              </span>
              <span className="rounded bg-black/75 px-2 py-0.5 text-[10px] font-medium text-white">
                {isCachingVideo
                  ? "正在缓存到浏览器…"
                  : isLocallyCached
                    ? `秒开播放 · 已缓存 (${formatBytes(artifact.size_bytes)})`
                    : `点击播放并缓存 (${formatBytes(artifact.size_bytes)})`}
              </span>
            </div>
          </button>
        ) : (
          <div className="relative flex h-full w-full items-center justify-center">
            {isLocallyCached && (
              <span
                title="已缓存在本地浏览器，刷新或切换视图无需重新下载"
                className="pointer-events-none absolute top-2 left-2 z-10 rounded-full bg-emerald-600/85 px-2 py-0.5 text-[10px] font-medium text-white backdrop-blur-xs"
              >
                已缓存
              </span>
            )}
            <video
              controls
              autoPlay={isPlaying}
              preload="metadata"
              poster={coverThumbUrl ?? undefined}
              src={videoSrc}
              onPlay={handleNativeVideoPlay}
              className="h-full w-full object-contain"
            />
          </div>
        )
      ) : (
        <div className="p-4 text-xs text-muted-foreground">
          非媒体文件，请点击下载查看
        </div>
      )}
    </div>
  );
}

export function JobReuseActions({
  jobId,
  artifact,
  summary,
  compact,
  onAddArtifactRef,
  onRemoveBackground,
  mattingBusyModel,
  onInterpolateVideo,
  rifeBusy,
  onUpscaleArtifact,
  upscaleBusyEngine,
}: {
  jobId: string;
  artifact: ArtifactMeta;
  summary: CachedArtifactSummary;
  compact: boolean;
  onAddArtifactRef?: (
    jobId: string,
    artifact: CachedArtifactSummary,
    target: ArtifactReuseTarget
  ) => Promise<void>;
  onRemoveBackground?: (model: MattingModelId) => Promise<void>;
  mattingBusyModel?: MattingModelId | null;
  onInterpolateVideo?: () => Promise<void>;
  rifeBusy?: boolean;
  onUpscaleArtifact?: (engine: UpscaleEngineId) => Promise<void>;
  upscaleBusyEngine?: UpscaleEngineId | null;
}) {
  const isImage = artifact.content_type.startsWith("image/");
  const isVideo = artifact.content_type.startsWith("video/");
  if (
    (!onAddArtifactRef &&
      !onRemoveBackground &&
      !onInterpolateVideo &&
      !onUpscaleArtifact) ||
    (!isImage && !isVideo)
  ) {
    return null;
  }

  return (
    <div className="flex flex-wrap items-center gap-1">
      {isImage && onRemoveBackground && (
        <>
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={mattingBusyModel != null}
            onClick={() => void onRemoveBackground("ben2")}
            title="使用 BEN2 ONNX（213MB · CPU）极速抠出透明背景 RGBA PNG"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            {mattingBusyModel === "ben2" ? (
              <Loader2 className="size-3 animate-spin text-primary" />
            ) : (
              <Eraser className="size-3 text-primary" />
            )}
            {compact ? "去背景" : "一键去背景 (BEN2)"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={mattingBusyModel != null}
            onClick={() => void onRemoveBackground("birefnet")}
            title="使用 BiRefNet Matting ONNX（897MB · CPU）精细抠出发丝与半透明边缘"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            {mattingBusyModel === "birefnet" ? (
              <Loader2 className="size-3 animate-spin text-primary" />
            ) : (
              <Eraser className="size-3 text-sky-500" />
            )}
            {compact ? "发丝精抠" : "发丝精抠 (BiRefNet)"}
          </Button>
        </>
      )}
      {onUpscaleArtifact && (
        <>
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={upscaleBusyEngine != null}
            onClick={() => void onUpscaleArtifact("seedvr2_3b")}
            title="原生 Tela SeedVR2 3B INT8 2× 细节重绘超分（Lab 色彩锁定，支持图片与视频）"
            className="h-6 gap-1 border-violet-500/35 bg-violet-500/8 px-1.5 text-[11px] text-violet-700 hover:bg-violet-500/15 dark:text-violet-300"
          >
            {upscaleBusyEngine === "seedvr2_3b" ? (
              <Loader2 className="size-3 animate-spin" />
            ) : (
              <Sparkles className="size-3" />
            )}
            {compact ? "SeedVR2 2×" : "超分 SeedVR2 2×"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={upscaleBusyEngine != null}
            onClick={() => void onUpscaleArtifact("seedvr2_7b")}
            title="原生 Tela SeedVR2 7B Sharp INT8 2× 极致锐利超分"
            className="h-6 gap-1 border-violet-500/30 bg-violet-500/6 px-1.5 text-[11px] text-violet-700 hover:bg-violet-500/15 dark:text-violet-300"
          >
            {upscaleBusyEngine === "seedvr2_7b" ? (
              <Loader2 className="size-3 animate-spin" />
            ) : (
              <Sparkles className="size-3" />
            )}
            {compact ? "7B 2×" : "SeedVR2 7B 2×"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={upscaleBusyEngine != null}
            onClick={() => void onUpscaleArtifact("relayvsr_x4")}
            title="原生 Tela RelayVSR ×4 极致四倍超分（一步直出 4× 放大）"
            className="h-6 gap-1 border-emerald-500/35 bg-emerald-500/8 px-1.5 text-[11px] text-emerald-700 hover:bg-emerald-500/15 dark:text-emerald-300"
          >
            {upscaleBusyEngine === "relayvsr_x4" ? (
              <Loader2 className="size-3 animate-spin" />
            ) : (
              <Sparkles className="size-3" />
            )}
            {compact ? "Relay 4×" : "RelayVSR 4×"}
          </Button>
        </>
      )}
      {isImage && onAddArtifactRef && (
        <>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-first-frame")
            }
            title="零上传设为 FL2VA 首帧图生视频"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Film className="size-3 text-primary" />
            {compact ? "图生视频" : "设为首帧图生"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "wan22-i2v")
            }
            title="零上传使用 Wan 2.2 A14B (Diffusers 4-bit) 图生视频"
            className="h-6 gap-1 border-indigo-500/35 bg-indigo-500/8 px-1.5 text-[11px] text-indigo-700 hover:bg-indigo-500/15 dark:text-indigo-300"
          >
            <Film className="size-3" />
            {compact ? "Wan 2.2 图生" : "Wan 2.2 图生视频"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-ref-image")
            }
            title="零上传加入 Ref2VA 多图参考槽位"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Clapperboard className="size-3 text-primary" />
            {compact ? "Ref2VA 参考" : "加入 Ref2VA 参考图"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() => void onAddArtifactRef(jobId, summary, "ideogram-ref")}
            title="零上传加入当前生图模型的参考图槽位（FLUX 3 / Qwen 2.1 / Ideogram）"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Wand2 className="size-3 text-primary" />
            {compact ? "参考修图" : "用作参考图编辑"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "image-canvas-inpaint")
            }
            title="零上传作为底图并直接打开画笔遮罩局部重绘 / FaceFix"
            className="h-6 gap-1 border-rose-500/35 bg-rose-500/8 px-1.5 text-[11px] text-rose-700 hover:bg-rose-500/15 dark:text-rose-300"
          >
            <Paintbrush className="size-3" />
            {compact ? "涂抹重绘" : "局部涂抹重绘"}
          </Button>
        </>
      )}
      {isVideo && onInterpolateVideo && (
        <Button
          type="button"
          size="xs"
          variant="outline"
          disabled={Boolean(rifeBusy)}
          onClick={() => void onInterpolateVideo()}
          title="使用零 PyTorch ONNX GPU（RIFE 4.25 Lite）将 24fps 视频一键补帧为 48fps 丝滑播放并保留原音轨"
          className="h-6 gap-1 border-sky-500/35 bg-sky-500/8 px-1.5 text-[11px] text-sky-700 hover:bg-sky-500/15 dark:text-sky-300"
        >
          {rifeBusy ? (
            <Loader2 className="size-3 animate-spin" />
          ) : (
            <FastForward className="size-3" />
          )}
          {compact ? "48fps 插帧" : "48fps 丝滑插帧"}
        </Button>
      )}
      {isVideo && onAddArtifactRef && (
        <>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-extend")
            }
            title="零上传作为 Tela 原生视音频无缝续写源（--extend）"
            className="h-6 gap-1 border-emerald-500/35 bg-emerald-500/8 px-1.5 text-[11px] text-emerald-700 hover:bg-emerald-500/15 dark:text-emerald-300"
          >
            <FastForward className="size-3" />
            {compact ? "原生续写" : "视音频无缝续写"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() => void onAddArtifactRef(jobId, summary, "video-dub")}
            title="零上传进行 Tela 无损视频 AI 配音（--dub，保留原画质仅生成 32kHz 立体声）"
            className="h-6 gap-1 border-amber-500/35 bg-amber-500/8 px-1.5 text-[11px] text-amber-800 hover:bg-amber-500/15 dark:text-amber-300"
          >
            <Volume2 className="size-3" />
            {compact ? "无损配音" : "无损 AI 配音"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-first-frame")
            }
            title="抽取视频尾帧作为下一段视频的首帧续写"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <ImageIcon className="size-3 text-primary" />
            {compact ? "尾帧续写" : "抽尾帧续写"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-ref-video")
            }
            title="零上传作为 Ref2VA 参考视频进行重拍或主体替换"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Clapperboard className="size-3 text-primary" />
            {compact ? "参考重拍" : "Ref2VA 参考视频"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "ideogram-ref-frame")
            }
            title="截取视频尾帧并加入 Ideogram 4.6 参考图"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Wand2 className="size-3 text-primary" />
            {compact ? "尾帧修图" : "抽尾帧修图"}
          </Button>
        </>
      )}
    </div>
  );
}

function formatEtaBrief(seconds: number | null | undefined): string | null {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return null;
  }
  const s = Math.max(0, Math.round(seconds));
  if (s < 1) return null;
  if (s < 60) return `约 ${s} 秒`;
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  if (mins < 60) {
    return rem >= 5 ? `约 ${mins} 分 ${rem} 秒` : `约 ${mins} 分钟`;
  }
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? `约 ${hrs} 小时 ${remMins} 分` : `约 ${hrs} 小时`;
}

export function JobActiveProgress({
  snap,
  onCancel,
}: {
  snap: JobProgressSnapshot;
  onCancel?: () => void;
}) {
  if (snap.status === "queued") {
    const pos = snap.queue_position;
    const waitLabel = formatEtaBrief(snap.queue_wait_seconds);
    const totalLabel = formatEtaBrief(snap.eta_seconds);
    const loadS =
      typeof snap.estimated_load_seconds === "number" &&
      Number.isFinite(snap.estimated_load_seconds)
        ? Math.round(snap.estimated_load_seconds)
        : null;
    const loadHint =
      loadS === null
        ? null
        : loadS <= 0
          ? "免换模"
          : `含约 ${loadS}s 载入`;
    const missingGib =
      typeof snap.missing_weights_gib === "number" &&
      snap.missing_weights_gib > 0.01
        ? snap.missing_weights_gib
        : null;

    return (
      <div className="space-y-1 text-[11px] text-muted-foreground tabular-nums">
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5">
          <span>
            {pos !== null
              ? `排队第 ${pos} 位${waitLabel ? ` · 预计等待 ${waitLabel}` : ""}`
              : snap.message || "等待调度中..."}
          </span>
          {(loadHint || totalLabel) && (
            <span className="text-[10.5px] text-muted-foreground/90">
              {loadHint ? `${loadHint}` : ""}
              {loadHint && totalLabel ? " · " : ""}
              {totalLabel ? `总完成${totalLabel}` : ""}
            </span>
          )}
        </div>
        {missingGib !== null && (
          <div className="text-[10.5px] text-amber-600 dark:text-amber-400">
            需首次下载约 {missingGib.toFixed(1)} GiB 权重（预估不含网速耗时）
          </div>
        )}
      </div>
    );
  }

  const remLabel = formatEtaBrief(snap.eta_seconds);
  const missingGib =
    typeof snap.missing_weights_gib === "number" &&
    snap.missing_weights_gib > 0.01
      ? snap.missing_weights_gib
      : null;
  const previewUrl = snap.preview_data_url || null;

  return (
    <div className="space-y-1.5">
      {previewUrl && (
        <div className="relative overflow-hidden rounded-lg border border-border/80 bg-black/85">
          <img
            src={previewUrl}
            alt="实时去噪预览草图"
            className="mx-auto max-h-44 w-full object-contain"
          />
          <div className="pointer-events-none absolute top-1.5 left-1.5 rounded bg-black/70 px-1.5 py-0.5 font-mono text-[10px] font-medium text-white backdrop-blur-xs">
            实时去噪草图
            {snap.step > 0 && snap.total_steps > 0
              ? ` · 第 ${snap.step}/${snap.total_steps} 步`
              : ""}
          </div>
          {onCancel && (
            <Button
              type="button"
              size="xs"
              variant="destructive"
              onClick={onCancel}
              title="在当前步边界立即中止，保留已驻留显存权重，免去下次冷重载"
              className="absolute right-1.5 bottom-1.5 h-6 gap-1 px-2 text-[10.5px] shadow-sm"
            >
              <Ban className="size-3" />
              立即取消止损
            </Button>
          )}
        </div>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground tabular-nums">
        <span>{snap.message || JOB_STAGE_LABELS[snap.stage]}</span>
        {remLabel && (
          <span className="shrink-0 font-mono text-[10.5px] text-muted-foreground/90">
            预计剩余 {remLabel}
          </span>
        )}
      </div>
      {missingGib !== null && (
        <div className="text-[10.5px] text-amber-600 dark:text-amber-400 tabular-nums">
          含首次下载约 {missingGib.toFixed(1)} GiB 权重（不含网速耗时）
        </div>
      )}
    </div>
  );
}

export function JobElapsedBadge({
  elapsedLabel,
  stepDurationTip,
}: {
  elapsedLabel: string | null;
  stepDurationTip?: string;
}) {
  if (!elapsedLabel) return null;
  return (
    <span
      title={stepDurationTip}
      className="inline-flex h-5 items-center gap-1 rounded-full border border-border/70 bg-background/80 px-2 font-mono text-[10px] font-medium text-muted-foreground tabular-nums"
    >
      <Clock className="size-2.5 shrink-0" />
      <span>耗时 {elapsedLabel}</span>
    </span>
  );
}
