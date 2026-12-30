import {
  Clapperboard,
  Clock,
  Download,
  Film,
  Maximize2,
  Play,
  Sparkles,
  StepForward,
  User,
  Wand2,
} from "lucide-react";
import { motion } from "motion/react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  JOB_STAGE_LABELS,
  buildArtifactDownloadUrl,
  formatBytes,
} from "../constants";
import type {
  ArtifactMeta,
  ArtifactReuseTarget,
  CachedArtifactSummary,
  InferenceMetrics,
  JobProgressSnapshot,
  JobStatus,
  StoredJobParams,
} from "../types";

const PREPARE_LABELS: Record<string, string> = {
  load_or_reuse: "主干加载或复用",
  hyperflow_setup: "主干优化",
  attention: "注意力设置",
  cache_compile_ffn: "缓存与编译",
  bind_components: "组件绑定",
  lora: "LoRA 挂载",
  swap_plan: "显存规划",
  resident_transfer: "常驻权重迁移",
  cuda_sync: "CUDA 同步等待",
  offload_setup: "换页设置",
  resident_compile: "常驻后编译检查",
  state_snapshot: "状态快照",
};

function processorCounts(counts?: Record<string, number>) {
  return Object.entries(counts ?? {})
    .map(([name, count]) => name + " × " + count)
    .join("、");
}

export function JobBackendDetails({ metrics }: { metrics?: InferenceMetrics }) {
  if (!metrics) return null;
  if (metrics.engine_reused != null) {
    const stages = metrics.stage_wall_s;
    const time = (n?: number) => n == null ? "—" : n.toFixed(1) + "s";
    return (
      <details className="text-xs text-muted-foreground">
        <summary className="cursor-pointer">
          Tela · {metrics.engine_reused ? "已复用引擎" : "新装载"} · 第 {metrics.session_run} 条 · 生成 {time(metrics.elapsed_s)}
        </summary>
        <p>装载 {time(metrics.load_s)} · 文本 {time(stages?.encode)}{metrics.cache_hit && "（命中缓存）"} · DiT {time(stages?.dit)} · 解码 {time(stages?.decode)} · {stages?.save != null ? "保存 " + time(stages.save) : "封装 " + time(stages?.mux)}</p>
        <p>执行合计 {time(metrics.total_s)} · 引擎峰值 {metrics.tela_peak_gib?.toFixed(2)} GiB</p>
      </details>
    );
  }
  const segments = Object.keys(metrics)
    .filter((key) => /^segment_\d+$/.test(key))
    .map((key) => Number(key.slice(8)))
    .sort((a, b) => a - b);
  if (segments.length) {
    return (
      <details className="text-[11px] text-muted-foreground">
        <summary className="cursor-pointer">分段推理详情</summary>
        {segments.map((id) => (
          <div className="mt-1 pl-2" key={id}>
            第 {id} 段
            <JobBackendDetails metrics={metrics[`segment_${id}`]} />
          </div>
        ))}
      </details>
    );
  }
  const timings = Object.entries(metrics.dit_prepare_s ?? {});
  if (!metrics.attention && !timings.length) return null;
  const low = metrics.attention_low_noise;
  const notes = new Set([
    ...(metrics.attention_notes ?? []),
    ...(metrics.attention_low_noise_notes ?? []),
  ]);
  return (
    <details className="min-w-0 text-[11px] leading-relaxed text-muted-foreground">
      <summary className="cursor-pointer break-words hover:text-foreground">
        {low ? "高噪" : "注意力"} {metrics.attention ?? "未设置"}
        {low && " · 低噪 " + low}
        {timings.length > 0 && (
          <> · 主干准备 {timings.reduce((sum, [, s]) => sum + s, 0).toFixed(2)} 秒</>
        )}
      </summary>
      <div className="mt-1 space-y-1 rounded-md bg-muted/50 px-2 py-1.5">
        {metrics.attention_requested && (
          <p>请求 {metrics.attention_requested} · 预选 {metrics.attention_planned}</p>
        )}
        {processorCounts(metrics.attention_processors) && (
          <p>{low && "高噪"}处理器 {processorCounts(metrics.attention_processors)}</p>
        )}
        {processorCounts(metrics.attention_low_noise_processors) && (
          <p>低噪处理器 {processorCounts(metrics.attention_low_noise_processors)}</p>
        )}
        {[...notes].map((note) => <p key={note}>{note}</p>)}
        {metrics.dit_handle_reused != null && (
          <p>{metrics.dit_handle_reused ? "已复用主干对象" : "已重新加载主干"}</p>
        )}
        {timings.map(([name, seconds]) => (
          <div key={name} className="flex justify-between gap-2 tabular-nums">
            <span>{PREPARE_LABELS[name] ?? name}</span>
            <span>{seconds.toFixed(3)} 秒</span>
          </div>
        ))}
      </div>
    </details>
  );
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

/** 计算任务实际生成耗时（优先 started_at -> finished_at，缺失时回退 created_at）。 */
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
  if (totalSec < 60) {
    return `${totalSec.toFixed(1)} 秒`;
  }
  const mins = Math.floor(totalSec / 60);
  const remSec = Math.round(totalSec % 60);
  if (remSec === 60) {
    return `${mins + 1} 分`;
  }
  if (remSec === 0) {
    return `${mins} 分`;
  }
  return `${mins} 分 ${remSec} 秒`;
}

export function ParameterChips({ params }: { params?: StoredJobParams }) {
  if (!params) return null;
  const chips: string[] = [];
  if (params.width && params.height) {
    chips.push(`${params.width}×${params.height}`);
  }
  if (typeof params.duration_sec === "number") {
    chips.push(`${params.duration_sec}s`);
  }
  if (typeof params.steps === "number") {
    chips.push(`Steps ${params.steps}`);
  }
  if (typeof params.guidance_scale === "number") {
    chips.push(`CFG ${params.guidance_scale}`);
  }
  if (typeof params.creativity === "number" && params.creativity > 0) {
    chips.push(`创意 ${params.creativity.toFixed(2)}`);
  }
  if (typeof params.seed === "number") {
    chips.push(`Seed ${params.seed}`);
  }
  if (params.variation_strength && params.variation_seed != null) {
    chips.push(`随机 ${params.variation_strength}% · 变化种子 ${params.variation_seed}`);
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

export function OwnerBadge({
  showOwnerBadge,
  effectiveOwnerId,
  viewerUserId,
}: {
  showOwnerBadge: boolean;
  effectiveOwnerId: string | null;
  viewerUserId: string | null;
}) {
  if (!showOwnerBadge) return null;
  if (!effectiveOwnerId) {
    return (
      <Badge
        variant="outline"
        title="历史未标记用户的任务"
        className="h-5 gap-1 border-border/80 bg-muted/60 text-[10px] font-normal text-muted-foreground"
      >
        <User className="size-2.5" />
        未标记
      </Badge>
    );
  }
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
            src={artifact.download_url}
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
            onClick={() => onStartPlay(artifact.filename)}
            aria-label={`点击按需加载并播放 ${artifact.filename}`}
            className="relative h-full w-full"
          >
            <img
              src={coverThumbUrl}
              alt={`${artifact.filename} 封面缩略图`}
              loading="lazy"
              className="h-full w-full object-contain"
            />
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-black/35 transition-colors hover:bg-black/20">
              <span className="flex size-10 items-center justify-center rounded-full bg-primary/90 text-primary-foreground shadow-md">
                <Play className="ml-0.5 size-4 fill-current" />
              </span>
              <span className="rounded bg-black/75 px-2 py-0.5 text-[10px] font-medium text-white">
                点击播放 ({formatBytes(artifact.size_bytes)})
              </span>
            </div>
          </button>
        ) : (
          <video
            controls
            autoPlay={isPlaying}
            preload="none"
            poster={coverThumbUrl ?? undefined}
            src={artifact.download_url}
            className="h-full w-full object-contain"
          />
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
  onUpscaleVideo,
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
  onUpscaleVideo?: (
    jobId: string,
    artifact: CachedArtifactSummary,
    targetVariant: "video_pruned_fl2va" | "video_pro_fl2va"
  ) => Promise<void>;
}) {
  const isImage = artifact.content_type.startsWith("image/");
  const isVideo = artifact.content_type.startsWith("video/");
  if (!onAddArtifactRef || (!isImage && !isVideo)) return null;

  return (
    <div className="flex flex-wrap items-center gap-1">
      {isImage && (
        <>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() => void onAddArtifactRef(jobId, summary, "image-edit")}
            title="将此图加入图像编辑参考图"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Wand2 className="size-3 text-primary" />
            {compact ? "图编" : "引用到图像编辑"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-first-frame")
            }
            title="设为视频生成首帧"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Film className="size-3 text-primary" />
            设为首帧
          </Button>
        </>
      )}
      {isVideo && (
        <>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-last-frame-continue")
            }
            title="零上传自动截取视频最后一帧作为下一段视频首帧"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <StepForward className="size-3 text-primary" />
            {compact ? "续拍" : "截尾帧续拍"}
          </Button>
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() =>
              void onAddArtifactRef(jobId, summary, "video-viggle-animate")
            }
            title="保留这段视频的动作，用 Viggle 一键替换主角"
            className="h-6 gap-1 px-1.5 text-[11px]"
          >
            <Wand2 className="size-3 text-primary" />
            一键换角
          </Button>
          {onUpscaleVideo && (
            <>
              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={() =>
                  void onUpscaleVideo(jobId, summary, "video_pruned_fl2va")
                }
                title="零上传使用 20B 主力模型进行 1080p 高清细节二次精修"
                className="h-6 gap-1 border-amber-500/40 bg-amber-500/8 px-1.5 text-[11px] text-amber-700 hover:bg-amber-500/15 dark:text-amber-300"
              >
                <Sparkles className="size-3" />
                高清精修
              </Button>
              {!compact && (
                <Button
                  type="button"
                  size="xs"
                  variant="ghost"
                  onClick={() =>
                    void onUpscaleVideo(jobId, summary, "video_pro_fl2va")
                  }
                  title="使用 33B 电影旗舰模型进行 1080p 最高画质二次精修"
                  className="h-6 px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
                >
                  33B精修
                </Button>
              )}
            </>
          )}
        </>
      )}
      <Button
        type="button"
        size="xs"
        variant="outline"
        onClick={() => void onAddArtifactRef(jobId, summary, "video-edit")}
        title="引用到视频多参考编辑"
        className="h-6 gap-1 px-1.5 text-[11px]"
      >
        <Clapperboard className="size-3 text-primary" />
        {compact ? "视频编辑" : "引用到视频编辑"}
      </Button>
    </div>
  );
}

export function LongVideoSegmentBar({
  switcherVideos,
  activeVideoFilename,
  isActive,
  formatClipLabel,
  onSelectVideo,
}: {
  switcherVideos: ArtifactMeta[];
  activeVideoFilename: string | null;
  isActive: boolean;
  formatClipLabel: (filename: string) => string;
  onSelectVideo: (filename: string) => void;
}) {
  if (switcherVideos.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-1 rounded-lg border border-border/70 bg-background/75 px-2 py-1.5">
      <span className="text-[10px] font-medium text-muted-foreground">
        片段：
      </span>
      {switcherVideos.map((clip) => {
        const isSelected = clip.filename === activeVideoFilename;
        const isMerged = clip.filename === "output.mp4";
        return (
          <div key={clip.filename} className="inline-flex items-center">
            <button
              type="button"
              onClick={() => onSelectVideo(clip.filename)}
              className={cn(
                "inline-flex h-5.5 items-center gap-1 rounded-md border px-1.5 text-[10px] font-medium transition-colors",
                isSelected
                  ? isMerged
                    ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : "border-primary/50 bg-primary/12 text-primary"
                  : "border-border bg-background text-muted-foreground hover:text-foreground"
              )}
            >
              <Film className="size-2.5" />
              <span>{formatClipLabel(clip.filename)}</span>
            </button>
            <a
              href={buildArtifactDownloadUrl(clip.download_url)}
              download={clip.filename}
              aria-label={`下载 ${formatClipLabel(clip.filename)}`}
              title={`下载 ${clip.filename}`}
              className="inline-flex size-5.5 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              <Download className="size-2.5" />
            </a>
          </div>
        );
      })}
      {isActive && (
        <span className="ml-auto text-[10px] text-sky-600 dark:text-sky-400">
          后台续写中...
        </span>
      )}
    </div>
  );
}

/** 进行中才渲染进度条；结束后完全隐藏进度条，改为显示实际耗时。 */
export function JobActiveProgress({
  snap,
  pct,
}: {
  snap: JobProgressSnapshot;
  pct: number;
}) {
  return (
    <div className="space-y-1.5">
      {snap.stage !== "tela" && <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--meter-track)] ring-1 ring-border/50">
        <motion.div
          className="h-full rounded-full bg-gradient-to-r from-primary to-sky-400"
          initial={false}
          animate={{ width: `${pct}%` }}
          transition={{ type: "spring", stiffness: 220, damping: 26 }}
        />
      </div>}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground tabular-nums">
        <span>
          {(snap.is_long_video || snap.stage === "benchmark" || snap.stage === "tela") && snap.message
            ? snap.message
            : snap.status === "queued" && snap.queue_position !== null
              ? `前面还有 ${Math.max(snap.queue_position - 1, 0)} 个作品排队中...`
              : JOB_STAGE_LABELS[snap.stage]}
        </span>
        {snap.status === "running" && snap.stage !== "tela" && snap.total_steps > 0 && (
          <span className="font-mono">
            {snap.stage === "benchmark" ? "已校验" : "第"} {snap.step}/{snap.total_steps}{" "}
            {snap.stage === "benchmark" ? "轮" : "步"}
            {typeof snap.eta_seconds === "number" && snap.eta_seconds > 0
              ? ` · 约 ${Math.ceil(snap.eta_seconds)} 秒`
              : ""}
          </span>
        )}
      </div>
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
