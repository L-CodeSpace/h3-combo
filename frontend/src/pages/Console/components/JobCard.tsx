import {
  AlertCircle,
  Ban,
  Check,
  Clapperboard,
  Clock,
  Copy,
  CornerUpLeft,
  Dices,
  Download,
  ExternalLink,
  Film,
  FileVideo,
  Image as ImageIcon,
  Link2,
  Maximize2,
  Play,
  RefreshCw,
  Sparkles,
  StepForward,
  Trash2,
  User,
  Wand2,
} from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  FEATURE_CREATOR_LABELS,
  JOB_STAGE_LABELS,
  JOB_STATUS_LABELS,
  buildArtifactDownloadUrl,
  formatBytes,
} from "../constants";
import type {
  ArtifactMeta,
  ArtifactReuseTarget,
  CachedArtifactSummary,
  JobCacheEntry,
  JobStatus,
  StoredJobEntry,
  StoredJobParams,
} from "../types";

export type JobCardLayout = "grid" | "list";

interface JobCardProps {
  jobId: string;
  layout?: JobCardLayout;
  meta?: StoredJobEntry;
  cacheEntry?: JobCacheEntry;
  allowRemove?: boolean;
  unfetched?: boolean;
  showOwnerBadge?: boolean;
  viewerUserId?: string | null;
  onRefresh: (jobId: string) => Promise<void>;
  onCancel: (jobId: string) => Promise<void>;
  onRemove?: (jobId: string) => void;
  onPreviewArtifact: (artifact: ArtifactMeta) => void;
  onReuseJob?: (entry: StoredJobEntry) => void;
  onRerollJob?: (entry: StoredJobEntry) => void;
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
}

const CHECKERBOARD_STYLE: React.CSSProperties = {
  backgroundColor: "var(--muted)",
  backgroundImage:
    "conic-gradient(rgba(148,163,184,0.26) 90deg, transparent 90deg 180deg, rgba(148,163,184,0.26) 180deg 270deg, transparent 270deg)",
  backgroundSize: "14px 14px",
};

function statusBadgeClass(status: JobStatus): string {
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
function formatJobElapsed(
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

function ParameterChips({ params }: { params?: StoredJobParams }) {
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
  if (typeof params.seed === "number") {
    chips.push(`Seed ${params.seed}`);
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

export function JobCard({
  jobId,
  layout = "grid",
  meta,
  cacheEntry,
  allowRemove = true,
  unfetched = false,
  showOwnerBadge = false,
  viewerUserId = null,
  onRefresh,
  onCancel,
  onRemove,
  onPreviewArtifact,
  onReuseJob,
  onRerollJob,
  onAddArtifactRef,
  onUpscaleVideo,
}: JobCardProps) {
  const [copied, setCopied] = useState(false);
  const [sharedCopied, setSharedCopied] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [playingVideos, setPlayingVideos] = useState<Record<string, boolean>>(
    {}
  );
  const [selectedVideoName, setSelectedVideoName] = useState<string | null>(
    null
  );

  const isGrid = layout === "grid";

  const handleCopyShareLink = async () => {
    const shareUrl = `${window.location.origin}${window.location.pathname}?job_id=${encodeURIComponent(jobId)}`;
    try {
      await navigator.clipboard.writeText(shareUrl);
      setSharedCopied(true);
      toast.success("已复制任务直达分享链接");
      window.setTimeout(() => setSharedCopied(false), 1600);
    } catch {
      toast.info(shareUrl);
    }
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(jobId);
      setCopied(true);
      toast.success("已复制任务 ID");
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      toast.info(`任务 ID: ${jobId}`);
    }
  };

  const handleRefresh = async () => {
    setIsRefreshing(true);
    try {
      await onRefresh(jobId);
    } finally {
      setIsRefreshing(false);
    }
  };

  const canReuseParams = Boolean(
    onReuseJob && meta && (meta.prompt || meta.params)
  );

  // 未拉取（超过默认近 5 条窗口的省流占位卡片，但仍可直接展示本地缓存的缩略图、提示词与参数并一键复用）
  if (unfetched) {
    const cachedArts = meta?.artifacts ?? [];
    return (
      <motion.div
        layout="position"
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.98 }}
        transition={{ duration: 0.16 }}
        className="flex flex-col justify-between gap-2.5 rounded-xl border border-dashed border-border bg-[var(--surface-subtle)] p-3"
      >
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              {meta?.feature_id && (
                <Badge variant="secondary" className="h-5 text-[10px]">
                  {FEATURE_CREATOR_LABELS[meta.feature_id] ?? meta.feature_id}
                </Badge>
              )}
              <span className="font-mono text-[11px] text-muted-foreground">
                #{jobId.slice(0, 8)}
              </span>
              <span className="text-[10px] text-muted-foreground">
                本地缓存
              </span>
            </div>

            <div className="flex items-center gap-0.5">
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                onClick={() => void handleCopy()}
                aria-label="复制任务 ID"
              >
                {copied ? (
                  <Check className="size-3 text-emerald-500" />
                ) : (
                  <Copy className="size-3" />
                )}
              </Button>
              {allowRemove && onRemove && (
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={() => onRemove(jobId)}
                  aria-label="移除本地记录"
                  className="text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="size-3" />
                </Button>
              )}
            </div>
          </div>

          {meta?.prompt && (
            <p className="line-clamp-2 text-xs text-muted-foreground">
              {meta.prompt}
            </p>
          )}

          <ParameterChips params={meta?.params} />

          {/* 本地缓存缩略图快捷引用条（零网络开销） */}
          {cachedArts.length > 0 && (
            <div className="flex flex-wrap gap-2 pt-0.5">
              {cachedArts.map((art) => {
                const isImg = art.content_type.startsWith("image/");
                const isVid = art.content_type.startsWith("video/");
                return (
                  <div
                    key={art.filename}
                    className="flex items-center gap-2 rounded-lg border border-border/80 bg-background p-1.5 pr-2"
                  >
                    <div className="flex size-10 shrink-0 items-center justify-center overflow-hidden rounded bg-muted">
                      {art.thumbnail_data_url ? (
                        <img
                          src={art.thumbnail_data_url}
                          alt={art.filename}
                          className="size-full object-cover"
                        />
                      ) : isVid ? (
                        <FileVideo className="size-4 text-primary" />
                      ) : (
                        <ImageIcon className="size-4 text-muted-foreground" />
                      )}
                    </div>
                    <div className="min-w-0 space-y-1">
                      <div className="max-w-[140px] truncate font-mono text-[11px] font-medium">
                        {art.filename}
                      </div>
                      {onAddArtifactRef && (
                        <div className="flex flex-wrap items-center gap-1">
                          {isImg && (
                            <>
                              <button
                                type="button"
                                onClick={() =>
                                  void onAddArtifactRef(
                                    jobId,
                                    art,
                                    "image-edit"
                                  )
                                }
                                className="inline-flex items-center gap-0.5 rounded bg-primary/10 px-1.5 py-0.5 text-[10px] font-medium text-primary hover:bg-primary/20"
                              >
                                <Wand2 className="size-2.5" />
                                图编
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  void onAddArtifactRef(
                                    jobId,
                                    art,
                                    "video-first-frame"
                                  )
                                }
                                className="inline-flex items-center gap-0.5 rounded bg-secondary px-1.5 py-0.5 text-[10px] font-medium text-secondary-foreground hover:bg-muted"
                              >
                                <Film className="size-2.5" />
                                首帧
                              </button>
                            </>
                          )}
                          {(isImg || isVid) && (
                            <button
                              type="button"
                              onClick={() =>
                                void onAddArtifactRef(jobId, art, "video-edit")
                              }
                              className="inline-flex items-center gap-0.5 rounded bg-secondary px-1.5 py-0.5 text-[10px] font-medium text-secondary-foreground hover:bg-muted"
                            >
                              <Clapperboard className="size-2.5" />
                              视频编辑
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-2">
          {canReuseParams && meta && (
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() => onReuseJob?.(meta)}
              className="h-6.5 gap-1 px-2 text-[11px]"
            >
              <CornerUpLeft className="size-3" />
              复用参数
            </Button>
          )}
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={isRefreshing}
            onClick={() => void handleRefresh()}
            className="h-6.5 gap-1 px-2 text-[11px]"
          >
            <Download className="size-3" />
            拉取最新
          </Button>
        </div>
      </motion.div>
    );
  }

  // 加载中占位
  if (!cacheEntry) {
    return (
      <div className="rounded-xl border border-border bg-[var(--surface-subtle)] p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-xs font-medium">
            #{jobId.slice(0, 8)}
          </span>
          <Badge variant="secondary" className="text-[11px]">
            正在获取最新状态...
          </Badge>
        </div>
      </div>
    );
  }

  // 查询报错态（保留本地缓存的提示词、参数和缩略图供复用）
  if (cacheEntry.kind === "error") {
    const cachedArts = meta?.artifacts ?? [];
    return (
      <motion.div
        layout="position"
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.98 }}
        className="flex flex-col justify-between gap-2 rounded-xl border border-destructive/35 bg-destructive/[0.04] p-3"
      >
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              <span className="font-mono text-xs font-semibold">
                #{jobId.slice(0, 8)}
              </span>
              <Badge variant="destructive" className="text-[10px]">
                服务端未找到
              </Badge>
            </div>
            <div className="flex items-center gap-1">
              {canReuseParams && meta && (
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => onReuseJob?.(meta)}
                  className="h-6.5 gap-1 px-2 text-[11px]"
                >
                  <CornerUpLeft className="size-3" />
                  复用
                </Button>
              )}
              <Button
                type="button"
                size="xs"
                variant="outline"
                disabled={isRefreshing}
                onClick={() => void handleRefresh()}
                className="h-6.5 px-2 text-[11px]"
              >
                重试
              </Button>
              {allowRemove && onRemove && (
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={() => onRemove(jobId)}
                  aria-label="移除本地记录"
                  className="text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="size-3" />
                </Button>
              )}
            </div>
          </div>
          <p className="flex items-start gap-1.5 text-xs text-destructive">
            <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
            <span className="line-clamp-3 break-all">{cacheEntry.message}</span>
          </p>
          {meta?.prompt && (
            <p className="line-clamp-2 text-xs text-muted-foreground">
              {meta.prompt}
            </p>
          )}
          <ParameterChips params={meta?.params} />
          {cachedArts.some((a) => a.thumbnail_data_url) && (
            <div className="flex flex-wrap gap-2">
              {cachedArts
                .filter((a) => a.thumbnail_data_url)
                .map((art) => (
                  <div
                    key={art.filename}
                    className="flex items-center gap-2 rounded-md border border-border bg-background p-1.5 text-[11px]"
                  >
                    <img
                      src={art.thumbnail_data_url}
                      alt={art.filename}
                      className="size-8 rounded object-cover"
                    />
                    <span className="font-mono text-muted-foreground">
                      {art.filename} (本地缩略图)
                    </span>
                  </div>
                ))}
            </div>
          )}
        </div>
      </motion.div>
    );
  }

  const snap = cacheEntry.snapshot;
  const pct = Math.round(Math.min(Math.max(snap.progress, 0), 1) * 100);
  const isActive = snap.status === "queued" || snap.status === "running";
  const effectiveOwnerId = snap.owner_id ?? meta?.owner_id ?? null;
  const renderOwnerBadge = () => {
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
  };
  const elapsedLabel = !isActive
    ? formatJobElapsed(snap.started_at, snap.finished_at, snap.created_at)
    : null;
  const stepDurationTip =
    typeof snap.step_duration_s === "number" && snap.step_duration_s > 0
      ? `平均 ${snap.step_duration_s.toFixed(2)} 秒/步`
      : undefined;

  // 解析展示产物（过滤视频伴随缩略图、聚合长视频分段）
  const hasVideo = snap.artifacts.some((a) =>
    a.content_type.startsWith("video/")
  );
  const rawDisplayArtifacts = hasVideo
    ? snap.artifacts.filter((a) => a.filename !== "thumb.webp")
    : snap.artifacts;
  const segmentVideos = rawDisplayArtifacts.filter((a) =>
    /^seg_\d+\.mp4$/i.test(a.filename)
  );
  const mergedVideo = rawDisplayArtifacts.find(
    (a) => a.filename === "output.mp4"
  );
  const isLongMultiClip =
    Boolean(snap.is_long_video) && segmentVideos.length > 0;
  const switcherVideos: ArtifactMeta[] = isLongMultiClip
    ? [...(mergedVideo ? [mergedVideo] : []), ...segmentVideos]
    : [];
  const defaultSelectedVideo =
    mergedVideo?.filename ??
    segmentVideos[segmentVideos.length - 1]?.filename ??
    null;
  const activeVideoFilename =
    selectedVideoName &&
    switcherVideos.some((v) => v.filename === selectedVideoName)
      ? selectedVideoName
      : defaultSelectedVideo;
  const displayArtifacts = isLongMultiClip
    ? switcherVideos.filter((v) => v.filename === activeVideoFilename)
    : rawDisplayArtifacts;
  const primaryArtifact = displayArtifacts[0] ?? null;

  const coverThumbUrl =
    snap.thumbnail_url ??
    snap.artifacts.find((a) => a.filename === "thumb.webp")?.download_url ??
    null;

  const formatClipLabel = (fname: string): string => {
    if (fname === "output.mp4") {
      return snap.status === "cancelled"
        ? `已合并（前 ${snap.completed_segments ?? segmentVideos.length} 段）`
        : `完整成片（${snap.completed_segments ?? segmentVideos.length} 段）`;
    }
    const match = /^seg_(\d+)\.mp4$/i.exec(fname);
    if (match) {
      const idx = Number(match[1]);
      const dur = snap.segment_durations?.[idx - 1];
      return dur ? `段 ${idx}（${dur}s）` : `段 ${idx}`;
    }
    return fname;
  };

  const buildSummary = (art: ArtifactMeta): CachedArtifactSummary => ({
    filename: art.filename,
    content_type: art.content_type,
    size_bytes: art.size_bytes,
    download_url: art.download_url,
    thumbnail_data_url: meta?.artifacts?.find((a) => a.filename === art.filename)
      ?.thumbnail_data_url,
  });

  const renderMediaBox = (art: ArtifactMeta, aspectClass: string) => {
    const isImage = art.content_type.startsWith("image/");
    const isVideo = art.content_type.startsWith("video/");
    const isPlaying = Boolean(playingVideos[art.filename]);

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
              src={art.download_url}
              alt={art.filename}
              loading="lazy"
              onClick={() => onPreviewArtifact(art)}
              className="h-full w-full cursor-zoom-in object-contain transition-transform duration-200 group-hover:scale-[1.015]"
            />
            <button
              type="button"
              onClick={() => onPreviewArtifact(art)}
              aria-label={`放大预览 ${art.filename}`}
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
              onClick={() =>
                setPlayingVideos((prev) => ({
                  ...prev,
                  [art.filename]: true,
                }))
              }
              aria-label={`点击按需加载并播放 ${art.filename}`}
              className="relative h-full w-full"
            >
              <img
                src={coverThumbUrl}
                alt={`${art.filename} 封面缩略图`}
                loading="lazy"
                className="h-full w-full object-contain"
              />
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-black/35 transition-colors hover:bg-black/20">
                <span className="flex size-10 items-center justify-center rounded-full bg-primary/90 text-primary-foreground shadow-md">
                  <Play className="ml-0.5 size-4 fill-current" />
                </span>
                <span className="rounded bg-black/75 px-2 py-0.5 text-[10px] font-medium text-white">
                  点击播放 ({formatBytes(art.size_bytes)})
                </span>
              </div>
            </button>
          ) : (
            <video
              controls
              autoPlay={isPlaying}
              preload="none"
              poster={coverThumbUrl ?? undefined}
              src={art.download_url}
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
  };

  const renderReuseActions = (art: ArtifactMeta, compact: boolean) => {
    const isImage = art.content_type.startsWith("image/");
    const isVideo = art.content_type.startsWith("video/");
    if (!onAddArtifactRef || (!isImage && !isVideo)) return null;
    const summary = buildSummary(art);

    return (
      <div className="flex flex-wrap items-center gap-1">
        {isImage && (
          <>
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() =>
                void onAddArtifactRef(jobId, summary, "image-edit")
              }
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
                void onAddArtifactRef(
                  jobId,
                  summary,
                  "video-last-frame-continue"
                )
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
  };

  const renderLongSegmentBar = () => {
    if (!isLongMultiClip) return null;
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
                onClick={() => setSelectedVideoName(clip.filename)}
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
  };

  /** 进行中才渲染进度条；结束后完全隐藏进度条，改为显示实际耗时。 */
  const renderActiveProgress = () => {
    if (!isActive) return null;
    return (
      <div className="space-y-1.5">
        <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--meter-track)] ring-1 ring-border/50">
          <motion.div
            className="h-full rounded-full bg-gradient-to-r from-primary to-sky-400"
            initial={false}
            animate={{ width: `${pct}%` }}
            transition={{ type: "spring", stiffness: 220, damping: 26 }}
          />
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground tabular-nums">
          <span>
            {snap.is_long_video && snap.message
              ? snap.message
              : snap.status === "queued" && snap.queue_position !== null
                ? `前面还有 ${Math.max(snap.queue_position - 1, 0)} 个作品排队中...`
                : JOB_STAGE_LABELS[snap.stage]}
          </span>
          {snap.status === "running" && snap.total_steps > 0 && (
            <span className="font-mono">
              第 {snap.step}/{snap.total_steps} 步
              {typeof snap.eta_seconds === "number" && snap.eta_seconds > 0
                ? ` · 约 ${Math.ceil(snap.eta_seconds)} 秒`
                : ""}
            </span>
          )}
        </div>
      </div>
    );
  };

  const renderElapsedBadge = () => {
    if (isActive || !elapsedLabel) return null;
    return (
      <span
        title={stepDurationTip}
        className="inline-flex h-5 items-center gap-1 rounded-full border border-border/70 bg-background/80 px-2 font-mono text-[10px] font-medium text-muted-foreground tabular-nums"
      >
        <Clock className="size-2.5 shrink-0" />
        <span>耗时 {elapsedLabel}</span>
      </span>
    );
  };

  const statusLabel = isActive
    ? `${JOB_STATUS_LABELS[snap.status]} · ${JOB_STAGE_LABELS[snap.stage]} (${pct}%)`
    : JOB_STATUS_LABELS[snap.status];

  // =========================================================================
  // 卡片布局（多列画廊视图：媒体置顶 + 紧凑信息体 + 底部操作条）
  // =========================================================================
  if (isGrid) {
    return (
      <motion.div
        layout="position"
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.98 }}
        transition={{ duration: 0.18 }}
        className="flex flex-col overflow-hidden rounded-xl border border-border/80 bg-[var(--surface-subtle)] shadow-2xs transition-colors hover:border-border"
      >
        {/* 顶部媒体区（有产物直接展示；无产物时仅在运行中/报错由主体展示） */}
        {primaryArtifact && (
          <div className="border-b border-border/60 bg-background">
            {renderMediaBox(
              primaryArtifact,
              primaryArtifact.content_type.startsWith("video/")
                ? "aspect-video"
                : "aspect-[4/3]"
            )}
          </div>
        )}

        <div className="flex flex-1 flex-col gap-2.5 p-3">
          {/* 元信息行：模型 + 状态 + 实际耗时 + ID */}
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge variant="secondary" className="h-5 text-[10px] font-medium">
              {FEATURE_CREATOR_LABELS[snap.feature_id] ?? snap.feature_id}
            </Badge>
            <Badge
              variant="outline"
              className={cn(
                "h-5 text-[10px] font-medium tabular-nums",
                statusBadgeClass(snap.status)
              )}
            >
              {statusLabel}
            </Badge>
            {renderElapsedBadge()}
            {snap.is_long_video && (snap.total_segments ?? 1) > 1 && (
              <Badge
                variant="outline"
                className="h-5 border-sky-500/35 bg-sky-500/10 text-[10px] font-medium text-sky-700 tabular-nums dark:text-sky-300"
              >
                {isActive
                  ? `${snap.current_segment ?? 1}/${snap.total_segments} 段`
                  : `${snap.completed_segments ?? 0}/${snap.total_segments} 段`}
              </Badge>
            )}
            {renderOwnerBadge()}
            <span
              title={`作品编号：${jobId}`}
              className="ml-auto font-mono text-[10px] text-muted-foreground"
            >
              #{jobId.slice(0, 8)}
            </span>
          </div>

          {/* 仅在进行中显示进度条 */}
          {renderActiveProgress()}

          {/* 长视频分段切换 */}
          {renderLongSegmentBar()}

          {/* 提示词与参数 */}
          {meta?.prompt && meta.source !== "manual" && (
            <p
              title={meta.prompt}
              className="line-clamp-2 text-xs leading-relaxed text-foreground/90"
            >
              {meta.prompt}
            </p>
          )}

          <ParameterChips params={meta?.params} />

          {/* 失败原因 */}
          {snap.error && (
            <div className="flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2 py-1.5 text-[11px] text-destructive">
              <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
              <span className="line-clamp-3 break-all">{snap.error}</span>
            </div>
          )}

          {/* 若同一任务包含多张独立产物，补充额外小缩略图列表 */}
          {displayArtifacts.length > 1 && (
            <div className="flex flex-wrap gap-1.5">
              {displayArtifacts.slice(1).map((extra) => (
                <a
                  key={extra.filename}
                  href={buildArtifactDownloadUrl(extra.download_url)}
                  download={extra.filename}
                  className="inline-flex items-center gap-1 rounded border border-border bg-background px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground hover:text-foreground"
                >
                  <Download className="size-2.5" />
                  <span>{extra.filename}</span>
                </a>
              ))}
            </div>
          )}

          {/* 快捷二次创作复用条 */}
          {primaryArtifact && renderReuseActions(primaryArtifact, true)}

          {/* 底部统一操作栏 */}
          <div className="mt-auto flex flex-wrap items-center justify-between gap-1.5 border-t border-border/60 pt-2">
            <div className="flex items-center gap-1">
              {canReuseParams && meta && (
                <>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    onClick={() => onReuseJob?.(meta)}
                    title="填入同款参数与提示词"
                    className="h-6.5 gap-1 px-2 text-[11px]"
                  >
                    <CornerUpLeft className="size-3" />
                    同款
                  </Button>
                  {onRerollJob && (
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={() => onRerollJob(meta)}
                      title="保留同样设置，换个随机种子再拍一条"
                      className="h-6.5 gap-1 px-2 text-[11px]"
                    >
                      <Dices className="size-3" />
                      再拍
                    </Button>
                  )}
                </>
              )}
              {isActive && (
                <Button
                  type="button"
                  size="xs"
                  variant="destructive"
                  onClick={() => void onCancel(jobId)}
                  className="h-6.5 gap-1 px-2 text-[11px]"
                >
                  <Ban className="size-3" />
                  {snap.is_long_video ? "中止" : "取消"}
                </Button>
              )}
            </div>

            <div className="flex items-center gap-0.5">
              {primaryArtifact && (
                <>
                  <a
                    href={buildArtifactDownloadUrl(primaryArtifact.download_url)}
                    download={primaryArtifact.filename}
                    title={`下载 ${primaryArtifact.filename} (${formatBytes(primaryArtifact.size_bytes)})`}
                    className="inline-flex h-6.5 items-center gap-1 rounded-md border border-border bg-secondary px-2 text-[11px] font-medium text-secondary-foreground transition-colors hover:bg-muted"
                  >
                    <Download className="size-3" />
                    下载
                  </a>
                  <a
                    href={primaryArtifact.download_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    aria-label="在新窗口打开产物"
                    title="在新窗口打开"
                    className="inline-flex size-6.5 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                  >
                    <ExternalLink className="size-3" />
                  </a>
                </>
              )}
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                onClick={() => void handleCopy()}
                aria-label="复制作品编号"
                title={`复制作品编号：${jobId}`}
              >
                {copied ? (
                  <Check className="size-3 text-emerald-500" />
                ) : (
                  <Copy className="size-3" />
                )}
              </Button>
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                onClick={() => void handleCopyShareLink()}
                aria-label="复制分享链接"
                title="复制分享链接"
              >
                {sharedCopied ? (
                  <Check className="size-3 text-emerald-500" />
                ) : (
                  <Link2 className="size-3" />
                )}
              </Button>
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                disabled={isRefreshing}
                onClick={() => void handleRefresh()}
                aria-label="刷新任务状态"
                title="刷新状态"
              >
                <RefreshCw
                  className={cn("size-3", isRefreshing && "animate-spin")}
                />
              </Button>
              {allowRemove && onRemove && (
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={() => onRemove(jobId)}
                  aria-label="从本地历史移除"
                  title="移除本地记录"
                  className="text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="size-3" />
                </Button>
              )}
            </div>
          </div>
        </div>
      </motion.div>
    );
  }

  // =========================================================================
  // 列表排列（左图右文紧凑横排：彻底消除旧版右侧大面积留白）
  // =========================================================================
  return (
    <motion.div
      layout="position"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.98 }}
      transition={{ duration: 0.18 }}
      className="flex flex-col gap-3 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3 shadow-2xs transition-colors hover:border-border sm:flex-row"
    >
      {/* 左侧定宽媒体缩略图 / 播放器 */}
      {primaryArtifact && (
        <div className="w-full shrink-0 overflow-hidden rounded-lg border border-border bg-background sm:w-52 md:w-60">
          {renderMediaBox(
            primaryArtifact,
            primaryArtifact.content_type.startsWith("video/")
              ? "aspect-video"
              : "aspect-[4/3]"
          )}
          <div className="flex items-center justify-between gap-2 border-t border-border/60 px-2 py-1.5 text-[11px]">
            <div className="min-w-0 truncate font-mono text-[10px] text-muted-foreground">
              {primaryArtifact.filename} ·{" "}
              {formatBytes(primaryArtifact.size_bytes)}
            </div>
            <div className="flex shrink-0 items-center gap-0.5">
              {primaryArtifact.content_type.startsWith("video/") && (
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={() => onPreviewArtifact(primaryArtifact)}
                  aria-label="弹窗播放视频"
                >
                  <Maximize2 className="size-3" />
                </Button>
              )}
              <a
                href={buildArtifactDownloadUrl(primaryArtifact.download_url)}
                download={primaryArtifact.filename}
                aria-label={`下载 ${primaryArtifact.filename}`}
                title="下载产物"
                className="inline-flex size-6 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              >
                <Download className="size-3" />
              </a>
              <a
                href={primaryArtifact.download_url}
                target="_blank"
                rel="noopener noreferrer"
                aria-label="在新窗口打开产物"
                title="新窗口打开"
                className="inline-flex size-6 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              >
                <ExternalLink className="size-3" />
              </a>
            </div>
          </div>
        </div>
      )}

      {/* 右侧元信息、提示词、参数与操作区 */}
      <div className="flex min-w-0 flex-1 flex-col justify-between gap-2.5">
        <div className="space-y-2">
          {/* 顶行：模型 + 状态 + 实际耗时 + ID + 快捷操作 */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              <Badge
                variant="secondary"
                className="h-5 text-[11px] font-medium"
              >
                {FEATURE_CREATOR_LABELS[snap.feature_id] ?? snap.feature_id}
              </Badge>
              <Badge
                variant="outline"
                className={cn(
                  "h-5 text-[11px] font-medium tabular-nums",
                  statusBadgeClass(snap.status)
                )}
              >
                {statusLabel}
              </Badge>
              {renderElapsedBadge()}
              {snap.is_long_video && (snap.total_segments ?? 1) > 1 && (
                <Badge
                  variant="outline"
                  className="h-5 border-sky-500/35 bg-sky-500/10 text-[10px] font-medium text-sky-700 tabular-nums dark:text-sky-300"
                >
                  长视频 ·{" "}
                  {isActive
                    ? `第 ${snap.current_segment ?? 1}/${snap.total_segments} 段`
                    : `${snap.completed_segments ?? 0}/${snap.total_segments} 段`}
                  {isActive && snap.job_priority === "HIGH" ? " · 高优续写" : ""}
                </Badge>
              )}
              {renderOwnerBadge()}
              <span
                title={`作品编号：${jobId}`}
                className="font-mono text-[11px] text-muted-foreground"
              >
                #{jobId.slice(0, 8)}
              </span>
              {meta?.source === "manual" && (
                <Badge variant="outline" className="h-5 text-[10px]">
                  他人分享
                </Badge>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1">
              {canReuseParams && meta && (
                <>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    onClick={() => onReuseJob?.(meta)}
                    className="h-6.5 gap-1 px-2 text-[11px]"
                  >
                    <CornerUpLeft className="size-3" />
                    同款设置
                  </Button>
                  {onRerollJob && (
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={() => onRerollJob(meta)}
                      title="保留同样设置，换个随机灵感重新生成一条"
                      className="h-6.5 gap-1 px-2 text-[11px]"
                    >
                      <Dices className="size-3" />
                      换灵感再拍
                    </Button>
                  )}
                </>
              )}
              <Button
                type="button"
                size="xs"
                variant="ghost"
                onClick={() => void handleCopy()}
                title={`复制完整作品编号：${jobId}`}
                className="h-6.5 gap-1 px-2 text-[11px]"
              >
                {copied ? (
                  <Check className="size-3 text-emerald-500" />
                ) : (
                  <Copy className="size-3" />
                )}
                复制编号
              </Button>
              <Button
                type="button"
                size="xs"
                variant="ghost"
                onClick={() => void handleCopyShareLink()}
                title="复制直达链接发给朋友查看此作品"
                className="h-6.5 gap-1 px-2 text-[11px]"
              >
                {sharedCopied ? (
                  <Check className="size-3 text-emerald-500" />
                ) : (
                  <Link2 className="size-3" />
                )}
                分享
              </Button>
              <Button
                type="button"
                size="xs"
                variant="ghost"
                disabled={isRefreshing}
                onClick={() => void handleRefresh()}
                className="h-6.5 gap-1 px-2 text-[11px]"
              >
                <RefreshCw
                  className={cn("size-3", isRefreshing && "animate-spin")}
                />
                刷新
              </Button>
              {isActive && (
                <Button
                  type="button"
                  size="xs"
                  variant="destructive"
                  onClick={() => void onCancel(jobId)}
                  title={
                    snap.is_long_video
                      ? "立即中止剩余分段，并将已完成分段自动拼接为完整视频"
                      : "取消当前任务"
                  }
                  className="h-6.5 gap-1 px-2 text-[11px]"
                >
                  <Ban className="size-3" />
                  {snap.is_long_video
                    ? (snap.completed_segments ?? 0) > 0
                      ? "提前中止并合并"
                      : "提前中止"
                    : "取消"}
                </Button>
              )}
              {allowRemove && onRemove && (
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={() => onRemove(jobId)}
                  aria-label="从本地历史移除"
                  className="text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="size-3" />
                </Button>
              )}
            </div>
          </div>

          {/* 仅在进行中渲染进度条 */}
          {renderActiveProgress()}

          {/* 长视频分段切换条 */}
          {renderLongSegmentBar()}

          {/* 提示词 */}
          {meta?.prompt && meta.source !== "manual" && (
            <p className="line-clamp-3 text-xs leading-relaxed text-foreground/90">
              {meta.prompt}
            </p>
          )}

          {/* 参数芯片 */}
          <ParameterChips params={meta?.params} />

          {/* 错误信息 */}
          {snap.error && (
            <div className="flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
              <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
              <span className="break-all">{snap.error}</span>
            </div>
          )}
        </div>

        {/* 底部产物下载与一键二次创作复用区 */}
        {primaryArtifact && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2">
            {renderReuseActions(primaryArtifact, false)}
            <a
              href={buildArtifactDownloadUrl(primaryArtifact.download_url)}
              download={primaryArtifact.filename}
              className="inline-flex h-6 items-center gap-1 rounded-md border border-border bg-secondary px-2 text-[11px] font-medium text-secondary-foreground transition-colors hover:bg-muted"
            >
              <Download className="size-3" />
              下载原件
            </a>
          </div>
        )}
      </div>
    </motion.div>
  );
}
