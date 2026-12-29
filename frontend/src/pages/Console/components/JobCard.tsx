import {
  AlertCircle,
  Ban,
  Check,
  Copy,
  CornerUpLeft,
  Dices,
  Download,
  ExternalLink,
  Link2,
  Maximize2,
  RefreshCw,
  Trash2,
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
  StoredJobEntry,
} from "../types";
import { ErrorJobCard, UnfetchedJobCard } from "./JobCardFallbackViews";
import {
  JobActiveProgress,
  JobBackendDetails,
  JobElapsedBadge,
  JobMediaBox,
  JobReuseActions,
  LongVideoSegmentBar,
  OwnerBadge,
  ParameterChips,
  formatJobElapsed,
  statusBadgeClass,
} from "./JobCardPrimitives";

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

  const handleStartPlay = (filename: string) => {
    setPlayingVideos((prev) => ({ ...prev, [filename]: true }));
  };

  const canReuseParams = Boolean(
    onReuseJob && meta && (meta.prompt || meta.params)
  );

  if (unfetched) {
    return (
      <UnfetchedJobCard
        jobId={jobId}
        meta={meta}
        copied={copied}
        isRefreshing={isRefreshing}
        allowRemove={allowRemove}
        canReuseParams={canReuseParams}
        onCopy={handleCopy}
        onRefresh={handleRefresh}
        onRemove={onRemove}
        onReuseJob={onReuseJob}
        onAddArtifactRef={onAddArtifactRef}
      />
    );
  }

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

  if (cacheEntry.kind === "error") {
    return (
      <ErrorJobCard
        jobId={jobId}
        message={cacheEntry.message}
        meta={meta}
        isRefreshing={isRefreshing}
        allowRemove={allowRemove}
        canReuseParams={canReuseParams}
        onRefresh={handleRefresh}
        onRemove={onRemove}
        onReuseJob={onReuseJob}
      />
    );
  }

  const snap = cacheEntry.snapshot;
  const pct = Math.round(Math.min(Math.max(snap.progress, 0), 1) * 100);
  const isActive = snap.status === "queued" || snap.status === "running";
  const effectiveOwnerId = snap.owner_id ?? meta?.owner_id ?? null;
  const elapsedLabel = !isActive
    ? formatJobElapsed(snap.started_at, snap.finished_at, snap.created_at)
    : null;
  const stepDurationTip =
    typeof snap.step_duration_s === "number" && snap.step_duration_s > 0
      ? `平均 ${snap.step_duration_s.toFixed(2)} 秒/步`
      : undefined;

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

  const primarySummary: CachedArtifactSummary | null = primaryArtifact
    ? {
        filename: primaryArtifact.filename,
        content_type: primaryArtifact.content_type,
        size_bytes: primaryArtifact.size_bytes,
        download_url: primaryArtifact.download_url,
        thumbnail_data_url: meta?.artifacts?.find(
          (a) => a.filename === primaryArtifact.filename
        )?.thumbnail_data_url,
      }
    : null;

  const statusLabel = isActive && snap.stage !== "tela"
    ? `${JOB_STATUS_LABELS[snap.status]} · ${JOB_STAGE_LABELS[snap.stage]} (${pct}%)`
    : JOB_STATUS_LABELS[snap.status];

  const primaryAspectClass = primaryArtifact?.content_type.startsWith("video/")
    ? "aspect-video"
    : "aspect-[4/3]";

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
        {primaryArtifact && (
          <div className="border-b border-border/60 bg-background">
            <JobMediaBox
              artifact={primaryArtifact}
              aspectClass={primaryAspectClass}
              isPlaying={Boolean(playingVideos[primaryArtifact.filename])}
              coverThumbUrl={coverThumbUrl}
              onStartPlay={handleStartPlay}
              onPreviewArtifact={onPreviewArtifact}
            />
          </div>
        )}

        <div className="flex flex-1 flex-col gap-2.5 p-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge variant="secondary" className="h-5 text-[10px] font-medium">
              {snap.params_summary?.tela_recipe ? "Tela 文生视频" : FEATURE_CREATOR_LABELS[snap.feature_id] ?? snap.feature_id}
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
            {!isActive && (
              <JobElapsedBadge
                elapsedLabel={elapsedLabel}
                stepDurationTip={stepDurationTip}
              />
            )}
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
            <OwnerBadge
              showOwnerBadge={showOwnerBadge}
              effectiveOwnerId={effectiveOwnerId}
              viewerUserId={viewerUserId}
            />
            <span
              title={`作品编号：${jobId}`}
              className="ml-auto font-mono text-[10px] text-muted-foreground"
            >
              #{jobId.slice(0, 8)}
            </span>
          </div>

          {isActive && <JobActiveProgress snap={snap} pct={pct} />}

          <LongVideoSegmentBar
            switcherVideos={switcherVideos}
            activeVideoFilename={activeVideoFilename}
            isActive={isActive}
            formatClipLabel={formatClipLabel}
            onSelectVideo={setSelectedVideoName}
          />

          {meta?.prompt && meta.source !== "manual" && (
            <p
              title={meta.prompt}
              className="line-clamp-2 text-xs leading-relaxed text-foreground/90"
            >
              {meta.prompt}
            </p>
          )}

          <ParameterChips params={meta?.params} />
          <JobBackendDetails metrics={snap.metrics} />

          {snap.error && (
            <div className="flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2 py-1.5 text-[11px] text-destructive">
              <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
              <span className="line-clamp-3 break-all">{snap.error}</span>
            </div>
          )}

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

          {primaryArtifact && primarySummary && (
            <JobReuseActions
              jobId={jobId}
              artifact={primaryArtifact}
              summary={primarySummary}
              compact
              onAddArtifactRef={onAddArtifactRef}
              onUpscaleVideo={onUpscaleVideo}
            />
          )}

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

  return (
    <motion.div
      layout="position"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.98 }}
      transition={{ duration: 0.18 }}
      className="flex flex-col gap-3 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3 shadow-2xs transition-colors hover:border-border sm:flex-row"
    >
      {primaryArtifact && (
        <div className="w-full shrink-0 overflow-hidden rounded-lg border border-border bg-background sm:w-52 md:w-60">
          <JobMediaBox
            artifact={primaryArtifact}
            aspectClass={primaryAspectClass}
            isPlaying={Boolean(playingVideos[primaryArtifact.filename])}
            coverThumbUrl={coverThumbUrl}
            onStartPlay={handleStartPlay}
            onPreviewArtifact={onPreviewArtifact}
          />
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

      <div className="flex min-w-0 flex-1 flex-col justify-between gap-2.5">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              <Badge
                variant="secondary"
                className="h-5 text-[11px] font-medium"
              >
                {snap.params_summary?.tela_recipe ? "Tela 文生视频" : FEATURE_CREATOR_LABELS[snap.feature_id] ?? snap.feature_id}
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
              {!isActive && (
                <JobElapsedBadge
                  elapsedLabel={elapsedLabel}
                  stepDurationTip={stepDurationTip}
                />
              )}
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
              <OwnerBadge
                showOwnerBadge={showOwnerBadge}
                effectiveOwnerId={effectiveOwnerId}
                viewerUserId={viewerUserId}
              />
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

          {isActive && <JobActiveProgress snap={snap} pct={pct} />}

          <LongVideoSegmentBar
            switcherVideos={switcherVideos}
            activeVideoFilename={activeVideoFilename}
            isActive={isActive}
            formatClipLabel={formatClipLabel}
            onSelectVideo={setSelectedVideoName}
          />

          {meta?.prompt && meta.source !== "manual" && (
            <p className="line-clamp-3 text-xs leading-relaxed text-foreground/90">
              {meta.prompt}
            </p>
          )}

          <ParameterChips params={meta?.params} />
          <JobBackendDetails metrics={snap.metrics} />

          {snap.error && (
            <div className="flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
              <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
              <span className="break-all">{snap.error}</span>
            </div>
          )}
        </div>

        {primaryArtifact && primarySummary && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2">
            <JobReuseActions
              jobId={jobId}
              artifact={primaryArtifact}
              summary={primarySummary}
              compact={false}
              onAddArtifactRef={onAddArtifactRef}
              onUpscaleVideo={onUpscaleVideo}
            />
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
