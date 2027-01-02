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
  Sparkles,
  Trash2,
} from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  JOB_STATUS_LABELS,
  buildArtifactDownloadUrl,
  formatBytes,
  resolveJobModelLabel,
} from "../constants";
import {
  interpolateVideoArtifact,
  removeArtifactBackground,
  upscaleJobArtifact,
} from "@/api/generated/operations";
import type {
  ArtifactReuseTarget,
  CachedArtifactSummary,
  HdRefineTier,
  JobCacheEntry,
  LightboxMediaItem,
  MattingModelId,
  StoredJobEntry,
  UpscaleEngineId,
} from "../types";
import { ErrorJobCard, UnfetchedJobCard } from "./JobCardFallbackViews";
import {
  JobActiveProgress,
  JobBackendDetails,
  JobElapsedBadge,
  JobGeneratedTimeBadge,
  JobMediaBox,
  JobReferenceStrip,
  JobReuseActions,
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
  onPreviewArtifact: (artifact: LightboxMediaItem) => void;
  onReuseJob?: (entry: StoredJobEntry) => void;
  onRerollJob?: (entry: StoredJobEntry) => void;
  onHdRefineJob?: (entry: StoredJobEntry, tier: HdRefineTier) => void;
  onAddArtifactRef?: (
    jobId: string,
    artifact: CachedArtifactSummary,
    target: ArtifactReuseTarget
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
  onHdRefineJob,
  onAddArtifactRef,
}: JobCardProps) {
  const [copied, setCopied] = useState(false);
  const [sharedCopied, setSharedCopied] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [selectedFilename, setSelectedFilename] = useState<string | null>(null);
  const [mattingBusyModel, setMattingBusyModel] =
    useState<MattingModelId | null>(null);
  const [rifeBusy, setRifeBusy] = useState(false);
  const [upscaleBusyEngine, setUpscaleBusyEngine] =
    useState<UpscaleEngineId | null>(null);
  const [playingVideos, setPlayingVideos] = useState<Record<string, boolean>>(
    {}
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
  const isActive = snap.status === "queued" || snap.status === "running";
  const effectiveOwnerId = snap.owner_id ?? meta?.owner_id ?? null;
  const elapsedLabel = !isActive
    ? formatJobElapsed(snap.started_at, snap.finished_at, snap.created_at)
    : null;

  const hasVideo = snap.artifacts.some((a) =>
    a.content_type.startsWith("video/")
  );
  const displayArtifacts = hasVideo
    ? snap.artifacts.filter((a) => a.filename !== "thumb.webp")
    : snap.artifacts;
  const primaryArtifact =
    (selectedFilename
      ? displayArtifacts.find((a) => a.filename === selectedFilename)
      : undefined) ??
    displayArtifacts[0] ??
    null;

  const originalImageArtifact =
    displayArtifacts.find(
      (a) =>
        a.content_type.startsWith("image/") &&
        !a.filename.includes("_transparent")
    ) ??
    (primaryArtifact?.content_type.startsWith("image/")
      ? primaryArtifact
      : null);

  const canRemoveBackground = Boolean(!isActive && originalImageArtifact);

  const originalVideoArtifact =
    displayArtifacts.find(
      (a) =>
        a.content_type.startsWith("video/") && !a.filename.includes("_48fps")
    ) ??
    (primaryArtifact?.content_type.startsWith("video/")
      ? primaryArtifact
      : null);

  const canInterpolateVideo = Boolean(!isActive && originalVideoArtifact);
  const canUpscaleArtifact = Boolean(
    !isActive &&
      primaryArtifact &&
      (primaryArtifact.content_type.startsWith("image/") ||
        primaryArtifact.content_type.startsWith("video/"))
  );

  const artifactShortLabel = (filename: string): string => {
    const lower = filename.toLowerCase();
    if (lower.includes("_seedvr2_7b_2x")) return "SeedVR2 7B 2×";
    if (lower.includes("_seedvr2_2x")) return "SeedVR2 2×";
    if (lower.includes("_relayvsr_4x")) return "RelayVSR 4×";
    if (lower.includes("_relayvsr_2x")) return "RelayVSR 2×";
    if (lower.includes("_transparent_birefnet")) return "透明 (BiRefNet)";
    if (lower.includes("_transparent_ben2")) return "透明 (BEN2)";
    if (lower.includes("_transparent")) return "透明 PNG";
    if (lower.includes("_48fps")) return "48fps 丝滑";
    if (lower.endsWith(".mp4") && lower.startsWith("output."))
      return "原片 24fps";
    if (lower.startsWith("output.")) return "原图";
    return filename;
  };

  const handleUpscaleArtifact = async (engine: UpscaleEngineId) => {
    if (!primaryArtifact || upscaleBusyEngine !== null) return;
    setUpscaleBusyEngine(engine);
    const labelMap: Record<UpscaleEngineId, string> = {
      seedvr2_3b: "SeedVR2 3B 2×",
      seedvr2_7b: "SeedVR2 7B 2×",
      relayvsr_x2: "RelayVSR 2×",
      relayvsr_x4: "RelayVSR 4×",
    };
    const label = labelMap[engine];
    try {
      const updated = await upscaleJobArtifact({
        path: { job_id: jobId, filename: primaryArtifact.filename },
        body: { engine, color_fix: "lab" },
      }).json();
      const newest = updated.artifacts[0]?.filename ?? null;
      if (newest) {
        setSelectedFilename(newest);
      }
      await onRefresh(jobId);
      const rawSec = updated.metrics?.upscale_s;
      const sz = updated.metrics?.upscale_size;
      const dimSuffix =
        Array.isArray(sz) && sz.length === 2 ? ` · ${sz[0]}×${sz[1]}` : "";
      const secSuffix =
        typeof rawSec === "number" ? `（耗时 ${rawSec.toFixed(1)}s）` : "";
      toast.success(`已完成 ${label} 超分${dimSuffix}${secSuffix}`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "超分失败";
      toast.error(`${label} 超分失败：${message}`);
    } finally {
      setUpscaleBusyEngine(null);
    }
  };

  const handleInterpolateVideo = async () => {
    if (!originalVideoArtifact || rifeBusy) return;
    setRifeBusy(true);
    try {
      const updated = await interpolateVideoArtifact({
        path: { job_id: jobId, filename: originalVideoArtifact.filename },
        body: { factor: 2 },
      }).json();
      const newest = updated.artifacts[0]?.filename ?? null;
      if (newest) {
        setSelectedFilename(newest);
      }
      await onRefresh(jobId);
      const rawRife = updated.metrics?.rife_s;
      const outFps = updated.metrics?.rife_fps ?? 48;
      const elapsedSuffix =
        typeof rawRife === "number" ? `（耗时 ${rawRife.toFixed(1)}s）` : "";
      toast.success(`已完成 ${outFps}fps 丝滑插帧${elapsedSuffix}`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "插帧失败";
      toast.error(`48fps 插帧失败：${message}`);
    } finally {
      setRifeBusy(false);
    }
  };

  const handleRemoveBackground = async (model: MattingModelId) => {
    if (!originalImageArtifact || mattingBusyModel !== null) return;
    setMattingBusyModel(model);
    const engineLabel = model === "birefnet" ? "BiRefNet 精细" : "BEN2 极速";
    try {
      const updated = await removeArtifactBackground({
        path: { job_id: jobId, filename: originalImageArtifact.filename },
        body: { model },
      }).json();
      const newest = updated.artifacts[0]?.filename ?? null;
      if (newest) {
        setSelectedFilename(newest);
      }
      await onRefresh(jobId);
      const rawMatting = updated.metrics?.matting_s;
      const elapsedSuffix =
        typeof rawMatting === "number" ? `（耗时 ${rawMatting.toFixed(1)}s）` : "";
      toast.success(`已完成 ${engineLabel} 透明抠图${elapsedSuffix}`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "抠图失败";
      toast.error(`${engineLabel} 抠图失败：${message}`);
    } finally {
      setMattingBusyModel(null);
    }
  };

  const coverThumbUrl =
    snap.thumbnail_url ??
    snap.artifacts.find((a) => a.filename === "thumb.webp")?.download_url ??
    null;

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

  const effectiveReferences =
    snap.references && snap.references.length > 0
      ? snap.references
      : (meta?.references ?? []);

  const reuseEntry: StoredJobEntry | undefined = meta
    ? {
        ...meta,
        references:
          effectiveReferences.length > 0 ? effectiveReferences : meta.references,
      }
    : undefined;

  const isCompleted = snap.status === "completed";
  const paramW = meta?.params?.width ?? 0;
  const paramH = meta?.params?.height ?? 0;
  const canHdRefineImage = false;
  const canHdRefineVideo = Boolean(
    isCompleted &&
      onHdRefineJob &&
      reuseEntry &&
      snap.feature_id === "video_tela" &&
      meta?.params?.video_mode !== "ref2va" &&
      meta?.params?.tela_recipe?.model !== "tela-ref2va-int8" &&
      meta?.params?.tela_recipe?.model !== "tela-ref2va-w4a8" &&
      (Math.max(paramW, paramH) < 1024 ||
        meta?.params?.tela_recipe?.decoder === "dwd" ||
        meta?.params?.tela_recipe?.sampler === "piflow2")
  );

  const creator = resolveJobModelLabel({
    featureId: snap.feature_id,
    paramsSummary: snap.params_summary,
    storedParams: meta?.params,
  });
  const statusLabel = JOB_STATUS_LABELS[snap.status];

  const handlePreviewWithModel = (artifact: LightboxMediaItem) => {
    onPreviewArtifact({
      ...artifact,
      title_label: artifact.title_label || creator,
    });
  };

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
              onPreviewArtifact={handlePreviewWithModel}
            />
            {displayArtifacts.length > 1 && (
              <div className="flex flex-wrap items-center gap-1 border-t border-border/60 bg-[var(--surface-subtle)] px-2 py-1">
                {displayArtifacts.map((art) => {
                  const active = art.filename === primaryArtifact.filename;
                  return (
                    <button
                      key={art.filename}
                      type="button"
                      onClick={() => setSelectedFilename(art.filename)}
                      title={`${art.filename} (${formatBytes(art.size_bytes)})`}
                      className={cn(
                        "rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors",
                        active
                          ? "bg-primary text-primary-foreground"
                          : "bg-muted/70 text-muted-foreground hover:bg-muted hover:text-foreground"
                      )}
                    >
                      {artifactShortLabel(art.filename)}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}

        <div className="flex flex-1 flex-col gap-2.5 p-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge
              variant="outline"
              className="h-5 border-primary/30 bg-primary/10 text-[10px] font-medium text-primary"
            >
              {creator}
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
            {!isActive && <JobElapsedBadge elapsedLabel={elapsedLabel} />}
            <JobGeneratedTimeBadge
              startedAtTs={primaryArtifact?.generated_at ?? snap.started_at_ts}
              fallbackIso={snap.started_at ?? snap.created_at}
            />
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

          {isActive && (
            <JobActiveProgress
              snap={snap}
              onCancel={() => void onCancel(jobId)}
            />
          )}

          {meta?.prompt && meta.source !== "manual" && (
            <p
              title={meta.prompt}
              className="line-clamp-2 text-xs leading-relaxed text-foreground/90"
            >
              {meta.prompt}
            </p>
          )}

          <ParameterChips params={meta?.params} />
          <JobReferenceStrip
            references={effectiveReferences}
            onPreview={onPreviewArtifact}
          />
          <JobBackendDetails metrics={snap.metrics} />

          {snap.error && (
            <div className="flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2 py-1.5 text-[11px] text-destructive">
              <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
              <span className="line-clamp-3 break-all">{snap.error}</span>
            </div>
          )}

          {primaryArtifact && primarySummary && (
            <JobReuseActions
              jobId={jobId}
              artifact={primaryArtifact}
              summary={primarySummary}
              compact
              onAddArtifactRef={onAddArtifactRef}
              onRemoveBackground={
                canRemoveBackground ? handleRemoveBackground : undefined
              }
              mattingBusyModel={mattingBusyModel}
              onInterpolateVideo={
                canInterpolateVideo ? handleInterpolateVideo : undefined
              }
              rifeBusy={rifeBusy}
              onUpscaleArtifact={
                canUpscaleArtifact ? handleUpscaleArtifact : undefined
              }
              upscaleBusyEngine={upscaleBusyEngine}
            />
          )}

          <div className="mt-auto flex flex-wrap items-center justify-between gap-1.5 border-t border-border/60 pt-2">
            <div className="flex items-center gap-1">
              {canReuseParams && reuseEntry && (
                <>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    onClick={() => onReuseJob?.(reuseEntry)}
                    title={
                      effectiveReferences.length > 0
                        ? "填入同款参数、提示词并自动回填参考素材"
                        : "填入同款参数与提示词"
                    }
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
                      onClick={() => onRerollJob(reuseEntry)}
                      title={
                        effectiveReferences.length > 0
                          ? "保留同样设置与参考素材，换个随机种子再拍一条"
                          : "保留同样设置，换个随机种子再拍一条"
                      }
                      className="h-6.5 gap-1 px-2 text-[11px]"
                    >
                      <Dices className="size-3" />
                      再拍
                    </Button>
                  )}
                  {canHdRefineImage && onHdRefineJob && (
                    <>
                      <Button
                        type="button"
                        size="xs"
                        variant="outline"
                        onClick={() => onHdRefineJob(reuseEntry, "2k")}
                        title="保持相同 Seed 与提示词，升级为 2K 高质量档高清精绘"
                        className="h-6.5 gap-1 border-primary/40 bg-primary/8 px-2 text-[11px] text-primary hover:bg-primary/15"
                      >
                        <Sparkles className="size-3" />
                        2K 精绘
                      </Button>
                      <Button
                        type="button"
                        size="xs"
                        variant="outline"
                        onClick={() => onHdRefineJob(reuseEntry, "4k")}
                        title="保持相同 Seed 与提示词，升级为 4K 高质量档高清精绘"
                        className="h-6.5 gap-1 border-emerald-500/40 bg-emerald-500/10 px-2 text-[11px] text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300"
                      >
                        <Sparkles className="size-3" />
                        4K 精绘
                      </Button>
                    </>
                  )}
                  {canHdRefineVideo && onHdRefineJob && (
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={() => onHdRefineJob(reuseEntry, "720p_vae")}
                      title="保持相同 Seed 与提示词，升级为 720p · 4 步 Video VAE FP16 高清重拍"
                      className="h-6.5 gap-1 border-primary/40 bg-primary/8 px-2 text-[11px] text-primary hover:bg-primary/15"
                    >
                      <Sparkles className="size-3" />
                      720p 精拍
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
                  取消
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
                  aria-label="永久删除任务与产物"
                  title="永久删除任务与服务端产物"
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
            onPreviewArtifact={handlePreviewWithModel}
          />
          {displayArtifacts.length > 1 && (
            <div className="flex flex-wrap items-center gap-1 border-t border-border/60 bg-[var(--surface-subtle)] px-2 py-1">
              {displayArtifacts.map((art) => {
                const active = art.filename === primaryArtifact.filename;
                return (
                  <button
                    key={art.filename}
                    type="button"
                    onClick={() => setSelectedFilename(art.filename)}
                    title={`${art.filename} (${formatBytes(art.size_bytes)})`}
                    className={cn(
                      "rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors",
                      active
                        ? "bg-primary text-primary-foreground"
                        : "bg-muted/70 text-muted-foreground hover:bg-muted hover:text-foreground"
                    )}
                  >
                    {artifactShortLabel(art.filename)}
                  </button>
                );
              })}
            </div>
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
                  onClick={() => handlePreviewWithModel(primaryArtifact)}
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
                variant="outline"
                className="h-5 border-primary/30 bg-primary/10 text-[11px] font-medium text-primary"
              >
                {creator}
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
              {!isActive && <JobElapsedBadge elapsedLabel={elapsedLabel} />}
              <JobGeneratedTimeBadge
                startedAtTs={
                  primaryArtifact?.generated_at ?? snap.started_at_ts
                }
                fallbackIso={snap.started_at ?? snap.created_at}
              />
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
            </div>

            <div className="flex flex-wrap items-center gap-1">
              {canReuseParams && reuseEntry && (
                <>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    onClick={() => onReuseJob?.(reuseEntry)}
                    title={
                      effectiveReferences.length > 0
                        ? "填入同款参数、提示词并自动回填参考素材"
                        : "填入同款参数与提示词"
                    }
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
                      onClick={() => onRerollJob(reuseEntry)}
                      title={
                        effectiveReferences.length > 0
                          ? "保留同样设置与参考素材，换个随机种子再拍一条"
                          : "保留同样设置，换个随机种子再拍一条"
                      }
                      className="h-6.5 gap-1 px-2 text-[11px]"
                    >
                      <Dices className="size-3" />
                      换灵感再拍
                    </Button>
                  )}
                  {canHdRefineImage && onHdRefineJob && (
                    <>
                      <Button
                        type="button"
                        size="xs"
                        variant="outline"
                        onClick={() => onHdRefineJob(reuseEntry, "2k")}
                        title="保持相同 Seed 与提示词，升级为 2K 高质量档高清精绘"
                        className="h-6.5 gap-1 border-primary/40 bg-primary/8 px-2 text-[11px] text-primary hover:bg-primary/15"
                      >
                        <Sparkles className="size-3" />
                        2K 精绘
                      </Button>
                      <Button
                        type="button"
                        size="xs"
                        variant="outline"
                        onClick={() => onHdRefineJob(reuseEntry, "4k")}
                        title="保持相同 Seed 与提示词，升级为 4K 高质量档高清精绘"
                        className="h-6.5 gap-1 border-emerald-500/40 bg-emerald-500/10 px-2 text-[11px] text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300"
                      >
                        <Sparkles className="size-3" />
                        4K 精绘
                      </Button>
                    </>
                  )}
                  {canHdRefineVideo && onHdRefineJob && (
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={() => onHdRefineJob(reuseEntry, "720p_vae")}
                      title="保持相同 Seed 与提示词，升级为 720p · 4 步 Video VAE FP16 高清重拍"
                      className="h-6.5 gap-1 border-primary/40 bg-primary/8 px-2 text-[11px] text-primary hover:bg-primary/15"
                    >
                      <Sparkles className="size-3" />
                      720p 精拍
                    </Button>
                  )}
                </>
              )}
              <Button
                type="button"
                size="xs"
                variant="ghost"
                onClick={() => void handleCopy()}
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
                  className="h-6.5 gap-1 px-2 text-[11px]"
                >
                  <Ban className="size-3" />
                  取消
                </Button>
              )}
              {allowRemove && onRemove && (
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={() => onRemove(jobId)}
                  aria-label="永久删除任务与产物"
                  title="永久删除任务与服务端产物"
                  className="text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="size-3" />
                </Button>
              )}
            </div>
          </div>

          {isActive && (
            <JobActiveProgress
              snap={snap}
              onCancel={() => void onCancel(jobId)}
            />
          )}

          {meta?.prompt && meta.source !== "manual" && (
            <p className="line-clamp-3 text-xs leading-relaxed text-foreground/90">
              {meta.prompt}
            </p>
          )}

          <ParameterChips params={meta?.params} />
          <JobReferenceStrip
            references={effectiveReferences}
            onPreview={onPreviewArtifact}
          />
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
              onRemoveBackground={
                canRemoveBackground ? handleRemoveBackground : undefined
              }
              mattingBusyModel={mattingBusyModel}
              onInterpolateVideo={
                canInterpolateVideo ? handleInterpolateVideo : undefined
              }
              rifeBusy={rifeBusy}
              onUpscaleArtifact={
                canUpscaleArtifact ? handleUpscaleArtifact : undefined
              }
              upscaleBusyEngine={upscaleBusyEngine}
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
