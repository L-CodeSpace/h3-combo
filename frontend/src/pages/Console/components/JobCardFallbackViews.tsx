import {
  AlertCircle,
  Check,
  Copy,
  CornerUpLeft,
  Download,
  FileVideo,
  Film,
  Image as ImageIcon,
  Trash2,
  Wand2,
} from "lucide-react";
import { motion } from "motion/react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { resolveJobModelLabel } from "../constants";
import type {
  ArtifactReuseTarget,
  CachedArtifactSummary,
  StoredJobEntry,
} from "../types";
import { JobDetailedParamsCollapsible } from "./JobCardPrimitives";

export function UnfetchedJobCard({
  jobId,
  meta,
  copied,
  isRefreshing,
  allowRemove,
  canReuseParams,
  onCopy,
  onRefresh,
  onRemove,
  onReuseJob,
  onAddArtifactRef,
}: {
  jobId: string;
  meta?: StoredJobEntry;
  copied: boolean;
  isRefreshing: boolean;
  allowRemove: boolean;
  canReuseParams: boolean;
  onCopy: () => Promise<void>;
  onRefresh: () => Promise<void>;
  onRemove?: (jobId: string) => void;
  onReuseJob?: (entry: StoredJobEntry) => void;
  onAddArtifactRef?: (
    jobId: string,
    artifact: CachedArtifactSummary,
    target: ArtifactReuseTarget
  ) => Promise<void>;
}) {
  const cachedArts = meta?.artifacts ?? [];
  const modelLabel = meta?.feature_id
    ? resolveJobModelLabel({
        featureId: meta.feature_id,
        storedParams: meta.params,
      })
    : null;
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
            {modelLabel && (
              <Badge
                variant="outline"
                className="h-5 border-primary/30 bg-primary/10 text-[10px] font-medium text-primary"
              >
                {modelLabel}
              </Badge>
            )}
            <span className="font-mono text-[11px] text-muted-foreground">
              #{jobId.slice(0, 8)}
            </span>
            <span className="text-[10px] text-muted-foreground">本地缓存</span>
          </div>

          <div className="flex items-center gap-0.5">
            <Button
              type="button"
              size="icon-xs"
              variant="ghost"
              onClick={() => void onCopy()}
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

        <JobDetailedParamsCollapsible
          params={meta?.params}
          prompt={meta?.prompt}
        />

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
                          <button
                            type="button"
                            onClick={() =>
                              void onAddArtifactRef(jobId, art, "ideogram-ref")
                            }
                            className="inline-flex items-center gap-0.5 rounded bg-primary/10 px-1.5 py-0.5 text-[10px] font-medium text-primary hover:bg-primary/20"
                          >
                            <Wand2 className="size-2.5" />
                            Ideogram 修图
                          </button>
                        )}
                        {isVid && (
                          <button
                            type="button"
                            onClick={() =>
                              void onAddArtifactRef(
                                jobId,
                                art,
                                "ideogram-ref-frame"
                              )
                            }
                            className="inline-flex items-center gap-0.5 rounded bg-secondary px-1.5 py-0.5 text-[10px] font-medium text-secondary-foreground hover:bg-muted"
                          >
                            <Film className="size-2.5" />
                            尾帧修图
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
          onClick={() => void onRefresh()}
          className="h-6.5 gap-1 px-2 text-[11px]"
        >
          <Download className="size-3" />
          拉取最新
        </Button>
      </div>
    </motion.div>
  );
}

export function ErrorJobCard({
  jobId,
  message,
  meta,
  isRefreshing,
  allowRemove,
  canReuseParams,
  onRefresh,
  onRemove,
  onReuseJob,
}: {
  jobId: string;
  message: string;
  meta?: StoredJobEntry;
  isRefreshing: boolean;
  allowRemove: boolean;
  canReuseParams: boolean;
  onRefresh: () => Promise<void>;
  onRemove?: (jobId: string) => void;
  onReuseJob?: (entry: StoredJobEntry) => void;
}) {
  const cachedArts = meta?.artifacts ?? [];
  const modelLabel = meta?.feature_id
    ? resolveJobModelLabel({
        featureId: meta.feature_id,
        storedParams: meta.params,
      })
    : null;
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
            {modelLabel && (
              <Badge
                variant="outline"
                className="h-5 border-primary/30 bg-primary/10 text-[10px] font-medium text-primary"
              >
                {modelLabel}
              </Badge>
            )}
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
              onClick={() => void onRefresh()}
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
          <span className="line-clamp-3 break-all">{message}</span>
        </p>
        {meta?.prompt && (
          <p className="line-clamp-2 text-xs text-muted-foreground">
            {meta.prompt}
          </p>
        )}
        <JobDetailedParamsCollapsible
          params={meta?.params}
          prompt={meta?.prompt}
        />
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
