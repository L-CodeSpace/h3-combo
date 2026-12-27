import {
  ChevronDown,
  Filter,
  History,
  Inbox,
  LayoutGrid,
  List,
  Loader2,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { AnimatePresence } from "motion/react";
import { useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { RECENT_FETCH_LIMIT } from "../services/jobStorage";
import type {
  ArtifactMeta,
  ArtifactReuseTarget,
  CachedArtifactSummary,
  JobCacheEntry,
  StoredJobEntry,
} from "../types";
import { ArtifactLightbox } from "./ArtifactLightbox";
import { JobCard, type JobCardLayout } from "./JobCard";

const GALLERY_LAYOUT_STORAGE_KEY = "h3_combo_gallery_layout";

function readInitialGalleryLayout(): JobCardLayout {
  try {
    const saved = window.localStorage.getItem(GALLERY_LAYOUT_STORAGE_KEY);
    if (saved === "list" || saved === "grid") return saved;
  } catch {
    // ignore storage errors
  }
  return "grid";
}

interface JobsPanelProps {
  storedJobs: StoredJobEntry[];
  jobCache: Record<string, JobCacheEntry>;
  fetchedWindowSize: number;
  lookupJobId: string;
  isLookingUp: boolean;
  onLookup: (jobId: string, saveToLocal: boolean) => Promise<void>;
  onClearLookup: () => void;
  onRefreshJob: (jobId: string) => Promise<void>;
  onCancelJob: (jobId: string) => Promise<void>;
  onRemoveJob: (jobId: string) => void;
  onLoadMore: () => Promise<void>;
  onClearHistory: () => void;
  onReuseJob: (entry: StoredJobEntry) => void;
  onRerollJob: (entry: StoredJobEntry) => void;
  onAddArtifactRef: (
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

type HistoryFilterKind = "all" | "image" | "video";

export function JobsPanel({
  storedJobs,
  jobCache,
  fetchedWindowSize,
  lookupJobId,
  isLookingUp,
  onLookup,
  onClearLookup,
  onRefreshJob,
  onCancelJob,
  onRemoveJob,
  onLoadMore,
  onClearHistory,
  onReuseJob,
  onRerollJob,
  onAddArtifactRef,
  onUpscaleVideo,
}: JobsPanelProps) {
  const [lookupInput, setLookupInput] = useState("");
  const [saveLocal, setSaveLocal] = useState(true);
  const [previewArtifact, setPreviewArtifact] = useState<ArtifactMeta | null>(
    null
  );
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

  // 本地缓存历史搜索、类型筛选与排版布局（卡片 / 列表）
  const [historyQuery, setHistoryQuery] = useState("");
  const [historyKind, setHistoryKind] = useState<HistoryFilterKind>("all");
  const [layoutMode, setLayoutMode] = useState<JobCardLayout>(
    readInitialGalleryLayout
  );

  const handleLayoutChange = (next: JobCardLayout) => {
    setLayoutMode(next);
    try {
      window.localStorage.setItem(GALLERY_LAYOUT_STORAGE_KEY, next);
    } catch {
      // ignore storage errors
    }
  };

  const filteredEntries = useMemo(() => {
    const q = historyQuery.trim().toLowerCase();
    return storedJobs
      .map((meta, originalIdx) => ({ meta, originalIdx }))
      .filter(({ meta }) => {
        if (historyKind === "image" && !meta.feature_id.startsWith("image")) {
          return false;
        }
        if (historyKind === "video" && !meta.feature_id.startsWith("video")) {
          return false;
        }
        if (!q) return true;
        const matchPrompt = meta.prompt.toLowerCase().includes(q);
        const matchId = meta.job_id.toLowerCase().includes(q);
        const matchFeature = meta.feature_id.toLowerCase().includes(q);
        const matchFile = (meta.artifacts ?? []).some((a) =>
          a.filename.toLowerCase().includes(q)
        );
        return matchPrompt || matchId || matchFeature || matchFile;
      });
  }, [storedJobs, historyQuery, historyKind]);

  const fetchedCount = Math.min(storedJobs.length, fetchedWindowSize);
  const remaining = Math.max(0, storedJobs.length - fetchedWindowSize);
  const hasFilter = historyQuery.trim().length > 0 || historyKind !== "all";

  const handleLookupSubmit = async (evt: React.FormEvent) => {
    evt.preventDefault();
    if (!lookupInput.trim()) return;
    await onLookup(lookupInput, saveLocal);
  };

  return (
    <>
      <Card className="shadow-xs">
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2 text-sm font-semibold sm:text-base">
              <History className="size-4 text-primary" />
              <span>我的作品库</span>
              <Badge
                variant="secondary"
                className="font-mono text-[11px] tabular-nums"
              >
                {storedJobs.length}
              </Badge>
            </CardTitle>
            {storedJobs.length > 0 && (
              <span className="text-[11px] text-muted-foreground tabular-nums">
                已显示最近 {fetchedCount} 条（共 {storedJobs.length} 条）
              </span>
            )}
          </div>
        </CardHeader>

        <CardContent className="space-y-4">
          {/* Arbitrary job_id Lookup Bar */}
          <form
            onSubmit={handleLookupSubmit}
            className="flex flex-wrap items-center gap-2 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-2.5"
          >
            <div className="relative w-full basis-full sm:basis-0 sm:min-w-[200px] sm:flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
              <Input
                id="lookup-job-id"
                type="text"
                value={lookupInput}
                onChange={(e) => setLookupInput(e.target.value)}
                placeholder="输入作品编号提取成片（支持他人分享的编号）..."
                className="h-8 bg-background pl-8 text-xs"
                required
              />
            </div>

            <label className="flex cursor-pointer items-center gap-1.5 px-1 text-xs whitespace-nowrap text-muted-foreground select-none">
              <Checkbox
                checked={saveLocal}
                onCheckedChange={(checked) => setSaveLocal(Boolean(checked))}
              />
              <span>存入作品库</span>
            </label>

            <Button
              type="submit"
              size="sm"
              disabled={isLookingUp}
              className="h-8 gap-1.5"
            >
              {isLookingUp ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Search className="size-3.5" />
              )}
              提取成片
            </Button>
          </form>

          {/* Local Cache Filter & Search Bar */}
          {storedJobs.length > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="relative w-full sm:max-w-xs sm:flex-1">
                <Filter className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  type="text"
                  value={historyQuery}
                  onChange={(e) => setHistoryQuery(e.target.value)}
                  placeholder="搜索提示词 / ID / 文件名..."
                  aria-label="筛选本地缓存任务"
                  className="h-7.5 bg-background pr-7 pl-8 text-xs"
                />
                {historyQuery && (
                  <button
                    type="button"
                    onClick={() => setHistoryQuery("")}
                    aria-label="清空筛选词"
                    className="absolute top-1/2 right-2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                  >
                    <X className="size-3.5" />
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1 rounded-lg border border-border/70 bg-muted/50 p-0.5 text-xs">
                  {(
                    [
                      { key: "all", label: "全部" },
                      { key: "image", label: "图像" },
                      { key: "video", label: "视频" },
                    ] as const
                  ).map((item) => (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => setHistoryKind(item.key)}
                      className={cn(
                        "rounded-md px-2.5 py-0.5 text-xs font-medium transition-colors",
                        historyKind === item.key
                          ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>

                {/* 卡片布局 / 列表排列切换 */}
                <div
                  role="group"
                  aria-label="作品排版切换"
                  className="flex items-center gap-0.5 rounded-lg border border-border/70 bg-muted/50 p-0.5 text-xs"
                >
                  <button
                    type="button"
                    aria-pressed={layoutMode === "grid"}
                    title="卡片布局"
                    onClick={() => handleLayoutChange("grid")}
                    className={cn(
                      "inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-medium transition-colors",
                      layoutMode === "grid"
                        ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <LayoutGrid className="size-3.5" />
                    <span>卡片</span>
                  </button>
                  <button
                    type="button"
                    aria-pressed={layoutMode === "list"}
                    title="列表排列"
                    onClick={() => handleLayoutChange("list")}
                    className={cn(
                      "inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-medium transition-colors",
                      layoutMode === "list"
                        ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <List className="size-3.5" />
                    <span>列表</span>
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Lookup Result Highlight Section */}
          {lookupJobId && jobCache[lookupJobId] && (
            <div className="space-y-2 rounded-xl border border-primary/25 bg-primary/[0.03] p-2.5">
              <div className="flex items-center justify-between px-1 text-xs font-medium text-primary">
                <span>指定 ID 查询结果</span>
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={onClearLookup}
                  aria-label="关闭查询结果"
                >
                  <X className="size-3.5" />
                </Button>
              </div>
              <JobCard
                jobId={lookupJobId}
                layout="list"
                meta={
                  storedJobs.find((j) => j.job_id === lookupJobId) ?? {
                    job_id: lookupJobId,
                    feature_id: "",
                    prompt: "",
                    source: "manual",
                    saved_at: "",
                  }
                }
                cacheEntry={jobCache[lookupJobId]}
                allowRemove={false}
                onRefresh={onRefreshJob}
                onCancel={onCancelJob}
                onPreviewArtifact={setPreviewArtifact}
                onReuseJob={onReuseJob}
                onRerollJob={onRerollJob}
                onAddArtifactRef={onAddArtifactRef}
                onUpscaleVideo={onUpscaleVideo}
              />
            </div>
          )}

          {/* Local History List */}
          {storedJobs.length === 0 ? (
            <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-border py-10 text-center">
              <div className="flex size-10 items-center justify-center rounded-full bg-muted text-muted-foreground">
                <Inbox className="size-5" />
              </div>
              <div className="space-y-0.5">
                <p className="text-sm font-medium text-muted-foreground">
                  暂无任务记录
                </p>
              </div>
            </div>
          ) : filteredEntries.length === 0 ? (
            <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-border py-8 text-center">
              <p className="text-xs text-muted-foreground">
                没有匹配当前筛选条件的本地缓存记录
              </p>
              {hasFilter && (
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => {
                    setHistoryQuery("");
                    setHistoryKind("all");
                  }}
                >
                  清除筛选条件
                </Button>
              )}
            </div>
          ) : (
            <div
              className={cn(
                layoutMode === "grid"
                  ? "grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3"
                  : "space-y-2.5"
              )}
            >
              <AnimatePresence initial={false}>
                {filteredEntries.map(({ meta, originalIdx }) => {
                  const cacheEntry = jobCache[meta.job_id];
                  const unfetched =
                    !cacheEntry && originalIdx >= fetchedWindowSize;
                  return (
                    <JobCard
                      key={meta.job_id}
                      jobId={meta.job_id}
                      layout={layoutMode}
                      meta={meta}
                      cacheEntry={cacheEntry}
                      allowRemove
                      unfetched={unfetched}
                      onRefresh={onRefreshJob}
                      onCancel={onCancelJob}
                      onRemove={onRemoveJob}
                      onPreviewArtifact={setPreviewArtifact}
                      onReuseJob={onReuseJob}
                      onRerollJob={onRerollJob}
                      onAddArtifactRef={onAddArtifactRef}
                      onUpscaleVideo={onUpscaleVideo}
                    />
                  );
                })}
              </AnimatePresence>
            </div>
          )}

          {/* Data-Saving Pagination & Clear Footer */}
          {storedJobs.length > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-3">
              <span className="text-xs text-muted-foreground tabular-nums">
                {hasFilter
                  ? `匹配 ${filteredEntries.length} / ${storedJobs.length}`
                  : remaining > 0
                    ? `剩余 ${remaining} 条未拉取`
                    : `共 ${storedJobs.length} 条`}
              </span>

              <div className="flex items-center gap-2">
                {remaining > 0 && (
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => void onLoadMore()}
                    className="gap-1"
                  >
                    <ChevronDown className="size-3.5" />
                    加载下 {Math.min(remaining, RECENT_FETCH_LIMIT)} 条历史产物
                  </Button>
                )}

                <Button
                  type="button"
                  size="sm"
                  variant="destructive"
                  onClick={() => setConfirmClearOpen(true)}
                  className="gap-1"
                >
                  <Trash2 className="size-3.5" />
                  清空本地记录
                </Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Artifact Preview Lightbox */}
      <ArtifactLightbox
        artifact={previewArtifact}
        onClose={() => setPreviewArtifact(null)}
      />

      {/* Clear Local History Confirmation Dialog */}
      <Dialog open={confirmClearOpen} onOpenChange={setConfirmClearOpen}>
        <DialogContent className="sm:max-w-sm">
          <DialogHeader>
            <DialogTitle>清空本地任务记录？</DialogTitle>
            <DialogDescription>
              此操作仅清除浏览器 localStorage 中保存的 {storedJobs.length} 条
              job_id、提示词、参数及缓存缩略图，不会删除服务器上的已生成产物；若记有
              job_id 仍可随时重新查询。
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => setConfirmClearOpen(false)}
            >
              取消
            </Button>
            <Button
              type="button"
              variant="destructive"
              size="sm"
              onClick={() => {
                onClearHistory();
                setConfirmClearOpen(false);
              }}
            >
              确认清空
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
