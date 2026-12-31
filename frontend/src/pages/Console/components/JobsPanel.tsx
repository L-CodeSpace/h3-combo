import {
  CalendarClock,
  CheckSquare,
  ChevronDown,
  Columns2,
  Download,
  Eraser,
  Film,
  Filter,
  Fingerprint,
  History,
  Inbox,
  LayoutGrid,
  List,
  Loader2,
  RefreshCw,
  Scissors,
  Search,
  ShieldCheck,
  Trash2,
  Users,
  X,
} from "lucide-react";
import { AnimatePresence } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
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
import { batchRemoveBackground } from "@/api/generated/operations";
import { downloadBatchZip } from "../services/h3Api";
import { RECENT_FETCH_LIMIT } from "../services/jobStorage";
import type {
  ArtifactReuseTarget,
  CachedArtifactSummary,
  HdRefineTier,
  JobCacheEntry,
  JobOwnerSummary,
  JobProgressSnapshot,
  LightboxMediaItem,
  MattingModelId,
  ServerJobFilterParams,
  StoredJobEntry,
} from "../types";
import { ArtifactLightbox } from "./ArtifactLightbox";
import {
  BatchFl2vaModal,
  type BatchFl2vaCandidate,
} from "./BatchFl2vaModal";
import {
  ImageCompareModal,
  type CompareImageArtifact,
  type CompareSideData,
} from "./ImageCompareModal";
import { JobCard, type JobCardLayout } from "./JobCard";
import { UserIdentityDialog } from "./UserIdentityDialog";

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
  viewerRole?: "user" | "admin";
  viewerUserId?: string | null;
  browserFingerprint?: string | null;
  isCustomUserId?: boolean;
  serverTotal?: number;
  serverOwners?: JobOwnerSummary[];
  adminOwnerFilter?: string;
  isSyncingServerJobs?: boolean;
  onAdminOwnerFilterChange?: (ownerId: string) => void;
  onServerFiltersChange?: (filters: ServerJobFilterParams) => void;
  onSyncServerJobs?: () => Promise<void>;
  onSwitchUserId?: (nextId: string) => Promise<boolean>;
  onResetUserId?: () => Promise<void>;
  onLookup: (jobId: string, saveToLocal: boolean) => Promise<void>;
  onClearLookup: () => void;
  onRefreshJob: (jobId: string) => Promise<void>;
  onCancelJob: (jobId: string) => Promise<void>;
  onRemoveJob: (jobId: string) => Promise<void>;
  onBatchDeleteJobs: (jobIds: string[]) => Promise<void>;
  onLoadMore: () => Promise<void>;
  onClearHistory: () => Promise<void>;
  onReuseJob: (entry: StoredJobEntry) => void;
  onRerollJob: (entry: StoredJobEntry) => void;
  onHdRefineJob?: (entry: StoredJobEntry, tier: HdRefineTier) => void;
  onAddArtifactRef: (
    jobId: string,
    artifact: CachedArtifactSummary,
    target: ArtifactReuseTarget
  ) => Promise<void>;
  onBatchJobsSubmitted?: (
    snapshots: JobProgressSnapshot[],
    prompt: string
  ) => void;
}

type HistoryFilterKind = "all" | "image" | "video";
type HistoryOwnerScope = "all" | "mine" | "public";
type HistoryTimePreset = "all" | "1h" | "today" | "7d" | "custom";

function computeTimeBounds(
  preset: HistoryTimePreset,
  customStart: string,
  customEnd: string
): { started_after: number | null; started_before: number | null } {
  const nowSec = Math.floor(Date.now() / 1000);
  if (preset === "1h") {
    return { started_after: nowSec - 3600, started_before: null };
  }
  if (preset === "today") {
    const start = new Date();
    start.setHours(0, 0, 0, 0);
    return {
      started_after: Math.floor(start.getTime() / 1000),
      started_before: null,
    };
  }
  if (preset === "7d") {
    return { started_after: nowSec - 7 * 86400, started_before: null };
  }
  if (preset === "custom") {
    const afterMs = customStart ? Date.parse(customStart) : Number.NaN;
    const beforeMs = customEnd ? Date.parse(customEnd) : Number.NaN;
    return {
      started_after: Number.isFinite(afterMs)
        ? Math.floor(afterMs / 1000)
        : null,
      started_before: Number.isFinite(beforeMs)
        ? Math.floor(beforeMs / 1000)
        : null,
    };
  }
  return { started_after: null, started_before: null };
}

export function JobsPanel({
  storedJobs,
  jobCache,
  fetchedWindowSize,
  lookupJobId,
  isLookingUp,
  viewerRole = "user",
  viewerUserId = null,
  browserFingerprint = null,
  isCustomUserId = false,
  serverTotal = 0,
  serverOwners = [],
  adminOwnerFilter = "__all__",
  isSyncingServerJobs = false,
  onAdminOwnerFilterChange,
  onServerFiltersChange,
  onSyncServerJobs,
  onSwitchUserId,
  onResetUserId,
  onLookup,
  onClearLookup,
  onRefreshJob,
  onCancelJob,
  onRemoveJob,
  onBatchDeleteJobs,
  onLoadMore,
  onClearHistory,
  onReuseJob,
  onRerollJob,
  onHdRefineJob,
  onAddArtifactRef,
  onBatchJobsSubmitted,
}: JobsPanelProps) {
  const [lookupInput, setLookupInput] = useState("");
  const [saveLocal, setSaveLocal] = useState(true);
  const [previewArtifact, setPreviewArtifact] =
    useState<LightboxMediaItem | null>(null);
  const [batchFl2vaOpen, setBatchFl2vaOpen] = useState(false);
  const [compareSides, setCompareSides] = useState<{
    left: CompareSideData;
    right: CompareSideData;
  } | null>(null);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);
  const [confirmBatchOpen, setConfirmBatchOpen] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isZipping, setIsZipping] = useState(false);
  const [batchMattingModel, setBatchMattingModel] =
    useState<MattingModelId | null>(null);
  const [selectMode, setSelectMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [identityDialogOpen, setIdentityDialogOpen] = useState(false);
  const isBatchBusy = isDeleting || isZipping || batchMattingModel !== null;

  // 本地与服务端联动筛选（关键词/ID、媒体类型、归属范围、生成时间区间与布局）
  const [historyQuery, setHistoryQuery] = useState("");
  const [historyKind, setHistoryKind] = useState<HistoryFilterKind>("all");
  const [historyScope, setHistoryScope] = useState<HistoryOwnerScope>("all");
  const [timePreset, setTimePreset] = useState<HistoryTimePreset>("all");
  const [customStart, setCustomStart] = useState("");
  const [customEnd, setCustomEnd] = useState("");
  const [layoutMode, setLayoutMode] = useState<JobCardLayout>(
    readInitialGalleryLayout
  );
  const filterMountedRef = useRef(false);

  const timeBounds = useMemo(
    () => computeTimeBounds(timePreset, customStart, customEnd),
    [timePreset, customStart, customEnd]
  );

  useEffect(() => {
    if (!onServerFiltersChange) return;
    if (!filterMountedRef.current) {
      filterMountedRef.current = true;
      return;
    }
    const timer = window.setTimeout(() => {
      onServerFiltersChange({
        q: historyQuery.trim() || undefined,
        modality: historyKind,
        started_after: timeBounds.started_after,
        started_before: timeBounds.started_before,
      });
    }, 260);
    return () => window.clearTimeout(timer);
  }, [
    historyQuery,
    historyKind,
    timeBounds.started_after,
    timeBounds.started_before,
    onServerFiltersChange,
  ]);

  const hasPublicJobs = useMemo(
    () => viewerRole === "user" && storedJobs.some((item) => !item.owner_id),
    [viewerRole, storedJobs]
  );

  const effectiveScope: HistoryOwnerScope = hasPublicJobs
    ? historyScope
    : "all";

  const handleLayoutChange = (next: JobCardLayout) => {
    setLayoutMode(next);
    try {
      window.localStorage.setItem(GALLERY_LAYOUT_STORAGE_KEY, next);
    } catch {
      // ignore storage errors
    }
  };

  const filteredEntries = useMemo(() => {
    const q = historyQuery.trim().replace(/^#/, "").toLowerCase();
    return storedJobs
      .map((meta, originalIdx) => ({ meta, originalIdx }))
      .filter(({ meta }) => {
        if (effectiveScope === "mine" && !meta.owner_id) {
          return false;
        }
        if (effectiveScope === "public" && Boolean(meta.owner_id)) {
          return false;
        }
        if (historyKind === "image" && !meta.feature_id.startsWith("image")) {
          return false;
        }
        if (historyKind === "video" && !meta.feature_id.startsWith("video")) {
          return false;
        }
        if (
          timeBounds.started_after !== null ||
          timeBounds.started_before !== null
        ) {
          const cached = jobCache[meta.job_id];
          const snap = cached?.kind === "snapshot" ? cached.snapshot : null;
          const entryTs =
            snap?.started_at_ts ??
            (snap?.started_at
              ? Date.parse(snap.started_at) / 1000
              : meta.saved_at
                ? Date.parse(meta.saved_at) / 1000
                : Number.NaN);
          if (Number.isFinite(entryTs)) {
            if (
              timeBounds.started_after !== null &&
              entryTs < timeBounds.started_after
            ) {
              return false;
            }
            if (
              timeBounds.started_before !== null &&
              entryTs > timeBounds.started_before
            ) {
              return false;
            }
          }
        }
        if (!q) return true;
        const matchPrompt = meta.prompt.toLowerCase().includes(q);
        const matchId = meta.job_id.toLowerCase().includes(q);
        const matchFeature = meta.feature_id.toLowerCase().includes(q);
        const matchOwner = (meta.owner_id ?? "公开").toLowerCase().includes(q);
        const matchFile = (meta.artifacts ?? []).some((a) =>
          a.filename.toLowerCase().includes(q)
        );
        return (
          matchPrompt || matchId || matchFeature || matchOwner || matchFile
        );
      });
  }, [
    storedJobs,
    jobCache,
    historyQuery,
    historyKind,
    effectiveScope,
    timeBounds.started_after,
    timeBounds.started_before,
  ]);

  const totalAvailable = Math.max(storedJobs.length, serverTotal);
  const fetchedCount = Math.min(storedJobs.length, fetchedWindowSize);
  const remaining = Math.max(0, totalAvailable - fetchedCount);
  const hasFilter =
    historyQuery.trim().length > 0 ||
    historyKind !== "all" ||
    effectiveScope !== "all" ||
    timePreset !== "all";
  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const visibleIds = useMemo(
    () => filteredEntries.map(({ meta }) => meta.job_id),
    [filteredEntries]
  );

  const getJobImageArtifacts = (jobId: string): CompareImageArtifact[] => {
    const cached = jobCache[jobId];
    const snap = cached?.kind === "snapshot" ? cached.snapshot : null;
    if (snap && snap.artifacts.length > 0) {
      return snap.artifacts
        .filter(
          (a) =>
            a.filename !== "thumb.webp" && a.content_type.startsWith("image/")
        )
        .map((a) => ({
          filename: a.filename,
          downloadUrl: a.download_url,
          sha256: a.sha256,
          label: a.filename.toLowerCase().includes("transparent")
            ? a.filename.toLowerCase().includes("birefnet")
              ? "透明 (BiRefNet)"
              : a.filename.toLowerCase().includes("ben2")
                ? "透明 (BEN2)"
                : "透明 PNG"
            : "原图",
        }));
    }
    const meta = storedJobs.find((j) => j.job_id === jobId);
    return (meta?.artifacts ?? [])
      .filter(
        (a) =>
          a.filename !== "thumb.webp" && a.content_type.startsWith("image/")
      )
      .map((a) => ({
        filename: a.filename,
        downloadUrl: a.download_url,
        label: a.filename.toLowerCase().includes("transparent")
          ? "透明 PNG"
          : "原图",
      }));
  };

  const selectedFl2vaInfo = useMemo(() => {
    const candidates: BatchFl2vaCandidate[] = [];
    let skipped = 0;
    for (const jid of selectedIds) {
      const cached = jobCache[jid];
      const snap = cached?.kind === "snapshot" ? cached.snapshot : null;
      const meta = storedJobs.find((j) => j.job_id === jid);
      if (snap && snap.status !== "completed") {
        skipped++;
        continue;
      }
      const imgs = getJobImageArtifacts(jid);
      if (imgs.length === 0) {
        skipped++;
        continue;
      }
      // Prefer original image preview if available
      const preferred =
        imgs.find((a) => !a.filename.toLowerCase().includes("transparent")) ??
        imgs[0];
      if (!preferred) {
        skipped++;
        continue;
      }
      candidates.push({
        jobId: jid,
        prompt: snap?.prompt_preview || meta?.prompt || "",
        thumbnailUrl: preferred.downloadUrl,
        filename: preferred.filename,
      });
    }
    return { candidates, skipped };
  }, [selectedIds, jobCache, storedJobs]);

  const selectedComparePair = useMemo(() => {
    if (selectedIds.length !== 2) return null;
    const [idA, idB] = selectedIds;
    if (!idA || !idB) return null;
    const imgsA = getJobImageArtifacts(idA);
    const imgsB = getJobImageArtifacts(idB);
    if (imgsA.length === 0 || imgsB.length === 0) return null;
    const metaA = storedJobs.find((j) => j.job_id === idA);
    const metaB = storedJobs.find((j) => j.job_id === idB);
    const snapA =
      jobCache[idA]?.kind === "snapshot" ? jobCache[idA].snapshot : null;
    const snapB =
      jobCache[idB]?.kind === "snapshot" ? jobCache[idB].snapshot : null;
    return {
      left: {
        jobId: idA,
        title: `#${idA.slice(0, 8)}`,
        subtitle: snapA?.prompt_preview || metaA?.prompt || "",
        artifacts: imgsA,
      } satisfies CompareSideData,
      right: {
        jobId: idB,
        title: `#${idB.slice(0, 8)}`,
        subtitle: snapB?.prompt_preview || metaB?.prompt || "",
        artifacts: imgsB,
      } satisfies CompareSideData,
    };
  }, [selectedIds, jobCache, storedJobs]);

  const lightboxComparePair = useMemo(() => {
    if (!previewArtifact || !previewArtifact.content_type.startsWith("image/")) {
      return null;
    }
    const match = previewArtifact.download_url.match(/\/jobs\/([^/]+)\/artifacts\//);
    const jid = match?.[1] ? decodeURIComponent(match[1]) : null;
    if (!jid) return null;
    const imgs = getJobImageArtifacts(jid);
    if (imgs.length < 2) return null;
    const original =
      imgs.find((a) => !a.filename.toLowerCase().includes("transparent")) ??
      imgs[0];
    const other =
      imgs.find((a) => a.filename !== original?.filename) ?? imgs[1];
    if (!original || !other) return null;
    const meta = storedJobs.find((j) => j.job_id === jid);
    const snap =
      jobCache[jid]?.kind === "snapshot" ? jobCache[jid].snapshot : null;
    const subtitle = snap?.prompt_preview || meta?.prompt || "";
    return {
      left: {
        jobId: jid,
        title: `#${jid.slice(0, 8)}`,
        subtitle,
        artifacts: imgs,
        initialFilename: original.filename,
      } satisfies CompareSideData,
      right: {
        jobId: jid,
        title: `#${jid.slice(0, 8)}`,
        subtitle,
        artifacts: imgs,
        initialFilename: other.filename,
      } satisfies CompareSideData,
    };
  }, [previewArtifact, jobCache, storedJobs]);

  const toggleSelectId = (jobId: string) => {
    setSelectedIds((prev) =>
      prev.includes(jobId) ? prev.filter((id) => id !== jobId) : [...prev, jobId]
    );
  };

  const handleToggleSelectMode = () => {
    setSelectMode((prev) => {
      if (prev) setSelectedIds([]);
      return !prev;
    });
  };

  const handleConfirmBatchDelete = async () => {
    if (selectedIds.length === 0) return;
    setIsDeleting(true);
    try {
      await onBatchDeleteJobs(selectedIds);
      setSelectedIds([]);
      setSelectMode(false);
      setConfirmBatchOpen(false);
    } finally {
      setIsDeleting(false);
    }
  };

  const handleBatchDownloadZip = async () => {
    if (selectedIds.length === 0 || isBatchBusy) return;
    setIsZipping(true);
    try {
      const res = await downloadBatchZip(selectedIds);
      toast.success(`已开始打包下载 ${selectedIds.length} 条任务产物`, {
        description: res.filename,
      });
    } catch (err) {
      toast.error("打包下载 ZIP 失败", {
        description: err instanceof Error ? err.message : "请稍后重试",
      });
    } finally {
      setIsZipping(false);
    }
  };

  const handleBatchMatting = async (model: MattingModelId) => {
    if (selectedIds.length === 0 || isBatchBusy) return;
    setBatchMattingModel(model);
    const label = model === "birefnet" ? "BiRefNet 精抠" : "BEN2 抠图";
    try {
      const res = await batchRemoveBackground({
        body: { job_ids: selectedIds, matting_model: model },
      }).json();
      if (res.processed_count > 0) {
        toast.success(`批量${label}完成`, {
          description:
            res.skipped.length > 0
              ? `成功 ${res.processed_count} 条，跳过 ${res.skipped.length} 条`
              : res.message || `已为 ${res.processed_count} 条产物生成透明 PNG`,
        });
      } else {
        toast.warning(`批量${label}未处理新产物`, {
          description:
            res.message ||
            `已跳过 ${res.skipped.length} 条（仅支持已完成图像任务）`,
        });
      }
      if (res.processed.length > 0) {
        await Promise.allSettled(
          res.processed.map((item) => onRefreshJob(item.job_id))
        );
      }
      if (onSyncServerJobs) {
        await onSyncServerJobs();
      }
    } catch (err) {
      toast.error(`批量${label}失败`, {
        description: err instanceof Error ? err.message : "请稍后重试",
      });
    } finally {
      setBatchMattingModel(null);
    }
  };

  const handleConfirmClearAll = async () => {
    setIsDeleting(true);
    try {
      await onClearHistory();
      setSelectedIds([]);
      setSelectMode(false);
      setConfirmClearOpen(false);
    } finally {
      setIsDeleting(false);
    }
  };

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
            <CardTitle className="flex flex-wrap items-center gap-2 text-sm font-semibold sm:text-base">
              <History className="size-4 text-primary" />
              <span>{viewerRole === "admin" ? "全员作品库" : "我的作品库"}</span>
              <Badge
                variant="secondary"
                className="font-mono text-[11px] tabular-nums"
              >
                {totalAvailable}
              </Badge>
              {viewerRole === "admin" ? (
                <Badge
                  variant="outline"
                  className="gap-1 border-violet-500/40 bg-violet-500/12 text-[11px] font-medium text-violet-700 dark:text-violet-300"
                >
                  <ShieldCheck className="size-3" />
                  管理员视角 · 全部用户产物
                </Badge>
              ) : (
                viewerUserId && (
                  <button
                    type="button"
                    onClick={() => setIdentityDialogOpen(true)}
                    title={`点击复制或粘贴旧指纹 ID 找回历史作品（当前：${viewerUserId}）`}
                    className={cn(
                      "inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] font-normal transition-colors",
                      isCustomUserId
                        ? "border-primary/45 bg-primary/10 text-primary hover:bg-primary/15"
                        : "border-border/70 bg-muted/50 text-muted-foreground hover:border-primary/40 hover:text-foreground"
                    )}
                  >
                    <Fingerprint className="size-3" />
                    <span>
                      {isCustomUserId ? "已恢复" : "ID"}:{" "}
                      {viewerUserId.slice(0, 12)}
                    </span>
                  </button>
                )
              )}
            </CardTitle>
            <div className="flex items-center gap-2">
              {totalAvailable > 0 && (
                <span className="text-[11px] text-muted-foreground tabular-nums">
                  {viewerRole === "admin"
                    ? `共 ${totalAvailable} 条全员记录`
                    : `已显示最近 ${fetchedCount} 条（共 ${totalAvailable} 条）`}
                </span>
              )}
              {onSyncServerJobs && (
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={isSyncingServerJobs}
                  onClick={() => void onSyncServerJobs()}
                  title="同步服务端最新作品（控制台注入管理员密钥后点击立即生效）"
                  className="h-7 gap-1 px-2 text-[11px]"
                >
                  <RefreshCw
                    className={cn(
                      "size-3",
                      isSyncingServerJobs && "animate-spin"
                    )}
                  />
                  同步
                </Button>
              )}
            </div>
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

          {/* Server-Backed Multi-Condition Filter Bar */}
          {(storedJobs.length > 0 || viewerRole === "admin" || hasFilter) && (
            <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="relative w-full sm:max-w-xs sm:flex-1">
                <Filter className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  type="text"
                  value={historyQuery}
                  onChange={(e) => setHistoryQuery(e.target.value)}
                  placeholder={
                    viewerRole === "admin"
                      ? "搜索提示词 / ID / 用户 ID / 文件名..."
                      : "搜索提示词 / ID / 文件名..."
                  }
                  aria-label="筛选任务记录"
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
                {viewerRole === "admin" &&
                  serverOwners.length > 0 &&
                  onAdminOwnerFilterChange && (
                    <label className="inline-flex items-center gap-1.5 rounded-lg border border-violet-500/35 bg-violet-500/8 px-2 py-0.5 text-xs text-violet-800 dark:text-violet-200">
                      <Users className="size-3.5 shrink-0" />
                      <select
                        aria-label="按用户筛选作品"
                        value={adminOwnerFilter}
                        onChange={(e) =>
                          onAdminOwnerFilterChange(e.target.value)
                        }
                        className="h-6 bg-transparent pr-1 font-mono text-[11px] outline-none"
                      >
                        <option value="__all__" className="bg-background text-foreground">
                          全部用户 ({serverOwners.length})
                        </option>
                        {serverOwners.map((owner) => (
                          <option
                            key={owner.owner_id}
                            value={owner.owner_id}
                            className="bg-background text-foreground"
                          >
                            {owner.label} ({owner.job_count})
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                {hasPublicJobs && (
                  <div className="flex items-center gap-1 rounded-lg border border-sky-500/30 bg-sky-500/5 p-0.5 text-xs">
                    {(
                      [
                        { key: "all", label: "全部" },
                        { key: "mine", label: "我的" },
                        { key: "public", label: "公开" },
                      ] as const
                    ).map((item) => (
                      <button
                        key={item.key}
                        type="button"
                        onClick={() => setHistoryScope(item.key)}
                        className={cn(
                          "rounded-md px-2 py-0.5 text-xs font-medium transition-colors",
                          effectiveScope === item.key
                            ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                            : "text-muted-foreground hover:text-foreground"
                        )}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>
                )}
                <label className="inline-flex items-center gap-1 rounded-lg border border-border/70 bg-muted/50 px-2 py-0.5 text-xs text-muted-foreground">
                  <CalendarClock className="size-3.5 shrink-0" />
                  <select
                    aria-label="按生成时间筛选"
                    value={timePreset}
                    onChange={(e) =>
                      setTimePreset(e.target.value as HistoryTimePreset)
                    }
                    className="h-6 bg-transparent pr-1 text-xs font-medium text-foreground outline-none"
                  >
                    <option value="all" className="bg-background text-foreground">
                      全部时间
                    </option>
                    <option value="1h" className="bg-background text-foreground">
                      近 1 小时
                    </option>
                    <option value="today" className="bg-background text-foreground">
                      今天
                    </option>
                    <option value="7d" className="bg-background text-foreground">
                      近 7 天
                    </option>
                    <option value="custom" className="bg-background text-foreground">
                      自定义时间
                    </option>
                  </select>
                </label>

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

                {storedJobs.length > 0 && (
                  <Button
                    type="button"
                    size="xs"
                    variant={selectMode ? "default" : "outline"}
                    onClick={handleToggleSelectMode}
                    className="h-7 gap-1 px-2 text-xs"
                  >
                    <CheckSquare className="size-3.5" />
                    <span>{selectMode ? "退出批量" : "批量操作"}</span>
                  </Button>
                )}
              </div>
            </div>
            {timePreset === "custom" && (
              <div className="flex flex-wrap items-center gap-2 rounded-lg border border-border/70 bg-[var(--surface-subtle)] px-2.5 py-1.5 text-xs">
                <span className="text-muted-foreground">开始时间范围：</span>
                <input
                  type="datetime-local"
                  aria-label="起始时间"
                  value={customStart}
                  onChange={(e) => setCustomStart(e.target.value)}
                  className="h-7 rounded-md border border-border bg-background px-2 font-mono text-[11px] text-foreground"
                />
                <span className="text-muted-foreground">至</span>
                <input
                  type="datetime-local"
                  aria-label="结束时间"
                  value={customEnd}
                  onChange={(e) => setCustomEnd(e.target.value)}
                  className="h-7 rounded-md border border-border bg-background px-2 font-mono text-[11px] text-foreground"
                />
                {(customStart || customEnd) && (
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    onClick={() => {
                      setCustomStart("");
                      setCustomEnd("");
                    }}
                    className="h-6.5 px-2 text-[11px]"
                  >
                    清空区间
                  </Button>
                )}
              </div>
            )}
            </div>
          )}

          {selectMode && storedJobs.length > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-primary/35 bg-primary/5 px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-medium text-foreground tabular-nums">
                  已勾选 {selectedIds.length} 条产物
                </span>
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => setSelectedIds(visibleIds)}
                  disabled={visibleIds.length === 0 || isBatchBusy}
                >
                  全选当前 ({visibleIds.length})
                </Button>
                {selectedIds.length > 0 && (
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    disabled={isBatchBusy}
                    onClick={() => setSelectedIds([])}
                  >
                    取消全选
                  </Button>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={
                    selectedFl2vaInfo.candidates.length === 0 || isBatchBusy
                  }
                  onClick={() => setBatchFl2vaOpen(true)}
                  title={
                    selectedFl2vaInfo.candidates.length > 0
                      ? `将所选 ${selectedFl2vaInfo.candidates.length} 张已完成图片批量转为 FL2VA 循环视频`
                      : "请勾选至少 1 条已完成图片产物"
                  }
                  className="gap-1 whitespace-nowrap bg-background/80"
                >
                  <Film className="size-3.5 text-primary" />
                  批量转视频 (FL2VA)
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={!selectedComparePair || isBatchBusy}
                  onClick={() => {
                    if (selectedComparePair) {
                      setCompareSides(selectedComparePair);
                    }
                  }}
                  title={
                    selectedComparePair
                      ? "左右卷帘对比所选 2 张图片"
                      : "请勾选恰好 2 条含图片产物开启双图卷帘对比"
                  }
                  className="gap-1 whitespace-nowrap bg-background/80"
                >
                  <Columns2 className="size-3.5 text-primary" />
                  双图对比
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={selectedIds.length === 0 || isBatchBusy}
                  onClick={() => void handleBatchDownloadZip()}
                  className="gap-1 whitespace-nowrap bg-background/80"
                >
                  {isZipping ? (
                    <Loader2 className="size-3.5 animate-spin" />
                  ) : (
                    <Download className="size-3.5" />
                  )}
                  打包下载 ZIP
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={selectedIds.length === 0 || isBatchBusy}
                  onClick={() => void handleBatchMatting("ben2")}
                  className="gap-1 whitespace-nowrap bg-background/80"
                >
                  {batchMattingModel === "ben2" ? (
                    <Loader2 className="size-3.5 animate-spin" />
                  ) : (
                    <Eraser className="size-3.5" />
                  )}
                  批量抠图 (BEN2)
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={selectedIds.length === 0 || isBatchBusy}
                  onClick={() => void handleBatchMatting("birefnet")}
                  className="gap-1 whitespace-nowrap bg-background/80"
                >
                  {batchMattingModel === "birefnet" ? (
                    <Loader2 className="size-3.5 animate-spin" />
                  ) : (
                    <Scissors className="size-3.5" />
                  )}
                  批量精抠 (BiRefNet)
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant="destructive"
                  disabled={selectedIds.length === 0 || isBatchBusy}
                  onClick={() => setConfirmBatchOpen(true)}
                  className="gap-1 whitespace-nowrap"
                >
                  <Trash2 className="size-3.5" />
                  永久删除所选 ({selectedIds.length})
                </Button>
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
                onHdRefineJob={onHdRefineJob}
                onAddArtifactRef={onAddArtifactRef}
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
                    setHistoryScope("all");
                    setTimePreset("all");
                    setCustomStart("");
                    setCustomEnd("");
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
                  const checked = selectedSet.has(meta.job_id);
                  return (
                    <div
                      key={meta.job_id}
                      className={cn(
                        "relative rounded-xl",
                        selectMode && checked && "ring-2 ring-primary ring-offset-1 ring-offset-background"
                      )}
                    >
                      {selectMode && (
                        <button
                          type="button"
                          onClick={() => toggleSelectId(meta.job_id)}
                          aria-pressed={checked}
                          aria-label={`选择任务 ${meta.job_id.slice(0, 8)}`}
                          className="absolute top-2 left-2 z-20 flex items-center gap-1.5 rounded-md border border-border bg-background/95 px-2 py-1 text-[11px] font-medium shadow-xs backdrop-blur-xs hover:border-primary"
                        >
                          <Checkbox checked={checked} />
                          <span>{checked ? "已选" : "选择"}</span>
                        </button>
                      )}
                      <JobCard
                        jobId={meta.job_id}
                        layout={layoutMode}
                        meta={meta}
                        cacheEntry={cacheEntry}
                        allowRemove={!selectMode}
                        unfetched={unfetched}
                        showOwnerBadge={viewerRole === "admin"}
                        viewerUserId={viewerUserId}
                        onRefresh={onRefreshJob}
                        onCancel={onCancelJob}
                        onRemove={(jid) => void onRemoveJob(jid)}
                        onPreviewArtifact={setPreviewArtifact}
                        onReuseJob={onReuseJob}
                        onRerollJob={onRerollJob}
                        onAddArtifactRef={onAddArtifactRef}
                      />
                    </div>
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
                  disabled={isDeleting}
                  onClick={() => setConfirmClearOpen(true)}
                  className="gap-1"
                >
                  <Trash2 className="size-3.5" />
                  清空已结束产物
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
        onOpenCompare={
          lightboxComparePair
            ? () => {
                setPreviewArtifact(null);
                setCompareSides(lightboxComparePair);
              }
            : undefined
        }
        compareLabel="对比原图 / 透明图"
      />

      {/* Batch FL2VA Loop Video Modal */}
      <BatchFl2vaModal
        open={batchFl2vaOpen}
        onOpenChange={setBatchFl2vaOpen}
        candidates={selectedFl2vaInfo.candidates}
        skippedCount={selectedFl2vaInfo.skipped}
        onSubmitted={(snapshots, prompt) => {
          onBatchJobsSubmitted?.(snapshots, prompt);
          setSelectedIds([]);
          setSelectMode(false);
        }}
      />

      {/* Dual-Image Split Curtain Compare Modal */}
      <ImageCompareModal
        open={compareSides !== null}
        onOpenChange={(open) => {
          if (!open) setCompareSides(null);
        }}
        left={compareSides?.left ?? null}
        right={compareSides?.right ?? null}
      />

      {/* Browser Fingerprint Identity Copy / Restore Dialog */}
      {onSwitchUserId && onResetUserId && (
        <UserIdentityDialog
          open={identityDialogOpen}
          onOpenChange={setIdentityDialogOpen}
          currentUserId={viewerUserId}
          browserFingerprint={browserFingerprint}
          isCustomUserId={isCustomUserId}
          isSyncing={isSyncingServerJobs}
          onSwitchUserId={onSwitchUserId}
          onResetUserId={onResetUserId}
        />
      )}

      {/* Batch Delete Selected Confirmation Dialog */}
      <Dialog open={confirmBatchOpen} onOpenChange={setConfirmBatchOpen}>
        <DialogContent className="sm:max-w-sm">
          <DialogHeader>
            <DialogTitle>永久删除所选 {selectedIds.length} 条产物？</DialogTitle>
            <DialogDescription>
              将同时永久删除服务器磁盘上的成片文件与任务记录（不可恢复），正在排队或生成中的任务会自动跳过。
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={isDeleting}
              onClick={() => setConfirmBatchOpen(false)}
            >
              取消
            </Button>
            <Button
              type="button"
              variant="destructive"
              size="sm"
              disabled={isDeleting}
              onClick={() => void handleConfirmBatchDelete()}
            >
              {isDeleting ? "删除中..." : "确认永久删除"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Clear All Finished Artifacts Confirmation Dialog */}
      <Dialog open={confirmClearOpen} onOpenChange={setConfirmClearOpen}>
        <DialogContent className="sm:max-w-sm">
          <DialogHeader>
            <DialogTitle>永久清空全部已结束产物？</DialogTitle>
            <DialogDescription>
              此操作将永久删除当前视图下服务器磁盘上的已结束产物文件及本地历史记录（不可恢复）；正在排队或执行中的任务会自动保留。
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={isDeleting}
              onClick={() => setConfirmClearOpen(false)}
            >
              取消
            </Button>
            <Button
              type="button"
              variant="destructive"
              size="sm"
              disabled={isDeleting}
              onClick={() => void handleConfirmClearAll()}
            >
              {isDeleting ? "清空中..." : "确认永久清空"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
