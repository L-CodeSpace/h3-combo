import {
  AlertTriangle,
  CheckCircle2,
  CloudDownload,
  Film,
  Image as ImageIcon,
  Loader2,
  Lock,
  RefreshCw,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import {
  getTelaWeightsStatus,
  prefetchTelaWeights,
} from "@/api/generated/operations";
import type {
  TelaWeightBundleId,
  TelaWeightsStatusResponse,
} from "../types";

interface TelaWeightsModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function TelaWeightsModal({
  open,
  onOpenChange,
}: TelaWeightsModalProps) {
  const [status, setStatus] = useState<TelaWeightsStatusResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [submittingId, setSubmittingId] = useState<TelaWeightBundleId | null>(
    null
  );

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const next = await getTelaWeightsStatus().json();
      setStatus(next);
    } catch (err) {
      if (!silent) {
        toast.error(err instanceof Error ? err.message : "读取权重缓存状态失败");
      }
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    void load(false);
  }, [open, load]);

  useEffect(() => {
    if (!open || !status?.downloading) return;
    const timer = window.setInterval(() => {
      void load(true);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [open, status?.downloading, load]);

  const handlePrefetch = async (bundleId: TelaWeightBundleId) => {
    setSubmittingId(bundleId);
    try {
      const next = await prefetchTelaWeights({
        body: { bundle_id: bundleId },
      }).json();
      setStatus(next);
      toast.success("已开始后台预下载权重（不占用显存）");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "发起预下载失败");
    } finally {
      setSubmittingId(null);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="w-[calc(100vw-2rem)] max-w-none sm:max-w-none">
        <DialogHeader className="min-w-0">
          <div className="flex items-center justify-between gap-2 pr-6">
            <DialogTitle className="flex items-center gap-2 text-base">
              <CloudDownload className="size-4 text-primary" />
              Tela 权重缓存与提前预下载
            </DialogTitle>
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() => void load(false)}
              disabled={loading}
              className="h-7 gap-1.5"
            >
              <RefreshCw
                className={cn("size-3.5", loading && "animate-spin")}
              />
              刷新
            </Button>
          </div>
          <DialogDescription className="text-xs">
            提前把模型拉入本地 HuggingFace 缓存，避免首次创作等待。后台下载不占用 GPU 显存，同名共享权重自动去重。
          </DialogDescription>
        </DialogHeader>

        {status?.downloading && (
          <div className="min-w-0 space-y-1.5 rounded-lg border border-primary/35 bg-primary/5 px-3 py-2.5 text-xs">
            <div className="flex min-w-0 items-center justify-between gap-2 font-medium text-foreground">
              <span className="flex min-w-0 flex-1 items-center gap-1.5 truncate">
                <Loader2 className="size-3.5 shrink-0 animate-spin text-primary" />
                {status.message || "正在后台预下载权重..."}
              </span>
              {status.progress != null && (
                <span className="shrink-0 tabular-nums text-primary">
                  {Math.round(status.progress * 100)}%
                </span>
              )}
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full bg-primary transition-all duration-300"
                style={{
                  width: `${Math.max(4, Math.round((status.progress ?? 0) * 100))}%`,
                }}
              />
            </div>
          </div>
        )}

        {status?.last_error && !status.downloading && (
          <div className="flex items-start gap-2 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
            <span className="break-all">{status.last_error}</span>
          </div>
        )}

        <div className="space-y-2 max-h-[72vh] overflow-y-auto pr-0.5">
          {status?.bundles.map((bundle) => {
            const isActive =
              status.downloading && status.active_bundle_id === bundle.bundle_id;
            const pct =
              bundle.total_gib > 0
                ? Math.min(100, Math.round((bundle.cached_gib / bundle.total_gib) * 100))
                : 0;
            const needToken = bundle.gated && !bundle.ready && !status.hf_token_configured;

            return (
              <div
                key={bundle.bundle_id}
                className="rounded-xl border border-border/80 bg-card/70 p-2.5 space-y-1.5"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {bundle.category === "video" ? (
                        <Film className="size-3.5 text-primary" />
                      ) : (
                        <ImageIcon className="size-3.5 text-sky-500" />
                      )}
                      <span className="text-sm font-medium text-foreground">
                        {bundle.name}
                      </span>
                      {bundle.ready ? (
                        <Badge
                          variant="outline"
                          className="h-5 gap-1 border-emerald-500/40 bg-emerald-500/10 px-1.5 text-[10px] text-emerald-700 dark:text-emerald-300"
                        >
                          <CheckCircle2 className="size-3" />
                          已全部就绪
                        </Badge>
                      ) : (
                        <Badge
                          variant="outline"
                          className="h-5 px-1.5 text-[10px] tabular-nums"
                        >
                          缺 {bundle.missing_gib.toFixed(2)} GiB
                        </Badge>
                      )}
                      {bundle.gated && (
                        <Badge
                          variant="outline"
                          className="h-5 gap-1 px-1.5 text-[10px] text-amber-600 dark:text-amber-400"
                        >
                          <Lock className="size-2.5" />
                          门控仓库
                        </Badge>
                      )}
                    </div>
                    <p className="text-xs text-muted-foreground">
                      {bundle.description}
                    </p>
                  </div>

                  <div className="shrink-0">
                    {bundle.ready ? (
                      <Button
                        type="button"
                        size="xs"
                        variant="secondary"
                        disabled
                        className="h-7 gap-1 text-xs"
                      >
                        <CheckCircle2 className="size-3.5 text-emerald-500" />
                        已缓存
                      </Button>
                    ) : (
                      <Button
                        type="button"
                        size="xs"
                        variant="default"
                        disabled={
                          status.downloading ||
                          submittingId !== null ||
                          needToken
                        }
                        onClick={() => void handlePrefetch(bundle.bundle_id)}
                        className="h-7 gap-1.5 text-xs"
                      >
                        {isActive || submittingId === bundle.bundle_id ? (
                          <>
                            <Loader2 className="size-3.5 animate-spin" />
                            下载中
                          </>
                        ) : (
                          <>
                            <CloudDownload className="size-3.5" />
                            提前下载
                          </>
                        )}
                      </Button>
                    )}
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] text-muted-foreground tabular-nums">
                    <span>
                      已缓存 {bundle.cached_files}/{bundle.total_files} 个文件（
                      {bundle.cached_gib.toFixed(2)} / {bundle.total_gib.toFixed(2)} GiB）
                    </span>
                    <span>{pct}%</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted/80">
                    <div
                      className={cn(
                        "h-full rounded-full transition-all",
                        bundle.ready ? "bg-emerald-500" : "bg-primary/70"
                      )}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  {needToken && (
                    <p className="text-[11px] text-amber-600 dark:text-amber-400">
                      未检测到 HF_TOKEN：请先在 HuggingFace 同意门控许可并在 Colab Secret / 环境变量配置 HF_TOKEN 后再下载。
                    </p>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </DialogContent>
    </Dialog>
  );
}
