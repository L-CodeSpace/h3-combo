import {
  AlertTriangle,
  Clock,
  Inbox,
  ListOrdered,
  Loader2,
  Play,
  RefreshCw,
  XCircle,
  Zap,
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
import { cancelJob, getLiveQueue } from "@/api/generated/operations";
import type { LiveQueueItem, LiveQueueResponse } from "../types";

interface QueueDrawerModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onQueueMutated?: () => void;
}

export function formatQueueSeconds(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    return "计算中";
  }
  if (seconds < 1) return "< 1 秒";
  if (seconds < 60) return `${Math.round(seconds)} 秒`;
  const totalSec = Math.round(seconds);
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  if (mins < 60) {
    return remSec > 0 ? `${mins} 分 ${remSec} 秒` : `${mins} 分钟`;
  }
  const hours = Math.floor(mins / 60);
  const remMin = mins % 60;
  return remMin > 0 ? `${hours} 小时 ${remMin} 分` : `${hours} 小时`;
}

export function QueueDrawerModal({
  open,
  onOpenChange,
  onQueueMutated,
}: QueueDrawerModalProps) {
  const [data, setData] = useState<LiveQueueResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cancellingId, setCancellingId] = useState<string | null>(null);

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const next = await getLiveQueue().json<LiveQueueResponse>();
      setData(next);
      setError(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "读取实时队列失败";
      setError(msg);
      if (!silent) {
        toast.error("读取实时队列失败", { description: msg });
      }
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    void load(false);
    const timer = window.setInterval(() => {
      void load(true);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [open, load]);

  const handleCancelQueued = async (item: LiveQueueItem) => {
    setCancellingId(item.job_id);
    try {
      await cancelJob({ path: { job_id: item.job_id } });
      toast.success("已取消排队任务", {
        description: `${item.display_name} · #${item.job_id.slice(0, 8)}`,
      });
      await load(true);
      onQueueMutated?.();
    } catch (err) {
      toast.error("取消排队失败", {
        description: err instanceof Error ? err.message : "请稍后重试",
      });
    } finally {
      setCancellingId(null);
    }
  };

  const running = data?.running ?? null;
  const queued = data?.queued ?? [];
  const totalEta = data?.estimated_queue_remaining_seconds ?? null;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <div className="flex items-center justify-between gap-2 pr-6">
            <DialogTitle className="flex flex-wrap items-center gap-2 text-base">
              <ListOrdered className="size-4 text-primary" />
              <span>实时执行队列</span>
              {totalEta !== null && totalEta >= 1 && (
                <Badge
                  variant="outline"
                  className="h-5 gap-1 border-primary/40 bg-primary/10 px-2 font-normal text-[11px] text-primary tabular-nums"
                >
                  <Clock className="size-3" />
                  总预计剩余 {formatQueueSeconds(totalEta)}
                </Badge>
              )}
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
            每 2.5 秒自动刷新。同模型任务优先按亲和度连续执行，减少显存切换重载耗时。
          </DialogDescription>
        </DialogHeader>

        {error && (
          <div className="flex items-start gap-2 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
            <span className="break-all">{error}</span>
          </div>
        )}

        <div className="max-h-[70vh] space-y-3 overflow-y-auto pr-0.5">
          {!data && loading ? (
            <div className="flex items-center justify-center gap-2 py-10 text-xs text-muted-foreground">
              <Loader2 className="size-4 animate-spin text-primary" />
              正在加载实时队列...
            </div>
          ) : !running && queued.length === 0 ? (
            <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-border py-10 text-center">
              <div className="flex size-10 items-center justify-center rounded-full bg-muted text-muted-foreground">
                <Inbox className="size-5" />
              </div>
              <p className="text-sm font-medium text-muted-foreground">
                当前队列空闲
              </p>
              <p className="text-xs text-muted-foreground/80">
                新提交的生成任务将立即开始执行
              </p>
            </div>
          ) : (
            <>
              {/* Active Running Job Card */}
              {running && (
                <div className="space-y-2 rounded-xl border border-emerald-500/40 bg-emerald-500/8 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge
                        variant="outline"
                        className="h-5 gap-1 border-emerald-500/50 bg-emerald-500/15 px-2 text-[11px] font-medium text-emerald-700 dark:text-emerald-300"
                      >
                        <Play className="size-2.5 fill-current" />
                        正在执行
                      </Badge>
                      <span className="text-sm font-semibold text-foreground">
                        {running.display_name}
                      </span>
                      {running.is_mine && (
                        <Badge
                          variant="secondary"
                          className="h-5 px-1.5 text-[10px]"
                        >
                          我的
                        </Badge>
                      )}
                      <span className="font-mono text-[11px] text-muted-foreground">
                        #{running.job_id.slice(0, 8)}
                      </span>
                    </div>

                    <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 tabular-nums dark:text-emerald-300">
                      <Clock className="size-3.5" />
                      预计剩余 {formatQueueSeconds(running.eta_seconds)}
                    </span>
                  </div>

                  <p className="line-clamp-2 text-xs text-foreground/85">
                    {running.prompt_preview?.trim() || "（无提示词预览）"}
                  </p>

                  {running.missing_weights_gib !== null &&
                    running.missing_weights_gib > 0 && (
                      <div className="flex items-center gap-1.5 text-[11px] text-amber-600 dark:text-amber-400">
                        <AlertTriangle className="size-3 shrink-0" />
                        <span>
                          首次运行需拉取约 {running.missing_weights_gib.toFixed(2)}{" "}
                          GiB 权重
                        </span>
                      </div>
                    )}
                </div>
              )}

              {/* Affinity-Ordered Upcoming Queue List */}
              {queued.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between px-0.5 text-xs font-medium text-muted-foreground">
                    <span>待执行队列（按模型亲和顺序 · {queued.length} 项）</span>
                  </div>

                  <div className="space-y-2">
                    {queued.map((item, idx) => {
                      const pos = item.queue_position ?? idx + 1;
                      const loadSec = item.estimated_load_seconds ?? 0;
                      const needsSwitch = loadSec >= 1;
                      const isCancelling = cancellingId === item.job_id;

                      return (
                        <div
                          key={item.job_id}
                          className="space-y-1.5 rounded-xl border border-border/80 bg-card/75 p-2.5"
                        >
                          <div className="flex flex-wrap items-start justify-between gap-2">
                            <div className="min-w-0 flex-1 space-y-1">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <Badge
                                  variant="secondary"
                                  className="h-5 px-1.5 font-mono text-[11px] tabular-nums"
                                >
                                  #{pos}
                                </Badge>
                                <span className="text-xs font-semibold text-foreground sm:text-sm">
                                  {item.display_name}
                                </span>
                                {needsSwitch ? (
                                  <Badge
                                    variant="outline"
                                    className="h-5 gap-1 border-amber-500/45 bg-amber-500/10 px-1.5 text-[10px] text-amber-700 tabular-nums dark:text-amber-300"
                                  >
                                    含约 {Math.round(loadSec)}s 切模
                                  </Badge>
                                ) : (
                                  <Badge
                                    variant="outline"
                                    className="h-5 gap-1 border-emerald-500/45 bg-emerald-500/10 px-1.5 text-[10px] text-emerald-700 dark:text-emerald-300"
                                  >
                                    <Zap className="size-2.5 fill-current" />
                                    免换模
                                  </Badge>
                                )}
                                {item.is_mine && (
                                  <Badge
                                    variant="secondary"
                                    className="h-5 px-1.5 text-[10px]"
                                  >
                                    我的
                                  </Badge>
                                )}
                                <span className="font-mono text-[10px] text-muted-foreground">
                                  #{item.job_id.slice(0, 8)}
                                </span>
                              </div>

                              <p className="line-clamp-2 text-xs text-muted-foreground">
                                {item.prompt_preview?.trim() || "（无提示词预览）"}
                              </p>
                            </div>

                            {item.can_cancel && (
                              <Button
                                type="button"
                                size="xs"
                                variant="outline"
                                disabled={isCancelling}
                                onClick={() => void handleCancelQueued(item)}
                                className="h-7 shrink-0 gap-1 border-destructive/35 text-destructive hover:bg-destructive/10 hover:text-destructive"
                              >
                                {isCancelling ? (
                                  <Loader2 className="size-3 animate-spin" />
                                ) : (
                                  <XCircle className="size-3" />
                                )}
                                取消排队
                              </Button>
                            )}
                          </div>

                          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/50 pt-1.5 text-[11px] text-muted-foreground tabular-nums">
                            <div className="flex flex-wrap items-center gap-3">
                              <span>
                                预计等待：
                                <strong className="font-medium text-foreground">
                                  {formatQueueSeconds(item.queue_wait_seconds)}
                                </strong>
                              </span>
                              <span>
                                总完成 ETA：
                                <strong className="font-medium text-foreground">
                                  {formatQueueSeconds(item.eta_seconds)}
                                </strong>
                              </span>
                            </div>

                            {item.missing_weights_gib !== null &&
                              item.missing_weights_gib > 0 && (
                                <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400">
                                  <AlertTriangle className="size-3 shrink-0" />
                                  缺 {item.missing_weights_gib.toFixed(2)} GiB 权重
                                </span>
                              )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
