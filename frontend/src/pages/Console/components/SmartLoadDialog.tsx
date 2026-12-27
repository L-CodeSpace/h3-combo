import {
  AlertTriangle,
  ArrowDownToLine,
  ArrowUpFromLine,
  ChevronDown,
  ChevronUp,
  Clock,
  HardDrive,
  Hourglass,
  Loader2,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { LIFECYCLE_LABELS, TIER_LABELS } from "../constants";
import type { SmartActionKind, SmartLoadPlan } from "../types";

interface SmartLoadDialogProps {
  plan: SmartLoadPlan | null;
  hasPendingSubmit: boolean;
  isExecuting: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

function formatIdle(seconds: number | null): string {
  if (seconds === null) return "无记录";
  if (seconds < 60) return `${Math.round(seconds)} 秒前`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} 分钟前`;
  return `${(seconds / 3600).toFixed(1)} 小时前`;
}

function actionMeta(kind: SmartActionKind): {
  label: string;
  badgeClass: string;
  icon: React.ReactNode;
} {
  switch (kind) {
    case "LOAD_TO_VRAM":
    case "PROMOTE_TO_VRAM":
      return {
        label: "启用创作",
        badgeClass:
          "border-emerald-500/40 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300",
        icon: <ArrowUpFromLine className="size-3.5 text-emerald-500" />,
      };
    case "LOAD_TO_OFFLOAD":
      return {
        label: "节能模式启用",
        badgeClass:
          "border-sky-500/40 bg-sky-500/12 text-sky-700 dark:text-sky-300",
        icon: <ArrowUpFromLine className="size-3.5 text-sky-500" />,
      };
    case "DEMOTE_TO_RAM":
      return {
        label: "暂时收起（可快切回）",
        badgeClass:
          "border-amber-500/40 bg-amber-500/12 text-amber-700 dark:text-amber-300",
        icon: <ArrowDownToLine className="size-3.5 text-amber-500" />,
      };
    case "UNLOAD_TO_DISK":
      return {
        label: "释放空间",
        badgeClass:
          "border-destructive/40 bg-destructive/12 text-destructive",
        icon: <Trash2 className="size-3.5 text-destructive" />,
      };
    case "DRAIN_AND_UNLOAD":
      return {
        label: "等当前作品跑完后释放",
        badgeClass:
          "border-destructive/40 bg-destructive/12 text-destructive",
        icon: <Hourglass className="size-3.5 text-destructive" />,
      };
  }
}

export function SmartLoadDialog({
  plan,
  hasPendingSubmit,
  isExecuting,
  onConfirm,
  onCancel,
}: SmartLoadDialogProps) {
  const [showTechDetails, setShowTechDetails] = useState(false);

  if (!plan) return null;

  const vBeforePct = Math.min(
    100,
    (plan.before_budget.total_vram_gb / Math.max(plan.before_budget.vram_limit_gb, 1)) * 100
  );
  const vAfterPct = Math.min(
    100,
    (plan.after_budget.total_vram_gb / Math.max(plan.after_budget.vram_limit_gb, 1)) * 100
  );
  const rBeforePct = Math.min(
    100,
    (plan.before_budget.static_ram_gb / Math.max(plan.before_budget.ram_limit_gb, 1)) * 100
  );
  const rAfterPct = Math.min(
    100,
    (plan.after_budget.static_ram_gb / Math.max(plan.after_budget.ram_limit_gb, 1)) * 100
  );

  return (
    <Dialog open={Boolean(plan)} onOpenChange={(open) => !open && !isExecuting && onCancel()}>
      <DialogContent className="max-h-[88vh] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <Sparkles className="size-4 text-primary" />
            <span>切换创作功能确认</span>
          </DialogTitle>
          <DialogDescription>{plan.summary}</DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          {/* 1. 计划执行的调整动作清单 */}
          <div className="space-y-2">
            <div className="text-xs font-semibold text-muted-foreground">
              将自动为你完成以下切换（优先收起最久未使用的功能）
            </div>
            <div className="space-y-1.5">
              {plan.actions.map((act, idx) => {
                const meta = actionMeta(act.kind);
                return (
                  <div
                    key={`${act.feature_id}-${act.kind}-${idx}`}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/80 bg-[var(--surface-subtle)] px-3 py-2 text-xs"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      {meta.icon}
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5 font-medium text-foreground">
                          <Badge
                            variant="outline"
                            className={cn("h-5 px-1.5 text-[11px]", meta.badgeClass)}
                          >
                            {meta.label}
                          </Badge>
                          <span className="truncate">{act.feature_name}</span>
                        </div>
                        <div className="mt-0.5 text-[11px] text-muted-foreground">
                          {act.reason}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 2. 可折叠的高级显存/内存详情（懂技术的人按需展开） */}
          <Collapsible open={showTechDetails} onOpenChange={setShowTechDetails}>
            <CollapsibleTrigger
              render={
                <button
                  type="button"
                  className="inline-flex items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground"
                />
              }
            >
              <HardDrive className="size-3.5" />
              <span>查看显存与内存占用明细</span>
              {showTechDetails ? (
                <ChevronUp className="size-3.5" />
              ) : (
                <ChevronDown className="size-3.5" />
              )}
            </CollapsibleTrigger>
            <CollapsibleContent className="mt-2.5 space-y-3">
              {plan.loaded_features.length > 0 && (
                <div className="max-h-40 space-y-1.5 overflow-y-auto pr-1">
                  {plan.loaded_features.map((item) => {
                    const planned = item.planned_action
                      ? actionMeta(item.planned_action)
                      : null;
                    const jobs = item.pending_jobs + item.running_jobs;
                    return (
                      <div
                        key={item.feature_id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/70 px-3 py-2 text-xs"
                      >
                        <div className="min-w-0 space-y-0.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-medium text-foreground">
                              {item.display_name}
                            </span>
                            <Badge variant="secondary" className="h-4.5 px-1.5 text-[10px]">
                              {LIFECYCLE_LABELS[item.state]}
                            </Badge>
                            {planned && (
                              <Badge
                                variant="outline"
                                className={cn("h-4.5 px-1.5 text-[10px]", planned.badgeClass)}
                              >
                                {planned.label}
                              </Badge>
                            )}
                            {jobs > 0 && (
                              <Badge variant="outline" className="h-4.5 px-1.5 text-[10px]">
                                排队 {jobs}
                              </Badge>
                            )}
                          </div>
                          <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
                            <span className="inline-flex items-center gap-1">
                              <Clock className="size-3" />
                              {formatIdle(item.idle_seconds)}
                            </span>
                            <span className="inline-flex items-center gap-1 font-mono">
                              <HardDrive className="size-3" />
                              {TIER_LABELS[item.primary_tier]} · VRAM {item.vram_gb}G / RAM {item.ram_gb}G
                            </span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              <div className="grid gap-3 rounded-lg border border-border/80 bg-[var(--surface-subtle)] p-3 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium">显存预计变化</span>
                    <span className="font-mono text-[11px] tabular-nums">
                      {plan.before_budget.total_vram_gb.toFixed(1)}G →{" "}
                      <strong>{plan.after_budget.total_vram_gb.toFixed(1)}G</strong> /{" "}
                      {plan.after_budget.vram_limit_gb.toFixed(1)}G
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-muted">
                    <div
                      className={cn(
                        "h-full transition-all",
                        plan.after_budget.vram_overflow_gb > 0
                          ? "bg-destructive"
                          : "bg-emerald-500"
                      )}
                      style={{ width: `${Math.max(vAfterPct, vBeforePct > 0 ? 4 : 0)}%` }}
                    />
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium">内存预计变化</span>
                    <span className="font-mono text-[11px] tabular-nums">
                      {plan.before_budget.static_ram_gb.toFixed(1)}G →{" "}
                      <strong>{plan.after_budget.static_ram_gb.toFixed(1)}G</strong> /{" "}
                      {plan.after_budget.ram_limit_gb.toFixed(1)}G
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-muted">
                    <div
                      className={cn(
                        "h-full transition-all",
                        plan.after_budget.ram_overflow_gb > 0
                          ? "bg-destructive"
                          : "bg-indigo-500"
                      )}
                      style={{ width: `${Math.max(rAfterPct, rBeforePct > 0 ? 4 : 0)}%` }}
                    />
                  </div>
                </div>
              </div>
            </CollapsibleContent>
          </Collapsible>

          {/* 3. 风险或兜底提示 */}
          {plan.warnings.length > 0 && (
            <Alert variant={plan.executable ? "default" : "destructive"}>
              <AlertTriangle className="size-4" />
              <AlertDescription className="space-y-1 text-xs">
                {plan.warnings.map((w, i) => (
                  <div key={i}>{w}</div>
                ))}
              </AlertDescription>
            </Alert>
          )}
        </div>

        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            disabled={isExecuting}
            onClick={onCancel}
          >
            取消
          </Button>
          <Button
            type="button"
            disabled={!plan.executable || isExecuting}
            onClick={onConfirm}
          >
            {isExecuting ? <Loader2 className="size-3.5 animate-spin" /> : null}
            {hasPendingSubmit ? "确认切换并自动开始创作" : "确认切换"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
