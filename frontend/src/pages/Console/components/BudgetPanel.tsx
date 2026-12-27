import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Cpu,
  HardDrive,
  Lock,
  Sparkles,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import {
  QUALITY_PRESET_OPTIONS,
  TIER_LABELS,
  VIDEO_DURATION_BUDGET_OPTIONS,
  findLabel,
} from "../constants";
import type {
  BudgetSnapshot,
  ComponentId,
  DryRunResult,
  LiveMemoryTelemetry,
  QualityPreset,
  StorageTier,
} from "../types";

interface BudgetPanelProps {
  snapshot: BudgetSnapshot | null;
  liveMemory: LiveMemoryTelemetry | null;
  isLoading: boolean;
  busyComponentId: ComponentId | null;
  dryRunResult: DryRunResult | null;
  onClearDryRun: () => void;
  onQualityChange: (preset: QualityPreset, durationSec: number) => void;
  onSetComponentTier: (
    componentId: ComponentId,
    tier: StorageTier
  ) => Promise<void>;
}

export function BudgetPanel({
  snapshot,
  liveMemory,
  isLoading,
  busyComponentId,
  dryRunResult,
  onClearDryRun,
  onQualityChange,
  onSetComponentTier,
}: BudgetPanelProps) {
  const [componentsOpen, setComponentsOpen] = useState(false);

  if (isLoading && !snapshot) {
    return (
      <Card>
        <CardHeader>
          <Skeleton className="h-5 w-64" />
          <Skeleton className="h-4 w-96" />
        </CardHeader>
        <CardContent className="grid gap-4 md:grid-cols-2">
          <Skeleton className="h-14 w-full rounded-lg" />
          <Skeleton className="h-14 w-full rounded-lg" />
        </CardContent>
      </Card>
    );
  }

  const budget = snapshot?.budget;
  const qualityPreset: QualityPreset = budget?.quality_preset ?? "720p";
  const videoDurationStr = String(
    Math.round(budget?.video_duration_sec ?? 5)
  );

  const vLimit = Math.max(budget?.vram_limit_gb ?? 1, 1);
  const rLimit = Math.max(budget?.ram_limit_gb ?? 1, 1);

  const vStaticPct = budget
    ? Math.min(100, (budget.static_vram_gb / vLimit) * 100)
    : 0;
  const vActPct = budget
    ? Math.min(
        100 - vStaticPct,
        (budget.peak_activation_vram_gb / vLimit) * 100
      )
    : 0;
  const vOverPct =
    budget && budget.vram_overflow_gb > 0
      ? Math.min(25, (budget.vram_overflow_gb / vLimit) * 100)
      : 0;

  const rStaticPct = budget
    ? Math.min(100, (budget.static_ram_gb / rLimit) * 100)
    : 0;
  const rOverPct =
    budget && budget.ram_overflow_gb > 0
      ? Math.min(25, (budget.ram_overflow_gb / rLimit) * 100)
      : 0;

  return (
    <Card className="shadow-xs">
      <CardHeader className="gap-3">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0 space-y-1">
            <CardTitle className="flex flex-wrap items-center gap-2 text-sm font-semibold sm:text-base">
              <span className="inline-flex items-center gap-2">
                <HardDrive className="size-4 shrink-0 text-primary" />
                <span>显存 / 内存负载</span>
              </span>
              {budget && budget.saved_by_sharing_gb > 0 && (
                <Badge
                  variant="outline"
                  className="border-emerald-500/35 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                >
                  <Sparkles className="size-3" />
                  共享省 {budget.saved_by_sharing_gb.toFixed(1)} GB
                </Badge>
              )}
            </CardTitle>
          </div>

          <div className="flex flex-wrap items-center gap-2 sm:shrink-0">
            <Select
              value={qualityPreset}
              onValueChange={(val) => {
                if (!val) return;
                onQualityChange(
                  val as QualityPreset,
                  Number(videoDurationStr) || 5
                );
              }}
            >
              <SelectTrigger
                size="sm"
                aria-label="预算画质档位"
                className="w-[88px] bg-background"
              >
                <SelectValue>
                  {() => findLabel(QUALITY_PRESET_OPTIONS, qualityPreset)}
                </SelectValue>
              </SelectTrigger>
              <SelectContent alignItemWithTrigger={false}>
                {QUALITY_PRESET_OPTIONS.map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>

            <Select
              value={
                VIDEO_DURATION_BUDGET_OPTIONS.some(
                  (o) => o.value === videoDurationStr
                )
                  ? videoDurationStr
                  : "5"
              }
              onValueChange={(val) => {
                if (!val) return;
                onQualityChange(qualityPreset, Number(val));
              }}
            >
              <SelectTrigger
                size="sm"
                aria-label="预算视频时长"
                className="w-[76px] bg-background"
              >
                <SelectValue>
                  {() =>
                    findLabel(
                      VIDEO_DURATION_BUDGET_OPTIONS,
                      videoDurationStr
                    ) || `${videoDurationStr}s`
                  }
                </SelectValue>
              </SelectTrigger>
              <SelectContent alignItemWithTrigger={false}>
                {VIDEO_DURATION_BUDGET_OPTIONS.map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {/* Dual Game-Settings Style Meters */}
        <div className="grid gap-4 md:grid-cols-2">
          {/* VRAM Meter */}
          <div className="rounded-xl border border-border/70 bg-[var(--surface-subtle)] p-3.5">
            <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold">
                <Cpu className="size-3.5 text-[var(--vram-static)]" />
                <span>VRAM 显存预算</span>
              </div>
              <div className="font-mono text-xs font-semibold tabular-nums">
                <span
                  className={cn(
                    budget && budget.vram_overflow_gb > 0 && "text-destructive"
                  )}
                >
                  {budget ? budget.total_vram_gb.toFixed(1) : "0.0"}
                </span>
                <span className="text-muted-foreground">
                  {" "}
                  / {budget ? budget.vram_limit_gb.toFixed(1) : "0.0"} GB
                </span>
              </div>
            </div>

            <div className="relative flex h-3 w-full overflow-hidden rounded-full bg-[var(--meter-track)] ring-1 ring-border/60">
              <motion.div
                className="h-full bg-[var(--vram-static)]"
                initial={false}
                animate={{ width: `${vStaticPct}%` }}
                transition={{ type: "spring", stiffness: 260, damping: 28 }}
              />
              <motion.div
                className="h-full bg-[var(--vram-activation)]"
                initial={false}
                animate={{ width: `${vActPct}%` }}
                transition={{ type: "spring", stiffness: 260, damping: 28 }}
              />
              {vOverPct > 0 && (
                <motion.div
                  className="meter-overflow-stripes h-full"
                  initial={false}
                  animate={{ width: `${vOverPct}%` }}
                  transition={{ type: "spring", stiffness: 260, damping: 28 }}
                />
              )}
            </div>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground tabular-nums">
              <div className="flex flex-wrap items-center gap-3">
                <span className="inline-flex items-center gap-1.5">
                  <span className="size-2 rounded-full bg-[var(--vram-static)]" />
                  静态底模 {budget ? budget.static_vram_gb.toFixed(1) : "0.0"}G
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="size-2 rounded-full bg-[var(--vram-activation)]" />
                  峰值激活{" "}
                  {budget ? budget.peak_activation_vram_gb.toFixed(1) : "0.0"}G
                </span>
              </div>
              {liveMemory && (
                <span>实时已分配 {liveMemory.vram_allocated_gb.toFixed(1)}G</span>
              )}
            </div>
          </div>

          {/* RAM Meter */}
          <div className="rounded-xl border border-border/70 bg-[var(--surface-subtle)] p-3.5">
            <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold">
                <HardDrive className="size-3.5 text-[var(--ram-static)]" />
                <span>RAM 内存预算</span>
              </div>
              <div className="font-mono text-xs font-semibold tabular-nums">
                <span
                  className={cn(
                    budget && budget.ram_overflow_gb > 0 && "text-destructive"
                  )}
                >
                  {budget ? budget.static_ram_gb.toFixed(1) : "0.0"}
                </span>
                <span className="text-muted-foreground">
                  {" "}
                  / {budget ? budget.ram_limit_gb.toFixed(1) : "0.0"} GB
                </span>
              </div>
            </div>

            <div className="relative flex h-3 w-full overflow-hidden rounded-full bg-[var(--meter-track)] ring-1 ring-border/60">
              <motion.div
                className="h-full bg-[var(--ram-static)]"
                initial={false}
                animate={{ width: `${rStaticPct}%` }}
                transition={{ type: "spring", stiffness: 260, damping: 28 }}
              />
              {rOverPct > 0 && (
                <motion.div
                  className="meter-overflow-stripes h-full"
                  initial={false}
                  animate={{ width: `${rOverPct}%` }}
                  transition={{ type: "spring", stiffness: 260, damping: 28 }}
                />
              )}
            </div>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground tabular-nums">
              <span className="inline-flex items-center gap-1.5">
                <span className="size-2 rounded-full bg-[var(--ram-static)]" />
                Pinned 共享编码器 + Warm 热待命
              </span>
              {liveMemory && (
                <span>
                  宿主机可用 {liveMemory.ram_available_gb.toFixed(1)}G
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Dry-Run Preview Banner */}
        <AnimatePresence initial={false}>
          {dryRunResult && (
            <motion.div
              key="dry-run-banner"
              initial={{ opacity: 0, y: -6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
            >
              <Alert
                variant={dryRunResult.allowed ? "default" : "destructive"}
                className={cn(
                  dryRunResult.allowed &&
                    "border-emerald-500/35 bg-emerald-500/8 text-foreground"
                )}
              >
                {dryRunResult.allowed ? (
                  <CheckCircle2 className="size-4 text-emerald-500" />
                ) : (
                  <AlertTriangle className="size-4" />
                )}
                <AlertTitle className="flex items-center justify-between gap-2 text-xs font-semibold">
                  <span>
                    试算结果 ({dryRunResult.target_feature})：
                    {dryRunResult.allowed ? "满足硬上限，允许加载" : "超出资源上限"}
                  </span>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon-xs"
                    onClick={onClearDryRun}
                    aria-label="关闭试算提示"
                  >
                    <X className="size-3.5" />
                  </Button>
                </AlertTitle>
                <AlertDescription className="text-xs tabular-nums">
                  <span>{dryRunResult.reason}</span>
                  <span className="ml-2 font-mono text-[11px] opacity-80">
                    ΔVRAM {dryRunResult.delta_vram_gb >= 0 ? "+" : ""}
                    {dryRunResult.delta_vram_gb.toFixed(1)}G · ΔRAM{" "}
                    {dryRunResult.delta_ram_gb >= 0 ? "+" : ""}
                    {dryRunResult.delta_ram_gb.toFixed(1)}G
                  </span>
                </AlertDescription>
              </Alert>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Budget Overflow Suggestions */}
        {budget && budget.suggestions.length > 0 && (
          <Alert variant="destructive">
            <AlertTriangle className="size-4" />
            <AlertTitle className="text-xs font-semibold">
              资源预算超限提示
            </AlertTitle>
            <AlertDescription className="text-xs">
              {budget.suggestions.join(" ")}
            </AlertDescription>
          </Alert>
        )}

        {/* Expandable Component Usage Breakdown */}
        {budget && (
          <Collapsible open={componentsOpen} onOpenChange={setComponentsOpen}>
            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-xs text-muted-foreground">
              <div className="flex flex-wrap items-center gap-2">
                <span>已装载底层组件：{budget.components.length} 个</span>
                {budget.shared_components.length > 0 && (
                  <span className="text-[11px]">
                    · 复用组件：{budget.shared_components.join(", ")}
                  </span>
                )}
              </div>

              {budget.components.length > 0 && (
                <CollapsibleTrigger
                  render={
                    <Button
                      type="button"
                      variant="ghost"
                      size="xs"
                      className="gap-1 text-muted-foreground hover:text-foreground"
                    />
                  }
                >
                  <span>{componentsOpen ? "收起组件明细" : "查看组件明细与层级"}</span>
                  <ChevronDown
                    className={cn(
                      "size-3.5 transition-transform duration-200",
                      componentsOpen && "rotate-180"
                    )}
                  />
                </CollapsibleTrigger>
              )}
            </div>

            <CollapsibleContent className="pt-3">
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {budget.components.map((comp) => {
                  const isBusy = busyComponentId === comp.component_id;
                  return (
                    <div
                      key={comp.component_id}
                      className="flex flex-col justify-between gap-2 rounded-lg border border-border/70 bg-background p-2.5"
                    >
                      <div className="space-y-1">
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-xs font-medium leading-snug">
                            {comp.display_name}
                          </span>
                          {comp.pinned && (
                            <Badge
                              variant="secondary"
                              className="h-4.5 shrink-0 gap-1 px-1.5 text-[10px]"
                            >
                              <Lock className="size-2.5" />
                              Pinned
                            </Badge>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-muted-foreground tabular-nums">
                          <span>{comp.quant_mode}</span>
                          <span>·</span>
                          <span>VRAM {comp.vram_gb.toFixed(1)}G</span>
                          <span>·</span>
                          <span>RAM {comp.ram_gb.toFixed(1)}G</span>
                          <span>·</span>
                          <span>引用×{comp.ref_count}</span>
                        </div>
                      </div>

                      <div className="flex items-center justify-between gap-1.5 border-t border-border/50 pt-2">
                        <span className="text-[11px] text-muted-foreground">
                          {TIER_LABELS[comp.effective_tier]}
                        </span>
                        <div className="flex items-center gap-1">
                          {(["VRAM", "RAM", "OFFLOAD_STREAM"] as const).map(
                            (tier) => {
                              const isCurrent = comp.effective_tier === tier;
                              return (
                                <Button
                                  key={tier}
                                  type="button"
                                  size="xs"
                                  variant={isCurrent ? "default" : "outline"}
                                  disabled={isCurrent || isBusy}
                                  onClick={() =>
                                    void onSetComponentTier(
                                      comp.component_id,
                                      tier
                                    )
                                  }
                                  className="h-5.5 px-1.5 text-[10px]"
                                >
                                  {tier === "OFFLOAD_STREAM" ? "换页" : tier}
                                </Button>
                              );
                            }
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </CollapsibleContent>
          </Collapsible>
        )}
      </CardContent>
    </Card>
  );
}
