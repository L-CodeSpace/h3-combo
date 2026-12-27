import {
  ArrowDownToLine,
  Calculator,
  Film,
  Flame,
  Image as ImageIcon,
  Layers,
  Loader2,
  Power,
  Sparkles,
  Trash2,
} from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { LIFECYCLE_LABELS } from "../constants";
import type {
  FeatureId,
  FeatureLifecycleState,
  FeatureModality,
  FeatureRuntimeInfo,
  StorageTier,
} from "../types";

interface ModelPoolCardProps {
  features: FeatureRuntimeInfo[];
  isLoading: boolean;
  busyFeatureId: FeatureId | null;
  isMaintenanceBusy: boolean;
  onSmartLoad: (featureId: FeatureId) => Promise<boolean>;
  onLoadFeature: (
    featureId: FeatureId,
    tier: StorageTier
  ) => Promise<boolean>;
  onUnloadFeature: (featureId: FeatureId) => Promise<void>;
  onDryRun: (featureId: FeatureId, tier: StorageTier) => Promise<unknown>;
  onDemoteAllVram: () => Promise<void>;
  onUnloadAllIdle: (releasePinned?: boolean) => Promise<void>;
}

type ModalityFilter = "all" | FeatureModality;

const FILTER_TABS: ReadonlyArray<{
  value: ModalityFilter;
  label: string;
}> = [
  { value: "all", label: "全部" },
  { value: "video", label: "视频" },
  { value: "image", label: "图像" },
];

function stateBadgeStyle(state: FeatureLifecycleState): string {
  switch (state) {
    case "LOADED_VRAM":
      return "border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300";
    case "LOADED_RAM":
      return "border-amber-500/35 bg-amber-500/12 text-amber-700 dark:text-amber-300";
    case "LOADING":
      return "border-primary/35 bg-primary/12 text-primary";
    case "DRAINING":
      return "border-destructive/40 bg-destructive/12 text-destructive";
    case "UNLOADED":
      return "border-border bg-muted/60 text-muted-foreground";
  }
}

function ModalityIcon({ modality }: { modality: FeatureModality }) {
  switch (modality) {
    case "video":
      return <Film className="size-3.5 text-primary" />;
    case "image":
      return <ImageIcon className="size-3.5 text-violet-500" />;
  }
}

export function ModelPoolCard({
  features,
  isLoading,
  busyFeatureId,
  isMaintenanceBusy,
  onSmartLoad,
  onLoadFeature,
  onUnloadFeature,
  onDryRun,
  onDemoteAllVram,
  onUnloadAllIdle,
}: ModelPoolCardProps) {
  const [filter, setFilter] = useState<ModalityFilter>("all");
  const [releasePinnedOnClear, setReleasePinnedOnClear] = useState(false);

  const visibleFeatures =
    filter === "all"
      ? features
      : features.filter((f) => f.modality === filter);

  const loadedCount = features.filter(
    (f) => f.state === "LOADED_VRAM" || f.state === "LOADED_RAM"
  ).length;

  return (
    <Card className="shadow-xs">
      <CardHeader className="gap-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-0.5">
            <CardTitle className="flex items-center gap-2 text-sm font-semibold sm:text-base">
              <Layers className="size-4 text-primary" />
              <span>模型状态池</span>
              <Badge variant="secondary" className="font-mono text-[11px] tabular-nums">
                {loadedCount}/{features.length}
              </Badge>
            </CardTitle>
          </div>
        </div>

        {/* 手动兜底控制条（防止自动淘汰失效时一键释放显存/内存） */}
        <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-border/70 bg-[var(--surface-subtle)] px-2.5 py-2">
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={isMaintenanceBusy}
                  onClick={() => void onDemoteAllVram()}
                  className="h-6.5 gap-1 px-2 text-[11px]"
                />
              }
            >
              <ArrowDownToLine className="size-3" />
              全降级到 RAM
            </TooltipTrigger>
            <TooltipContent>
              一键将所有空闲显存模型降级到内存热待命（安全跳过正在运行的模型）
            </TooltipContent>
          </Tooltip>

          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type="button"
                  size="xs"
                  variant="destructive"
                  disabled={isMaintenanceBusy}
                  onClick={() => void onUnloadAllIdle(releasePinnedOnClear)}
                  className="h-6.5 gap-1 px-2 text-[11px]"
                />
              }
            >
              <Trash2 className="size-3" />
              清空空闲到硬盘
            </TooltipTrigger>
            <TooltipContent>
              一键将所有无排队/运行任务的空闲模型卸载到硬盘释放显存与内存
            </TooltipContent>
          </Tooltip>

          <label className="ml-auto inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground select-none">
            <input
              type="checkbox"
              checked={releasePinnedOnClear}
              onChange={(e) => setReleasePinnedOnClear(e.target.checked)}
              className="size-3 accent-primary"
            />
            <span>含共享编码器</span>
          </label>
        </div>

        {/* Modality Filter Pills */}
        <div className="inline-flex w-fit items-center rounded-lg border border-border/70 bg-muted/50 p-0.5">
          {FILTER_TABS.map((tab) => {
            const active = filter === tab.value;
            return (
              <button
                key={tab.value}
                type="button"
                onClick={() => setFilter(tab.value)}
                className={cn(
                  "relative rounded-md px-2.5 py-1 text-xs font-medium transition-colors",
                  active
                    ? "text-foreground"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                {active && (
                  <motion.span
                    layoutId="model-pool-filter-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 32 }}
                    className="absolute inset-0 rounded-md bg-background shadow-xs ring-1 ring-border/70"
                  />
                )}
                <span className="relative z-10">{tab.label}</span>
              </button>
            );
          })}
        </div>
      </CardHeader>

      <CardContent className="space-y-2.5">
        {isLoading && features.length === 0 ? (
          <div className="space-y-2.5">
            {[1, 2, 3, 4].map((i) => (
              <Skeleton key={i} className="h-24 w-full rounded-xl" />
            ))}
          </div>
        ) : (
          visibleFeatures.map((feat) => {
            const isLoaded =
              feat.state === "LOADED_VRAM" || feat.state === "LOADED_RAM";
            const isLoadingFeat = feat.state === "LOADING";
            const isDraining = feat.state === "DRAINING";
            const isBusy = busyFeatureId === feat.feature_id || isLoadingFeat;
            const qCount = feat.pending_jobs + feat.running_jobs;

            return (
              <div
                key={feat.feature_id}
                className={cn(
                  "rounded-xl border p-3 transition-colors",
                  feat.state === "LOADED_VRAM"
                    ? "border-emerald-500/30 bg-emerald-500/[0.03] dark:bg-emerald-500/[0.05]"
                    : feat.state === "LOADED_RAM"
                      ? "border-amber-500/30 bg-amber-500/[0.03] dark:bg-amber-500/[0.05]"
                      : isDraining
                        ? "border-destructive/35 bg-destructive/[0.04]"
                        : "border-border/75 bg-[var(--surface-subtle)]"
                )}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0 space-y-1">
                    <div className="flex items-center gap-1.5">
                      <ModalityIcon modality={feat.modality} />
                      <h3 className="truncate text-xs font-semibold sm:text-[13px]">
                        {feat.display_name}
                      </h3>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-muted-foreground">
                      <span>{feat.feature_id}</span>
                      <span>·</span>
                      <span>{feat.primary_tier}</span>
                      {feat.ephemeral && (
                        <Badge
                          variant="outline"
                          className="h-4 gap-0.5 px-1 font-sans text-[10px] text-muted-foreground"
                        >
                          <Flame className="size-2.5 text-amber-500" />
                          用完即焚
                        </Badge>
                      )}
                    </div>
                  </div>

                  <Badge
                    variant="outline"
                    className={cn(
                      "h-5.5 shrink-0 font-medium tabular-nums",
                      stateBadgeStyle(feat.state)
                    )}
                  >
                    {LIFECYCLE_LABELS[feat.state]}
                    {qCount > 0 ? ` (${qCount})` : ""}
                  </Badge>
                </div>

                <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                  <Button
                    type="button"
                    size="xs"
                    variant="default"
                    disabled={
                      isDraining ||
                      feat.state === "LOADING" ||
                      isBusy ||
                      feat.state === "LOADED_VRAM"
                    }
                    onClick={() => void onSmartLoad(feat.feature_id)}
                    className="h-6.5 gap-1 px-2 text-[11px]"
                  >
                    <Sparkles className="size-3" />
                    智能载入
                  </Button>

                  <Button
                    type="button"
                    size="xs"
                    variant={
                      feat.state === "LOADED_VRAM" &&
                      feat.primary_tier === "VRAM"
                        ? "secondary"
                        : "outline"
                    }
                    disabled={isDraining || feat.state === "LOADING" || isBusy}
                    onClick={() => void onLoadFeature(feat.feature_id, "VRAM")}
                    className="h-6.5 px-2 text-[11px]"
                  >
                    {isBusy ? (
                      <Loader2 className="size-3 animate-spin" />
                    ) : null}
                    载入 VRAM
                  </Button>

                  <Button
                    type="button"
                    size="xs"
                    variant={
                      feat.state === "LOADED_RAM" && feat.primary_tier === "RAM"
                        ? "default"
                        : "outline"
                    }
                    disabled={isDraining || isBusy}
                    onClick={() => void onLoadFeature(feat.feature_id, "RAM")}
                    className="h-6.5 px-2 text-[11px]"
                  >
                    RAM 热待命
                  </Button>

                  <Button
                    type="button"
                    size="xs"
                    variant={
                      isLoaded && feat.primary_tier === "OFFLOAD_STREAM"
                        ? "default"
                        : "outline"
                    }
                    disabled={isDraining || isBusy}
                    onClick={() =>
                      void onLoadFeature(feat.feature_id, "OFFLOAD_STREAM")
                    }
                    className="h-6.5 px-2 text-[11px]"
                  >
                    异步换页
                  </Button>

                  <Tooltip>
                    <TooltipTrigger
                      render={
                        <Button
                          type="button"
                          size="xs"
                          variant="ghost"
                          disabled={isBusy}
                          onClick={() => void onDryRun(feat.feature_id, "VRAM")}
                          className="h-6.5 gap-1 px-2 text-[11px] text-muted-foreground hover:text-foreground"
                        />
                      }
                    >
                      <Calculator className="size-3" />
                      试算
                    </TooltipTrigger>
                    <TooltipContent>
                      预计算（Dry-Run）载入 VRAM 后的显存/内存增量
                    </TooltipContent>
                  </Tooltip>

                  <Button
                    type="button"
                    size="xs"
                    variant="destructive"
                    disabled={(!isLoaded && !isDraining) || isBusy}
                    onClick={() => void onUnloadFeature(feat.feature_id)}
                    className="ml-auto h-6.5 gap-1 px-2 text-[11px]"
                  >
                    <Power className="size-3" />
                    {isDraining ? "排空中..." : "安全卸载"}
                  </Button>
                </div>
              </div>
            );
          })
        )}
      </CardContent>
    </Card>
  );
}
