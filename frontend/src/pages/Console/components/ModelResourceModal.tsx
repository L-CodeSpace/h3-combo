import {
  ArrowRight,
  CheckCircle2,
  Clock,
  CloudDownload,
  ExternalLink,
  Film,
  HardDrive,
  Image as ImageIcon,
  Layers,
  Loader2,
  SlidersHorizontal,
  Sparkles,
  Wand2,
  Zap,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import type {
  AccelerationConfig,
  AccelerationStatusResponse,
  BudgetSnapshot,
  ComponentId,
  DryRunResult,
  FeatureId,
  FeatureModality,
  FeatureReadinessItem,
  FeaturesReadinessSnapshot,
  LiveMemoryTelemetry,
  PromptLlmConfigPublic,
  PromptLlmConfigUpdatePayload,
  QualityPreset,
  ServerActivitySnapshot,
  StorageTier,
} from "../types";
import { AccelerationCard } from "./AccelerationCard";
import { BudgetPanel } from "./BudgetPanel";
import { ModelPoolCard } from "./ModelPoolCard";
import { PromptLlmCard } from "./PromptLlmCard";

export type ModelResourceModalTab = "ready" | "llm" | "advanced";

interface ModelResourceModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  defaultTab?: ModelResourceModalTab;
  readiness: FeaturesReadinessSnapshot | null;
  budgetSnapshot: BudgetSnapshot | null;
  liveMemory: LiveMemoryTelemetry | null;
  accelStatus: AccelerationStatusResponse | null;
  promptLlmConfig: PromptLlmConfigPublic | null;
  activity: ServerActivitySnapshot | null;
  isInitialLoading: boolean;
  busyFeatureId: FeatureId | null;
  prefetchBusyId: FeatureId | null;
  busyComponentId: ComponentId | null;
  isMaintenanceBusy: boolean;
  dryRunResult: DryRunResult | null;
  onClearDryRun: () => void;
  onQualityChange: (preset: QualityPreset, durationSec: number) => void;
  onSetComponentTier: (
    componentId: ComponentId,
    tier: StorageTier
  ) => Promise<void>;
  onSelectFeatureToUse: (featureId: FeatureId) => void;
  onSmartLoad: (featureId: FeatureId) => Promise<boolean>;
  onPrefetchFeature: (featureId: FeatureId) => Promise<void>;
  onLoadFeature: (
    featureId: FeatureId,
    tier: StorageTier
  ) => Promise<boolean>;
  onUnloadFeature: (
    featureId: FeatureId,
    releasePinned?: boolean
  ) => Promise<void>;
  onDryRun: (
    featureId: FeatureId,
    tier: StorageTier
  ) => Promise<DryRunResult | null>;
  onDemoteAllVram: () => Promise<void>;
  onUnloadAllIdle: (releasePinned?: boolean) => Promise<void>;
  onSaveAccel: (config: AccelerationConfig) => Promise<boolean>;
  onSavePromptLlm: (payload: PromptLlmConfigUpdatePayload) => Promise<boolean>;
}

const MODALITY_FILTERS: ReadonlyArray<{
  key: "all" | FeatureModality;
  label: string;
}> = [
  { key: "all", label: "全部" },
  { key: "video", label: "视频" },
  { key: "image", label: "图像" },
];

function ModalityIcon({ modality }: { modality: FeatureModality }) {
  if (modality === "video") {
    return <Film className="size-4 text-sky-500" />;
  }
  return <ImageIcon className="size-4 text-violet-500" />;
}

function ReadinessBadge({ item }: { item: FeatureReadinessItem }) {
  switch (item.readiness) {
    case "READY_NOW":
      return (
        <Badge
          variant="outline"
          className="h-5.5 gap-1 border-emerald-500/45 bg-emerald-500/12 text-[11px] font-medium text-emerald-700 dark:text-emerald-300"
        >
          <Zap className="size-3" />
          立即使用 · 0s
        </Badge>
      );
    case "LOADING":
      return (
        <Badge
          variant="outline"
          className="h-5.5 gap-1 border-primary/45 bg-primary/12 text-[11px] font-medium text-primary"
        >
          <Loader2 className="size-3 animate-spin" />
          正在载入
        </Badge>
      );
    case "PREFETCHING":
      return (
        <Badge
          variant="outline"
          className="h-5.5 gap-1 border-sky-500/45 bg-sky-500/12 text-[11px] font-medium text-sky-700 dark:text-sky-300"
        >
          <CloudDownload className="size-3 animate-pulse" />
          {item.short_badge}
        </Badge>
      );
    case "SWITCH_FAST":
      return (
        <Badge
          variant="outline"
          className="h-5.5 gap-1 border-amber-500/40 bg-amber-500/10 text-[11px] font-medium text-amber-700 dark:text-amber-300"
        >
          <Clock className="size-3" />
          {item.short_badge}
        </Badge>
      );
    case "DRAINING":
      return (
        <Badge
          variant="outline"
          className="h-5.5 gap-1 border-destructive/40 bg-destructive/10 text-[11px] font-medium text-destructive"
        >
          排空卸载中
        </Badge>
      );
    case "NEEDS_DOWNLOAD":
      return (
        <Badge
          variant="secondary"
          className="h-5.5 gap-1 text-[11px] font-normal text-muted-foreground"
        >
          <CloudDownload className="size-3" />
          需下载 {item.missing_download_gb.toFixed(1)} GB
        </Badge>
      );
  }
}

export function ModelResourceModal({
  open,
  onOpenChange,
  defaultTab = "ready",
  readiness,
  budgetSnapshot,
  liveMemory,
  accelStatus,
  promptLlmConfig,
  activity,
  isInitialLoading,
  busyFeatureId,
  prefetchBusyId,
  busyComponentId,
  isMaintenanceBusy,
  dryRunResult,
  onClearDryRun,
  onQualityChange,
  onSetComponentTier,
  onSelectFeatureToUse,
  onSmartLoad,
  onPrefetchFeature,
  onLoadFeature,
  onUnloadFeature,
  onDryRun,
  onDemoteAllVram,
  onUnloadAllIdle,
  onSaveAccel,
  onSavePromptLlm,
}: ModelResourceModalProps) {
  const [tab, setTab] = useState<ModelResourceModalTab>(defaultTab);
  const [filter, setFilter] = useState<"all" | FeatureModality>("all");

  useEffect(() => {
    if (open) {
      setTab(defaultTab);
    }
  }, [open, defaultTab]);

  const items = readiness?.features ?? [];
  const filteredItems =
    filter === "all" ? items : items.filter((it) => it.modality === filter);

  // 合并 SSE 实时预下载进度（无需等待轮询）
  const livePrefetch = activity?.prefetch;
  const anyPrefetchActive = Boolean(
    readiness?.prefetch.active || livePrefetch
  );
  const activePrefetchFeatureId =
    livePrefetch?.feature_id ??
    (readiness?.prefetch.active ? readiness.prefetch.feature_id : null);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex max-h-[88vh] flex-col gap-3 overflow-hidden sm:max-w-4xl">
        <DialogHeader className="shrink-0">
          <div className="flex flex-wrap items-center justify-between gap-2 pr-6">
            <DialogTitle className="flex items-center gap-2 text-base">
              <Layers className="size-4 text-primary" />
              <span>模型可用状态与资源管理</span>
              {readiness && (
                <Badge
                  variant="outline"
                  className="border-emerald-500/40 bg-emerald-500/10 font-mono text-[11px] text-emerald-700 dark:text-emerald-300"
                >
                  {readiness.ready_now_count}/{readiness.total_count} 立即使用
                </Badge>
              )}
            </DialogTitle>
          </div>
          <DialogDescription className="text-xs">
            直接查看哪个模型可立即生成、切换预计耗时（仅算下载后的本地载入，网络下载另算），或提前后台下载（0 显存占用，与生成不冲突）。
          </DialogDescription>
        </DialogHeader>

        <Tabs
          value={tab}
          onValueChange={(v) => setTab(v as ModelResourceModalTab)}
          className="flex min-h-0 flex-1 flex-col gap-3"
        >
          <TabsList className="grid w-full shrink-0 grid-cols-3">
            <TabsTrigger value="ready" className="gap-1.5 text-xs">
              <Sparkles className="size-3.5" />
              <span>模型就绪清单</span>
            </TabsTrigger>
            <TabsTrigger value="llm" className="gap-1.5 text-xs">
              <Wand2 className="size-3.5" />
              <span>外接润色</span>
              {promptLlmConfig?.configured && promptLlmConfig.enabled && (
                <span className="size-1.5 rounded-full bg-emerald-500" />
              )}
            </TabsTrigger>
            <TabsTrigger value="advanced" className="gap-1.5 text-xs">
              <SlidersHorizontal className="size-3.5" />
              <span>高级管理</span>
            </TabsTrigger>
          </TabsList>

          {/* Tab 1: Plain-language Model Readiness List */}
          <TabsContent
            value="ready"
            className="flex min-h-0 flex-1 flex-col gap-3 overflow-hidden"
          >
            {/* Active background pre-download live banner */}
            {anyPrefetchActive && (
              <div className="shrink-0 space-y-1.5 rounded-xl border border-sky-500/35 bg-sky-500/[0.06] px-3 py-2.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 font-medium text-sky-700 dark:text-sky-300">
                    <CloudDownload className="size-3.5 animate-pulse" />
                    {livePrefetch?.message ?? readiness?.prefetch.message}
                  </span>
                  <span className="font-mono text-[11px] font-semibold text-sky-700 tabular-nums dark:text-sky-300">
                    {Math.round(
                      (livePrefetch?.progress ??
                        readiness?.prefetch.progress ??
                        0) * 100
                    )}
                    %
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-sky-500/20">
                  <div
                    className="h-full bg-sky-500 transition-all duration-200"
                    style={{
                      width: `${Math.round(
                        (livePrefetch?.progress ??
                          readiness?.prefetch.progress ??
                          0) * 100
                      )}%`,
                    }}
                  />
                </div>
                <p className="text-[11px] text-muted-foreground">
                  单任务后台预下载进行中：不占显存、不影响正在生成的任务；本次完成后可继续预下载其他模型。
                </p>
              </div>
            )}

            {/* Modality filter */}
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-2">
              <div className="inline-flex items-center gap-1 rounded-lg border border-border/70 bg-muted/40 p-0.5 text-xs">
                {MODALITY_FILTERS.map((f) => (
                  <button
                    key={f.key}
                    type="button"
                    onClick={() => setFilter(f.key)}
                    className={cn(
                      "rounded-md px-2.5 py-1 text-xs font-medium transition-colors",
                      filter === f.key
                        ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
              <span className="text-[11px] text-muted-foreground">
                耗时仅估算下载完成后的本地加载/切换，网络下载另算
              </span>
            </div>

            {/* Plain-language feature cards */}
            <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto pr-1">
              {filteredItems.map((item) => {
                const isThisDownloading =
                  activePrefetchFeatureId === item.feature_id;
                const livePct = isThisDownloading
                  ? Math.round(
                      (livePrefetch?.progress ??
                        item.download_progress ??
                        0) * 100
                    )
                  : null;
                const isUnsupported = item.supported === false;
                const isActionBusy =
                  busyFeatureId === item.feature_id ||
                  item.readiness === "LOADING";
                const prefetchDisabled =
                  isUnsupported ||
                  anyPrefetchActive ||
                  prefetchBusyId !== null ||
                  item.is_downloaded;

                return (
                  <div
                    key={item.feature_id}
                    className={cn(
                      "flex flex-col gap-2.5 rounded-xl border p-3.5 transition-colors sm:flex-row sm:items-center sm:justify-between",
                      isUnsupported
                        ? "border-border/60 bg-muted/30 opacity-65"
                        : item.can_use_immediately
                          ? "border-emerald-500/40 bg-emerald-500/[0.04]"
                          : isThisDownloading
                            ? "border-sky-500/40 bg-sky-500/[0.04]"
                            : "border-border/80 bg-[var(--surface-subtle)]"
                    )}
                  >
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <ModalityIcon modality={item.modality} />
                        <span className="text-sm font-semibold text-foreground">
                          {item.display_name}
                        </span>
                        {item.speed_hint && (
                          <span className="rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">
                            {item.speed_hint}
                          </span>
                        )}
                        <ReadinessBadge item={item} />
                        {item.gen_estimate_label && (
                          <span
                            title={
                              item.upgrade_hint ||
                              (item.benchmark_spec
                                ? `按基准参数（${item.benchmark_spec}）结合当前机器算力与换页倍率预估`
                                : "结合当前机器算力与换页倍率预估")
                            }
                            className={cn(
                              "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium",
                              item.upgrade_recommended
                                ? "border-amber-500/40 bg-amber-500/12 text-amber-800 dark:text-amber-200"
                                : (item.offload_penalty_pct ?? 100) > 105
                                  ? "border-sky-500/35 bg-sky-500/10 text-sky-700 dark:text-sky-300"
                                  : "border-border bg-muted/60 text-muted-foreground"
                            )}
                          >
                            {item.gen_estimate_label}
                          </span>
                        )}
                        {item.is_downloaded && !item.can_use_immediately && (
                          <span className="inline-flex items-center gap-1 text-[11px] text-emerald-700 dark:text-emerald-400">
                            <HardDrive className="size-3" />
                            已下载到本地
                          </span>
                        )}
                      </div>

                      {item.use_case && (
                        <p className="text-xs font-medium text-foreground/85">
                          用处：{item.use_case}
                        </p>
                      )}

                      <p className="text-[11px] text-muted-foreground">
                        {isThisDownloading && livePct !== null
                          ? `正在后台预下载（${livePct}%，不影响当前生成）· 下载后载入约 ${item.estimated_load_seconds}s`
                          : item.headline}
                      </p>

                      {item.upgrade_recommended && item.upgrade_hint && (
                        <p className="text-[11px] text-amber-700 dark:text-amber-300">
                          {item.upgrade_hint}
                        </p>
                      )}

                      {item.evict_summary && !item.can_use_immediately && (
                        <p className="text-[11px] text-amber-700 dark:text-amber-300">
                          切换影响：{item.evict_summary}
                        </p>
                      )}
                    </div>

                    <div className="flex shrink-0 flex-wrap items-center gap-2">
                      {!isUnsupported && !item.is_downloaded && (
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          disabled={prefetchDisabled}
                          onClick={() =>
                            void onPrefetchFeature(item.feature_id)
                          }
                          title={
                            anyPrefetchActive && !isThisDownloading
                              ? "当前已有另一个模型正在预下载，请等待完成后再下载"
                              : "仅下载权重到硬盘缓存，不占显存、不影响当前生成"
                          }
                          className="h-8 gap-1.5 text-xs"
                        >
                          {prefetchBusyId === item.feature_id ||
                          isThisDownloading ? (
                            <Loader2 className="size-3.5 animate-spin" />
                          ) : (
                            <CloudDownload className="size-3.5" />
                          )}
                          <span>
                            {isThisDownloading
                              ? `下载中 ${livePct ?? 0}%`
                              : "提前下载"}
                          </span>
                        </Button>
                      )}

                      {isUnsupported ? (
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          disabled
                          title={item.unsupported_reason ?? "当前设备配置不足，请更换更高配置"}
                          className="h-8 border-amber-500/40 text-xs text-amber-700 dark:text-amber-300"
                        >
                          {item.short_badge || "需换更高配置"}
                        </Button>
                      ) : item.can_use_immediately ? (
                        <Button
                          type="button"
                          size="sm"
                          onClick={() => {
                            onSelectFeatureToUse(item.feature_id);
                            onOpenChange(false);
                          }}
                          className="h-8 gap-1.5 bg-emerald-600 text-xs text-white hover:bg-emerald-700"
                        >
                          <CheckCircle2 className="size-3.5" />
                          <span>立即使用</span>
                          <ArrowRight className="size-3" />
                        </Button>
                      ) : (
                        <Button
                          type="button"
                          size="sm"
                          disabled={
                            isActionBusy || item.readiness === "DRAINING"
                          }
                          onClick={() => {
                            void onSmartLoad(item.feature_id).then((ok) => {
                              if (ok) {
                                onSelectFeatureToUse(item.feature_id);
                              }
                            });
                          }}
                          className="h-8 gap-1.5 text-xs"
                        >
                          {isActionBusy ? (
                            <Loader2 className="size-3.5 animate-spin" />
                          ) : (
                            <Sparkles className="size-3.5" />
                          )}
                          <span>
                            {item.readiness === "LOADING"
                              ? "载入中..."
                              : item.is_downloaded
                                ? `切换使用 (~${item.estimated_load_seconds}s)`
                                : `下载并载入`}
                          </span>
                        </Button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </TabsContent>

          {/* Tab 2: Global External Prompt LLM Config */}
          <TabsContent
            value="llm"
            className="min-h-0 flex-1 overflow-y-auto pr-1"
          >
            <PromptLlmCard
              config={promptLlmConfig}
              onSave={onSavePromptLlm}
            />
          </TabsContent>

          {/* Tab 3: Advanced Resource Budget, Manual Fallbacks & CUDA Acceleration */}
          <TabsContent
            value="advanced"
            className="min-h-0 flex-1 space-y-4 overflow-y-auto pr-1"
          >
            <BudgetPanel
              snapshot={budgetSnapshot}
              liveMemory={liveMemory}
              isLoading={isInitialLoading}
              busyComponentId={busyComponentId}
              dryRunResult={dryRunResult}
              onClearDryRun={onClearDryRun}
              onQualityChange={onQualityChange}
              onSetComponentTier={onSetComponentTier}
            />

            <ModelPoolCard
              features={budgetSnapshot?.features ?? []}
              isLoading={isInitialLoading}
              busyFeatureId={busyFeatureId}
              isMaintenanceBusy={isMaintenanceBusy}
              onSmartLoad={onSmartLoad}
              onLoadFeature={onLoadFeature}
              onUnloadFeature={onUnloadFeature}
              onDryRun={onDryRun}
              onDemoteAllVram={onDemoteAllVram}
              onUnloadAllIdle={onUnloadAllIdle}
            />

            <AccelerationCard
              status={accelStatus}
              onSave={onSaveAccel}
            />

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border/70 bg-[var(--surface-subtle)] px-3.5 py-2.5 text-xs">
              <span className="font-medium text-muted-foreground">
                开发者接口文档（OpenAPI）
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                {[
                  { href: "/docs", label: "Swagger UI" },
                  { href: "/redoc", label: "ReDoc v3" },
                  { href: "/openapi.json", label: "OpenAPI JSON" },
                ].map((doc) => (
                  <a
                    key={doc.href}
                    href={doc.href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex h-7 items-center gap-1 rounded-md border border-border bg-background px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-muted"
                  >
                    {doc.label}
                    <ExternalLink className="size-3 opacity-60" />
                  </a>
                ))}
              </div>
            </div>
          </TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}
