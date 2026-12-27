import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Clock,
  CloudDownload,
  Layers,
  Loader2,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Zap,
} from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";
import { BATCH_COUNT_OPTIONS } from "../constants";
import type {
  FeatureId,
  FeatureReadinessItem,
  FeatureRuntimeInfo,
  PromptEnhanceMode,
  PromptLlmConfigPublic,
} from "../types";

export function TabReadinessPill({ item }: { item?: FeatureReadinessItem }) {
  if (!item) return null;
  if (item.can_use_immediately) {
    return (
      <span className="ml-1 inline-flex items-center rounded-full bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
        立即创作
      </span>
    );
  }
  if (item.readiness === "PREFETCHING") {
    return (
      <span className="ml-1 inline-flex items-center rounded-full bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 dark:text-sky-300">
        {item.short_badge}
      </span>
    );
  }
  if (item.readiness === "SWITCH_FAST") {
    return (
      <span className="ml-1 inline-flex items-center rounded-full bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-300">
        ~{item.estimated_load_seconds}s
      </span>
    );
  }
  return null;
}

export function ModelReadinessBanner({
  feature,
  readiness,
  featureId,
  isBusy,
  anyPrefetchActive,
  prefetchBusyId,
  onSmartLoad,
  onPrefetchFeature,
  onOpenModelsModal,
}: {
  feature: FeatureRuntimeInfo | undefined;
  readiness: FeatureReadinessItem | undefined;
  featureId: FeatureId;
  isBusy: boolean;
  anyPrefetchActive: boolean;
  prefetchBusyId: FeatureId | null;
  onSmartLoad: (featureId: FeatureId) => Promise<boolean>;
  onPrefetchFeature?: (featureId: FeatureId) => Promise<void>;
  onOpenModelsModal?: () => void;
}) {
  if (!feature) return null;

  if (readiness?.supported === false) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/45 bg-amber-500/10 px-3 py-2.5 text-xs text-amber-900 dark:text-amber-200">
        <span className="inline-flex items-start gap-2 font-medium leading-relaxed">
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <span>
            {readiness.unsupported_reason ||
              `${feature.display_name} 暂不支持当前运行环境。`}
          </span>
        </span>
      </div>
    );
  }

  const upgradeAdvisory = readiness?.upgrade_recommended && readiness.upgrade_hint ? (
    <div className="flex items-start gap-2 rounded-lg border border-amber-500/35 bg-amber-500/8 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
      <AlertCircle className="mt-0.5 size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
      <span className="leading-relaxed">{readiness.upgrade_hint}</span>
    </div>
  ) : null;

  if (feature.state === "LOADED_VRAM" || readiness?.can_use_immediately) {
    return (
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-500/35 bg-emerald-500/8 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300">
          <span className="inline-flex items-center gap-1.5 font-medium">
            <Zap className="size-3.5 shrink-0" />
            <span>
              {feature.display_name} · 立即使用（0s，已在显存就绪）
              {readiness?.gen_estimate_label ? ` · ${readiness.gen_estimate_label}` : ""}
            </span>
          </span>
          {onOpenModelsModal && (
            <Button
              type="button"
              size="xs"
              variant="ghost"
              onClick={onOpenModelsModal}
              className="h-6 gap-1 px-2 text-[11px] text-emerald-700 hover:bg-emerald-500/15 dark:text-emerald-300"
            >
              <Layers className="size-3" />
              管理全部模型
            </Button>
          )}
        </div>
        {upgradeAdvisory}
      </div>
    );
  }

  if (feature.state === "LOADING") {
    return (
      <div className="flex items-center justify-between gap-2 rounded-lg border border-primary/30 bg-primary/8 px-3 py-2 text-xs text-primary">
        <span className="inline-flex items-center gap-1.5 font-medium">
          <Loader2 className="size-3.5 shrink-0 animate-spin" />
          {feature.display_name} 正在后台载入，完成后立即可用...
        </span>
      </div>
    );
  }

  if (feature.state === "DRAINING") {
    return (
      <div className="flex items-center justify-between gap-2 rounded-lg border border-destructive/35 bg-destructive/10 px-3 py-2 text-xs text-destructive">
        <span className="inline-flex items-center gap-1.5 font-medium">
          <AlertCircle className="size-3.5 shrink-0" />
          该模型正在等待剩余 {feature.pending_jobs + feature.running_jobs}{" "}
          个作品完成后释放，暂不可提交新任务
        </span>
      </div>
    );
  }

  if (readiness?.readiness === "PREFETCHING") {
    return (
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-500/35 bg-sky-500/8 px-3 py-2 text-xs text-sky-700 dark:text-sky-300">
        <span className="inline-flex items-center gap-1.5 font-medium">
          <CloudDownload className="size-3.5 shrink-0 animate-pulse" />
          <span>{readiness.headline}</span>
        </span>
      </div>
    );
  }

  const isDownloaded = readiness
    ? readiness.is_downloaded
    : feature.state === "LOADED_RAM";
  const estSec = readiness?.estimated_load_seconds ?? 5;
  const headline =
    readiness?.headline ?? `${feature.display_name} 尚未载入，直接提交将自动切换`;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-[var(--surface-subtle)] px-3 py-2 text-xs">
        <span className="inline-flex items-center gap-1.5 text-muted-foreground">
          {isDownloaded ? (
            <Clock className="size-3.5 shrink-0 text-amber-500" />
          ) : (
            <CloudDownload className="size-3.5 shrink-0 text-sky-500" />
          )}
          <span className="text-foreground/90">{headline}</span>
        </span>
        <div className="flex flex-wrap items-center gap-1.5">
          {!isDownloaded && onPrefetchFeature && (
            <Button
              type="button"
              size="xs"
              variant="outline"
              disabled={anyPrefetchActive || prefetchBusyId !== null}
              onClick={() => void onPrefetchFeature(featureId)}
              title={
                anyPrefetchActive
                  ? "当前已有另一个模型正在后台预下载"
                  : "提前下载到硬盘，不占显存、不影响当前生成"
              }
              className="gap-1"
            >
              {prefetchBusyId === featureId ? (
                <Loader2 className="size-3 animate-spin" />
              ) : (
                <CloudDownload className="size-3" />
              )}
              提前下载
            </Button>
          )}
          <Button
            type="button"
            size="xs"
            disabled={isBusy}
            onClick={() => void onSmartLoad(featureId)}
            className="gap-1"
          >
            {isBusy ? (
              <Loader2 className="size-3 animate-spin" />
            ) : (
              <Sparkles className="size-3" />
            )}
            {isDownloaded ? `切换使用 (~${estSec}s)` : "下载并载入"}
          </Button>
        </div>
      </div>
      {upgradeAdvisory}
    </div>
  );
}

export function BatchCountPicker({
  unit,
  value,
  onChange,
}: {
  unit: "条" | "张";
  value: number;
  onChange: (count: number) => void;
}) {
  return (
    <div className="flex items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-2.5 py-1.5 text-xs">
      <span className="text-muted-foreground">一次出片</span>
      <div className="inline-flex items-center gap-1">
        {BATCH_COUNT_OPTIONS.map((count) => (
          <button
            key={count}
            type="button"
            onClick={() => onChange(count)}
            className={cn(
              "h-6 min-w-7 rounded px-1.5 text-[11px] transition-colors",
              value === count
                ? "bg-primary font-semibold text-primary-foreground shadow-2xs"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            )}
          >
            {count}
            {unit}
          </button>
        ))}
      </div>
    </div>
  );
}

export function EnhancePromptAction({
  mode,
  enhancingMode,
  isExternalLlmReady,
  promptLlmConfig,
  onEnhance,
  onOpenSettings,
}: {
  mode: PromptEnhanceMode;
  enhancingMode: PromptEnhanceMode | null;
  isExternalLlmReady: boolean;
  promptLlmConfig?: PromptLlmConfigPublic | null;
  onEnhance: () => void;
  onOpenSettings?: () => void;
}) {
  return (
    <div className="inline-flex items-center gap-0.5">
      <Button
        type="button"
        size="xs"
        variant="ghost"
        disabled={enhancingMode !== null}
        onClick={onEnhance}
        title={
          isExternalLlmReady
            ? `使用外接模型 ${promptLlmConfig?.model || ""} 润色提示词`
            : "未配置外接模型时将使用本地模板补全，点击右侧齿轮配置外接大模型"
        }
        className="h-6 gap-1 px-2 text-[11px] text-amber-600 hover:bg-amber-500/10 hover:text-amber-700 dark:text-amber-400 dark:hover:text-amber-300"
      >
        {enhancingMode === mode ? (
          <Loader2 className="size-3 animate-spin" />
        ) : (
          <Sparkles className="size-3" />
        )}
        <span>一键润色</span>
        {isExternalLlmReady && (
          <span className="size-1.5 rounded-full bg-emerald-500" />
        )}
      </Button>
      {onOpenSettings && (
        <Button
          type="button"
          size="xs"
          variant="ghost"
          onClick={onOpenSettings}
          aria-label="配置外接润色模型"
          title="配置全局外接润色模型（URL / API Key）"
          className="h-6 w-6 px-0 text-muted-foreground hover:text-foreground"
        >
          <Settings className="size-3" />
        </Button>
      )}
    </div>
  );
}

export function AdvancedParamsCollapsible({
  open,
  onOpenChange,
  children,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  children: ReactNode;
}) {
  return (
    <Collapsible open={open} onOpenChange={onOpenChange}>
      <CollapsibleTrigger
        render={
          <button
            type="button"
            className="inline-flex items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground"
          />
        }
      >
        <SlidersHorizontal className="size-3.5" />
        <span>专业微调（默认已优化）</span>
        {open ? (
          <ChevronUp className="size-3.5" />
        ) : (
          <ChevronDown className="size-3.5" />
        )}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2.5 space-y-3 border-t border-border/60 pt-2.5">
        {children}
      </CollapsibleContent>
    </Collapsible>
  );
}
