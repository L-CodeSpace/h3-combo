import {
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  CloudDownload,
  Loader2,
  Zap,
} from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { CATEGORY_LABELS, type ModelCatalogEntry } from "../constants";
import type {
  FeatureCategory,
  FeatureId,
  FeatureReadinessItem,
} from "../types";

interface ModelSelectorPanelProps<T extends FeatureId> {
  models: ReadonlyArray<ModelCatalogEntry<T>>;
  selectedId: T;
  onSelect: (id: T) => void;
  readinessMap: Map<FeatureId, FeatureReadinessItem>;
  anyPrefetchActive: boolean;
  prefetchBusyId: FeatureId | null;
  onPrefetchFeature?: (featureId: FeatureId) => Promise<void>;
  alwaysExpanded?: boolean;
}

function StatusDot({ item }: { item?: FeatureReadinessItem }) {
  if (!item || item.supported === false) {
    return (
      <span
        title={item?.unsupported_reason ?? "需换更高配置"}
        className="size-2 shrink-0 rounded-full bg-amber-500/60"
      />
    );
  }
  if (item.can_use_immediately) {
    return (
      <span
        title="已在显存，0 秒立即使用"
        className="size-2 shrink-0 rounded-full bg-emerald-500 ring-2 ring-emerald-500/25"
      />
    );
  }
  if (item.readiness === "PREFETCHING" || item.readiness === "LOADING") {
    return (
      <span
        title="后台处理中"
        className="size-2 shrink-0 animate-pulse rounded-full bg-sky-500 ring-2 ring-sky-500/25"
      />
    );
  }
  if (item.readiness === "SWITCH_FAST") {
    return (
      <span
        title={`已下载到本地，切换约 ${item.estimated_load_seconds}s`}
        className="size-2 shrink-0 rounded-full bg-amber-500 ring-2 ring-amber-500/25"
      />
    );
  }
  return (
    <span
      title={`尚未下载（约 ${item.missing_download_gb.toFixed(1)} GB）`}
      className="size-2 shrink-0 rounded-full bg-muted-foreground/45"
    />
  );
}

function MiniReadinessTag({ item }: { item?: FeatureReadinessItem }) {
  if (!item) return null;
  if (item.supported === false) {
    return (
      <Badge
        variant="outline"
        className="h-5 border-amber-500/40 bg-amber-500/10 px-1.5 text-[10px] font-medium text-amber-700 dark:text-amber-300"
      >
        {item.short_badge || "需换更高配置"}
      </Badge>
    );
  }
  if (item.can_use_immediately) {
    return (
      <Badge
        variant="outline"
        className="h-5 gap-1 border-emerald-500/40 bg-emerald-500/12 px-1.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300"
      >
        <Zap className="size-2.5" />
        立即使用
      </Badge>
    );
  }
  if (item.readiness === "LOADING" || item.readiness === "PREFETCHING") {
    return (
      <Badge
        variant="outline"
        className="h-5 gap-1 border-sky-500/40 bg-sky-500/12 px-1.5 text-[10px] font-medium text-sky-700 dark:text-sky-300"
      >
        <Loader2 className="size-2.5 animate-spin" />
        {item.short_badge}
      </Badge>
    );
  }
  if (item.readiness === "SWITCH_FAST") {
    return (
      <Badge
        variant="outline"
        className="h-5 gap-1 border-amber-500/40 bg-amber-500/10 px-1.5 text-[10px] font-medium text-amber-700 dark:text-amber-300"
      >
        <Clock className="size-2.5" />
        {item.short_badge}
      </Badge>
    );
  }
  return (
    <Badge
      variant="secondary"
      className="h-5 gap-1 px-1.5 text-[10px] font-normal text-muted-foreground"
    >
      <CloudDownload className="size-2.5" />
      {item.short_badge}
    </Badge>
  );
}

function GenEstimateBadge({ item }: { item?: FeatureReadinessItem }) {
  if (!item?.gen_estimate_label) return null;
  const penalty = item.offload_penalty_pct ?? 100;
  const isUpgrade = Boolean(item.upgrade_recommended);
  const isMildOffload = !isUpgrade && penalty > 105;
  const tooltip =
    item.upgrade_hint ||
    (item.benchmark_spec
      ? `基准参数：${item.benchmark_spec}${penalty > 105 ? `（换页倍率 ${penalty}%，约 ${item.estimated_gen_seconds ?? item.benchmark_base_seconds}s）` : ""}`
      : undefined);

  return (
    <Badge
      variant="outline"
      title={tooltip}
      className={cn(
        "h-5 px-1.5 font-mono text-[10px] font-medium",
        isUpgrade
          ? "border-amber-500/45 bg-amber-500/12 text-amber-800 dark:text-amber-300"
          : isMildOffload
            ? "border-sky-500/35 bg-sky-500/8 text-sky-700 dark:text-sky-300"
            : "border-border/80 bg-muted/40 text-muted-foreground"
      )}
    >
      {item.gen_estimate_label}
    </Badge>
  );
}

export function ModelSelectorPanel<T extends FeatureId>({
  models,
  selectedId,
  onSelect,
  readinessMap,
  anyPrefetchActive,
  prefetchBusyId,
  onPrefetchFeature,
  alwaysExpanded = false,
}: ModelSelectorPanelProps<T>) {
  const [expanded, setExpanded] = useState(alwaysExpanded);

  const selectedModel = models.find((m) => m.id === selectedId) ?? models[0];
  const selectedReadiness = selectedModel
    ? readinessMap.get(selectedModel.id)
    : undefined;

  // 按 category 保持声明顺序分组
  const grouped: Array<{
    category: FeatureCategory;
    items: Array<ModelCatalogEntry<T>>;
  }> = [];
  for (const model of models) {
    const existing = grouped.find((g) => g.category === model.category);
    if (existing) {
      existing.items.push(model);
    } else {
      grouped.push({ category: model.category, items: [model] });
    }
  }

  const quickCategoryEntries = grouped.map((g) => {
    const firstSupported = g.items.find(
      (it) => readinessMap.get(it.id)?.supported !== false
    );
    const allUnsupported =
      g.items.length > 0 &&
      g.items.every((it) => readinessMap.get(it.id)?.supported === false);
    const firstReason = g.items
      .map((it) => readinessMap.get(it.id)?.unsupported_reason)
      .find(Boolean);
    return {
      category: g.category,
      label: CATEGORY_LABELS[g.category].split("（")[0] ?? g.category,
      firstId: firstSupported?.id ?? g.items[0]?.id,
      active: g.items.some((it) => it.id === selectedId),
      disabled: allUnsupported,
      disabledReason: firstReason ?? "需换更高配置",
    };
  });

  const showList = alwaysExpanded || expanded;

  return (
    <div className="space-y-2">
      {/* 快捷场景切换条（多分组时展示，1 键直达 通用生成 / 精准控镜 / 多参考编辑 / 换角重拍） */}
      {grouped.length > 1 && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {quickCategoryEntries.map((cat) => (
              <button
                key={cat.category}
                type="button"
                disabled={cat.disabled}
                title={cat.disabled ? cat.disabledReason : undefined}
                onClick={() => {
                  if (cat.disabled) return;
                  if (cat.firstId && !cat.active) {
                    onSelect(cat.firstId);
                  }
                  setExpanded(true);
                }}
                className={cn(
                  "rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors",
                  cat.disabled
                    ? "cursor-not-allowed border-border/60 bg-muted/40 text-muted-foreground/60"
                    : cat.active
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border bg-background text-muted-foreground hover:border-primary/40 hover:text-foreground"
                )}
              >
                {cat.label}
                {cat.disabled ? "（需更高配置）" : ""}
              </button>
            ))}
          </div>

          {!alwaysExpanded && (
            <button
              type="button"
              onClick={() => setExpanded((prev) => !prev)}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-primary hover:underline"
            >
              <span>
                {expanded ? "收起模型列表" : `展开全部 ${models.length} 款模型`}
              </span>
              {expanded ? (
                <ChevronUp className="size-3.5" />
              ) : (
                <ChevronDown className="size-3.5" />
              )}
            </button>
          )}
        </div>
      )}

      {/* 折叠态：当前选中模型一栏通览（左：名称+状态 ｜ 右：清晰人话用处） */}
      {!showList && selectedModel && (
        <button
          type="button"
          onClick={() => setExpanded(true)}
          className="flex w-full flex-col gap-1.5 rounded-xl border border-primary/35 bg-primary/[0.03] px-3.5 py-2.5 text-left transition-colors hover:border-primary/60 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <StatusDot item={selectedReadiness} />
            <span className="text-xs font-semibold text-foreground sm:text-sm">
              {selectedModel.name}
            </span>
            <Badge
              variant="secondary"
              className="h-5 px-1.5 text-[10px] font-normal"
            >
              {selectedReadiness?.speed_hint || selectedModel.speedHint}
            </Badge>
            <GenEstimateBadge item={selectedReadiness} />
            <MiniReadinessTag item={selectedReadiness} />
          </div>

          <div className="flex items-center justify-between gap-2 sm:justify-end">
            <span className="text-xs text-muted-foreground">
              {selectedReadiness?.use_case || selectedModel.useCase}
            </span>
            <ChevronDown className="size-4 shrink-0 text-muted-foreground" />
          </div>
        </button>
      )}

      {/* 展开态：完整分组模型清单，每个模型右侧清晰标注用处 */}
      {showList && (
        <div className="space-y-3 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-2.5">
          {grouped.map((group) => (
            <div key={group.category} className="space-y-1.5">
              {grouped.length > 1 && (
                <div className="px-1.5 text-[11px] font-semibold text-muted-foreground">
                  {CATEGORY_LABELS[group.category]}
                </div>
              )}

              <div className="space-y-1">
                {group.items.map((model) => {
                  const isSelected = model.id === selectedId;
                  const rItem = readinessMap.get(model.id);
                  const isUnsupported = rItem?.supported === false;
                  const useCaseText = isUnsupported
                    ? (rItem?.unsupported_reason ?? "当前设备配置不足，请更换更高配置设备")
                    : rItem?.use_case || model.useCase;
                  const speedText = rItem?.speed_hint || model.speedHint;
                  const canPrefetch =
                    !isUnsupported &&
                    Boolean(onPrefetchFeature) &&
                    rItem !== undefined &&
                    !rItem.is_downloaded &&
                    rItem.readiness !== "PREFETCHING" &&
                    rItem.readiness !== "LOADING";

                  return (
                    <div
                      key={model.id}
                      role="radio"
                      aria-checked={isSelected}
                      aria-disabled={isUnsupported}
                      tabIndex={isUnsupported ? -1 : 0}
                      title={
                        isUnsupported
                          ? (rItem?.unsupported_reason ?? "当前设备配置不足")
                          : undefined
                      }
                      onClick={() => {
                        if (isUnsupported) return;
                        onSelect(model.id);
                        if (!alwaysExpanded) {
                          setExpanded(false);
                        }
                      }}
                      onKeyDown={(evt) => {
                        if (isUnsupported) return;
                        if (evt.key === "Enter" || evt.key === " ") {
                          evt.preventDefault();
                          onSelect(model.id);
                          if (!alwaysExpanded) {
                            setExpanded(false);
                          }
                        }
                      }}
                      className={cn(
                        "group flex flex-col gap-1.5 rounded-lg border px-3 py-2 transition-all sm:flex-row sm:items-center sm:justify-between",
                        isUnsupported
                          ? "cursor-not-allowed border-transparent bg-muted/35 opacity-60"
                          : isSelected
                            ? "cursor-pointer border-primary bg-background shadow-2xs ring-1 ring-primary/25"
                            : "cursor-pointer border-transparent bg-background/60 hover:border-border hover:bg-background"
                      )}
                    >
                      {/* 左侧：单选态 + 状态灯 + 模型名 + 速度徽章 */}
                      <div className="flex min-w-0 shrink-0 flex-wrap items-center gap-2">
                        <span
                          className={cn(
                            "flex size-4 shrink-0 items-center justify-center rounded-full border transition-colors",
                            isSelected
                              ? "border-primary bg-primary text-primary-foreground"
                              : "border-muted-foreground/40 bg-background"
                          )}
                        >
                          {isSelected && <Check className="size-2.5 stroke-[3]" />}
                        </span>
                        <StatusDot item={rItem} />
                        <span
                          className={cn(
                            "text-xs font-medium",
                            isSelected ? "font-semibold text-foreground" : "text-foreground/90"
                          )}
                        >
                          {model.name}
                        </span>
                        <span className="rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">
                          {speedText}
                        </span>
                        <GenEstimateBadge item={rItem} />
                        <MiniReadinessTag item={rItem} />
                      </div>

                      {/* 右侧：醒目清晰的一句话用处 + 可选提前下载 */}
                      <div className="flex min-w-0 flex-1 items-center justify-between gap-2 pl-6 sm:justify-end sm:pl-4">
                        <span className="text-xs leading-snug text-muted-foreground sm:text-right">
                          {useCaseText}
                        </span>

                        {canPrefetch && onPrefetchFeature && (
                          <Button
                            type="button"
                            size="xs"
                            variant="ghost"
                            disabled={
                              anyPrefetchActive || prefetchBusyId !== null
                            }
                            onClick={(evt) => {
                              evt.stopPropagation();
                              void onPrefetchFeature(model.id);
                            }}
                            title={
                              anyPrefetchActive
                                ? "已有另一个模型正在后台预下载"
                                : "提前后台下载到硬盘，不占显存、不影响当前生成"
                            }
                            className="h-6 shrink-0 gap-1 px-2 text-[11px] text-sky-700 hover:bg-sky-500/12 dark:text-sky-300"
                          >
                            {prefetchBusyId === model.id ? (
                              <Loader2 className="size-3 animate-spin" />
                            ) : (
                              <CloudDownload className="size-3" />
                            )}
                            <span className="hidden md:inline">预下载</span>
                          </Button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
