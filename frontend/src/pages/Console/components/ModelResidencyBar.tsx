import {
  CloudDownload,
  Cpu,
  Download,
  Film,
  HardDrive,
  Image as ImageIcon,
  Layers,
  Loader2,
  MemoryStick,
  RefreshCw,
  X,
  Zap,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type {
  HardwareProfile,
  LiveMemoryTelemetry,
  ModelResidencyItem,
  ModelResidencyResponse,
  ResidencyTier,
} from "../types";

interface ModelResidencyBarProps {
  residency: ModelResidencyResponse | null;
  memory?: LiveMemoryTelemetry | null;
  hardware?: HardwareProfile | null;
  isGpuBusy?: boolean;
  isRefreshing?: boolean;
  onRefresh?: () => void;
  onSelectModel: (item: ModelResidencyItem) => void;
  onPrewarmModel?: (modelId: string, shortLabel: string) => void;
  onCancelPrewarm?: () => void;
  onEvictParkedModel?: (modelId: string, shortLabel: string) => void;
}

function tierCardStyle(tier: ResidencyTier): string {
  switch (tier) {
    case "vram":
      return "border-emerald-500/55 bg-emerald-500/10 ring-1 ring-emerald-500/20";
    case "ram":
      return "border-sky-500/45 bg-sky-500/10";
    case "hybrid":
      return "border-amber-500/45 bg-amber-500/8";
    case "disk":
      return "border-border/80 bg-background/80";
    case "not_downloaded":
      return "border-dashed border-border/70 bg-muted/20 opacity-85";
  }
}

function tierBadgeStyle(tier: ResidencyTier): string {
  switch (tier) {
    case "vram":
      return "bg-emerald-500/20 text-emerald-700 dark:text-emerald-300";
    case "ram":
      return "bg-sky-500/20 text-sky-700 dark:text-sky-300";
    case "hybrid":
      return "bg-amber-500/20 text-amber-800 dark:text-amber-300";
    case "disk":
      return "bg-muted text-muted-foreground";
    case "not_downloaded":
      return "bg-muted/70 text-muted-foreground";
  }
}

function TierIcon({ tier }: { tier: ResidencyTier }) {
  switch (tier) {
    case "vram":
      return (
        <Zap className="size-3 shrink-0 fill-current text-emerald-600 dark:text-emerald-400" />
      );
    case "ram":
      return (
        <MemoryStick className="size-3 shrink-0 text-sky-600 dark:text-sky-400" />
      );
    case "hybrid":
      return (
        <Layers className="size-3 shrink-0 text-amber-600 dark:text-amber-400" />
      );
    case "disk":
      return <HardDrive className="size-3 shrink-0 text-muted-foreground" />;
    case "not_downloaded":
      return (
        <CloudDownload className="size-3 shrink-0 text-muted-foreground" />
      );
  }
}

export function ModelResidencyBar({
  residency,
  memory,
  hardware,
  isGpuBusy = false,
  isRefreshing = false,
  onRefresh,
  onSelectModel,
  onPrewarmModel,
  onCancelPrewarm,
  onEvictParkedModel,
}: ModelResidencyBarProps) {
  const models = residency?.models ?? [];
  if (!residency || models.length === 0) {
    return null;
  }

  const prewarm = residency.prewarm;
  const parkedPoolCount = residency.parked_pool_count ?? 0;
  const parkedPoolRamGb = residency.parked_pool_ram_gib ?? 0;
  const totalRamGb =
    memory?.ram_total_gb && memory.ram_total_gb > 0
      ? memory.ram_total_gb
      : (hardware?.total_ram_gb ?? 0);
  const usedRamGb = memory?.ram_used_gb ?? 0;
  const cachedRamGb = memory?.ram_cached_gb ?? 0;
  const availRamGb =
    memory?.ram_available_gb && memory.ram_available_gb > 0
      ? memory.ram_available_gb
      : Math.max(0, totalRamGb - usedRamGb);
  const freeRamGb =
    typeof memory?.ram_free_gb === "number" && memory.ram_free_gb >= 0
      ? memory.ram_free_gb
      : Math.max(0, totalRamGb - usedRamGb - cachedRamGb);

  // 去重后的真实模型权重页缓存（与 Linux 其他可回收系统缓存区分，避免满条深蓝误导）
  const rawModelsRamGb = residency.models_ram_cached_gib ?? 0;
  const modelsRamGb = Math.min(cachedRamGb, Math.max(0, rawModelsRamGb));
  const otherCacheGb = Math.max(0, cachedRamGb - modelsRamGb);

  const usedPct =
    totalRamGb > 0 ? Math.min(100, (usedRamGb / totalRamGb) * 100) : 0;
  const modelsCachePct =
    totalRamGb > 0
      ? Math.min(100 - usedPct, (modelsRamGb / totalRamGb) * 100)
      : 0;
  const otherCachePct =
    totalRamGb > 0
      ? Math.min(
          100 - usedPct - modelsCachePct,
          (otherCacheGb / totalRamGb) * 100
        )
      : 0;
  const safePrewarmHeadroomGb = Math.max(0, availRamGb - 8.0);

  return (
    <section
      aria-label="模型驻留与内存预载"
      className="space-y-2.5 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3 shadow-2xs"
    >
      {/* 顶栏：标题 + 图例 + 刷新 */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-foreground">
            <Cpu className="size-3.5 text-primary" />
            模型待机分布与内存预载
          </span>
          <span className="text-[11px] text-muted-foreground">
            按 显存 → 内存 → 内存+硬盘 → 硬盘 排序 · 点击卡片切换使用，GPU 空闲时点「预载」可热停泊到内存约 3.5s 秒切
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground tabular-nums">
          <span className="hidden items-center gap-2.5 sm:inline-flex">
            <span className="inline-flex items-center gap-1">
              <span className="size-2 rounded-full bg-emerald-500" />
              显存
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="size-2 rounded-full bg-sky-500" />
              内存
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="size-2 rounded-full bg-amber-500" />
              内存+硬盘
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="size-2 rounded-full bg-slate-400 dark:bg-slate-600" />
              硬盘
            </span>
          </span>
          {onRefresh && (
            <Button
              type="button"
              size="icon-xs"
              variant="ghost"
              disabled={isRefreshing}
              onClick={onRefresh}
              aria-label="刷新模型内存分布"
              title="刷新显存与系统内存容量"
            >
              <RefreshCw
                className={cn("size-3", isRefreshing && "animate-spin")}
              />
            </Button>
          )}
        </div>
      </div>

      {/* 系统内存容量可视条（主指标对齐 Colab：进程已用 / 总内存，并区分模型缓存与可回收系统缓存） */}
      {totalRamGb > 0 && memory && (
        <Tooltip>
          <TooltipTrigger
            render={
              <div className="flex flex-col gap-1.5 rounded-lg border border-border/70 bg-background/80 px-2.5 py-2 sm:flex-row sm:items-center sm:justify-between" />
            }
          >
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] tabular-nums">
              <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
                <MemoryStick className="size-3.5 text-slate-600 dark:text-slate-300" />
                内存已用 {usedRamGb.toFixed(1)} / {totalRamGb.toFixed(1)} GB
                {parkedPoolCount > 0 && (
                  <span className="rounded bg-sky-500/15 px-1.5 py-[1px] text-[10px] font-medium text-sky-700 dark:text-sky-300">
                    热停泊 {parkedPoolCount} 个 ≈ {parkedPoolRamGb.toFixed(0)}G
                  </span>
                )}
              </span>
              <span className="inline-flex items-center gap-1 text-sky-700 dark:text-sky-300">
                <span className="size-2 rounded-xs bg-sky-500" />
                模型缓存 {modelsRamGb.toFixed(1)} GB
              </span>
              <span className="inline-flex items-center gap-1 text-muted-foreground">
                <span className="size-2 rounded-xs border border-sky-500/30 bg-sky-500/18" />
                系统缓存 {otherCacheGb.toFixed(1)} GB
                <span className="text-[10px] opacity-75">（可回收）</span>
              </span>
              <span className="font-mono text-[10.5px] font-medium text-emerald-700 dark:text-emerald-300">
                可用 {availRamGb.toFixed(1)} GB
              </span>
            </div>

            <div className="flex h-2 w-full shrink-0 overflow-hidden rounded-full bg-muted sm:w-52">
              {usedPct > 0 && (
                <div
                  className="h-full bg-slate-600/85 dark:bg-slate-400/85 transition-all duration-300"
                  style={{ width: `${usedPct}%` }}
                />
              )}
              {modelsCachePct > 0 && (
                <div
                  className="h-full bg-sky-500 transition-all duration-300"
                  style={{ width: `${modelsCachePct}%` }}
                />
              )}
              {otherCachePct > 0 && (
                <div
                  className="h-full bg-sky-500/18 dark:bg-sky-400/20 transition-all duration-300"
                  style={{ width: `${otherCachePct}%` }}
                />
              )}
            </div>
          </TooltipTrigger>
          <TooltipContent side="bottom" className="max-w-sm space-y-1 text-xs">
            <p className="font-medium">
              宿主机内存：已用 {usedRamGb.toFixed(1)} / {totalRamGb.toFixed(1)}{" "}
              GB（与 Colab「系统 RAM」口径一致）
            </p>
            <p className="opacity-90">
              深灰为进程实际占用；蓝色为已热缓的 H3/Ideogram 权重页缓存（去重共{" "}
              {modelsRamGb.toFixed(1)} GB）；淡蓝为 Linux 系统文件缓存（
              {otherCacheGb.toFixed(1)} GB）与纯空闲（{freeRamGb.toFixed(1)}{" "}
              GB），缺内存时内核毫秒级自动回收，不会 OOM。当前可用{" "}
              {availRamGb.toFixed(1)} GB（留 8 GB 安全余量，可手动预载约{" "}
              {safePrewarmHeadroomGb.toFixed(1)} GB）。
            </p>
          </TooltipContent>
        </Tooltip>
      )}

      {/* 后台内存预载实时进度条 */}
      {prewarm?.active && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-500/40 bg-sky-500/10 px-2.5 py-1.5 text-[11px] text-sky-900 dark:text-sky-200">
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
            <Loader2 className="size-3.5 shrink-0 animate-spin text-sky-600 dark:text-sky-400" />
            <span className="font-medium">
              正在后台预载 {prewarm.model_label ?? prewarm.model_id ?? "模型"} 到内存
            </span>
            {(prewarm.bytes_total ?? 0) > 0 && (
              <span className="font-mono text-[10.5px] tabular-nums">
                {((prewarm.bytes_done ?? 0) / 2 ** 30).toFixed(2)} /{" "}
                {((prewarm.bytes_total ?? 0) / 2 ** 30).toFixed(2)} GiB
                {prewarm.progress != null
                  ? ` (${Math.round(prewarm.progress * 100)}%)`
                  : ""}
              </span>
            )}
            {prewarm.speed_mib_s != null && prewarm.speed_mib_s > 0 && (
              <span className="font-mono text-[10.5px] opacity-85 tabular-nums">
                {prewarm.speed_mib_s.toFixed(0)} MB/s
              </span>
            )}
            {prewarm.current_file && (
              <span className="hidden max-w-[200px] truncate font-mono text-[10px] opacity-75 md:inline">
                {prewarm.current_file}
              </span>
            )}
          </div>
          {onCancelPrewarm && (
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={onCancelPrewarm}
              className="h-6 gap-1 border-sky-500/40 bg-background/80 px-2 text-[10.5px]"
            >
              <X className="size-3" />
              取消预载
            </Button>
          )}
          <div className="h-1 w-full overflow-hidden rounded-full bg-sky-500/20">
            <div
              className="h-full bg-sky-500 transition-all duration-300"
              style={{
                width: `${Math.max(4, Math.round((prewarm.progress ?? 0) * 100))}%`,
              }}
            />
          </div>
        </div>
      )}

      {/* 按显存 → 内存(热停泊/DiT页缓存) → 内存+硬盘 → 硬盘 → 未下载排序的模型列表（2×4 清晰布局） */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {models.map((item) => {
          const isImage = item.category === "image";
          const isPrewarmingThis = Boolean(
            prewarm?.active && prewarm.model_id === item.id
          );
          const ramWidth =
            item.tier === "vram"
              ? 0
              : Math.min(100, Math.max(0, item.ram_cached_pct));
          const diskWidth =
            item.tier === "vram"
              ? 0
              : Math.min(100 - ramWidth, Math.max(0, item.disk_only_pct));

          return (
            <div
              key={item.id}
              className={cn(
                "flex flex-col justify-between gap-1.5 rounded-lg border p-2 transition-all",
                tierCardStyle(item.tier),
                isPrewarmingThis && "ring-1 ring-sky-500/60"
              )}
            >
              <Tooltip>
                <TooltipTrigger
                  render={
                    <button
                      type="button"
                      onClick={() => onSelectModel(item)}
                      className="group flex flex-col gap-1.5 text-left focus-visible:outline-2 focus-visible:outline-ring"
                    />
                  }
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="inline-flex min-w-0 items-center gap-1 text-[11.5px] font-semibold text-foreground group-hover:text-primary">
                      {isImage ? (
                        <ImageIcon className="size-3 shrink-0 text-primary/80" />
                      ) : (
                        <Film className="size-3 shrink-0 text-primary/80" />
                      )}
                      <span className="truncate">{item.short_label}</span>
                    </span>
                    <TierIcon tier={item.tier} />
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-1">
                      <span
                        className={cn(
                          "inline-flex max-w-full truncate rounded px-1.5 py-[1px] text-[10px] font-medium tabular-nums",
                          tierBadgeStyle(item.tier)
                        )}
                      >
                        {item.state_label}
                      </span>
                    </div>

                    {/* 显存 / 内存 + 硬盘占比微进度条 */}
                    <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-muted/90">
                      {item.tier === "vram" ? (
                        <div className="h-full w-full bg-emerald-500" />
                      ) : item.tier === "not_downloaded" ? (
                        <div
                          className="h-full bg-sky-500/50"
                          style={{ width: `${ramWidth}%` }}
                        />
                      ) : (
                        <>
                          {ramWidth > 0 && (
                            <div
                              className="h-full bg-sky-500 transition-all"
                              style={{ width: `${ramWidth}%` }}
                            />
                          )}
                          {diskWidth > 0 && (
                            <div
                              className="h-full bg-slate-400/75 dark:bg-slate-600/80 transition-all"
                              style={{ width: `${diskWidth}%` }}
                            />
                          )}
                        </>
                      )}
                    </div>
                  </div>
                </TooltipTrigger>

                <TooltipContent side="bottom" className="max-w-xs space-y-1.5">
                  <div className="font-medium">
                    {item.name} · {item.state_label}
                  </div>
                  <div className="text-[11px] opacity-85">
                    {item.detail_label}
                  </div>
                  <div className="font-mono text-[10.5px] opacity-90 tabular-nums">
                    {item.is_resident_vram
                      ? "当前驻留 GPU 显存，点击立即 0s 复用"
                      : item.is_parked_ram
                        ? `完整权重热停泊在主机内存，恢复约 ${Math.round(item.estimated_switch_seconds)}s`
                        : `内存 ${item.ram_cached_gib.toFixed(1)} GiB (${item.ram_cached_pct.toFixed(0)}%) · 硬盘 ${item.disk_only_gib.toFixed(1)} GiB (${item.disk_only_pct.toFixed(0)}%)${item.missing_gib > 0.01 ? ` · 缺 ${item.missing_gib.toFixed(1)} GiB` : ""}`}
                  </div>
                  {(item.components?.length ?? 0) > 0 && !item.is_resident_vram && (
                    <div className="space-y-0.5 border-t border-border/40 pt-1 text-[10px] opacity-85 tabular-nums">
                      {(item.components ?? []).slice(0, 5).map((comp) => (
                        <div
                          key={comp.name}
                          className="flex items-center justify-between gap-3"
                        >
                          <span className="truncate">
                            {comp.role} ({comp.size_gib.toFixed(1)}G)
                          </span>
                          <span className="shrink-0 font-mono">
                            {!comp.cached_on_disk
                              ? "未下载"
                              : comp.ram_pct >= 5
                                ? `内存 ${comp.ram_pct.toFixed(0)}%`
                                : "硬盘"}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </TooltipContent>
              </Tooltip>

              <div className="flex items-center justify-between gap-1 border-t border-border/40 pt-1 font-mono text-[10px] text-muted-foreground tabular-nums">
                <span
                  className={cn(
                    "truncate font-medium",
                    item.tier === "vram"
                      ? "text-emerald-700 dark:text-emerald-300"
                      : item.tier === "ram"
                        ? "text-sky-700 dark:text-sky-300"
                        : item.tier === "hybrid"
                          ? "text-amber-800 dark:text-amber-300"
                          : "text-muted-foreground"
                  )}
                >
                  {item.switch_label}
                </span>

                {isPrewarmingThis ? (
                  <span className="inline-flex shrink-0 items-center gap-0.5 text-[10px] font-medium text-sky-600 dark:text-sky-400">
                    <Loader2 className="size-2.5 animate-spin" />
                    {prewarm?.progress != null
                      ? `${Math.round(prewarm.progress * 100)}%`
                      : "载入中"}
                  </span>
                ) : item.can_evict && onEvictParkedModel ? (
                  <button
                    type="button"
                    onClick={() => onEvictParkedModel(item.id, item.short_label)}
                    title={`释放 ${item.short_label} 在热停泊池中占用的主机内存（约 ${(item.parked_ram_gib ?? 20).toFixed(0)} GiB）`}
                    className="inline-flex shrink-0 items-center gap-0.5 rounded border border-border/70 bg-background/80 px-1.5 py-[1px] font-sans text-[10px] font-medium text-muted-foreground transition-colors hover:border-destructive/40 hover:text-destructive"
                  >
                    <X className="size-2.5" />
                    卸载
                  </button>
                ) : item.can_prewarm && onPrewarmModel ? (
                  <button
                    type="button"
                    disabled={isGpuBusy}
                    onClick={() => onPrewarmModel(item.id, item.short_label)}
                    title={
                      isGpuBusy
                        ? "GPU 正在执行任务，请等待队列空闲后再预载热停泊到内存"
                        : `GPU 空闲：将 ${item.short_label} 热停泊入主机内存池（完成后约 3.5～6s 秒切）`
                    }
                    className="inline-flex shrink-0 items-center gap-0.5 rounded border border-sky-500/35 bg-sky-500/10 px-1.5 py-[1px] font-sans text-[10px] font-medium text-sky-700 transition-colors hover:bg-sky-500/20 disabled:cursor-not-allowed disabled:opacity-45 dark:text-sky-300"
                  >
                    <Download className="size-2.5" />
                    预载
                  </button>
                ) : (
                  <span className="shrink-0 text-[9.5px] opacity-70">
                    {item.total_gib.toFixed(0)}G
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
