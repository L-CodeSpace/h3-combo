import {
  CloudDownload,
  Cpu,
  Film,
  HardDrive,
  Image as ImageIcon,
  Layers,
  MemoryStick,
  RefreshCw,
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
  LiveMemoryTelemetry,
  ModelResidencyItem,
  ModelResidencyResponse,
  ResidencyTier,
} from "../types";

interface ModelResidencyBarProps {
  residency: ModelResidencyResponse | null;
  memory?: LiveMemoryTelemetry | null;
  isRefreshing?: boolean;
  onRefresh?: () => void;
  onSelectModel: (item: ModelResidencyItem) => void;
}

function tierCardStyle(tier: ResidencyTier): string {
  switch (tier) {
    case "vram":
      return "border-emerald-500/55 bg-emerald-500/10 hover:bg-emerald-500/16 ring-1 ring-emerald-500/20";
    case "ram":
      return "border-sky-500/45 bg-sky-500/10 hover:bg-sky-500/16";
    case "hybrid":
      return "border-amber-500/45 bg-amber-500/8 hover:bg-amber-500/14";
    case "disk":
      return "border-border/80 bg-background/80 hover:border-border hover:bg-muted/50";
    case "not_downloaded":
      return "border-dashed border-border/70 bg-muted/20 opacity-80 hover:opacity-100 hover:bg-muted/40";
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
      return <Zap className="size-3 shrink-0 fill-current text-emerald-600 dark:text-emerald-400" />;
    case "ram":
      return <MemoryStick className="size-3 shrink-0 text-sky-600 dark:text-sky-400" />;
    case "hybrid":
      return <Layers className="size-3 shrink-0 text-amber-600 dark:text-amber-400" />;
    case "disk":
      return <HardDrive className="size-3 shrink-0 text-muted-foreground" />;
    case "not_downloaded":
      return <CloudDownload className="size-3 shrink-0 text-muted-foreground" />;
  }
}

export function ModelResidencyBar({
  residency,
  memory,
  isRefreshing = false,
  onRefresh,
  onSelectModel,
}: ModelResidencyBarProps) {
  if (!residency || residency.models.length === 0) {
    return null;
  }

  return (
    <section
      aria-label="模型驻留与快速切换"
      className="rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3 shadow-2xs"
    >
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-foreground">
            <Cpu className="size-3.5 text-primary" />
            模型待机分布
          </span>
          <span className="text-[11px] text-muted-foreground">
            按 显存 → 内存 → 内存+硬盘 → 硬盘 排序 · 点击直接切换使用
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
          {memory && (
            <span className="rounded-full border border-border/70 bg-background/80 px-2 py-0.5 font-mono text-[10.5px]">
              内存可用 {memory.ram_available_gb.toFixed(1)} GB
            </span>
          )}
          {onRefresh && (
            <Button
              type="button"
              size="icon-xs"
              variant="ghost"
              disabled={isRefreshing}
              onClick={onRefresh}
              aria-label="刷新模型内存分布"
              title="刷新显存与内存 Page Cache 分布"
            >
              <RefreshCw
                className={cn("size-3", isRefreshing && "animate-spin")}
              />
            </Button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-7">
        {residency.models.map((item) => {
          const isImage = item.category === "image";
          const ramWidth =
            item.tier === "vram"
              ? 0
              : Math.min(100, Math.max(0, item.ram_cached_pct));
          const diskWidth =
            item.tier === "vram"
              ? 0
              : Math.min(100 - ramWidth, Math.max(0, item.disk_only_pct));

          return (
            <Tooltip key={item.id}>
              <TooltipTrigger
                render={
                  <button
                    type="button"
                    onClick={() => onSelectModel(item)}
                    className={cn(
                      "group flex flex-col justify-between gap-1.5 rounded-lg border p-2 text-left transition-all focus-visible:outline-2 focus-visible:outline-ring",
                      tierCardStyle(item.tier)
                    )}
                  />
                }
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="inline-flex min-w-0 items-center gap-1 text-[11.5px] font-semibold text-foreground">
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

                <div className="flex items-center justify-between gap-1 font-mono text-[10px] text-muted-foreground tabular-nums">
                  <span
                    className={cn(
                      "font-medium",
                      item.tier === "vram"
                        ? "text-emerald-700 dark:text-emerald-300"
                        : item.tier === "ram"
                          ? "text-sky-700 dark:text-sky-300"
                          : item.tier === "hybrid"
                            ? "text-amber-800 dark:text-amber-300"
                            : "text-muted-foreground"
                    )}
                  >
                    切换 {item.switch_label}
                  </span>
                  <span className="text-[9.5px] opacity-75">
                    {item.total_gib.toFixed(0)}G
                  </span>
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
                {item.components.length > 0 && !item.is_resident_vram && (
                  <div className="space-y-0.5 border-t border-border/40 pt-1 text-[10px] opacity-85 tabular-nums">
                    {item.components.slice(0, 5).map((comp) => (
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
          );
        })}
      </div>
    </section>
  );
}
