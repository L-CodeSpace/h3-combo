import {
  ArrowUpCircle,
  CloudDownload,
  Cpu,
  ListOrdered,
  Monitor,
  Moon,
  RefreshCw,
  Settings,
  Sparkles,
  Sun,
  Terminal,
  Zap,
} from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { ThemeMode } from "@/hooks/useTheme";
import { cn } from "@/lib/utils";
import type {
  PromptLlmConfigPublic,
  ResidentModelInfo,
  SystemStatusResponse,
} from "../types";
import {
  formatQueueSeconds,
  QueueDrawerModal,
} from "./QueueDrawerModal";

export type ConsoleViewMode = "studio" | "logs";

interface ConsoleHeaderProps {
  systemStatus: SystemStatusResponse | null;
  promptLlmConfig: PromptLlmConfigPublic | null;
  activeView: ConsoleViewMode;
  onViewChange: (view: ConsoleViewMode) => void;
  isRefreshing: boolean;
  onRefresh: () => void;
  onOpenWeightsDialog: () => void;
  onOpenLlmDialog: () => void;
  onOpenUpdateDialog: () => void;
  hasAdminSecret?: boolean;
  onUseResidentModel?: (model: ResidentModelInfo) => void;
  theme: ThemeMode;
  onThemeChange: (mode: ThemeMode) => void;
}

const THEME_OPTIONS: ReadonlyArray<{
  mode: ThemeMode;
  label: string;
  icon: typeof Monitor;
}> = [
  { mode: "system", label: "跟随系统", icon: Monitor },
  { mode: "light", label: "亮色", icon: Sun },
  { mode: "dark", label: "暗色", icon: Moon },
];

export function ConsoleHeader({
  systemStatus,
  promptLlmConfig,
  activeView,
  onViewChange,
  isRefreshing,
  onRefresh,
  onOpenWeightsDialog,
  onOpenLlmDialog,
  onOpenUpdateDialog,
  hasAdminSecret = false,
  onUseResidentModel,
  theme,
  onThemeChange,
}: ConsoleHeaderProps) {
  const [queueModalOpen, setQueueModalOpen] = useState(false);
  const queue = systemStatus?.queue;
  const hw = systemStatus?.hardware;
  const mem = systemStatus?.memory;
  const llmReady = Boolean(
    promptLlmConfig?.configured && promptLlmConfig.enabled
  );
  const hasActiveQueue = Boolean(
    queue && (queue.total_queued > 0 || queue.running_feature !== null)
  );

  return (
    <header className="sticky top-0 z-30 border-b border-border/80 bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1160px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex flex-wrap items-center gap-2.5 sm:gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-primary to-sky-500 text-primary-foreground shadow-xs">
              <Sparkles className="size-4" />
            </div>
            <div className="flex flex-col">
              <h1 className="text-sm font-semibold tracking-tight sm:text-base">
                H3-Combo · Tela 创作台
              </h1>
              <p className="hidden text-[11px] text-muted-foreground sm:block">
                π-H3 1.5 · Wan 2.2 · FLUX 3 · Qwen 2.1 · Krea 2 · Ideogram 4.6
              </p>
            </div>
          </div>

          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            {hw && (
              <Badge
                variant="outline"
                className={cn(
                  "h-7 gap-1.5 rounded-full px-2.5 text-[11px] font-medium tabular-nums",
                  queue?.tela_resident
                    ? "border-emerald-500/45 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                    : "border-border bg-muted/50 text-foreground"
                )}
              >
                <Cpu className="size-3.5" />
                <span>
                  {hw.device_name}
                  {hw.cuda_available && mem
                    ? ` · ${mem.vram_allocated_gb.toFixed(1)}/${hw.total_vram_gb.toFixed(0)} GB`
                    : " · 仿真"}
                </span>
                {queue?.tela_resident && !queue.resident_model && (
                  <span className="rounded-full bg-emerald-500/20 px-1.5 text-[10px]">
                    {queue.tela_parked ? "热停泊" : "已驻留"}
                  </span>
                )}
              </Badge>
            )}

            {queue?.resident_model && (
              <Tooltip>
                <TooltipTrigger
                  render={
                    <button
                      type="button"
                      onClick={() =>
                        onUseResidentModel?.(queue.resident_model!)
                      }
                      className={cn(
                        "inline-flex h-7 items-center gap-1.5 rounded-full border px-2.5 text-[11px] font-medium transition-all hover:shadow-2xs focus-visible:outline-2 focus-visible:outline-ring",
                        queue.tela_parked
                          ? "border-sky-500/45 bg-sky-500/12 text-sky-700 hover:bg-sky-500/20 dark:text-sky-300"
                          : "border-emerald-500/50 bg-emerald-500/12 text-emerald-700 hover:bg-emerald-500/22 dark:text-emerald-300"
                      )}
                    />
                  }
                >
                  <Zap className="size-3 shrink-0 fill-current" />
                  <span className="whitespace-nowrap">
                    {queue.tela_parked ? "热停泊" : "显存中"}:{" "}
                    {queue.resident_model.short_label}
                  </span>
                  <span className="hidden rounded-full bg-background/70 px-1.5 py-[1px] text-[10px] sm:inline">
                    立即使用
                  </span>
                </TooltipTrigger>
                <TooltipContent side="bottom">
                  <p className="font-medium">
                    点击立即切换使用（
                    {queue.tela_parked ? "主机内存秒恢复" : "显存零重载"}）
                  </p>
                  <p className="text-[11px] opacity-85">
                    {queue.resident_model.detail_label}
                  </p>
                </TooltipContent>
              </Tooltip>
            )}

            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={onOpenWeightsDialog}
              className="h-7 gap-1.5 rounded-full px-3 text-xs font-medium"
            >
              <CloudDownload className="size-3.5" />
              <span>权重预下载</span>
            </Button>

            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={onOpenLlmDialog}
              className="h-7 gap-1.5 rounded-full px-3 text-xs font-medium"
            >
              <Settings className="size-3.5" />
              <span>润色模型</span>
              {llmReady && (
                <span className="size-1.5 rounded-full bg-emerald-500" />
              )}
            </Button>

            <Button
              type="button"
              size="xs"
              variant={activeView === "logs" ? "default" : "outline"}
              onClick={() =>
                onViewChange(activeView === "logs" ? "studio" : "logs")
              }
              className="h-7 gap-1.5 rounded-full px-3 text-xs font-medium"
            >
              <Terminal className="size-3.5" />
              <span>{activeView === "logs" ? "返回创作台" : "实时日志"}</span>
            </Button>

            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={onOpenUpdateDialog}
              className="h-7 gap-1.5 rounded-full px-3 text-xs font-medium"
            >
              <ArrowUpCircle className="size-3.5" />
              <span>系统更新</span>
              {hasAdminSecret && (
                <span className="size-1.5 rounded-full bg-emerald-500" />
              )}
            </Button>

            {queue && hasActiveQueue && (
              <Tooltip>
                <TooltipTrigger
                  render={
                    <button
                      type="button"
                      onClick={() => setQueueModalOpen(true)}
                      className={cn(
                        "inline-flex h-7 cursor-pointer items-center gap-1.5 rounded-full border px-2.5 text-[11px] font-medium tabular-nums transition-all hover:shadow-2xs focus-visible:outline-2 focus-visible:outline-ring",
                        queue.total_queued > 0
                          ? "border-primary/45 bg-primary/10 text-primary hover:bg-primary/18"
                          : "border-emerald-500/45 bg-emerald-500/10 text-emerald-700 hover:bg-emerald-500/18 dark:text-emerald-300"
                      )}
                    />
                  }
                >
                  {queue.total_queued > 0 ? (
                    <ListOrdered className="size-3.5 shrink-0" />
                  ) : (
                    <span className="size-2 shrink-0 animate-pulse rounded-full bg-emerald-500" />
                  )}
                  <span className="whitespace-nowrap">
                    {queue.total_queued > 0
                      ? `排队中 ${queue.total_queued}`
                      : "运行中"}
                    {queue.estimated_queue_remaining_seconds &&
                    queue.estimated_queue_remaining_seconds >= 1
                      ? ` · 约 ${formatQueueSeconds(queue.estimated_queue_remaining_seconds)}`
                      : ""}
                  </span>
                </TooltipTrigger>
                <TooltipContent side="bottom">
                  点击查看实时队列详情、模型亲和顺序与取消排队
                </TooltipContent>
              </Tooltip>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            role="radiogroup"
            aria-label="主题模式切换"
            className="inline-flex items-center rounded-lg border border-border/80 bg-muted/60 p-0.5"
          >
            {THEME_OPTIONS.map(({ mode, label, icon: Icon }) => {
              const active = theme === mode;
              return (
                <Tooltip key={mode}>
                  <TooltipTrigger
                    render={
                      <button
                        type="button"
                        role="radio"
                        aria-checked={active}
                        aria-label={label}
                        onClick={() => onThemeChange(mode)}
                        className={cn(
                          "relative inline-flex h-6.5 items-center gap-1 rounded-md px-2 text-xs font-medium whitespace-nowrap transition-colors focus-visible:outline-2 focus-visible:outline-ring",
                          active
                            ? "text-foreground"
                            : "text-muted-foreground hover:text-foreground"
                        )}
                      />
                    }
                  >
                    {active && (
                      <motion.span
                        layoutId="theme-switcher-pill"
                        transition={{
                          type: "spring",
                          stiffness: 420,
                          damping: 32,
                        }}
                        className="absolute inset-0 rounded-md bg-background shadow-xs ring-1 ring-border/70"
                      />
                    )}
                    <Icon className="relative z-10 size-3.5" />
                    <span className="relative z-10 hidden sm:inline">
                      {label}
                    </span>
                  </TooltipTrigger>
                  <TooltipContent side="bottom">{label}</TooltipContent>
                </Tooltip>
              );
            })}
          </div>

          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onRefresh}
            disabled={isRefreshing}
            className="h-7.5 gap-1.5"
          >
            <RefreshCw
              className={cn("size-3.5", isRefreshing && "animate-spin")}
            />
            <span className="hidden sm:inline">刷新</span>
          </Button>
        </div>
      </div>
      <QueueDrawerModal
        open={queueModalOpen}
        onOpenChange={setQueueModalOpen}
        onQueueMutated={onRefresh}
      />
    </header>
  );
}
