import {
  CloudDownload,
  Cpu,
  FlaskConical,
  Monitor,
  Moon,
  RefreshCw,
  Settings,
  Sparkles,
  Sun,
  Terminal,
} from "lucide-react";
import { motion } from "motion/react";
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
  SystemStatusResponse,
} from "../types";

export type ConsoleViewMode = "studio" | "logs" | "lab";

interface ConsoleHeaderProps {
  systemStatus: SystemStatusResponse | null;
  promptLlmConfig: PromptLlmConfigPublic | null;
  activeView: ConsoleViewMode;
  onViewChange: (view: ConsoleViewMode) => void;
  isRefreshing: boolean;
  onRefresh: () => void;
  onOpenWeightsDialog: () => void;
  onOpenLlmDialog: () => void;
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
  theme,
  onThemeChange,
}: ConsoleHeaderProps) {
  const queue = systemStatus?.queue;
  const hw = systemStatus?.hardware;
  const mem = systemStatus?.memory;
  const llmReady = Boolean(
    promptLlmConfig?.configured && promptLlmConfig.enabled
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
                π-H3 1.5 视频 · H3-Image · Ideogram 4.6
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
                {queue?.tela_resident && (
                  <span className="rounded-full bg-emerald-500/20 px-1.5 text-[10px]">
                    已驻留
                  </span>
                )}
              </Badge>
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
              variant={activeView === "lab" ? "default" : "outline"}
              onClick={() =>
                onViewChange(activeView === "lab" ? "studio" : "lab")
              }
              className="h-7 gap-1.5 rounded-full px-3 text-xs font-medium"
            >
              <FlaskConical className="size-3.5" />
              {activeView === "lab" ? "返回创作台" : "组合测试"}
            </Button>

            {queue && queue.total_queued > 0 && (
              <Badge
                variant="outline"
                className="h-6 gap-1.5 border-primary/40 bg-card/80 px-2.5 font-normal text-foreground tabular-nums"
              >
                <span>排队中 {queue.total_queued}</span>
              </Badge>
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
    </header>
  );
}
