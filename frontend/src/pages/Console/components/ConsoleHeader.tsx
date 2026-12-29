import {
  CloudDownload,
  Layers,
  FlaskConical,
  Monitor,
  Moon,
  RefreshCw,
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
  BudgetSnapshot,
  FeaturesReadinessSnapshot,
  ServerActivitySnapshot,
  SystemStatusResponse,
} from "../types";

export type ConsoleViewMode = "studio" | "logs" | "lab";

interface ConsoleHeaderProps {
  systemStatus: SystemStatusResponse | null;
  budgetSnapshot: BudgetSnapshot | null;
  readinessSnapshot: FeaturesReadinessSnapshot | null;
  activity: ServerActivitySnapshot | null;
  activeView: ConsoleViewMode;
  onViewChange: (view: ConsoleViewMode) => void;
  isRefreshing: boolean;
  onRefresh: () => void;
  onOpenModelsModal: () => void;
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
  readinessSnapshot,
  activity,
  activeView,
  onViewChange,
  isRefreshing,
  onRefresh,
  onOpenModelsModal,
  theme,
  onThemeChange,
}: ConsoleHeaderProps) {
  const queue = systemStatus?.queue;
  const readyNow = readinessSnapshot?.ready_now_count ?? 0;
  const totalModels = readinessSnapshot?.total_count ?? 16;
  const isPrefetching = Boolean(
    activity?.prefetch || readinessSnapshot?.prefetch.active
  );

  return (
    <header className="sticky top-0 z-30 border-b border-border/80 bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1160px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        {/* Brand & Plain-language Model Entry */}
        <div className="flex flex-wrap items-center gap-2.5 sm:gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-primary to-sky-500 text-primary-foreground shadow-xs">
              <Sparkles className="size-4" />
            </div>
            <div className="flex flex-col">
              <h1 className="text-sm font-semibold tracking-tight sm:text-base">
                H3 视频与图像创作台
              </h1>
              <p className="hidden text-[11px] text-muted-foreground sm:block">
                AI 视频生成 · 画面编辑 · 立体声配音
              </p>
            </div>
          </div>

          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <Button
              type="button"
              size="xs"
              variant={readyNow > 0 ? "outline" : "default"}
              onClick={onOpenModelsModal}
              className={cn(
                "h-7 gap-1.5 rounded-full px-3 text-xs font-medium",
                readyNow > 0 &&
                  "border-emerald-500/45 bg-emerald-500/10 text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300"
              )}
            >
              {isPrefetching ? (
                <CloudDownload
                  className={cn(
                    "size-3.5 animate-pulse",
                    readyNow > 0
                      ? "text-sky-600 dark:text-sky-300"
                      : "text-primary-foreground"
                  )}
                />
              ) : (
                <Layers className="size-3.5" />
              )}
              <span>
                {queue?.tela_resident ? "Tela 已驻留 · 模型管理" : `模型池 · ${readyNow}/${totalModels} 已就绪`}
              </span>
              {isPrefetching && (
                <span
                  className={cn(
                    "rounded-full px-1.5 py-0.2 font-mono text-[10px] font-medium",
                    readyNow > 0
                      ? "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                      : "bg-primary-foreground/20 text-primary-foreground"
                  )}
                >
                  提前下载中
                </span>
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
              onClick={() => onViewChange(activeView === "lab" ? "studio" : "lab")}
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

        {/* Right Controls: Theme Switcher & Refresh */}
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
