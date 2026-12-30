import {
  Activity,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Download,
  Film,
  Loader2,
  ScrollText,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";
import { ACTIVITY_PHASE_LABELS, FEATURE_CREATOR_LABELS } from "../constants";
import type {
  ActivityEventLevel,
  ActivityPhase,
  ServerActivitySnapshot,
} from "../types";

interface ServerActivityBarProps {
  activity: ServerActivitySnapshot | null;
}

function phaseBadgeStyle(phase: ActivityPhase): string {
  switch (phase) {
    case "downloading":
    case "loading":
      return "border-sky-500/40 bg-sky-500/12 text-sky-700 dark:text-sky-300";
    case "inferencing":
      return "border-emerald-500/40 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300";
    case "error":
      return "border-destructive/45 bg-destructive/12 text-destructive";
    case "idle":
      return "border-border bg-muted/60 text-muted-foreground";
  }
}

function PhaseIcon({ phase }: { phase: ActivityPhase }) {
  switch (phase) {
    case "downloading":
      return <Download className="size-3.5 animate-pulse" />;
    case "loading":
      return <Loader2 className="size-3.5 animate-spin" />;
    case "inferencing":
      return <Film className="size-3.5 animate-pulse" />;
    case "error":
      return <AlertCircle className="size-3.5" />;
    case "idle":
      return <Activity className="size-3.5" />;
  }
}

function eventDotColor(level: ActivityEventLevel): string {
  switch (level) {
    case "success":
      return "bg-emerald-500";
    case "warning":
      return "bg-amber-500";
    case "error":
      return "bg-destructive";
    case "info":
      return "bg-sky-500";
  }
}

function ElapsedTime({ startedAt }: { startedAt: string }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const elapsed = Math.max(0, Math.floor((now - Date.parse(startedAt)) / 1000));
  if (!Number.isFinite(elapsed)) return null;
  return (
    <span className="text-xs tabular-nums text-muted-foreground">
      已用 {Math.floor(elapsed / 60)}分{String(elapsed % 60).padStart(2, "0")}秒
    </span>
  );
}

function inferenceTitle(
  inference: NonNullable<ServerActivitySnapshot["inference"]>
) {
  if (inference.stage === "benchmark") return inference.feature_name;
  return (
    FEATURE_CREATOR_LABELS[inference.feature_id] ?? inference.feature_name
  );
}

export function ServerActivityBar({ activity }: ServerActivityBarProps) {
  const [timelineOpen, setTimelineOpen] = useState(false);

  const phase: ActivityPhase = activity?.overall_phase ?? "idle";
  const hasActiveWork = Boolean(activity?.inference || phase === "error");

  if (!hasActiveWork) {
    return null;
  }

  const inference = activity?.inference;
  const stageProgress = inference?.stage_progress ?? null;
  const progress = stageProgress ?? activity?.primary_progress ?? null;
  const pct = progress !== null ? Math.round(progress * 100) : null;
  const events = activity?.recent_events ?? [];
  const isBenchmark = inference?.stage === "benchmark";
  const friendlyHeadline = inference
    ? inferenceTitle(inference)
    : (activity?.headline ?? "正在处理中...");
  const showSteps = Boolean(inference && isBenchmark);
  const showProgress = pct !== null && (!inference || showSteps || stageProgress !== null);

  return (
    <Card className="shadow-xs">
      <CardContent className="space-y-2.5 p-3.5">
        <Collapsible open={timelineOpen} onOpenChange={setTimelineOpen}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 basis-full items-center gap-2.5 sm:flex-1">
              <Badge
                variant="outline"
                className={cn(
                  "h-6 shrink-0 gap-1.5 px-2.5 font-medium",
                  phaseBadgeStyle(phase)
                )}
              >
                <PhaseIcon phase={phase} />
                <span>
                  {isBenchmark ? "性能对比" : ACTIVITY_PHASE_LABELS[phase]}
                </span>
              </Badge>
              <span
                id="server-activity-headline"
                className="min-w-0 truncate text-xs font-medium text-foreground sm:text-sm"
                title={friendlyHeadline}
              >
                {friendlyHeadline}
              </span>
            </div>

            <div className="flex min-w-0 flex-wrap items-center gap-2">
              {inference?.started_at && (
                <ElapsedTime startedAt={inference.started_at} />
              )}
              {showSteps && inference && (
                <span className="text-xs font-medium tabular-nums text-foreground">
                  已校验 {inference.step}/{inference.total_steps} 轮
                </span>
              )}
              {showProgress && (
                <span className="font-mono text-xs font-semibold tabular-nums text-primary">
                  {stageProgress !== null && "当前阶段 "}
                  {pct}%
                </span>
              )}
              <CollapsibleTrigger
                render={
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    className="h-6.5 gap-1 text-[11px] text-muted-foreground"
                  />
                }
              >
                <ScrollText className="size-3" />
                <span>运行记录</span>
                {timelineOpen ? (
                  <ChevronUp className="size-3" />
                ) : (
                  <ChevronDown className="size-3" />
                )}
              </CollapsibleTrigger>
            </div>
          </div>

          {inference?.detail && (
            <p className="mt-1.5 text-xs leading-relaxed break-words text-muted-foreground">
              {inference.detail}
            </p>
          )}
          {showProgress && (
            <div
              className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-muted"
              role="progressbar"
              aria-label={stageProgress !== null ? "当前阶段" : friendlyHeadline}
              aria-valuenow={pct ?? 0}
            >
              <div
                className={cn(
                  "h-full transition-all duration-200",
                  phase === "inferencing"
                    ? "bg-emerald-500"
                    : phase === "error"
                      ? "bg-destructive"
                      : "bg-sky-500"
                )}
                style={{ width: `${pct}%` }}
              />
            </div>
          )}

          {inference && !showProgress && (
            <div
              className="mt-2 h-1.5 overflow-hidden rounded-full bg-muted"
              role="progressbar"
              aria-label={friendlyHeadline}
            >
              <div className="h-full w-full bg-emerald-500/35 motion-safe:animate-pulse" />
            </div>
          )}

          <CollapsibleContent className="mt-2.5 border-t border-border/70 pt-2">
            {events.length === 0 ? (
              <p className="text-xs text-muted-foreground">暂无运行记录。</p>
            ) : (
              <div className="max-h-44 space-y-1.5 overflow-y-auto pr-1">
                {events.map((ev) => (
                  <div
                    key={ev.event_id}
                    className="flex items-baseline gap-2 text-xs"
                  >
                    <span
                      className={cn(
                        "mt-1 size-2 shrink-0 rounded-full",
                        eventDotColor(ev.level)
                      )}
                    />
                    <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
                      {new Date(ev.timestamp).toLocaleTimeString()}
                    </span>
                    <span className="text-foreground/90">{ev.message}</span>
                  </div>
                ))}
              </div>
            )}
          </CollapsibleContent>
        </Collapsible>
      </CardContent>
    </Card>
  );
}
