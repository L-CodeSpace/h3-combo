import {
  Activity,
  AlertCircle,
  ArrowLeftRight,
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
    case "moving":
    case "unloading":
      return "border-amber-500/40 bg-amber-500/12 text-amber-700 dark:text-amber-300";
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
    case "moving":
    case "unloading":
      return <ArrowLeftRight className="size-3.5" />;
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

function formatEtaShort(seconds: number | null | undefined): string | null {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return null;
  }
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `剩余 ${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem > 0 ? `剩余 ${m}m${rem}s` : `剩余 ${m}m`;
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

function inferenceTitle(inference: NonNullable<ServerActivitySnapshot["inference"]>) {
  if (inference.stage === "tela") return inference.feature_id === "image_t2i" ? "Tela 生图" : "Tela 文生视频";
  if (inference.stage === "benchmark") return inference.feature_name;
  const name = FEATURE_CREATOR_LABELS[inference.feature_id] ?? inference.feature_name;
  const stage = {
    encode: "准备模型与编码",
    denoise: "去噪",
    decode: "成片解码",
    mux: "音视频混流",
  }[inference.stage] ?? "推理中";
  return name + " · " + stage;
}

export function ServerActivityBar({ activity }: ServerActivityBarProps) {
  const [timelineOpen, setTimelineOpen] = useState(false);

  const phase: ActivityPhase = activity?.overall_phase ?? "idle";
  const hasActiveWork = Boolean(
    activity?.loader ||
      activity?.prefetch ||
      activity?.inference ||
      phase === "error"
  );

  // 空闲且无异常时完全隐藏，避免占用创作主屏空间
  if (!hasActiveWork) {
    return null;
  }

  const stageProgress = activity?.inference?.stage_progress ?? null;
  const progress = stageProgress ?? activity?.primary_progress ?? null;
  const pct = progress !== null ? Math.round(progress * 100) : null;
  const events = activity?.recent_events ?? [];
  const loader = activity?.loader ?? null;
  const prefetch = activity?.prefetch ?? null;

  const isLoaderDownloading = Boolean(
    loader && (loader.phase === "downloading" || loader.total_gb !== null)
  );

  const inference = activity?.inference;
  const isBenchmark = inference?.stage === "benchmark";
  let friendlyHeadline = activity?.headline ?? "正在处理中...";
  if (inference) {
    friendlyHeadline = inferenceTitle(inference);
  } else if (isLoaderDownloading && loader) {
    friendlyHeadline = loader.component_name ?? "正在下载模型";
    if (loader.filename) friendlyHeadline += " · " + loader.filename;
  } else if (loader) {
    friendlyHeadline = loader.message;
  } else if (prefetch) {
    friendlyHeadline = prefetch.component_name ?? "后台预下载";
  }
  const progressLabel = isBenchmark ? "已校验" : "去噪";
  const progressLabelForActivity = inference ? progressLabel : friendlyHeadline;
  const showSteps = inference && (isBenchmark || inference.stage === "denoise");
  const showProgress = pct !== null && (!inference || showSteps || stageProgress !== null);

  // 独立不截断的下载数值指标（优先取主加载器，否则取后台预下载）
  const activeTransfer = isLoaderDownloading ? loader : !activity?.inference ? prefetch : null;
  const hasTransferMetrics = Boolean(
    activeTransfer &&
      (activeTransfer.total_gb !== null ||
        activeTransfer.speed_mb_s !== null ||
        activeTransfer.eta_seconds !== null)
  );
  const transferSizeText =
    activeTransfer &&
    activeTransfer.downloaded_gb !== null &&
    activeTransfer.total_gb !== null &&
    activeTransfer.total_gb > 0
      ? `${activeTransfer.downloaded_gb.toFixed(2)} / ${activeTransfer.total_gb.toFixed(2)} GB`
      : null;
  const transferSpeedText =
    activeTransfer && activeTransfer.speed_mb_s !== null
      ? `${activeTransfer.speed_mb_s.toFixed(1)} MB/s`
      : null;
  const transferEtaText = formatEtaShort(activeTransfer?.eta_seconds);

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
                <span>{isBenchmark ? "性能对比" : ACTIVITY_PHASE_LABELS[phase]}</span>
              </Badge>
              <span
                id="server-activity-headline"
                className="min-w-0 truncate text-xs font-medium text-foreground sm:text-sm"
                title={loader?.message ?? prefetch?.message ?? friendlyHeadline}
              >
                {friendlyHeadline}
              </span>
            </div>

            <div className="flex min-w-0 flex-wrap items-center gap-2">
              {inference?.started_at && <ElapsedTime startedAt={inference.started_at} />}
              {showSteps && (
                <span className="text-xs font-medium tabular-nums text-foreground">
                  {progressLabel} {inference.step}/{inference.total_steps} {isBenchmark ? "轮" : "步"}
                </span>
              )}
              {hasTransferMetrics && (
                <div className="inline-flex items-center gap-1.5 rounded-md border border-sky-500/25 bg-sky-500/[0.07] px-2 py-0.5 font-mono text-[11px] tabular-nums text-sky-700 dark:text-sky-300">
                  {transferSizeText && <span>{transferSizeText}</span>}
                  {transferSpeedText && (
                    <>
                      {transferSizeText && <span className="opacity-45">·</span>}
                      <span className="font-semibold">{transferSpeedText}</span>
                    </>
                  )}
                  {transferEtaText && (
                    <>
                      <span className="opacity-45">·</span>
                      <span>{transferEtaText}</span>
                    </>
                  )}
                </div>
              )}
              {showProgress && (
                <span className="font-mono text-xs font-semibold tabular-nums text-primary">
                  {stageProgress !== null && "当前阶段 "}{pct}%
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
              aria-label={stageProgress !== null ? "当前阶段" : progressLabelForActivity}
              aria-valuenow={pct}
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
            <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-muted" role="progressbar" aria-label={friendlyHeadline}>
              <div className="h-full w-full bg-emerald-500/35 motion-safe:animate-pulse" />
            </div>
          )}

          {prefetch && (loader || activity?.inference) && (
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-500/30 bg-sky-500/[0.06] px-2.5 py-1.5 text-xs">
              <span className="min-w-0 flex-1 truncate text-foreground" title={prefetch.message}>
                <span className="mr-1.5 font-semibold text-sky-600 dark:text-sky-400">
                  [后台提前下载 · 不影响当前创作]
                </span>
                {prefetch.component_name ?? prefetch.message}
              </span>
              <span className="shrink-0 font-mono text-[11px] text-sky-700 tabular-nums dark:text-sky-300">
                {prefetch.total_gb && prefetch.total_gb > 0
                  ? `${(prefetch.downloaded_gb ?? 0).toFixed(2)} / ${prefetch.total_gb.toFixed(2)} GB · `
                  : ""}
                {Math.round(prefetch.progress * 100)}%
                {prefetch.speed_mb_s !== null
                  ? ` · ${prefetch.speed_mb_s.toFixed(1)} MB/s`
                  : ""}
              </span>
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
