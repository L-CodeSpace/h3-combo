import {
  AlertTriangle,
  Dices,
  Film,
  Loader2,
  Repeat2,
  Sparkles,
  Volume2,
} from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { batchSubmitFl2va } from "@/api/generated/operations";
import type {
  BatchFl2vaResponse,
  DynamicPromptMode,
  JobProgressSnapshot,
} from "../types";
import { DynamicPromptBar } from "./DynamicPromptBar";

export interface BatchFl2vaCandidate {
  jobId: string;
  prompt: string;
  thumbnailUrl: string;
  filename: string;
}

interface BatchFl2vaModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  candidates: BatchFl2vaCandidate[];
  skippedCount: number;
  onSubmitted: (snapshots: JobProgressSnapshot[], prompt: string) => void;
}

const MOTION_PRESETS: ReadonlyArray<{ label: string; prompt: string }> = [
  {
    label: "待机呼吸循环",
    prompt:
      "Seamless loop idle animation, gentle rhythmic breathing, subtle golden aura shimmer, smooth natural fabric and hair sway, locked camera framing",
  },
  {
    label: "羽翼光效微动",
    prompt:
      "Seamless loop fantasy character motion, radiant golden wings gently undulating, warm glowing light particles drifting upward, steady framing",
  },
  {
    label: "缓慢展示旋转",
    prompt:
      "Smooth steady showcase animation, soft specular light gliding across ornate surface details, subtle floating particles, seamless loop",
  },
];

const MAX_BATCH_FL2VA = 10;

export function BatchFl2vaModal({
  open,
  onOpenChange,
  candidates,
  skippedCount,
  onSubmitted,
}: BatchFl2vaModalProps) {
  const [prompt, setPrompt] = useState(MOTION_PRESETS[0]?.prompt ?? "");
  const [dynamicPrompts, setDynamicPrompts] = useState(true);
  const [dynamicPromptMode, setDynamicPromptMode] =
    useState<DynamicPromptMode>("random");
  const [loopSameFrame, setLoopSameFrame] = useState(true);
  const [resolution, setResolution] = useState<"480p" | "720p">("480p");
  const [matchImageAspect, setMatchImageAspect] = useState(true);
  const [durationSec, setDurationSec] = useState(3);
  const [generateAudio, setGenerateAudio] = useState(false);
  const [seed, setSeed] = useState(42);
  const [submitting, setSubmitting] = useState(false);

  const effectiveCandidates = candidates.slice(0, MAX_BATCH_FL2VA);
  const truncatedCount = Math.max(0, candidates.length - MAX_BATCH_FL2VA);

  useEffect(() => {
    if (open && !prompt.trim()) {
      setPrompt(MOTION_PRESETS[0]?.prompt ?? "");
    }
  }, [open, prompt]);

  async function handleSubmit() {
    const trimmed = prompt.trim();
    if (!trimmed) {
      toast.warning("请输入动作与镜头描述提示词");
      return;
    }
    if (effectiveCandidates.length === 0) {
      toast.warning("所选记录中没有可转换的已完成图片产物");
      return;
    }

    setSubmitting(true);
    try {
      const res = await batchSubmitFl2va({
        body: {
          job_ids: effectiveCandidates.map((item) => item.jobId),
          prompt: trimmed,
          dynamic_prompts: dynamicPrompts,
          dynamic_prompt_mode: dynamicPromptMode,
          loop_same_frame: loopSameFrame,
          resolution,
          match_image_aspect: matchImageAspect,
          duration_sec: durationSec,
          generate_audio: generateAudio,
          audio_mode: generateAudio ? "generate" : "none",
          seed: Math.max(0, Math.floor(seed)),
          use_original_when_transparent: true,
        },
      }).json<BatchFl2vaResponse>();

      if (res.submitted.length > 0) {
        onSubmitted(res.submitted, trimmed);
        toast.success(`已批量入队 ${res.submitted_count} 条 FL2VA 视频任务`, {
          description:
            res.skipped.length > 0
              ? `同主干亲和队列连续执行（跳过 ${res.skipped.length} 条）`
              : "第 2 条起自动复用显存引擎（0s 换模）",
        });
        onOpenChange(false);
      } else {
        toast.warning("未提交任何视频任务", {
          description: res.message || "请检查所选图片状态",
        });
      }
    } catch (err) {
      toast.error("批量图生视频提交失败", {
        description: err instanceof Error ? err.message : "请稍后重试",
      });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <Film className="size-4 text-primary" />
            <span>批量图生视频（FL2VA 循环动效）</span>
          </DialogTitle>
          <DialogDescription className="text-xs">
            零上传直接从服务器磁盘入队，所有视频共享 π-H3 1.5 FL2VA 主干，第 2 条起免换模连跑。
          </DialogDescription>
        </DialogHeader>

        <div className="max-h-[70vh] space-y-3.5 overflow-y-auto pr-1">
          {/* Selected Images Strip */}
          <div className="space-y-1.5 rounded-xl border border-border/80 bg-muted/20 p-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-foreground">
                待转换图片（{effectiveCandidates.length} 张）
              </span>
              <span className="text-[11px] text-muted-foreground">
                若原任务已抠图，将自动优先使用原图避免透明区压黑
              </span>
            </div>
            {effectiveCandidates.length > 0 ? (
              <div className="flex items-center gap-2 overflow-x-auto pb-0.5">
                {effectiveCandidates.map((item) => (
                  <div
                    key={item.jobId}
                    className="relative size-14 shrink-0 overflow-hidden rounded-lg border border-border bg-background"
                    title={`#${item.jobId.slice(0, 8)} · ${item.prompt}`}
                  >
                    <img
                      src={item.thumbnailUrl}
                      alt={item.filename}
                      className="size-full object-cover"
                    />
                    <span className="absolute right-0 bottom-0 left-0 truncate bg-black/70 px-1 py-0.5 font-mono text-[9px] text-white">
                      #{item.jobId.slice(0, 6)}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="py-2 text-xs text-amber-600 dark:text-amber-400">
                当前勾选的任务中没有已完成图片产物，请先勾选图片任务。
              </p>
            )}

            {(skippedCount > 0 || truncatedCount > 0) && (
              <div className="flex items-start gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-800 dark:text-amber-200">
                <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                <span>
                  {skippedCount > 0 &&
                    `已自动过滤 ${skippedCount} 条非图片或未完成任务。`}
                  {truncatedCount > 0 &&
                    ` 单次最多批量提交 ${MAX_BATCH_FL2VA} 条，超出部分（${truncatedCount} 张）本次不会提交。`}
                </span>
              </div>
            )}
          </div>

          {/* Prompt + Presets + DynamicPromptBar */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label
                htmlFor="batch-fl2va-prompt"
                className="text-xs font-medium text-foreground"
              >
                动作与动效描述（支持 {"{A|B|C}"} 动态抽卡）
              </label>
              <div className="flex flex-wrap items-center gap-1">
                {MOTION_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => setPrompt(preset.prompt)}
                    className="inline-flex items-center gap-1 rounded-full border border-border/80 bg-muted/40 px-2 py-0.5 text-[10px] font-medium text-muted-foreground transition-colors hover:border-primary/50 hover:text-foreground"
                  >
                    <Sparkles className="size-2.5 text-primary" />
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>
            <Textarea
              id="batch-fl2va-prompt"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              rows={3}
              placeholder="描述动作节奏、粒子光效与镜头稳定性…"
              className="text-xs leading-relaxed"
            />
            <DynamicPromptBar
              prompt={prompt}
              enabled={dynamicPrompts}
              mode={dynamicPromptMode}
              batchCount={effectiveCandidates.length}
              unitLabel="条"
              onEnabledChange={setDynamicPrompts}
              onModeChange={setDynamicPromptMode}
            />
          </div>

          {/* Core FL2VA Parameters */}
          <div className="grid gap-2.5 sm:grid-cols-2">
            <div className="flex items-center justify-between gap-2 rounded-xl border border-border/80 bg-background px-3 py-2">
              <div className="min-w-0">
                <span className="flex items-center gap-1.5 text-xs font-medium">
                  <Repeat2 className="size-3.5 text-primary" />
                  首尾同图无缝循环
                </span>
                <p className="text-[10px] text-muted-foreground">
                  将同一张图同时设为首帧与尾帧
                </p>
              </div>
              <Switch
                size="sm"
                aria-label="首尾同图无缝循环"
                checked={loopSameFrame}
                onCheckedChange={setLoopSameFrame}
              />
            </div>

            <div className="flex items-center justify-between gap-2 rounded-xl border border-border/80 bg-background px-3 py-2">
              <div className="min-w-0">
                <span className="flex items-center gap-1.5 text-xs font-medium">
                  <Volume2 className="size-3.5 text-primary" />
                  生成同步立体声
                </span>
                <p className="text-[10px] text-muted-foreground">
                  默认静音，适合游戏待机/合成动效
                </p>
              </div>
              <Switch
                size="sm"
                aria-label="生成同步立体声"
                checked={generateAudio}
                onCheckedChange={setGenerateAudio}
              />
            </div>
          </div>

          <div className="grid gap-3 rounded-xl border border-border/80 bg-muted/20 p-3 sm:grid-cols-2">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-foreground">分辨率档位</span>
                <div className="inline-flex rounded-md border border-border bg-background p-0.5">
                  {(["480p", "720p"] as const).map((res) => (
                    <button
                      key={res}
                      type="button"
                      onClick={() => setResolution(res)}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                        resolution === res
                          ? "bg-primary text-primary-foreground"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      {res === "480p" ? "480p 极速" : "720p 高清"}
                    </button>
                  ))}
                </div>
              </div>
              <label className="flex cursor-pointer items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <span>自动匹配每张原图比例（32px 对齐）</span>
                <Switch
                  size="sm"
                  aria-label="自动匹配原图比例"
                  checked={matchImageAspect}
                  onCheckedChange={setMatchImageAspect}
                />
              </label>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-foreground">视频时长</span>
                <span className="font-mono text-xs font-medium text-primary tabular-nums">
                  {durationSec} 秒
                </span>
              </div>
              <input
                type="range"
                aria-label="批量图生视频时长"
                min={3}
                max={15}
                step={1}
                value={durationSec}
                onChange={(e) => setDurationSec(Number(e.target.value))}
                className="w-full accent-primary"
              />
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="text-muted-foreground">起始种子</span>
                <div className="flex items-center gap-1">
                  <Input
                    type="number"
                    min={0}
                    value={seed}
                    onChange={(e) =>
                      setSeed(Math.max(0, Number(e.target.value) || 0))
                    }
                    className="h-6.5 w-24 font-mono text-[11px]"
                    aria-label="起始随机种子"
                  />
                  <Button
                    type="button"
                    size="icon-xs"
                    variant="outline"
                    onClick={() =>
                      setSeed(Math.floor(Math.random() * 900_000) + 1000)
                    }
                    title="随机种子"
                  >
                    <Dices className="size-3" />
                  </Button>
                </div>
              </div>
            </div>
          </div>
        </div>

        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={submitting}
            onClick={() => onOpenChange(false)}
          >
            取消
          </Button>
          <Button
            type="button"
            size="sm"
            disabled={
              submitting || effectiveCandidates.length === 0 || !prompt.trim()
            }
            onClick={() => void handleSubmit()}
            className="gap-1.5"
          >
            {submitting ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <Film className="size-3.5" />
            )}
            <span>
              {submitting
                ? "提交中..."
                : `批量提交 ${effectiveCandidates.length} 条 FL2VA 视频`}
            </span>
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
