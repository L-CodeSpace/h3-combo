import { Clapperboard, Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

export interface StoryboardShot {
  id: string;
  framing: string;
  camera: string;
  description: string;
}

const FRAMING_OPTIONS = ["远景", "全景", "中景", "近景", "特写"] as const;
const CAMERA_OPTIONS = [
  "固定镜头",
  "缓慢推进",
  "平滑拉远",
  "环绕运镜",
  "侧面跟随",
  "航拍俯冲",
] as const;

const DEFAULT_SHOTS: StoryboardShot[] = [
  {
    id: "shot-1",
    framing: "全景",
    camera: "缓慢推进",
    description: "",
  },
  {
    id: "shot-2",
    framing: "特写",
    camera: "环绕运镜",
    description: "",
  },
];

function formatTimeMark(sec: number): string {
  const rounded = Math.round(sec * 10) / 10;
  return Number.isInteger(rounded) ? `${rounded}s` : `${rounded.toFixed(1)}s`;
}

export function buildStoryboardPrompt(
  shots: StoryboardShot[],
  durationSec: number
): string {
  const filled = shots.filter((s) => s.description.trim().length > 0);
  if (filled.length === 0) return "";
  const seg = Math.max(durationSec, 2) / filled.length;
  const parts = filled.map((shot, idx) => {
    const start = formatTimeMark(idx * seg);
    const end = formatTimeMark((idx + 1) * seg);
    return `[${start}-${end}] 镜头${idx + 1}（${shot.framing} · ${shot.camera}）：${shot.description.trim()}`;
  });
  return `多镜头连贯分镜短片：${parts.join("；")}。画面角色、服装与光影跨镜头保持一致，自然剪辑过渡与同步立体声效。`;
}

interface StoryboardBuilderProps {
  durationSec: number;
  onPromptSynthesized: (prompt: string) => void;
}

export function StoryboardBuilder({
  durationSec,
  onPromptSynthesized,
}: StoryboardBuilderProps) {
  const [shots, setShots] = useState<StoryboardShot[]>(DEFAULT_SHOTS);

  const synthesized = buildStoryboardPrompt(shots, durationSec);

  useEffect(() => {
    if (synthesized) {
      onPromptSynthesized(synthesized);
    }
  }, [synthesized, onPromptSynthesized]);

  const updateShot = (
    id: string,
    patch: Partial<Omit<StoryboardShot, "id">>
  ) => {
    setShots((prev) =>
      prev.map((item) => (item.id === id ? { ...item, ...patch } : item))
    );
  };

  const addShot = () => {
    if (shots.length >= 4) return;
    setShots((prev) => [
      ...prev,
      {
        id: `shot-${Date.now()}-${prev.length + 1}`,
        framing: "中景",
        camera: "侧面跟随",
        description: "",
      },
    ]);
  };

  const removeShot = (id: string) => {
    if (shots.length <= 2) return;
    setShots((prev) => prev.filter((item) => item.id !== id));
  };

  const seg = Math.max(durationSec, 2) / shots.length;

  return (
    <div className="space-y-2.5 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-medium">
          <Clapperboard className="size-3.5 text-primary" />
          <span>多镜头分镜脚本（2–4 个镜头自动无缝剪辑）</span>
        </div>
        <Button
          type="button"
          size="xs"
          variant="outline"
          disabled={shots.length >= 4}
          onClick={addShot}
          className="h-6 gap-1 px-2 text-[11px]"
        >
          <Plus className="size-3" />
          加一个镜头 ({shots.length}/4)
        </Button>
      </div>

      <div className="space-y-2">
        {shots.map((shot, idx) => {
          const start = formatTimeMark(idx * seg);
          const end = formatTimeMark((idx + 1) * seg);
          return (
            <div
              key={shot.id}
              className="space-y-2 rounded-lg border border-border/80 bg-background p-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <Badge
                    variant="secondary"
                    className="h-5 font-mono text-[10px] tabular-nums"
                  >
                    镜头 {idx + 1} · {start}–{end}
                  </Badge>

                  {/* 景别选择 */}
                  <div className="inline-flex items-center gap-0.5 rounded-md border border-border/70 bg-muted/40 p-0.5">
                    {FRAMING_OPTIONS.map((opt) => (
                      <button
                        key={opt}
                        type="button"
                        onClick={() => updateShot(shot.id, { framing: opt })}
                        className={cn(
                          "rounded px-1.5 py-0.5 text-[10px] transition-colors",
                          shot.framing === opt
                            ? "bg-primary font-semibold text-primary-foreground"
                            : "text-muted-foreground hover:text-foreground"
                        )}
                      >
                        {opt}
                      </button>
                    ))}
                  </div>

                  {/* 运镜选择 */}
                  <select
                    aria-label={`镜头 ${idx + 1} 运镜方式`}
                    value={shot.camera}
                    onChange={(e) =>
                      updateShot(shot.id, { camera: e.target.value })
                    }
                    className="h-6 rounded-md border border-border bg-background px-1.5 text-[11px] text-foreground outline-none focus:border-primary"
                  >
                    {CAMERA_OPTIONS.map((cam) => (
                      <option key={cam} value={cam}>
                        {cam}
                      </option>
                    ))}
                  </select>
                </div>

                {shots.length > 2 && (
                  <Button
                    type="button"
                    size="icon-xs"
                    variant="ghost"
                    onClick={() => removeShot(shot.id)}
                    aria-label={`删除镜头 ${idx + 1}`}
                    className="size-6 text-muted-foreground hover:text-destructive"
                  >
                    <Trash2 className="size-3" />
                  </Button>
                )}
              </div>

              <Input
                value={shot.description}
                onChange={(e) =>
                  updateShot(shot.id, { description: e.target.value })
                }
                placeholder={
                  idx === 0
                    ? "例如：清晨雨后的东京十字路口，撑透明伞的女孩缓步走过..."
                    : "例如：女孩转头望向镜头微笑，雨水顺着伞沿滑落，背景车灯虚化..."
                }
                className="h-8 bg-background text-xs"
              />
            </div>
          );
        })}
      </div>

      {synthesized && (
        <div className="rounded-lg border border-primary/20 bg-primary/[0.04] px-2.5 py-1.5 text-[11px] leading-relaxed text-muted-foreground">
          <span className="font-medium text-foreground">已自动生成分镜描述：</span>
          {synthesized}
        </div>
      )}
    </div>
  );
}
