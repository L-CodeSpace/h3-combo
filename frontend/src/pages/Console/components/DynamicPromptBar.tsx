import { AlertTriangle, Dices, RefreshCw } from "lucide-react";
import { useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import {
  formatCombinationsCount,
  inspectDynamicPrompt,
  sampleDynamicPrompt,
} from "../services/dynamicPrompts";
import type { DynamicPromptMode } from "../types";

interface DynamicPromptBarProps {
  prompt: string;
  enabled: boolean;
  mode: DynamicPromptMode;
  batchCount: number;
  unitLabel: string;
  onEnabledChange: (enabled: boolean) => void;
  onModeChange: (mode: DynamicPromptMode) => void;
}

export function DynamicPromptBar({
  prompt,
  enabled,
  mode,
  batchCount,
  unitLabel,
  onEnabledChange,
  onModeChange,
}: DynamicPromptBarProps) {
  const [rerollKey, setRerollKey] = useState(0);

  const info = useMemo(() => inspectDynamicPrompt(prompt), [prompt]);

  const sample = useMemo(() => {
    if (!enabled || !info.isDynamic || info.error || rerollKey < 0) {
      return null;
    }
    return sampleDynamicPrompt(prompt);
  }, [prompt, enabled, info.isDynamic, info.error, rerollKey]);

  if (!info.isDynamic && !info.error) {
    return null;
  }

  return (
    <div className="space-y-2 rounded-xl border border-border/80 bg-muted/25 px-3 py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded-md bg-primary/12 px-2 py-0.5 text-[11px] font-medium text-primary">
            <Dices className="size-3.5 shrink-0" />
            {info.error ? (
              <span>动态提示词 · 语法检查</span>
            ) : (
              <span>
                动态提示词 · {info.groupCount} 组 ·{" "}
                {formatCombinationsCount(info.combinations)} 种组合
              </span>
            )}
          </span>

          {enabled && !info.error && batchCount > 1 && (
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
              本次 {batchCount} {unitLabel}将各自独立抽卡
            </span>
          )}

          {!enabled && !info.error && (
            <span className="text-[11px] text-muted-foreground">
              已暂停展开（将按字面量发送）
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {enabled && !info.error && (
            <>
              <div
                className="inline-flex items-center rounded-md border border-border/80 bg-background p-0.5"
                role="group"
                aria-label="动态提示词抽取模式"
              >
                <button
                  type="button"
                  onClick={() => onModeChange("random")}
                  aria-pressed={mode === "random"}
                  className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                    mode === "random"
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  随机抽取
                </button>
                <button
                  type="button"
                  onClick={() => onModeChange("combinatorial")}
                  aria-pressed={mode === "combinatorial"}
                  className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                    mode === "combinatorial"
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  顺序组合
                </button>
              </div>

              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={() => setRerollKey((k) => k + 1)}
                className="h-6 gap-1 px-2 text-[11px]"
              >
                <RefreshCw className="size-3" />
                <span>换一条预览</span>
              </Button>
            </>
          )}

          <label className="ml-0.5 flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-muted-foreground select-none">
            <span>启用</span>
            <Switch
              size="sm"
              aria-label="启用动态提示词"
              checked={enabled}
              onCheckedChange={onEnabledChange}
            />
          </label>
        </div>
      </div>

      {info.error && (
        <div
          role="alert"
          className="flex items-start gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-800 dark:text-amber-200"
        >
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
          <span>{info.error}</span>
        </div>
      )}

      {enabled && !info.error && sample && (
        <div className="max-h-28 overflow-y-auto rounded-lg border border-border/70 bg-background/90 px-2.5 py-2 text-xs leading-relaxed break-words whitespace-pre-wrap text-muted-foreground">
          {sample.segments.length > 0 ? (
            sample.segments.map((seg, idx) =>
              seg.picked ? (
                <span
                  key={idx}
                  className="rounded bg-primary/15 px-1 font-medium text-foreground"
                >
                  {seg.text}
                </span>
              ) : (
                <span key={idx}>{seg.text}</span>
              )
            )
          ) : (
            <span className="italic opacity-70">（本次抽卡结果为空）</span>
          )}
        </div>
      )}
    </div>
  );
}
