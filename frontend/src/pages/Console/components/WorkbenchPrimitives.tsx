import {
  ChevronDown,
  ChevronUp,
  Loader2,
  Settings,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { useId, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Slider } from "@/components/ui/slider";
import type { PromptEnhanceMode, PromptLlmConfigPublic } from "../types";

export function BatchCountPicker({
  unit,
  value,
  max = 10,
  onChange,
}: {
  unit: "条" | "张";
  value: number;
  max?: number;
  onChange: (count: number) => void;
}) {
  const labelId = useId();

  return (
    <div className="flex items-center gap-3 rounded-lg border border-border/80 bg-background px-2.5 py-1.5 text-xs">
      <span id={labelId} className="shrink-0 text-muted-foreground">
        一次出片
      </span>
      <Slider
        aria-labelledby={labelId}
        className="min-w-0 flex-1 py-1.5"
        min={1}
        max={max}
        step={1}
        value={[value]}
        onValueChange={(next) => {
          const count = typeof next === "number" ? next : next[0];
          if (count !== undefined) onChange(count);
        }}
      />
      <span className="min-w-10 shrink-0 rounded bg-primary/10 px-1.5 py-1 text-center font-semibold tabular-nums text-primary">
        {value}
        {unit}
      </span>
    </div>
  );
}

export function EnhancePromptAction({
  mode,
  enhancingMode,
  isExternalLlmReady,
  promptLlmConfig,
  onEnhance,
  onOpenSettings,
}: {
  mode: PromptEnhanceMode;
  enhancingMode: PromptEnhanceMode | null;
  isExternalLlmReady: boolean;
  promptLlmConfig?: PromptLlmConfigPublic | null;
  onEnhance: () => void;
  onOpenSettings?: () => void;
}) {
  return (
    <div className="inline-flex items-center gap-0.5">
      <Button
        type="button"
        size="xs"
        variant="ghost"
        disabled={enhancingMode !== null}
        onClick={onEnhance}
        title={
          isExternalLlmReady
            ? `使用外接模型 ${promptLlmConfig?.model || ""} 润色提示词`
            : "未配置外接模型时将使用本地模板补全，点击右侧齿轮配置外接大模型"
        }
        className="h-6 gap-1 px-2 text-[11px] text-amber-600 hover:bg-amber-500/10 hover:text-amber-700 dark:text-amber-400 dark:hover:text-amber-300"
      >
        {enhancingMode === mode ? (
          <Loader2 className="size-3 animate-spin" />
        ) : (
          <Sparkles className="size-3" />
        )}
        <span>一键润色</span>
        {isExternalLlmReady && (
          <span className="size-1.5 rounded-full bg-emerald-500" />
        )}
      </Button>
      {onOpenSettings && (
        <Button
          type="button"
          size="xs"
          variant="ghost"
          onClick={onOpenSettings}
          aria-label="配置外接润色模型"
          title="配置全局外接润色模型（URL / API Key）"
          className="h-6 w-6 px-0 text-muted-foreground hover:text-foreground"
        >
          <Settings className="size-3" />
        </Button>
      )}
    </div>
  );
}

export function AdvancedParamsCollapsible({
  open,
  onOpenChange,
  children,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  children: ReactNode;
}) {
  return (
    <Collapsible open={open} onOpenChange={onOpenChange}>
      <CollapsibleTrigger
        render={
          <button
            type="button"
            className="inline-flex items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground"
          />
        }
      >
        <SlidersHorizontal className="size-3.5" />
        <span>专业微调（默认已优化）</span>
        {open ? (
          <ChevronUp className="size-3.5" />
        ) : (
          <ChevronDown className="size-3.5" />
        )}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2.5 space-y-3 border-t border-border/60 pt-2.5">
        {children}
      </CollapsibleContent>
    </Collapsible>
  );
}
