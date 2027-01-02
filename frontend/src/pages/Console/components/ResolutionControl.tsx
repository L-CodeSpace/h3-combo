import { AlertTriangle, ArrowLeftRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import {
  DIMENSION_STEP,
  IMAGE_ASPECT_SHORTCUTS,
  IMAGE_DIM_MAX,
  IMAGE_DIM_MIN,
  IMAGE_NATIVE_MAX_PIXELS,
  IMAGE_RESOLUTION_OPTIONS,
  VIDEO_ASPECT_SHORTCUTS,
  VIDEO_DIM_MAX,
  VIDEO_DIM_MIN,
  VIDEO_RESOLUTION_OPTIONS,
  findLabel,
  formatAspectRatio,
  parseResolution,
} from "../constants";
import { ParameterSlider } from "./ParameterSlider";

interface ResolutionControlProps {
  mode: "image" | "video";
  width: number;
  height: number;
  step?: number;
  minDimOverride?: number;
  maxDimOverride?: number;
  presetsOverride?: ReadonlyArray<{ value: string; label: string }>;
  shortcutsOverride?: ReadonlyArray<{ label: string; value: string }>;
  disabled?: boolean;
  disabledHint?: string;
  onChange: (width: number, height: number) => void;
}

const CUSTOM_SENTINEL = "__custom__";

export function ResolutionControl({
  mode,
  width,
  height,
  step = DIMENSION_STEP,
  minDimOverride,
  maxDimOverride,
  presetsOverride,
  shortcutsOverride,
  disabled = false,
  disabledHint,
  onChange,
}: ResolutionControlProps) {
  const presets =
    presetsOverride ??
    (mode === "image" ? IMAGE_RESOLUTION_OPTIONS : VIDEO_RESOLUTION_OPTIONS);
  const shortcuts =
    shortcutsOverride ??
    (mode === "image" ? IMAGE_ASPECT_SHORTCUTS : VIDEO_ASPECT_SHORTCUTS);
  const minDim =
    minDimOverride ?? (mode === "image" ? IMAGE_DIM_MIN : VIDEO_DIM_MIN);
  const maxDim =
    maxDimOverride ?? (mode === "image" ? IMAGE_DIM_MAX : VIDEO_DIM_MAX);

  const currentKey = `${width}x${height}`;
  const matchedPreset = presets.find((p) => p.value === currentKey);
  const selectValue = matchedPreset ? matchedPreset.value : CUSTOM_SENTINEL;

  const totalPixels = width * height;
  const megaPixels = totalPixels / 1_000_000;
  const aspectRatio = formatAspectRatio(width, height);
  const isOverNative4K =
    mode === "image" && !disabled && totalPixels > IMAGE_NATIVE_MAX_PIXELS;

  const handlePresetChange = (val: string | null) => {
    if (disabled || !val || val === CUSTOM_SENTINEL) return;
    const parsed = parseResolution(val);
    onChange(parsed.width, parsed.height);
  };

  const handleSwap = () => {
    if (disabled || width === height) return;
    onChange(height, width);
  };

  return (
    <div className={cn("space-y-2.5", disabled && "opacity-60")}>
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Label className="text-xs text-muted-foreground">分辨率</Label>
          <div className="flex flex-wrap items-center gap-1">
            {shortcuts.map((sc) => (
              <button
                key={sc.label}
                type="button"
                disabled={disabled}
                onClick={() => handlePresetChange(sc.value)}
                className={cn(
                  "rounded border px-1.5 py-0.5 font-mono text-[10px] transition-colors",
                  currentKey === sc.value
                    ? "border-primary bg-primary/10 font-semibold text-primary"
                    : "border-border text-muted-foreground hover:bg-muted"
                )}
              >
                {sc.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="min-w-[160px] flex-1">
            <Select
              value={selectValue}
              onValueChange={handlePresetChange}
              disabled={disabled}
            >
              <SelectTrigger size="sm" className="w-full bg-background">
                <SelectValue>
                  {() =>
                    matchedPreset
                      ? findLabel(presets, matchedPreset.value)
                      : `自定义 · ${width}×${height}`
                  }
                </SelectValue>
              </SelectTrigger>
              <SelectContent alignItemWithTrigger={false}>
                {presets.map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {opt.label}
                  </SelectItem>
                ))}
                {!matchedPreset && (
                  <SelectItem value={CUSTOM_SENTINEL}>
                    自定义 · {width}×{height}
                  </SelectItem>
                )}
              </SelectContent>
            </Select>
          </div>

          <Badge
            variant="secondary"
            className="h-7 shrink-0 px-2.5 font-mono text-[11px] font-normal tabular-nums"
          >
            {aspectRatio} · {megaPixels.toFixed(2)} MP
          </Badge>

          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={disabled || width === height}
                  onClick={handleSwap}
                  aria-label="互换宽高"
                  className="h-7 shrink-0 gap-1 px-2 text-xs"
                />
              }
            >
              <ArrowLeftRight className="size-3.5" />
              <span className="hidden sm:inline">互换</span>
            </TooltipTrigger>
            <TooltipContent>一键互换宽与高（横屏 ↔ 竖屏）</TooltipContent>
          </Tooltip>
        </div>
      </div>

      {disabled && disabledHint ? (
        <p className="rounded-lg border border-primary/30 bg-primary/5 px-2.5 py-1.5 text-[11px] text-primary">
          {disabledHint}
        </p>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2">
          <ParameterSlider
            label="宽度"
            value={width}
            min={minDim}
            max={maxDim}
            step={step}
            snapStep
            unit="px"
            onChange={(nextW) => onChange(nextW, height)}
          />

          <ParameterSlider
            label="高度"
            value={height}
            min={minDim}
            max={maxDim}
            step={step}
            snapStep
            unit="px"
            onChange={(nextH) => onChange(width, nextH)}
          />
        </div>
      )}

      {isOverNative4K && (
        <div className="flex items-center gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-700 dark:text-amber-300">
          <AlertTriangle className="size-3.5 shrink-0" />
          <span>
            当前 {megaPixels.toFixed(2)} MP 超过 Tela H3-Image 上限（16.82 MP），请缩小尺寸
          </span>
        </div>
      )}
    </div>
  );
}
