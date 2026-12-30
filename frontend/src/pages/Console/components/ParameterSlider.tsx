import { Dices, RotateCcw } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

interface ParameterSliderProps {
  label: string;
  value: number | null;
  autoValue?: number;
  autoLabel?: string;
  min: number;
  max: number;
  step?: number;
  snapStep?: boolean;
  unit?: string;
  hint?: string;
  onChange: (value: number) => void;
  onResetAuto?: () => void;
  className?: string;
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function formatNumeric(val: number, step: number): string {
  const decimals = step < 1 ? String(step).split(".")[1]?.length ?? 1 : 0;
  return decimals > 0 ? val.toFixed(decimals) : String(Math.round(val));
}

export function ParameterSlider({
  label,
  value,
  autoValue,
  autoLabel,
  min,
  max,
  step = 1,
  snapStep = false,
  unit,
  hint,
  onChange,
  onResetAuto,
  className,
}: ParameterSliderProps) {
  const inputId = useId();
  const isAuto = value === null;
  const effectiveValue = value ?? autoValue ?? min;
  const [text, setText] = useState<string>(
    value === null ? "" : formatNumeric(value, step)
  );

  useEffect(() => {
    setText(value === null ? "" : formatNumeric(value, step));
  }, [value, step]);

  const handleSliderChange = (next: number | readonly number[]) => {
    const picked = Array.isArray(next) ? next[0] : next;
    if (typeof picked !== "number" || !Number.isFinite(picked)) return;
    const clamped = clamp(picked, min, max);
    onChange(clamped);
  };

  const handleInputChange = (raw: string) => {
    setText(raw);
    if (raw.trim() === "") {
      if (onResetAuto) onResetAuto();
      return;
    }
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= min && parsed <= max) {
      onChange(parsed);
    }
  };

  const handleInputBlur = () => {
    if (text.trim() === "") {
      if (onResetAuto) {
        onResetAuto();
      } else {
        setText(formatNumeric(effectiveValue, step));
      }
      return;
    }
    const parsed = Number(text);
    if (!Number.isFinite(parsed)) {
      setText(value === null ? "" : formatNumeric(value, step));
      return;
    }
    const clamped = clamp(parsed, min, max);
    const finalized = snapStep
      ? clamp(Math.round(clamped / step) * step, min, max)
      : clamped;
    onChange(finalized);
    setText(formatNumeric(finalized, step));
  };

  return (
    <div
      className={cn(
        "space-y-2 rounded-lg border border-border/75 bg-[var(--surface-subtle)] p-2.5",
        className
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <Label
            htmlFor={inputId}
            className="truncate text-xs font-medium text-muted-foreground"
          >
            {label}
          </Label>
          {isAuto && (
            <Badge
              variant="secondary"
              className="h-4.5 px-1.5 font-mono text-[10px] font-normal"
            >
              自动
            </Badge>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {!isAuto && onResetAuto && (
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type="button"
                    size="icon-xs"
                    variant="ghost"
                    onClick={onResetAuto}
                    aria-label={`恢复${label}自动默认值`}
                    className="size-6 text-muted-foreground hover:text-foreground"
                  />
                }
              >
                <RotateCcw className="size-3" />
              </TooltipTrigger>
              <TooltipContent>恢复自动默认值</TooltipContent>
            </Tooltip>
          )}

          <div className="relative flex items-center">
            <Input
              id={inputId}
              type="number"
              min={min}
              max={max}
              step={step}
              value={text}
              placeholder={
                isAuto
                  ? autoLabel ?? formatNumeric(effectiveValue, step)
                  : undefined
              }
              onChange={(e) => handleInputChange(e.target.value)}
              onBlur={handleInputBlur}
              className={cn(
                "h-6.5 bg-background px-2 text-right font-mono text-xs tabular-nums [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none",
                isAuto && autoLabel ? "w-[96px]" : "w-[78px]",
                unit && "pr-5"
              )}
            />
            {unit && (
              <span className="pointer-events-none absolute right-2 text-[10px] text-muted-foreground">
                {unit}
              </span>
            )}
          </div>
        </div>
      </div>

      <div className="px-0.5 py-1">
        <Slider
          value={[effectiveValue]}
          min={min}
          max={max}
          step={step}
          aria-label={label}
          onValueChange={handleSliderChange}
          className={cn(isAuto && "opacity-75")}
        />
      </div>

      <div className="flex items-center justify-between gap-2 text-[10px] text-muted-foreground/85 tabular-nums">
        <span>
          {formatNumeric(min, step)}
          {unit ?? ""}
        </span>
        {hint && <span className="truncate">{hint}</span>}
        <span>
          {formatNumeric(max, step)}
          {unit ?? ""}
        </span>
      </div>
    </div>
  );
}

interface SeedFieldProps {
  value: string;
  onChange: (value: string) => void;
  className?: string;
}

export function SeedField({ value, onChange, className }: SeedFieldProps) {
  const inputId = useId();

  const rollRandomSeed = () => {
    const next = Math.floor(Math.random() * 2_147_483_647);
    onChange(String(next));
  };

  return (
    <div
      className={cn(
        "flex flex-col justify-between space-y-2 rounded-lg border border-border/75 bg-[var(--surface-subtle)] p-2.5",
        className
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <Label
          htmlFor={inputId}
          className="text-xs font-medium text-muted-foreground"
        >
          随机种子 Seed
        </Label>
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                type="button"
                size="xs"
                variant="ghost"
                onClick={rollRandomSeed}
                className="h-5.5 gap-1 px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
              />
            }
          >
            <Dices className="size-3" />
            随机
          </TooltipTrigger>
          <TooltipContent>生成随机种子</TooltipContent>
        </Tooltip>
      </div>

      <Input
        id={inputId}
        type="number"
        min={0}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="h-7.5 bg-background font-mono text-xs tabular-nums [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
      />
    </div>
  );
}
