import {
  Brush,
  Palette,
  Sparkles,
  SquareDashedMousePointer,
} from "lucide-react";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import { IMAGE_STYLE_PRESETS, QWEN_LAYER_MODE_OPTIONS } from "../constants";
import type { BBoxRegionSpec, QwenLayerMode } from "../types";
import { BBoxLayoutCanvas } from "./BBoxLayoutCanvas";
import { MaskPaintCanvas } from "./MaskPaintCanvas";

interface ImageSpecialPanelsProps {
  isQwenImageModel: boolean;
  isFlux3ImageModel: boolean;
  supportsMaskPaint: boolean;
  stylePreset: string;
  onStylePresetChange: (value: string) => void;
  transparentBg: boolean;
  onTransparentBgChange: (checked: boolean) => void;
  qwenLayerMode: QwenLayerMode;
  onSelectQwenLayerMode: (mode: QwenLayerMode) => void;
  posterText: string;
  onPosterTextChange: (value: string) => void;
  bboxEnabled: boolean;
  onBBoxEnabledChange: (checked: boolean) => void;
  boundingBoxes: BBoxRegionSpec[];
  onBoundingBoxesChange: (boxes: BBoxRegionSpec[]) => void;
  maskEnabled: boolean;
  onMaskEnabledChange: (checked: boolean) => void;
  onMaskChange: (maskFile: File | null) => void;
  hasMask: boolean;
  width: number;
  height: number;
  refImages: File[];
}

export function ImageSpecialPanels({
  isQwenImageModel,
  isFlux3ImageModel,
  supportsMaskPaint,
  stylePreset,
  onStylePresetChange,
  transparentBg,
  onTransparentBgChange,
  qwenLayerMode,
  onSelectQwenLayerMode,
  posterText,
  onPosterTextChange,
  bboxEnabled,
  onBBoxEnabledChange,
  boundingBoxes,
  onBoundingBoxesChange,
  maskEnabled,
  onMaskEnabledChange,
  onMaskChange,
  hasMask,
  width,
  height,
  refImages,
}: ImageSpecialPanelsProps) {
  const firstRefFile = refImages[0] ?? null;

  return (
    <>
      {/* 通用一键画风预设条 */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
          <Palette className="size-3" />
          画风预设：
        </span>
        {IMAGE_STYLE_PRESETS.map((preset) => {
          const active = stylePreset === preset.value;
          return (
            <button
              key={preset.label}
              type="button"
              onClick={() => onStylePresetChange(active ? "" : preset.value)}
              title={preset.value}
              className={cn(
                "rounded-full border px-2.5 py-0.5 text-[11px] transition-colors",
                active
                  ? "border-primary bg-primary/12 font-medium text-primary"
                  : "border-border bg-background text-muted-foreground hover:border-primary/40 hover:text-foreground"
              )}
            >
              {preset.label}
            </button>
          );
        })}
      </div>

      {/* Qwen-Image 2.1 / Turbo 专属：原生 RGBA 透明通道 / 一键抠图 / 文字海报 */}
      {isQwenImageModel && (
        <div className="space-y-3 rounded-xl border border-primary/25 bg-primary/4 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground">
              <Sparkles className="size-3.5 text-primary" />
              Qwen-Image 2.1 专属能力（原生 RGBA 透明通道 & 精准排版）
            </span>
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs">
              <span className="text-muted-foreground">透明底 PNG</span>
              <Switch
                size="sm"
                checked={transparentBg}
                onCheckedChange={(checked) => {
                  onTransparentBgChange(checked);
                  if (checked && qwenLayerMode === "none") {
                    onSelectQwenLayerMode("rgba_generate");
                  } else if (
                    !checked &&
                    (qwenLayerMode === "rgba_generate" ||
                      qwenLayerMode === "extract_subject")
                  ) {
                    onSelectQwenLayerMode("none");
                  }
                }}
              />
            </label>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {QWEN_LAYER_MODE_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => onSelectQwenLayerMode(opt.value)}
                title={opt.hint}
                className={cn(
                  "rounded-lg border px-2.5 py-1 text-xs transition-colors",
                  qwenLayerMode === opt.value
                    ? "border-primary bg-primary/12 font-semibold text-primary"
                    : "border-border bg-background text-muted-foreground hover:text-foreground"
                )}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {qwenLayerMode === "poster_text" && (
            <div className="space-y-1">
              <Label
                htmlFor="i-poster-text"
                className="text-[11px] text-muted-foreground"
              >
                画面精准呈现文字（支持中英文标题/标语）
              </Label>
              <Input
                id="i-poster-text"
                value={posterText}
                onChange={(e) => onPosterTextChange(e.target.value)}
                placeholder="例如：夏日冰咖节 SUMMER COFFEE 2026"
                className="h-8 bg-background text-xs"
              />
            </div>
          )}
        </div>
      )}

      {/* FLUX.3 Image Klein 专属：交互式 0–1000 坐标框画布 */}
      {isFlux3ImageModel && (
        <div className="space-y-3 rounded-xl border border-primary/25 bg-primary/4 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground">
              <SquareDashedMousePointer className="size-3.5 text-primary" />
              坐标框精准排版 / 局部改移删（0–1000 归一化）
            </span>
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs">
              <span className="text-muted-foreground">
                {bboxEnabled
                  ? `已启用（${boundingBoxes.length} 个区域）`
                  : "开启拉框编辑器"}
              </span>
              <Switch
                size="sm"
                checked={bboxEnabled}
                onCheckedChange={onBBoxEnabledChange}
              />
            </label>
          </div>

          {bboxEnabled && (
            <BBoxLayoutCanvas
              width={width}
              height={height}
              sourceFile={firstRefFile}
              refImageCount={refImages.length}
              boxes={boundingBoxes}
              onChange={onBoundingBoxesChange}
            />
          )}
        </div>
      )}

      {/* 画笔局部涂抹重绘（向 H3-Image 33B 与 Qwen-Image 2.1 开放，上传参考图后可一键涂抹蒙版） */}
      {supportsMaskPaint && firstRefFile && (
        <div className="space-y-3 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground">
              <Brush className="size-3.5 text-rose-500" />
              画笔局部涂抹重绘（针对第 1 张参考图）
            </span>
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs">
              <span className="text-muted-foreground">
                {maskEnabled
                  ? hasMask
                    ? "已绘制蒙版"
                    : "已开启画笔"
                  : "开启局部涂抹"}
              </span>
              <Switch
                size="sm"
                checked={maskEnabled}
                onCheckedChange={onMaskEnabledChange}
              />
            </label>
          </div>

          {maskEnabled && (
            <MaskPaintCanvas
              sourceFile={firstRefFile}
              onMaskChange={onMaskChange}
            />
          )}
        </div>
      )}
    </>
  );
}
