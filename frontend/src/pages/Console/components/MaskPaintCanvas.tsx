import { Brush, Eraser, Undo2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

interface NormalizedPoint {
  x: number;
  y: number;
}

interface Stroke {
  points: NormalizedPoint[];
  /** 画笔直径占画布宽度的比例 */
  sizeRatio: number;
}

interface MaskPaintCanvasProps {
  sourceFile: File;
  onMaskChange: (maskFile: File | null) => void;
}

export function MaskPaintCanvas({
  sourceFile,
  onMaskChange,
}: MaskPaintCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const drawingRef = useRef(false);
  const strokesRef = useRef<Stroke[]>([]);

  const [imageUrl, setImageUrl] = useState<string>("");
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({
    w: 1024,
    h: 1024,
  });
  const [brushSize, setBrushSize] = useState<number>(36);
  const [strokeCount, setStrokeCount] = useState<number>(0);

  // 当源图片改变时重置涂抹记录
  useEffect(() => {
    const url = URL.createObjectURL(sourceFile);
    setImageUrl(url);
    strokesRef.current = [];
    setStrokeCount(0);
    onMaskChange(null);

    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      setNaturalSize({
        w: img.naturalWidth || 1024,
        h: img.naturalHeight || 1024,
      });
    };
    img.src = url;

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [sourceFile, onMaskChange]);

  const redrawOverlay = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(244, 63, 94, 0.56)";
    ctx.fillStyle = "rgba(244, 63, 94, 0.56)";

    for (const stroke of strokesRef.current) {
      if (stroke.points.length === 0) continue;
      const pxWidth = Math.max(4, stroke.sizeRatio * w);
      ctx.lineWidth = pxWidth;
      if (stroke.points.length === 1) {
        const pt = stroke.points[0]!;
        ctx.beginPath();
        ctx.arc(pt.x * w, pt.y * h, pxWidth / 2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        const first = stroke.points[0]!;
        ctx.moveTo(first.x * w, first.y * h);
        for (let i = 1; i < stroke.points.length; i += 1) {
          const pt = stroke.points[i]!;
          ctx.lineTo(pt.x * w, pt.y * h);
        }
        ctx.stroke();
      }
    }
  }, []);

  const exportMaskFile = useCallback(() => {
    if (strokesRef.current.length === 0) {
      onMaskChange(null);
      return;
    }
    const offscreen = document.createElement("canvas");
    const targetW = Math.min(naturalSize.w, 2048);
    const scale = targetW / Math.max(naturalSize.w, 1);
    const targetH = Math.max(64, Math.round(naturalSize.h * scale));
    offscreen.width = targetW;
    offscreen.height = targetH;

    const ctx = offscreen.getContext("2d");
    if (!ctx) return;

    // 黑色=保留原图，白色=重绘区域
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, targetW, targetH);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#ffffff";
    ctx.fillStyle = "#ffffff";

    for (const stroke of strokesRef.current) {
      if (stroke.points.length === 0) continue;
      const pxWidth = Math.max(4, stroke.sizeRatio * targetW);
      ctx.lineWidth = pxWidth;
      if (stroke.points.length === 1) {
        const pt = stroke.points[0]!;
        ctx.beginPath();
        ctx.arc(pt.x * targetW, pt.y * targetH, pxWidth / 2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        const first = stroke.points[0]!;
        ctx.moveTo(first.x * targetW, first.y * targetH);
        for (let i = 1; i < stroke.points.length; i += 1) {
          const pt = stroke.points[i]!;
          ctx.lineTo(pt.x * targetW, pt.y * targetH);
        }
        ctx.stroke();
      }
    }

    offscreen.toBlob((blob) => {
      if (!blob) return;
      const maskFile = new File([blob], "inpaint_mask.png", {
        type: "image/png",
      });
      onMaskChange(maskFile);
    }, "image/png");
  }, [naturalSize, onMaskChange]);

  const getNormalizedPoint = (
    evt: React.PointerEvent<HTMLCanvasElement>
  ): NormalizedPoint | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (evt.clientY - rect.top) / rect.height)),
    };
  };

  const handlePointerDown = (evt: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.setPointerCapture(evt.pointerId);
    const pt = getNormalizedPoint(evt);
    if (!pt) return;
    const rect = canvas.getBoundingClientRect();
    drawingRef.current = true;
    strokesRef.current.push({
      points: [pt],
      sizeRatio: brushSize / Math.max(rect.width, 200),
    });
    redrawOverlay();
  };

  const handlePointerMove = (evt: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    const pt = getNormalizedPoint(evt);
    if (!pt) return;
    const active = strokesRef.current[strokesRef.current.length - 1];
    if (!active) return;
    active.points.push(pt);
    redrawOverlay();
  };

  const handlePointerUp = () => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    setStrokeCount(strokesRef.current.length);
    exportMaskFile();
  };

  const handleUndo = () => {
    if (strokesRef.current.length === 0) return;
    strokesRef.current.pop();
    setStrokeCount(strokesRef.current.length);
    redrawOverlay();
    exportMaskFile();
  };

  const handleClear = () => {
    strokesRef.current = [];
    setStrokeCount(0);
    redrawOverlay();
    onMaskChange(null);
  };

  return (
    <div className="space-y-2.5 rounded-xl border border-rose-500/30 bg-background p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-medium">
          <Brush className="size-3.5 text-rose-500" />
          <span>画笔涂抹重绘区域</span>
          <Badge variant="secondary" className="h-5 text-[10px] font-normal">
            {strokeCount > 0 ? `已涂抹 ${strokeCount} 笔` : "涂抹想要修改的局部"}
          </Badge>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <label className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
            <span>笔刷</span>
            <input
              type="range"
              min={12}
              max={84}
              step={4}
              value={brushSize}
              onChange={(e) => setBrushSize(Number(e.target.value))}
              className="h-1.5 w-20 accent-rose-500"
            />
            <span className="w-6 font-mono tabular-nums">{brushSize}</span>
          </label>
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={strokeCount === 0}
            onClick={handleUndo}
            className="h-6 gap-1 px-2 text-[11px]"
          >
            <Undo2 className="size-3" />
            撤销
          </Button>
          <Button
            type="button"
            size="xs"
            variant="ghost"
            disabled={strokeCount === 0}
            onClick={handleClear}
            className="h-6 gap-1 px-2 text-[11px] text-muted-foreground hover:text-destructive"
          >
            <Eraser className="size-3" />
            清空
          </Button>
        </div>
      </div>

      <div className="relative mx-auto w-full max-w-md overflow-hidden rounded-lg border border-border bg-black/5 select-none">
        {imageUrl && (
          <img
            src={imageUrl}
            alt="待涂抹原图"
            draggable={false}
            className="block max-h-72 w-full object-contain"
          />
        )}
        <canvas
          ref={canvasRef}
          width={640}
          height={Math.max(
            180,
            Math.round((640 * naturalSize.h) / Math.max(naturalSize.w, 1))
          )}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="absolute inset-0 h-full w-full cursor-crosshair touch-none"
        />
      </div>

      <p className="text-[11px] text-muted-foreground">
        红色涂抹区域将按你的画面描述重新绘制，未涂抹部分保持原图不动。
      </p>
    </div>
  );
}
