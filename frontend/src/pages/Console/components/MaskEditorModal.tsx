import {
  Check,
  Eraser,
  FlipHorizontal2,
  Paintbrush,
  RotateCcw,
  Square,
  Trash2,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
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

interface MaskEditorModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  canvasFile: File | null;
  initialMaskFile?: File | null;
  onConfirm: (maskFile: File) => void;
}

type ToolMode = "brush" | "eraser";

const MAX_UNDO_STEPS = 20;

export function MaskEditorModal({
  open,
  onOpenChange,
  canvasFile,
  initialMaskFile = null,
  onConfirm,
}: MaskEditorModalProps) {
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({
    w: 0,
    h: 0,
  });
  const [tool, setTool] = useState<ToolMode>("brush");
  const [brushPercent, setBrushPercent] = useState<number>(6);
  const [undoCount, setUndoCount] = useState<number>(0);
  const [hasPaint, setHasPaint] = useState<boolean>(false);
  const [saving, setSaving] = useState<boolean>(false);

  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const isDrawingRef = useRef<boolean>(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    if (!open || !canvasFile) {
      setImageUrl(null);
      setNaturalSize({ w: 0, h: 0 });
      undoStackRef.current = [];
      setUndoCount(0);
      setHasPaint(false);
      return;
    }
    const url = URL.createObjectURL(canvasFile);
    setImageUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [open, canvasFile]);

  const recalcHasPaint = useCallback(() => {
    const canvas = maskCanvasRef.current;
    if (!canvas || canvas.width === 0 || canvas.height === 0) {
      setHasPaint(false);
      return;
    }
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    for (let i = 3; i < data.length; i += 16) {
      if ((data[i] ?? 0) > 8) {
        setHasPaint(true);
        return;
      }
    }
    setHasPaint(false);
  }, []);

  const pushUndoSnapshot = useCallback(() => {
    const canvas = maskCanvasRef.current;
    if (!canvas || canvas.width === 0 || canvas.height === 0) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const snap = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const next = [...undoStackRef.current, snap].slice(-MAX_UNDO_STEPS);
    undoStackRef.current = next;
    setUndoCount(next.length);
  }, []);

  // 底图加载完毕后初始化画布尺寸，并可选回填已有遮罩
  const handleBaseImageLoad = useCallback(
    (img: HTMLImageElement) => {
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      if (!w || !h) return;
      setNaturalSize({ w, h });
      const canvas = maskCanvasRef.current;
      if (!canvas) return;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);
      undoStackRef.current = [];
      setUndoCount(0);
      setHasPaint(false);

      if (initialMaskFile) {
        const maskUrl = URL.createObjectURL(initialMaskFile);
        const maskImg = new Image();
        maskImg.onload = () => {
          const tmp = document.createElement("canvas");
          tmp.width = w;
          tmp.height = h;
          const tmpCtx = tmp.getContext("2d", { willReadFrequently: true });
          if (tmpCtx) {
            tmpCtx.drawImage(maskImg, 0, 0, w, h);
            const src = tmpCtx.getImageData(0, 0, w, h);
            const dst = ctx.createImageData(w, h);
            for (let i = 0; i < src.data.length; i += 4) {
              const lum =
                ((src.data[i] ?? 0) +
                  (src.data[i + 1] ?? 0) +
                  (src.data[i + 2] ?? 0)) /
                3;
              if (lum > 12) {
                dst.data[i] = 239;
                dst.data[i + 1] = 68;
                dst.data[i + 2] = 68;
                dst.data[i + 3] = Math.round(lum);
              }
            }
            ctx.putImageData(dst, 0, 0);
            recalcHasPaint();
          }
          URL.revokeObjectURL(maskUrl);
        };
        maskImg.onerror = () => URL.revokeObjectURL(maskUrl);
        maskImg.src = maskUrl;
      }
    },
    [initialMaskFile, recalcHasPaint]
  );

  const brushRadiusPx = Math.max(
    4,
    Math.round((Math.max(naturalSize.w, naturalSize.h) * brushPercent) / 100)
  );

  const getCanvasPoint = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    return { x, y };
  };

  const drawSegment = (
    from: { x: number; y: number },
    to: { x: number; y: number }
  ) => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = brushRadiusPx;
    if (tool === "eraser") {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
      ctx.fillStyle = "rgba(0,0,0,1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "rgba(239, 68, 68, 1)";
      ctx.fillStyle = "rgba(239, 68, 68, 1)";
    }
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(to.x, to.y, brushRadiusPx / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (naturalSize.w <= 0) return;
    e.preventDefault();
    const pt = getCanvasPoint(e);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    pushUndoSnapshot();
    isDrawingRef.current = true;
    lastPointRef.current = pt;
    drawSegment(pt, pt);
    if (tool === "brush") setHasPaint(true);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current) return;
    const pt = getCanvasPoint(e);
    if (!pt || !lastPointRef.current) return;
    drawSegment(lastPointRef.current, pt);
    lastPointRef.current = pt;
  };

  const handlePointerUp = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    lastPointRef.current = null;
    recalcHasPaint();
  };

  const handleUndo = () => {
    const canvas = maskCanvasRef.current;
    if (!canvas || undoStackRef.current.length === 0) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const prev = undoStackRef.current.pop();
    if (prev) {
      ctx.putImageData(prev, 0, 0);
      setUndoCount(undoStackRef.current.length);
      recalcHasPaint();
    }
  };

  const handleClear = () => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    pushUndoSnapshot();
    const ctx = canvas.getContext("2d");
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
    setHasPaint(false);
  };

  const handleFillAll = () => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    pushUndoSnapshot();
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "rgba(239, 68, 68, 1)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setHasPaint(true);
  };

  const handleInvert = () => {
    const canvas = maskCanvasRef.current;
    if (!canvas || canvas.width === 0 || canvas.height === 0) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    pushUndoSnapshot();
    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const d = imgData.data;
    for (let i = 0; i < d.length; i += 4) {
      const nextAlpha = 255 - (d[i + 3] ?? 0);
      d[i] = 239;
      d[i + 1] = 68;
      d[i + 2] = 68;
      d[i + 3] = nextAlpha;
    }
    ctx.putImageData(imgData, 0, 0);
    recalcHasPaint();
  };

  const handleConfirm = async () => {
    const canvas = maskCanvasRef.current;
    if (!canvas || canvas.width === 0 || canvas.height === 0) return;
    if (!hasPaint) {
      toast.warning("请先用画笔涂抹需要局部重绘的区域");
      return;
    }
    setSaving(true);
    try {
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return;
      const src = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const out = document.createElement("canvas");
      out.width = canvas.width;
      out.height = canvas.height;
      const outCtx = out.getContext("2d");
      if (!outCtx) return;
      const dst = outCtx.createImageData(out.width, out.height);
      for (let i = 0; i < src.data.length; i += 4) {
        const val = (src.data[i + 3] ?? 0) > 8 ? 255 : 0;
        dst.data[i] = val;
        dst.data[i + 1] = val;
        dst.data[i + 2] = val;
        dst.data[i + 3] = 255;
      }
      outCtx.putImageData(dst, 0, 0);
      const blob = await new Promise<Blob | null>((resolve) =>
        out.toBlob(resolve, "image/png")
      );
      if (!blob) {
        toast.error("导出遮罩图片失败");
        return;
      }
      const maskFile = new File([blob], `mask-${Date.now()}.png`, {
        type: "image/png",
      });
      onConfirm(maskFile);
      onOpenChange(false);
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-sm">
            <Paintbrush className="size-4 text-primary" />
            <span>涂抹局部重绘遮罩（红区 = 重绘，未涂区 = 锁定原图）</span>
          </DialogTitle>
          <DialogDescription className="text-xs">
            导出标准黑白遮罩 PNG（白 255 重绘 / 黑 0 保持原图），可搭配羽化与 FaceFix 精准精修。
            {naturalSize.w > 0 && ` · 原图 ${naturalSize.w}×${naturalSize.h}`}
          </DialogDescription>
        </DialogHeader>

        {/* 工具栏 */}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/80 bg-muted/30 px-2.5 py-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              type="button"
              size="xs"
              variant={tool === "brush" ? "default" : "outline"}
              onClick={() => setTool("brush")}
              className="gap-1"
            >
              <Paintbrush className="size-3" />
              画笔
            </Button>
            <Button
              type="button"
              size="xs"
              variant={tool === "eraser" ? "default" : "outline"}
              onClick={() => setTool("eraser")}
              className="gap-1"
            >
              <Eraser className="size-3" />
              橡皮擦
            </Button>
            <label className="ml-1 flex items-center gap-1.5 text-[11px] text-muted-foreground">
              <span>笔刷</span>
              <input
                type="range"
                min={1}
                max={20}
                step={1}
                value={brushPercent}
                onChange={(e) => setBrushPercent(Number(e.target.value))}
                className="w-24 accent-primary"
              />
              <span className="w-10 font-mono text-[10px] tabular-nums">
                {brushRadiusPx}px
              </span>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-1">
            <Button
              type="button"
              size="xs"
              variant="outline"
              disabled={undoCount === 0}
              onClick={handleUndo}
              title="撤销上一笔"
              className="gap-1"
            >
              <RotateCcw className="size-3" />
              撤销
            </Button>
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={handleInvert}
              title="反转遮罩（未涂区变为重绘区）"
              className="gap-1"
            >
              <FlipHorizontal2 className="size-3" />
              反选
            </Button>
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={handleFillAll}
              title="涂满全图"
              className="gap-1"
            >
              <Square className="size-3" />
              全选
            </Button>
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={handleClear}
              title="清空遮罩"
              className="gap-1 text-destructive hover:text-destructive"
            >
              <Trash2 className="size-3" />
              清空
            </Button>
          </div>
        </div>

        {/* 画布舞台 */}
        <div className="flex max-h-[60vh] min-h-[260px] items-center justify-center overflow-hidden rounded-lg border border-border bg-black/85 p-2 select-none">
          {imageUrl ? (
            <div className="relative inline-flex max-h-[56vh] max-w-full items-center justify-center">
              <img
                src={imageUrl}
                alt="底图"
                draggable={false}
                onLoad={(e) => handleBaseImageLoad(e.currentTarget)}
                className="pointer-events-none block max-h-[56vh] max-w-full object-contain select-none"
              />
              <canvas
                ref={maskCanvasRef}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
                style={{ opacity: 0.58 }}
                className="absolute inset-0 h-full w-full cursor-crosshair touch-none"
              />
            </div>
          ) : (
            <span className="text-xs text-muted-foreground">
              请先选择底图后再涂抹遮罩
            </span>
          )}
        </div>

        <DialogFooter className="flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] text-muted-foreground">
            提示：拖动鼠标或触控笔直接涂抹目标区域，可随时反选或橡皮擦微调。
          </span>
          <div className="flex items-center gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => onOpenChange(false)}
            >
              取消
            </Button>
            <Button
              type="button"
              size="sm"
              disabled={saving || !hasPaint}
              onClick={() => void handleConfirm()}
              className="gap-1.5"
            >
              <Check className="size-3.5" />
              <span>{saving ? "导出遮罩中…" : "确认使用遮罩"}</span>
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
