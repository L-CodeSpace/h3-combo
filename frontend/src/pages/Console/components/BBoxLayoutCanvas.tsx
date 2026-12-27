import {
  Crosshair,
  Move,
  SquareDashedMousePointer,
  Trash2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import type { BBoxAction, BBoxRegionSpec } from "../types";

const BOX_COLORS = [
  { border: "#3b82f6", bg: "rgba(59, 130, 246, 0.16)", badge: "bg-blue-500" },
  { border: "#10b981", bg: "rgba(16, 185, 129, 0.16)", badge: "bg-emerald-500" },
  { border: "#f59e0b", bg: "rgba(245, 158, 11, 0.16)", badge: "bg-amber-500" },
  { border: "#ec4899", bg: "rgba(236, 72, 153, 0.16)", badge: "bg-pink-500" },
  { border: "#8b5cf6", bg: "rgba(139, 92, 246, 0.16)", badge: "bg-violet-500" },
  { border: "#06b6d4", bg: "rgba(6, 182, 212, 0.16)", badge: "bg-cyan-500" },
];

const ACTION_OPTIONS: ReadonlyArray<{
  value: BBoxAction;
  label: string;
}> = [
  { value: "place", label: "精准生成" },
  { value: "edit", label: "局部改写" },
  { value: "move", label: "移动物体" },
  { value: "remove", label: "消除移除" },
];

interface DraftRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

interface BBoxLayoutCanvasProps {
  width: number;
  height: number;
  sourceFile?: File | null;
  refImageCount: number;
  boxes: BBoxRegionSpec[];
  onChange: (next: BBoxRegionSpec[]) => void;
}

function toNormalizedBBox(
  rect: DraftRect
): [number, number, number, number] | null {
  const xmin = Math.round(Math.min(rect.x0, rect.x1) * 1000);
  const xmax = Math.round(Math.max(rect.x0, rect.x1) * 1000);
  const ymin = Math.round(Math.min(rect.y0, rect.y1) * 1000);
  const ymax = Math.round(Math.max(rect.y0, rect.y1) * 1000);
  if (xmax - xmin < 20 || ymax - ymin < 20) return null;
  return [
    Math.max(0, Math.min(999, ymin)),
    Math.max(0, Math.min(999, xmin)),
    Math.max(1, Math.min(1000, ymax)),
    Math.max(1, Math.min(1000, xmax)),
  ];
}

export function BBoxLayoutCanvas({
  width,
  height,
  sourceFile = null,
  refImageCount,
  boxes,
  onChange,
}: BBoxLayoutCanvasProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [bgUrl, setBgUrl] = useState<string | null>(null);
  const [draft, setDraft] = useState<DraftRect | null>(null);
  const [defaultAction, setDefaultAction] = useState<BBoxAction>(
    sourceFile ? "edit" : "place"
  );
  /** 当用户点击某个 move 区域上的“框原位置”时，下一次拉框会写入该区域的 source_bbox */
  const [pickingSourceForId, setPickingSourceForId] = useState<string | null>(
    null
  );

  useEffect(() => {
    if (!sourceFile) {
      setBgUrl(null);
      return;
    }
    const url = URL.createObjectURL(sourceFile);
    setBgUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [sourceFile]);

  const getRelativePos = (evt: React.PointerEvent<HTMLDivElement>) => {
    const stage = stageRef.current;
    if (!stage) return null;
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (evt.clientY - rect.top) / rect.height)),
    };
  };

  const handlePointerDown = (evt: React.PointerEvent<HTMLDivElement>) => {
    const pos = getRelativePos(evt);
    if (!pos) return;
    stageRef.current?.setPointerCapture(evt.pointerId);
    setDraft({ x0: pos.x, y0: pos.y, x1: pos.x, y1: pos.y });
  };

  const handlePointerMove = (evt: React.PointerEvent<HTMLDivElement>) => {
    if (!draft) return;
    const pos = getRelativePos(evt);
    if (!pos) return;
    setDraft((prev) => (prev ? { ...prev, x1: pos.x, y1: pos.y } : null));
  };

  const handlePointerUp = () => {
    if (!draft) return;
    const normalized = toNormalizedBBox(draft);
    setDraft(null);
    if (!normalized) return;

    if (pickingSourceForId) {
      onChange(
        boxes.map((b) =>
          b.id === pickingSourceForId ? { ...b, source_bbox: normalized } : b
        )
      );
      setPickingSourceForId(null);
      return;
    }

    if (boxes.length >= 12) return;
    const nextNum = boxes.length + 1;
    onChange([
      ...boxes,
      {
        id: `box_${nextNum}`,
        action: defaultAction,
        bbox: normalized,
        source_bbox: null,
        description: "",
        ref_image_index: null,
      },
    ]);
  };

  const updateBox = (id: string, patch: Partial<BBoxRegionSpec>) => {
    onChange(boxes.map((b) => (b.id === id ? { ...b, ...patch } : b)));
  };

  const removeBox = (id: string) => {
    if (pickingSourceForId === id) setPickingSourceForId(null);
    onChange(boxes.filter((b) => b.id !== id));
  };

  const aspectRatio = Math.max(0.4, Math.min(2.4, width / Math.max(height, 1)));

  return (
    <div className="space-y-3 rounded-xl border border-primary/25 bg-[var(--surface-subtle)] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-medium">
          <SquareDashedMousePointer className="size-3.5 text-primary" />
          <span>FLUX.3 坐标框精准排版与局部编辑（0–1000 网格）</span>
          <Badge variant="secondary" className="h-5 font-mono text-[10px]">
            {boxes.length} / 12
          </Badge>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex items-center rounded-md border border-border bg-background p-0.5 text-[11px]">
            {ACTION_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => {
                  setDefaultAction(opt.value);
                  setPickingSourceForId(null);
                }}
                className={cn(
                  "rounded px-2 py-0.5 transition-colors",
                  defaultAction === opt.value
                    ? "bg-primary font-semibold text-primary-foreground"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {boxes.length > 0 && (
            <Button
              type="button"
              size="xs"
              variant="ghost"
              onClick={() => {
                setPickingSourceForId(null);
                onChange([]);
              }}
              className="h-6 px-2 text-[11px] text-muted-foreground hover:text-destructive"
            >
              清空全部
            </Button>
          )}
        </div>
      </div>

      {pickingSourceForId && (
        <div className="flex items-center justify-between gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-700 dark:text-amber-300">
          <span className="inline-flex items-center gap-1.5">
            <Move className="size-3.5" />
            请在画布上拖拽框出「{pickingSourceForId}」要移动物体的原位置
          </span>
          <button
            type="button"
            onClick={() => setPickingSourceForId(null)}
            className="underline"
          >
            取消
          </button>
        </div>
      )}

      {/* 交互拉框画布 */}
      <div
        ref={stageRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        style={{
          aspectRatio: `${aspectRatio}`,
          backgroundImage: bgUrl
            ? undefined
            : "linear-gradient(to right, rgba(148,163,184,0.16) 1px, transparent 1px), linear-gradient(to bottom, rgba(148,163,184,0.16) 1px, transparent 1px)",
          backgroundSize: bgUrl ? undefined : "10% 10%",
        }}
        className="relative mx-auto max-h-72 w-full max-w-lg cursor-crosshair overflow-hidden rounded-lg border border-border bg-background select-none touch-none"
      >
        {bgUrl ? (
          <img
            src={bgUrl}
            alt="坐标框参考底图"
            draggable={false}
            className="pointer-events-none h-full w-full object-fill"
          />
        ) : (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-background/85 px-3 py-1 text-[11px] text-muted-foreground shadow-2xs ring-1 ring-border/70">
              <Crosshair className="size-3 text-primary" />
              按住鼠标拖拽画框（上传参考图后自动作为底图）
            </span>
          </div>
        )}

        {/* 已创建的坐标框 */}
        {boxes.map((box, idx) => {
          const theme = BOX_COLORS[idx % BOX_COLORS.length]!;
          const [ymin, xmin, ymax, xmax] = box.bbox;
          const src = box.source_bbox;
          return (
            <div key={box.id}>
              {src && (
                <div
                  style={{
                    top: `${src[0] / 10}%`,
                    left: `${src[1] / 10}%`,
                    height: `${(src[2] - src[0]) / 10}%`,
                    width: `${(src[3] - src[1]) / 10}%`,
                    borderColor: theme.border,
                  }}
                  className="pointer-events-none absolute border-2 border-dashed bg-black/10"
                >
                  <span
                    className={cn(
                      "inline-block rounded-br px-1 py-0.5 font-mono text-[9px] font-semibold text-white",
                      theme.badge
                    )}
                  >
                    原位置
                  </span>
                </div>
              )}
              <div
                style={{
                  top: `${ymin / 10}%`,
                  left: `${xmin / 10}%`,
                  height: `${(ymax - ymin) / 10}%`,
                  width: `${(xmax - xmin) / 10}%`,
                  borderColor: theme.border,
                  backgroundColor: theme.bg,
                }}
                className="pointer-events-none absolute border-2"
              >
                <span
                  className={cn(
                    "inline-block rounded-br px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white shadow-2xs",
                    theme.badge
                  )}
                >
                  #{idx + 1}{" "}
                  {ACTION_OPTIONS.find((a) => a.value === box.action)?.label}
                </span>
              </div>
            </div>
          );
        })}

        {/* 正在拖拽绘制中的临时框 */}
        {draft && (
          <div
            style={{
              top: `${Math.min(draft.y0, draft.y1) * 100}%`,
              left: `${Math.min(draft.x0, draft.x1) * 100}%`,
              height: `${Math.abs(draft.y1 - draft.y0) * 100}%`,
              width: `${Math.abs(draft.x1 - draft.x0) * 100}%`,
            }}
            className="pointer-events-none absolute border-2 border-dashed border-primary bg-primary/15"
          />
        )}
      </div>

      {/* 区域描述编辑清单 */}
      {boxes.length > 0 && (
        <div className="space-y-1.5">
          {boxes.map((box, idx) => {
            const theme = BOX_COLORS[idx % BOX_COLORS.length]!;
            return (
              <div
                key={box.id}
                className="flex flex-wrap items-center gap-1.5 rounded-lg border border-border/80 bg-background p-2 text-xs"
              >
                <span
                  className={cn(
                    "inline-flex size-5 shrink-0 items-center justify-center rounded font-mono text-[10px] font-semibold text-white",
                    theme.badge
                  )}
                >
                  {idx + 1}
                </span>

                <select
                  aria-label={`区域 ${idx + 1} 动作`}
                  value={box.action}
                  onChange={(e) =>
                    updateBox(box.id, { action: e.target.value as BBoxAction })
                  }
                  className="h-7 rounded-md border border-border bg-background px-1.5 text-[11px] outline-none focus:border-primary"
                >
                  {ACTION_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>

                <Input
                  value={box.description}
                  onChange={(e) =>
                    updateBox(box.id, { description: e.target.value })
                  }
                  placeholder={
                    box.action === "remove"
                      ? "可选：说明要消除的元素（如：移除路人）"
                      : "输入该框内的画面内容或修改要求..."
                  }
                  className="h-7 min-w-[160px] flex-1 bg-background text-xs"
                />

                {refImageCount > 0 && (
                  <select
                    aria-label={`区域 ${idx + 1} 绑定参考图`}
                    value={box.ref_image_index ?? ""}
                    onChange={(e) =>
                      updateBox(box.id, {
                        ref_image_index: e.target.value
                          ? Number(e.target.value)
                          : null,
                      })
                    }
                    className="h-7 rounded-md border border-border bg-background px-1.5 font-mono text-[10px] outline-none focus:border-primary"
                  >
                    <option value="">不绑参考图</option>
                    {Array.from({ length: refImageCount }, (_, i) => (
                      <option key={i + 1} value={i + 1}>
                        绑定 &lt;Picture {i + 1}&gt;
                      </option>
                    ))}
                  </select>
                )}

                {box.action === "move" && (
                  <Button
                    type="button"
                    size="xs"
                    variant={
                      pickingSourceForId === box.id ? "default" : "outline"
                    }
                    onClick={() =>
                      setPickingSourceForId((prev) =>
                        prev === box.id ? null : box.id
                      )
                    }
                    className="h-7 gap-1 px-2 text-[10px]"
                  >
                    <Move className="size-3" />
                    {box.source_bbox ? "重画原位置" : "框原位置"}
                  </Button>
                )}

                <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                  [{box.bbox.join(", ")}]
                </span>

                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  onClick={() => removeBox(box.id)}
                  aria-label={`删除区域 ${idx + 1}`}
                  className="size-6 text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="size-3" />
                </Button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
