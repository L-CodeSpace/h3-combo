import { ArrowLeftRight, Columns2 } from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { buildVersionedMediaUrl } from "../services/mediaCache";

export interface CompareImageArtifact {
  filename: string;
  downloadUrl: string;
  sha256?: string;
  label?: string;
}

export interface CompareSideData {
  jobId: string;
  title: string;
  subtitle?: string;
  artifacts: CompareImageArtifact[];
  initialFilename?: string;
}

interface ImageCompareModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  left: CompareSideData | null;
  right: CompareSideData | null;
}

type CompareBackdropMode = "checkerboard" | "black" | "white" | "chroma";

const BACKDROP_OPTIONS: ReadonlyArray<{
  id: CompareBackdropMode;
  label: string;
  swatchClass: string;
  swatchStyle?: CSSProperties;
}> = [
  {
    id: "checkerboard",
    label: "棋盘格",
    swatchClass: "border border-border/80",
    swatchStyle: {
      backgroundColor: "#e2e8f0",
      backgroundImage:
        "conic-gradient(#94a3b8 90deg, transparent 90deg 180deg, #94a3b8 180deg 270deg, transparent 270deg)",
      backgroundSize: "6px 6px",
    },
  },
  {
    id: "black",
    label: "纯黑",
    swatchClass: "bg-black border border-white/30",
  },
  {
    id: "white",
    label: "纯白",
    swatchClass: "bg-white border border-border",
  },
  {
    id: "chroma",
    label: "绿幕",
    swatchClass: "bg-[#00b140] border border-emerald-900/30",
  },
];

const CHECKERBOARD_STAGE_STYLE: CSSProperties = {
  backgroundColor: "var(--muted)",
  backgroundImage:
    "conic-gradient(rgba(148,163,184,0.34) 90deg, transparent 90deg 180deg, rgba(148,163,184,0.34) 180deg 270deg, transparent 270deg)",
  backgroundSize: "18px 18px",
};

function clampPct(val: number): number {
  return Math.max(0, Math.min(100, val));
}

export function ImageCompareModal({
  open,
  onOpenChange,
  left,
  right,
}: ImageCompareModalProps) {
  const [swapped, setSwapped] = useState(false);
  const [splitPct, setSplitPct] = useState(50);
  const [leftFile, setLeftFile] = useState("");
  const [rightFile, setRightFile] = useState("");
  const [backdrop, setBackdrop] = useState<CompareBackdropMode>("black");
  const [dragging, setDragging] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);

  const sideA = swapped ? right : left;
  const sideB = swapped ? left : right;

  useEffect(() => {
    if (!open) return;
    setSwapped(false);
    setSplitPct(50);
    const initA =
      left?.initialFilename || left?.artifacts[0]?.filename || "";
    const initB =
      right?.initialFilename || right?.artifacts[0]?.filename || "";
    setLeftFile(initA);
    setRightFile(initB);
    const hasAlpha =
      initA.toLowerCase().includes("transparent") ||
      initB.toLowerCase().includes("transparent");
    setBackdrop(hasAlpha ? "checkerboard" : "black");
  }, [open, left, right]);

  const activeA = useMemo(() => {
    if (!sideA || sideA.artifacts.length === 0) return null;
    const targetName = swapped ? rightFile : leftFile;
    return (
      sideA.artifacts.find((a) => a.filename === targetName) ??
      sideA.artifacts[0] ??
      null
    );
  }, [sideA, swapped, leftFile, rightFile]);

  const activeB = useMemo(() => {
    if (!sideB || sideB.artifacts.length === 0) return null;
    const targetName = swapped ? leftFile : rightFile;
    return (
      sideB.artifacts.find((a) => a.filename === targetName) ??
      sideB.artifacts[0] ??
      null
    );
  }, [sideB, swapped, leftFile, rightFile]);

  const updateFromClientX = useCallback((clientX: number) => {
    const stage = stageRef.current;
    if (!stage) return;
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const next = clampPct(((clientX - rect.left) / rect.width) * 100);
    setSplitPct(Math.round(next * 10) / 10);
  }, []);

  const handlePointerDown = (evt: ReactPointerEvent<HTMLDivElement>) => {
    evt.currentTarget.setPointerCapture(evt.pointerId);
    setDragging(true);
    updateFromClientX(evt.clientX);
  };

  const handlePointerMove = (evt: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updateFromClientX(evt.clientX);
  };

  const handlePointerUp = (evt: ReactPointerEvent<HTMLDivElement>) => {
    if (evt.currentTarget.hasPointerCapture(evt.pointerId)) {
      evt.currentTarget.releasePointerCapture(evt.pointerId);
    }
    setDragging(false);
  };

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "ArrowLeft") {
        evt.preventDefault();
        setSplitPct((prev) => clampPct(prev - (evt.shiftKey ? 10 : 2)));
      } else if (evt.key === "ArrowRight") {
        evt.preventDefault();
        setSplitPct((prev) => clampPct(prev + (evt.shiftKey ? 10 : 2)));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  const stageBgClass =
    backdrop === "black"
      ? "bg-black"
      : backdrop === "white"
        ? "bg-white"
        : backdrop === "chroma"
          ? "bg-[#00b140]"
          : "";

  const stageStyle: CSSProperties | undefined =
    backdrop === "checkerboard" ? CHECKERBOARD_STAGE_STYLE : undefined;

  const urlA = activeA
    ? buildVersionedMediaUrl(activeA.downloadUrl, activeA.sha256)
    : "";
  const urlB = activeB
    ? buildVersionedMediaUrl(activeB.downloadUrl, activeB.sha256)
    : "";

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-4xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-sm sm:text-base">
            <Columns2 className="size-4 text-primary" />
            <span>双图卷帘对比</span>
          </DialogTitle>
          <DialogDescription className="text-xs">
            左右拖动中线（或使用键盘 ← / → 方向键，按住 Shift 步进 10%）细查构图、材质与抠图边缘。
          </DialogDescription>
        </DialogHeader>

        {sideA && sideB && activeA && activeB && (
          <div className="space-y-3">
            {/* Toolbar: Swap + Backdrop + Per-Side Variant Picker */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => setSwapped((prev) => !prev)}
                  className="h-7 gap-1 px-2 text-[11px]"
                >
                  <ArrowLeftRight className="size-3" />
                  <span>交换左右</span>
                </Button>

                {sideA.artifacts.length > 1 && (
                  <label className="inline-flex items-center gap-1 rounded-md border border-border/80 bg-muted/30 px-2 py-0.5 text-[11px]">
                    <span className="font-medium text-primary">左 A</span>
                    <select
                      aria-label="选择左侧对比图片"
                      value={activeA.filename}
                      onChange={(e) => {
                        if (swapped) setRightFile(e.target.value);
                        else setLeftFile(e.target.value);
                      }}
                      className="h-5.5 bg-transparent font-mono text-[11px] outline-none"
                    >
                      {sideA.artifacts.map((art) => (
                        <option
                          key={art.filename}
                          value={art.filename}
                          className="bg-background text-foreground"
                        >
                          {art.label || art.filename}
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                {sideB.artifacts.length > 1 && (
                  <label className="inline-flex items-center gap-1 rounded-md border border-border/80 bg-muted/30 px-2 py-0.5 text-[11px]">
                    <span className="font-medium text-emerald-600 dark:text-emerald-400">
                      右 B
                    </span>
                    <select
                      aria-label="选择右侧对比图片"
                      value={activeB.filename}
                      onChange={(e) => {
                        if (swapped) setLeftFile(e.target.value);
                        else setRightFile(e.target.value);
                      }}
                      className="h-5.5 bg-transparent font-mono text-[11px] outline-none"
                    >
                      {sideB.artifacts.map((art) => (
                        <option
                          key={art.filename}
                          value={art.filename}
                          className="bg-background text-foreground"
                        >
                          {art.label || art.filename}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
              </div>

              <div
                className="inline-flex items-center rounded-full border border-border/80 bg-muted/40 p-0.5"
                role="group"
                aria-label="对比底色切换"
              >
                {BACKDROP_OPTIONS.map((opt) => {
                  const active = backdrop === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setBackdrop(opt.id)}
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium transition-colors ${
                        active
                          ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      <span
                        aria-hidden="true"
                        style={opt.swatchStyle}
                        className={`size-2.5 shrink-0 rounded-full ${opt.swatchClass}`}
                      />
                      <span>{opt.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Interactive Split Curtain Stage */}
            <div
              ref={stageRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
              style={stageStyle}
              className={`relative flex h-[60vh] max-h-[640px] min-h-[300px] w-full cursor-ew-resize touch-none items-center justify-center overflow-hidden rounded-xl border border-border select-none ${stageBgClass}`}
            >
              {/* Right Image (Base Layer) */}
              <img
                src={urlB}
                alt={`${sideB.title} ${activeB.filename}`}
                draggable={false}
                className="pointer-events-none size-full object-contain"
              />

              {/* Left Image (Clipped Top Layer) */}
              <div
                className="pointer-events-none absolute inset-0"
                style={{
                  clipPath: `inset(0 ${100 - splitPct}% 0 0)`,
                }}
              >
                <img
                  src={urlA}
                  alt={`${sideA.title} ${activeA.filename}`}
                  draggable={false}
                  className="size-full object-contain"
                />
              </div>

              {/* Labels */}
              <div className="pointer-events-none absolute top-2.5 left-2.5 max-w-[44%] truncate rounded-md bg-black/72 px-2 py-1 font-mono text-[11px] text-white backdrop-blur-xs">
                A · {sideA.title} · {activeA.label || activeA.filename}
              </div>
              <div className="pointer-events-none absolute top-2.5 right-2.5 max-w-[44%] truncate rounded-md bg-black/72 px-2 py-1 font-mono text-[11px] text-white backdrop-blur-xs">
                B · {sideB.title} · {activeB.label || activeB.filename}
              </div>

              {/* Divider Line + Handle */}
              <div
                className="pointer-events-none absolute inset-y-0 z-10 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_8px_rgba(0,0,0,0.65)]"
                style={{ left: `${splitPct}%` }}
              >
                <div className="absolute top-1/2 left-1/2 flex size-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/80 bg-black/75 text-white shadow-md backdrop-blur-xs">
                  <ArrowLeftRight className="size-4" />
                </div>
              </div>
            </div>

            {/* Bottom Fine Slider + Side Prompts */}
            <div className="space-y-2">
              <div className="flex items-center gap-3 text-xs">
                <span className="w-12 font-mono text-[11px] text-muted-foreground tabular-nums">
                  A {Math.round(splitPct)}%
                </span>
                <input
                  type="range"
                  aria-label="卷帘对比位置"
                  min={0}
                  max={100}
                  step={0.5}
                  value={splitPct}
                  onChange={(e) => setSplitPct(Number(e.target.value))}
                  className="flex-1 accent-primary"
                />
                <span className="w-12 text-right font-mono text-[11px] text-muted-foreground tabular-nums">
                  B {Math.round(100 - splitPct)}%
                </span>
              </div>

              <div className="grid gap-2 text-[11px] text-muted-foreground sm:grid-cols-2">
                <div className="truncate rounded-lg border border-border/70 bg-muted/20 px-2.5 py-1.5">
                  <span className="font-medium text-foreground">
                    A（{sideA.title}）：
                  </span>
                  <span>{sideA.subtitle || activeA.filename}</span>
                </div>
                <div className="truncate rounded-lg border border-border/70 bg-muted/20 px-2.5 py-1.5">
                  <span className="font-medium text-foreground">
                    B（{sideB.title}）：
                  </span>
                  <span>{sideB.subtitle || activeB.filename}</span>
                </div>
              </div>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
