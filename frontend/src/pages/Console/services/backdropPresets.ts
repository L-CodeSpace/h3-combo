import type { CSSProperties } from "react";

export type AlphaBackdropMode = "checkerboard" | "black" | "white" | "chroma";

export const BACKDROP_OPTIONS: ReadonlyArray<{
  id: AlphaBackdropMode;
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

export const CHECKERBOARD_STAGE_STYLE: CSSProperties = {
  backgroundColor: "var(--muted)",
  backgroundImage:
    "conic-gradient(rgba(148,163,184,0.34) 90deg, transparent 90deg 180deg, rgba(148,163,184,0.34) 180deg 270deg, transparent 270deg)",
  backgroundSize: "18px 18px",
};
