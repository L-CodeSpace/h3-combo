import {
  Columns2,
  Download,
  ExternalLink,
  FileAudio,
  Loader2,
} from "lucide-react";
import { useEffect, useState, type CSSProperties } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { buildArtifactDownloadUrl, formatBytes } from "../constants";
import {
  buildVersionedMediaUrl,
  ensureCachedMediaUrl,
  peekCachedMediaUrl,
} from "../services/mediaCache";
import type { LightboxMediaItem } from "../types";
import { formatLocalizedTimestamp } from "./JobCardPrimitives";

type ImageBackdropMode = "default" | "checkerboard" | "black" | "white" | "chroma";

const BACKDROP_OPTIONS: ReadonlyArray<{
  id: Exclude<ImageBackdropMode, "default">;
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

interface ArtifactLightboxProps {
  artifact: LightboxMediaItem | null;
  onClose: () => void;
  onOpenCompare?: () => void;
  compareLabel?: string;
}

export function ArtifactLightbox({
  artifact,
  onClose,
  onOpenCompare,
  compareLabel = "双图卷帘对比",
}: ArtifactLightboxProps) {
  const isImage = Boolean(artifact?.content_type.startsWith("image/"));
  const isVideo = Boolean(artifact?.content_type.startsWith("video/"));
  const isAudio = Boolean(artifact?.content_type.startsWith("audio/"));
  const isTransparentImage = Boolean(
    isImage && artifact?.filename.toLowerCase().includes("transparent")
  );

  const [resolvedMediaUrl, setResolvedMediaUrl] = useState<string | null>(null);
  const [isLoadingMedia, setIsLoadingMedia] = useState(false);
  const [backdropMode, setBackdropMode] = useState<ImageBackdropMode>("default");

  useEffect(() => {
    if (!artifact || !isImage) {
      setBackdropMode("default");
      return;
    }
    setBackdropMode(
      artifact.filename.toLowerCase().includes("transparent")
        ? "checkerboard"
        : "default"
    );
  }, [artifact, isImage]);

  useEffect(() => {
    if (!artifact || (!isVideo && !isAudio)) {
      setResolvedMediaUrl(null);
      setIsLoadingMedia(false);
      return;
    }
    const immediate = peekCachedMediaUrl(
      artifact.download_url,
      artifact.sha256
    );
    if (immediate) {
      setResolvedMediaUrl(immediate);
      setIsLoadingMedia(false);
      return;
    }
    let active = true;
    setIsLoadingMedia(true);
    setResolvedMediaUrl(null);
    void ensureCachedMediaUrl(artifact.download_url, artifact.sha256)
      .then((url) => {
        if (active) setResolvedMediaUrl(url);
      })
      .finally(() => {
        if (active) setIsLoadingMedia(false);
      });
    return () => {
      active = false;
    };
  }, [artifact, isVideo, isAudio]);

  const imgSrc = artifact
    ? buildVersionedMediaUrl(artifact.download_url, artifact.sha256)
    : "";
  const generatedLabel = artifact
    ? formatLocalizedTimestamp(artifact.generated_at)
    : null;

  const imageStageBgClass =
    backdropMode === "black"
      ? "bg-black"
      : backdropMode === "white"
        ? "bg-white"
        : backdropMode === "chroma"
          ? "bg-[#00b140]"
          : backdropMode === "checkerboard"
            ? ""
            : "bg-black/90";

  const imageStageStyle: CSSProperties | undefined =
    isImage && backdropMode === "checkerboard"
      ? CHECKERBOARD_STAGE_STYLE
      : undefined;

  return (
    <Dialog
      open={artifact !== null}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <DialogContent className="sm:max-w-3xl">
        {artifact && (
          <>
            <DialogHeader>
              <DialogTitle className="font-mono text-sm">
                {artifact.title_label
                  ? `${artifact.title_label} · ${artifact.filename}`
                  : artifact.filename}
              </DialogTitle>
              <DialogDescription className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums">
                <span>{artifact.content_type}</span>
                <span>·</span>
                <span>{formatBytes(artifact.size_bytes)}</span>
                {generatedLabel && (
                  <>
                    <span>·</span>
                    <span title={generatedLabel.full}>
                      生成于 {generatedLabel.full}
                    </span>
                  </>
                )}
                {artifact.sha256 && (
                  <>
                    <span>·</span>
                    <span title={artifact.sha256}>
                      SHA-256: {artifact.sha256.slice(0, 16)}…
                    </span>
                  </>
                )}
              </DialogDescription>
            </DialogHeader>

            {isImage && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-muted-foreground">
                  {isTransparentImage
                    ? "透明通道预览 · 切换底色检查抠图边缘"
                    : "预览底色"}
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  {onOpenCompare && (
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={onOpenCompare}
                      className="h-6.5 gap-1 px-2 text-[11px]"
                    >
                      <Columns2 className="size-3 text-primary" />
                      <span>{compareLabel}</span>
                    </Button>
                  )}
                  <div
                    className="inline-flex items-center rounded-full border border-border/80 bg-muted/40 p-0.5"
                    role="group"
                    aria-label="预览背景模式"
                  >
                    {BACKDROP_OPTIONS.map((opt) => {
                      const active = backdropMode === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setBackdropMode(opt.id)}
                          className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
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
              </div>
            )}

            <div
              style={imageStageStyle}
              className={`flex max-h-[70vh] items-center justify-center overflow-hidden rounded-lg border border-border ${
                isImage ? imageStageBgClass : "bg-black/90"
              }`}
            >
              {isImage ? (
                <img
                  src={imgSrc}
                  alt={artifact.filename}
                  className="max-h-[68vh] w-auto object-contain"
                />
              ) : isVideo ? (
                isLoadingMedia || !resolvedMediaUrl ? (
                  <div className="flex h-60 w-full flex-col items-center justify-center gap-2 text-xs text-white/80">
                    <Loader2 className="size-5 animate-spin text-primary" />
                    <span>正在加载并缓存视频到浏览器…</span>
                  </div>
                ) : (
                  <video
                    controls
                    autoPlay
                    src={resolvedMediaUrl}
                    className="max-h-[68vh] w-full object-contain"
                  />
                )
              ) : isAudio ? (
                <div className="flex w-full flex-col items-center justify-center gap-3 bg-muted/30 p-8">
                  <div className="flex size-12 items-center justify-center rounded-full bg-amber-500/15 text-amber-500">
                    <FileAudio className="size-6" />
                  </div>
                  <audio
                    controls
                    autoPlay
                    src={resolvedMediaUrl ?? artifact.download_url}
                    className="w-full max-w-md"
                  />
                </div>
              ) : (
                <div className="p-8 text-xs text-muted-foreground">
                  暂不支持该媒体类型在线预览，请直接下载查看。
                </div>
              )}
            </div>

            <DialogFooter>
              <a
                href={artifact.download_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex"
              >
                <Button type="button" size="sm" variant="outline" className="gap-1.5">
                  <ExternalLink className="size-3.5" />
                  新标签页打开
                </Button>
              </a>
              <a
                href={buildArtifactDownloadUrl(artifact.download_url)}
                download={artifact.filename}
                className="inline-flex"
              >
                <Button type="button" size="sm" className="gap-1.5">
                  <Download className="size-3.5" />
                  下载原文件
                </Button>
              </a>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
