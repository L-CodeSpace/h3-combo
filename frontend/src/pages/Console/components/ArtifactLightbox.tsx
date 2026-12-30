import { Download, ExternalLink, FileAudio, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";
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

interface ArtifactLightboxProps {
  artifact: LightboxMediaItem | null;
  onClose: () => void;
}

export function ArtifactLightbox({ artifact, onClose }: ArtifactLightboxProps) {
  const isImage = Boolean(artifact?.content_type.startsWith("image/"));
  const isVideo = Boolean(artifact?.content_type.startsWith("video/"));
  const isAudio = Boolean(artifact?.content_type.startsWith("audio/"));

  const [resolvedMediaUrl, setResolvedMediaUrl] = useState<string | null>(null);
  const [isLoadingMedia, setIsLoadingMedia] = useState(false);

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

            <div
              style={
                isImage
                  ? {
                      backgroundColor: "var(--muted)",
                      backgroundImage:
                        "conic-gradient(rgba(148,163,184,0.28) 90deg, transparent 90deg 180deg, rgba(148,163,184,0.28) 180deg 270deg, transparent 270deg)",
                      backgroundSize: "18px 18px",
                    }
                  : undefined
              }
              className="flex max-h-[70vh] items-center justify-center overflow-hidden rounded-lg border border-border bg-black/90"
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
