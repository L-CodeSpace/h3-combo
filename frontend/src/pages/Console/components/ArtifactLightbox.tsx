import { Download, ExternalLink, FileAudio } from "lucide-react";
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
import type { LightboxMediaItem } from "../types";

interface ArtifactLightboxProps {
  artifact: LightboxMediaItem | null;
  onClose: () => void;
}

export function ArtifactLightbox({ artifact, onClose }: ArtifactLightboxProps) {
  const isImage = Boolean(artifact?.content_type.startsWith("image/"));
  const isVideo = Boolean(artifact?.content_type.startsWith("video/"));
  const isAudio = Boolean(artifact?.content_type.startsWith("audio/"));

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
                  src={artifact.download_url}
                  alt={artifact.filename}
                  className="max-h-[68vh] w-auto object-contain"
                />
              ) : isVideo ? (
                <video
                  controls
                  autoPlay
                  src={artifact.download_url}
                  className="max-h-[68vh] w-full object-contain"
                />
              ) : isAudio ? (
                <div className="flex w-full flex-col items-center justify-center gap-3 bg-muted/30 p-8">
                  <div className="flex size-12 items-center justify-center rounded-full bg-amber-500/15 text-amber-500">
                    <FileAudio className="size-6" />
                  </div>
                  <audio
                    controls
                    autoPlay
                    src={artifact.download_url}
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
