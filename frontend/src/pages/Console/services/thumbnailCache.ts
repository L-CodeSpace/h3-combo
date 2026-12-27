import type { CachedArtifactSummary } from "../types";

const MAX_THUMBNAIL_EDGE = 192;
const THUMBNAIL_QUALITY = 0.72;
const VISION_MAX_EDGE = 768;
const VISION_JPEG_QUALITY = 0.82;

export async function compressImageFileForVision(
  file: File
): Promise<string | null> {
  if (typeof window === "undefined") return null;
  const objectUrl = URL.createObjectURL(file);
  try {
    return await new Promise<string | null>((resolve) => {
      const img = new Image();
      img.onload = () => {
        try {
          const w = img.naturalWidth || img.width;
          const h = img.naturalHeight || img.height;
          if (!w || !h) {
            resolve(null);
            return;
          }
          const scale = Math.min(1, VISION_MAX_EDGE / Math.max(w, h));
          const targetW = Math.max(1, Math.round(w * scale));
          const targetH = Math.max(1, Math.round(h * scale));
          const canvas = document.createElement("canvas");
          canvas.width = targetW;
          canvas.height = targetH;
          const ctx = canvas.getContext("2d");
          if (!ctx) {
            resolve(null);
            return;
          }
          ctx.drawImage(img, 0, 0, targetW, targetH);
          resolve(canvas.toDataURL("image/jpeg", VISION_JPEG_QUALITY));
        } catch {
          resolve(null);
        }
      };
      img.onerror = () => resolve(null);
      img.src = objectUrl;
    });
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function extractVideoKeyframeForVision(
  file: File
): Promise<string | null> {
  if (typeof window === "undefined") return null;
  const objectUrl = URL.createObjectURL(file);
  try {
    return await new Promise<string | null>((resolve) => {
      const video = document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.preload = "auto";
      let settled = false;
      const finish = (val: string | null) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        video.pause();
        video.removeAttribute("src");
        video.load();
        resolve(val);
      };
      const timer = window.setTimeout(() => finish(null), 3000);

      const capture = () => {
        try {
          const w = video.videoWidth;
          const h = video.videoHeight;
          if (!w || !h) {
            finish(null);
            return;
          }
          const scale = Math.min(1, VISION_MAX_EDGE / Math.max(w, h));
          const targetW = Math.max(1, Math.round(w * scale));
          const targetH = Math.max(1, Math.round(h * scale));
          const canvas = document.createElement("canvas");
          canvas.width = targetW;
          canvas.height = targetH;
          const ctx = canvas.getContext("2d");
          if (!ctx) {
            finish(null);
            return;
          }
          ctx.drawImage(video, 0, 0, targetW, targetH);
          finish(canvas.toDataURL("image/jpeg", VISION_JPEG_QUALITY));
        } catch {
          finish(null);
        }
      };

      video.onloadeddata = () => {
        if (video.duration && Number.isFinite(video.duration) && video.duration > 0.2) {
          video.onseeked = capture;
          video.currentTime = Math.min(0.2, video.duration * 0.1);
        } else {
          capture();
        }
      };
      video.onerror = () => finish(null);
      video.src = objectUrl;
    });
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function generateImageThumbnail(
  imageUrl: string
): Promise<string | undefined> {
  if (typeof window === "undefined") return undefined;
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      try {
        const w = img.naturalWidth || img.width;
        const h = img.naturalHeight || img.height;
        if (!w || !h) {
          resolve(undefined);
          return;
        }
        const scale = Math.min(1, MAX_THUMBNAIL_EDGE / Math.max(w, h));
        const targetW = Math.max(1, Math.round(w * scale));
        const targetH = Math.max(1, Math.round(h * scale));

        const canvas = document.createElement("canvas");
        canvas.width = targetW;
        canvas.height = targetH;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve(undefined);
          return;
        }
        ctx.drawImage(img, 0, 0, targetW, targetH);

        let dataUrl = canvas.toDataURL("image/webp", THUMBNAIL_QUALITY);
        if (!dataUrl.startsWith("data:image/webp")) {
          dataUrl = canvas.toDataURL("image/jpeg", THUMBNAIL_QUALITY);
        }
        resolve(dataUrl);
      } catch {
        resolve(undefined);
      }
    };
    img.onerror = () => resolve(undefined);
    img.src = imageUrl;
  });
}

function dataUrlToBlob(dataUrl: string): Blob | null {
  try {
    const [header, base64] = dataUrl.split(",");
    if (!header || !base64) return null;
    const mimeMatch = /data:([^;]+);base64/.exec(header);
    const mime = mimeMatch?.[1] ?? "image/webp";
    const binary = window.atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Blob([bytes], { type: mime });
  } catch {
    return null;
  }
}

export async function fetchArtifactAsFile(
  artifact: Pick<
    CachedArtifactSummary,
    "download_url" | "filename" | "content_type" | "thumbnail_data_url"
  >,
  jobId: string
): Promise<{ file: File; usedFallbackThumbnail: boolean }> {
  const prefixedName = `${jobId.slice(0, 8)}_${artifact.filename}`;
  try {
    const resp = await fetch(artifact.download_url);
    if (resp.ok) {
      const blob = await resp.blob();
      const mime = blob.type || artifact.content_type || "application/octet-stream";
      return {
        file: new File([blob], prefixedName, { type: mime }),
        usedFallbackThumbnail: false,
      };
    }
  } catch {
    // 若服务已重启或产物被清理，尝试回退到本地缓存缩略图
  }

  if (artifact.thumbnail_data_url) {
    const fallbackBlob = dataUrlToBlob(artifact.thumbnail_data_url);
    if (fallbackBlob) {
      return {
        file: new File([fallbackBlob], prefixedName, {
          type: fallbackBlob.type || "image/webp",
        }),
        usedFallbackThumbnail: true,
      };
    }
  }

  throw new Error(
    `无法获取产物文件 ${artifact.filename}（服务器可能已重启或文件已清理）`
  );
}
