function extFromMime(mime: string): string {
  const lower = mime.toLowerCase().split(";")[0]?.trim() ?? "";
  if (lower === "image/png") return "png";
  if (lower === "image/jpeg" || lower === "image/jpg") return "jpg";
  if (lower === "image/webp") return "webp";
  if (lower === "image/gif") return "gif";
  if (lower === "video/mp4") return "mp4";
  if (lower === "video/webm") return "webm";
  if (lower === "video/quicktime") return "mov";
  if (lower === "audio/wav" || lower === "audio/x-wav") return "wav";
  if (lower === "audio/mpeg") return "mp3";
  if (lower === "audio/ogg") return "ogg";
  if (lower === "audio/flac") return "flac";
  return "bin";
}

export function matchesAccept(file: File, accept?: string): boolean {
  if (!accept || !accept.trim() || accept.trim() === "*/*") return true;
  const tokens = accept
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
  if (tokens.length === 0) return true;
  const mime = (file.type || "").toLowerCase();
  const name = (file.name || "").toLowerCase();
  return tokens.some((token) => {
    if (token === "*/*") return true;
    if (token.endsWith("/*")) {
      const prefix = token.slice(0, -1);
      return mime.startsWith(prefix);
    }
    if (token.startsWith(".")) {
      return name.endsWith(token);
    }
    return mime === token;
  });
}

function normalizePastedFile(raw: File, idx: number): File {
  const mime = raw.type || "image/png";
  const ext = extFromMime(mime);
  const existingName = raw.name?.trim() ?? "";
  const isGeneric =
    !existingName ||
    /^image\.(png|jpe?g|webp|gif)$/i.test(existingName) ||
    /^blob$/i.test(existingName);
  if (!isGeneric) return raw;
  const stamp = Date.now();
  const suffix = idx > 0 ? `-${idx + 1}` : "";
  return new File([raw], `clipboard-${stamp}${suffix}.${ext}`, {
    type: mime,
    lastModified: stamp,
  });
}

/**
 * 从原生 Paste 事件的 clipboardData 提取匹配的文件（支持截图与复制的文件）。
 */
export function extractClipboardFiles(
  clipboardData: DataTransfer | null | undefined,
  accept = "image/*"
): File[] {
  if (!clipboardData) return [];
  const rawFiles: File[] = [];

  if (clipboardData.items && clipboardData.items.length > 0) {
    for (const item of Array.from(clipboardData.items)) {
      if (item.kind !== "file") continue;
      const f = item.getAsFile();
      if (f) rawFiles.push(f);
    }
  } else if (clipboardData.files && clipboardData.files.length > 0) {
    rawFiles.push(...Array.from(clipboardData.files));
  }

  const matched = rawFiles.filter((f) => matchesAccept(f, accept));
  return matched.map((f, idx) => normalizePastedFile(f, idx));
}

/**
 * 主动读取浏览器异步剪贴板中的图片/媒体（用于点击「粘贴」按钮）。
 */
export async function readClipboardMediaFiles(
  accept = "image/*"
): Promise<File[]> {
  if (
    typeof navigator === "undefined" ||
    !navigator.clipboard ||
    typeof navigator.clipboard.read !== "function"
  ) {
    throw new Error("当前浏览器环境不支持按钮读取剪贴板，请直接按 Ctrl+V 粘贴");
  }
  const items = await navigator.clipboard.read();
  const results: File[] = [];
  let idx = 0;
  for (const item of items) {
    // 优先选择 PNG / WebP / JPEG，避免同一张图读出多种格式重复添加
    const preferredOrder = [
      "image/png",
      "image/webp",
      "image/jpeg",
      ...item.types,
    ];
    const pickedType = preferredOrder.find((mime) => {
      if (!item.types.includes(mime)) return false;
      if (mime.startsWith("text/")) return false;
      const probe = new File([], `probe.${extFromMime(mime)}`, { type: mime });
      return matchesAccept(probe, accept);
    });
    if (!pickedType) continue;
    const blob = await item.getType(pickedType);
    const stamp = Date.now();
    const ext = extFromMime(pickedType);
    const suffix = idx > 0 ? `-${idx + 1}` : "";
    results.push(
      new File([blob], `clipboard-${stamp}${suffix}.${ext}`, {
        type: pickedType,
        lastModified: stamp,
      })
    );
    idx++;
  }
  return results;
}
