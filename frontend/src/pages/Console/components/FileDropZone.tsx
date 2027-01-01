import {
  ArrowLeft,
  ArrowRight,
  ClipboardPaste,
  FileAudio,
  FileVideo,
  ImagePlus,
  Plus,
  Upload,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { cn } from "@/lib/utils";
import { formatBytes } from "../constants";
import {
  extractClipboardFiles,
  matchesAccept,
  readClipboardMediaFiles,
} from "../services/clipboard";

interface FileDropZoneProps {
  label: string;
  hint?: string;
  accept: string;
  multiple?: boolean;
  maxFiles?: number;
  files: File[];
  onChange: (files: File[]) => void;
  tagPrefix?: "Picture" | "Video" | "Audio";
  onInsertTag?: (tag: string) => void;
  required?: boolean;
}

export function FileDropZone({
  label,
  hint,
  accept,
  multiple = false,
  maxFiles = 1,
  files,
  onChange,
  tagPrefix,
  onInsertTag,
  required = false,
}: FileDropZoneProps) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const previews = useMemo(
    () =>
      files.map((file) => ({
        file,
        isImage: file.type.startsWith("image/"),
        isVideo: file.type.startsWith("video/"),
        isAudio: file.type.startsWith("audio/"),
        url: file.type.startsWith("image/") ? URL.createObjectURL(file) : null,
      })),
    [files]
  );

  useEffect(() => {
    return () => {
      for (const item of previews) {
        if (item.url) URL.revokeObjectURL(item.url);
      }
    };
  }, [previews]);

  const addFileArray = (picked: File[]) => {
    const filtered = picked.filter((f) => matchesAccept(f, accept));
    if (filtered.length === 0) return false;
    if (!multiple) {
      onChange(filtered.slice(0, 1));
    } else {
      const merged = [...files, ...filtered].slice(0, maxFiles);
      onChange(merged);
    }
    return true;
  };

  const addFiles = (incoming: FileList | null) => {
    if (!incoming || incoming.length === 0) return;
    addFileArray(Array.from(incoming));
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  const handlePasteButton = async () => {
    try {
      const pasted = await readClipboardMediaFiles(accept);
      if (pasted.length === 0) {
        toast.info("剪贴板中未找到匹配格式的素材（支持截图后直接 Ctrl+V）");
        return;
      }
      if (addFileArray(pasted)) {
        toast.success(`已从剪贴板粘贴 ${pasted.length} 个素材`);
      }
    } catch (err) {
      toast.info(
        err instanceof Error
          ? err.message
          : "请点击输入框或页面空白处按 Ctrl+V 直接粘贴"
      );
    }
  };

  const allowImagePaste = accept.includes("image");

  const removeAt = (index: number) => {
    onChange(files.filter((_, i) => i !== index));
  };

  const moveItem = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= files.length) return;
    const next = [...files];
    const current = next[index];
    const swapped = next[target];
    if (!current || !swapped) return;
    next[index] = swapped;
    next[target] = current;
    onChange(next);
  };

  return (
    <div className="min-w-0 space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <label
          htmlFor={inputId}
          className="truncate text-xs font-medium text-muted-foreground"
        >
          {label}
          {required && <span className="ml-0.5 text-destructive">*</span>}
        </label>
        {hint && (
          <span className="shrink-0 text-[11px] text-muted-foreground/80">
            {hint}
          </span>
        )}
      </div>

      <div
        tabIndex={0}
        onPaste={(e) => {
          const pasted = extractClipboardFiles(e.clipboardData, accept);
          if (pasted.length > 0) {
            e.preventDefault();
            e.stopPropagation();
            if (addFileArray(pasted)) {
              toast.success(`已从剪贴板粘贴 ${pasted.length} 个素材`);
            }
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          addFiles(e.dataTransfer.files);
        }}
        className={cn(
          "min-w-0 rounded-lg border border-dashed p-2.5 transition-colors focus:border-primary/60 focus:outline-none",
          isDragging
            ? "border-primary bg-primary/5"
            : "border-input bg-[var(--surface-subtle)] hover:border-primary/50"
        )}
      >
        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept={accept}
          multiple={multiple}
          onChange={(e) => addFiles(e.target.files)}
          className="sr-only"
        />

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md bg-background px-2.5 py-1.5 text-xs font-medium whitespace-nowrap text-foreground shadow-2xs ring-1 ring-border transition-colors hover:bg-muted"
            >
              {accept.startsWith("image/") ? (
                <ImagePlus className="size-3.5 text-primary" />
              ) : (
                <Upload className="size-3.5 text-primary" />
              )}
              <span>
                {files.length > 0 && multiple ? "继续添加" : "选择或拖拽文件"}
              </span>
            </button>
            {allowImagePaste && (
              <button
                type="button"
                onClick={() => void handlePasteButton()}
                title="从剪贴板粘贴截图或图片（也可直接 Ctrl+V）"
                className="inline-flex items-center gap-1 rounded-md bg-background px-2 py-1.5 text-xs font-medium whitespace-nowrap text-muted-foreground shadow-2xs ring-1 ring-border transition-colors hover:bg-muted hover:text-foreground"
              >
                <ClipboardPaste className="size-3.5 text-primary" />
                <span>粘贴</span>
              </button>
            )}
          </div>

          <span className="text-[11px] whitespace-nowrap text-muted-foreground tabular-nums">
            {files.length > 0
              ? `已选 ${files.length}${multiple ? ` / ${maxFiles}` : ""} 个`
              : multiple
                ? `最多 ${maxFiles} 个`
                : "未选择"}
          </span>
        </div>

        <AnimatePresence initial={false}>
          {previews.length > 0 && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              className="mt-2.5 flex flex-col gap-1.5 overflow-hidden"
            >
              {previews.map((item, idx) => {
                const tag = tagPrefix ? `<${tagPrefix} ${idx + 1}>` : null;
                return (
                  <motion.div
                    key={`${item.file.name}-${item.file.size}-${idx}`}
                    initial={{ opacity: 0, scale: 0.96 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.94 }}
                    transition={{ duration: 0.14 }}
                    className="group relative flex w-full min-w-0 items-center gap-2 rounded-md border border-border bg-background p-1.5 text-xs shadow-2xs"
                  >
                    {item.url ? (
                      <button
                        type="button"
                        onClick={() => {
                          if (tag && onInsertTag) onInsertTag(tag);
                        }}
                        title={
                          tag && onInsertTag
                            ? `点击插入 ${tag} 到提示词`
                            : item.file.name
                        }
                        className="relative shrink-0 overflow-hidden rounded"
                      >
                        <img
                          src={item.url}
                          alt={item.file.name}
                          className="size-10 rounded object-cover ring-1 ring-border/60"
                        />
                        {multiple && (
                          <span className="absolute top-0.5 left-0.5 rounded bg-black/75 px-1 font-mono text-[9px] font-semibold text-white">
                            #{idx + 1}
                          </span>
                        )}
                      </button>
                    ) : item.isVideo ? (
                      <div className="relative flex size-10 shrink-0 items-center justify-center rounded bg-primary/10 text-primary">
                        <FileVideo className="size-4" />
                        {multiple && (
                          <span className="absolute top-0.5 left-0.5 rounded bg-primary/85 px-1 font-mono text-[9px] font-semibold text-primary-foreground">
                            #{idx + 1}
                          </span>
                        )}
                      </div>
                    ) : item.isAudio ? (
                      <div className="relative flex size-10 shrink-0 items-center justify-center rounded bg-amber-500/12 text-amber-600 dark:text-amber-400">
                        <FileAudio className="size-4" />
                        {multiple && (
                          <span className="absolute top-0.5 left-0.5 rounded bg-amber-600 px-1 font-mono text-[9px] font-semibold text-white">
                            #{idx + 1}
                          </span>
                        )}
                      </div>
                    ) : null}

                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center justify-between gap-1">
                        <span className="min-w-0 flex-1 truncate text-[11px] font-medium">
                          {item.file.name}
                        </span>
                        <div className="flex shrink-0 items-center gap-0.5">
                          {multiple && files.length > 1 && (
                            <>
                              <button
                                type="button"
                                disabled={idx === 0}
                                onClick={() => moveItem(idx, -1)}
                                aria-label="前移顺序"
                                title="前移顺序（调整标签编号）"
                                className="rounded p-0.5 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground disabled:opacity-30"
                              >
                                <ArrowLeft className="size-3" />
                              </button>
                              <button
                                type="button"
                                disabled={idx === files.length - 1}
                                onClick={() => moveItem(idx, 1)}
                                aria-label="后移顺序"
                                title="后移顺序（调整标签编号）"
                                className="rounded p-0.5 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground disabled:opacity-30"
                              >
                                <ArrowRight className="size-3" />
                              </button>
                            </>
                          )}
                          <button
                            type="button"
                            onClick={() => removeAt(idx)}
                            aria-label={`移除 ${item.file.name}`}
                            className="rounded p-0.5 text-muted-foreground transition-colors hover:bg-destructive/12 hover:text-destructive"
                          >
                            <X className="size-3.5" />
                          </button>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-muted-foreground tabular-nums">
                        <span className="whitespace-nowrap">
                          {formatBytes(item.file.size)}
                        </span>
                        {tag && onInsertTag && (
                          <button
                            type="button"
                            onClick={() => onInsertTag(tag)}
                            title={`点击插入 ${tag} 到提示词`}
                            className="inline-flex shrink-0 items-center gap-0.5 rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[10px] font-medium whitespace-nowrap text-primary transition-colors hover:bg-primary/20"
                          >
                            <Plus className="size-2.5" />
                            <span>{tag}</span>
                          </button>
                        )}
                      </div>
                    </div>
                  </motion.div>
                );
              })}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
