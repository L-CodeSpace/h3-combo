import {
  AlertCircle,
  AtSign,
  CheckCircle2,
  FileAudio,
  FileVideo,
  History,
  Image as ImageIcon,
  Loader2,
  Paperclip,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { cn } from "@/lib/utils";
import { formatBytes } from "../constants";
import type { CachedArtifactSummary } from "../types";

export type MentionMediaKind = "image" | "video" | "audio";

export interface UploadedMentionSource {
  id: string;
  tag: string;
  filename: string;
  kind: MentionMediaKind;
  file: File;
}

export interface CachedMentionSource {
  id: string;
  jobId: string;
  artifact: CachedArtifactSummary;
  prompt: string;
  kind: MentionMediaKind;
}

export type Fl2vaPickedSource =
  | { group: "uploaded"; file: File; filename: string }
  | {
      group: "cached";
      jobId: string;
      artifact: CachedArtifactSummary;
      kind: MentionMediaKind;
    };

export interface Fl2vaMentionHandlers {
  onSetFirstFrame: (source: Fl2vaPickedSource) => Promise<void>;
  onSetLastFrame: (source: Fl2vaPickedSource) => Promise<void>;
  onSwitchToRef2va: (source: Fl2vaPickedSource) => Promise<string | null>;
}

interface PromptMentionTextareaProps {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  rows?: number;
  required?: boolean;
  headerAction?: ReactNode;
  textareaRef?: RefObject<HTMLTextAreaElement | null>;
  uploadedItems: UploadedMentionSource[];
  cachedItems: CachedMentionSource[];
  onSelectCached: (
    jobId: string,
    artifact: CachedArtifactSummary,
    kind: MentionMediaKind
  ) => Promise<string | null>;
  /** 为 true 时开启 <Picture n>/<Video n>/<Audio n> 实时高亮与缩略图命中栏（默认 true） */
  enableTagHighlight?: boolean;
  /** 当用于 T2V / FL2VA 视频生成时传入，使 @ 菜单支持设为首帧/尾帧或一键转多参考 */
  fl2vaHandlers?: Fl2vaMentionHandlers;
}

type FlattenedOption =
  | {
      group: "uploaded";
      id: string;
      tag: string;
      filename: string;
      subtitle: string;
      kind: MentionMediaKind;
      file: File;
      thumbUrl: string | null;
      sourceLabel: string;
    }
  | {
      group: "cached";
      id: string;
      jobId: string;
      artifact: CachedArtifactSummary;
      filename: string;
      subtitle: string;
      kind: MentionMediaKind;
      thumbUrl: string | null;
      sourceLabel: string;
    };

interface MentionTriggerState {
  startIndex: number;
  endIndex: number;
  query: string;
}

type TagPrefix = "Picture" | "Video" | "Audio";

interface ParsedSegment {
  type: "text" | "tag";
  raw: string;
  tagKey?: string;
  prefix?: TagPrefix;
  index?: number;
}

interface ReferencedTagInfo {
  tagKey: string;
  raw: string;
  prefix: TagPrefix;
  kind: MentionMediaKind;
  index: number;
  matched: UploadedMentionSource | null;
  thumbUrl: string | null;
  totalAvailableOfKind: number;
}

const TAG_REGEX = /<(Picture|Video|Audio)\s+(\d+)>|<(image)(\d+)>/g;

function prefixToKind(prefix: TagPrefix): MentionMediaKind {
  if (prefix === "Picture") return "image";
  if (prefix === "Video") return "video";
  return "audio";
}

function kindLabel(kind: MentionMediaKind): string {
  if (kind === "image") return "图片";
  if (kind === "video") return "视频";
  return "音频";
}

function parsePromptSegments(text: string): ParsedSegment[] {
  const segments: ParsedSegment[] = [];
  let lastIndex = 0;
  TAG_REGEX.lastIndex = 0;
  let match: RegExpExecArray | null = TAG_REGEX.exec(text);
  while (match !== null) {
    if (match.index > lastIndex) {
      segments.push({
        type: "text",
        raw: text.slice(lastIndex, match.index),
      });
    }
    if (match[1]) {
      const prefix = match[1] as TagPrefix;
      const num = Number.parseInt(match[2] ?? "0", 10);
      segments.push({
        type: "tag",
        raw: match[0],
        tagKey: `<${prefix} ${num}>`,
        prefix,
        index: num,
      });
    } else {
      const num = Number.parseInt(match[4] ?? "0", 10);
      segments.push({
        type: "tag",
        raw: match[0],
        tagKey: `<image${num}>`,
        prefix: "Picture",
        index: num,
      });
    }
    lastIndex = match.index + match[0].length;
    match = TAG_REGEX.exec(text);
  }
  if (lastIndex < text.length) {
    segments.push({ type: "text", raw: text.slice(lastIndex) });
  }
  return segments;
}

function detectMentionTrigger(
  text: string,
  caretPos: number
): MentionTriggerState | null {
  const before = text.slice(0, caretPos);
  // 支持中英文后紧跟 @（例如 "保持@" 或 "Keep @"），同时避开邮箱 user@domain
  const match = /(?:^|[^a-zA-Z0-9._%+-])(@[^\s@]*)$/.exec(before);
  if (!match?.[1]) return null;
  const token = match[1];
  const startIndex = caretPos - token.length;
  return {
    startIndex,
    endIndex: caretPos,
    query: token.slice(1).toLowerCase(),
  };
}

function matchedMarkClass(prefix: TagPrefix): string {
  switch (prefix) {
    case "Picture":
      return "rounded-[4px] bg-primary/18 ring-1 ring-inset ring-primary/35";
    case "Video":
      return "rounded-[4px] bg-violet-500/18 ring-1 ring-inset ring-violet-500/35";
    case "Audio":
      return "rounded-[4px] bg-amber-500/18 ring-1 ring-inset ring-amber-500/35";
  }
}

function matchedPillClass(prefix: TagPrefix): string {
  switch (prefix) {
    case "Picture":
      return "border-primary/35 bg-primary/[0.06] text-primary";
    case "Video":
      return "border-violet-500/35 bg-violet-500/[0.06] text-violet-700 dark:text-violet-300";
    case "Audio":
      return "border-amber-500/35 bg-amber-500/[0.06] text-amber-700 dark:text-amber-300";
  }
}

export function PromptMentionTextarea({
  id,
  label,
  value,
  onChange,
  placeholder,
  rows = 4,
  required = false,
  headerAction,
  textareaRef: externalTextareaRef,
  uploadedItems,
  cachedItems,
  onSelectCached,
  enableTagHighlight = true,
  fl2vaHandlers,
}: PromptMentionTextareaProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const internalTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const backdropRef = useRef<HTMLDivElement>(null);
  const itemRefs = useRef<Array<HTMLDivElement | null>>([]);

  const assignTextareaRef = useCallback(
    (node: HTMLTextAreaElement | null) => {
      internalTextareaRef.current = node;
      if (externalTextareaRef) {
        externalTextareaRef.current = node;
      }
    },
    [externalTextareaRef]
  );

  const [trigger, setTrigger] = useState<MentionTriggerState | null>(null);
  const [activeIndex, setActiveIndex] = useState(0);
  const [loadingActionKey, setLoadingActionKey] = useState<string | null>(null);
  const [hoveredTagKey, setHoveredTagKey] = useState<string | null>(null);

  // 为已上传图片生成临时缩略图 ObjectURL 并在卸载或变更时释放
  const uploadedPreviewMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const item of uploadedItems) {
      if (item.kind === "image") {
        map.set(item.id, URL.createObjectURL(item.file));
      }
    }
    return map;
  }, [uploadedItems]);

  useEffect(() => {
    return () => {
      for (const url of uploadedPreviewMap.values()) {
        URL.revokeObjectURL(url);
      }
    };
  }, [uploadedPreviewMap]);

  // 按标准标签键（<Picture 1> 等）建立快速索引
  const uploadedByTag = useMemo(() => {
    const map = new Map<string, UploadedMentionSource>();
    for (const item of uploadedItems) {
      map.set(item.tag, item);
    }
    return map;
  }, [uploadedItems]);

  const countByKind = useMemo(() => {
    const counts: Record<MentionMediaKind, number> = {
      image: 0,
      video: 0,
      audio: 0,
    };
    for (const item of uploadedItems) {
      counts[item.kind] += 1;
    }
    return counts;
  }, [uploadedItems]);

  const parsedSegments = useMemo(
    () => (enableTagHighlight ? parsePromptSegments(value) : []),
    [enableTagHighlight, value]
  );

  // 去重提取当前提示词里引用的所有标签及其命中状态与缩略图
  const referencedTags = useMemo<ReferencedTagInfo[]>(() => {
    if (!enableTagHighlight) return [];
    const seen = new Set<string>();
    const list: ReferencedTagInfo[] = [];
    for (const seg of parsedSegments) {
      if (seg.type !== "tag" || !seg.tagKey || !seg.prefix) continue;
      if (seen.has(seg.tagKey)) continue;
      seen.add(seg.tagKey);
      const matched = uploadedByTag.get(seg.tagKey) ?? null;
      const kind = prefixToKind(seg.prefix);
      list.push({
        tagKey: seg.tagKey,
        raw: seg.raw,
        prefix: seg.prefix,
        kind,
        index: seg.index ?? 0,
        matched,
        thumbUrl: matched ? (uploadedPreviewMap.get(matched.id) ?? null) : null,
        totalAvailableOfKind: countByKind[kind],
      });
    }
    return list;
  }, [
    enableTagHighlight,
    parsedSegments,
    uploadedByTag,
    uploadedPreviewMap,
    countByKind,
  ]);

  const options = useMemo<FlattenedOption[]>(() => {
    const q = trigger?.query ?? "";
    const uploadedOpts: FlattenedOption[] = uploadedItems
      .filter((item) => {
        if (!q) return true;
        return (
          item.filename.toLowerCase().includes(q) ||
          item.tag.toLowerCase().includes(q)
        );
      })
      .map((item) => ({
        group: "uploaded",
        id: `up:${item.id}`,
        tag: item.tag,
        filename: item.filename,
        subtitle: `${formatBytes(item.file.size)} · 已加入当前素材`,
        kind: item.kind,
        file: item.file,
        thumbUrl: uploadedPreviewMap.get(item.id) ?? null,
        sourceLabel: item.tag,
      }));

    const cachedOpts: FlattenedOption[] = cachedItems
      .filter((item) => {
        if (!q) return true;
        return (
          item.artifact.filename.toLowerCase().includes(q) ||
          item.prompt.toLowerCase().includes(q) ||
          item.jobId.toLowerCase().includes(q)
        );
      })
      .map((item) => ({
        group: "cached",
        id: `cache:${item.id}`,
        jobId: item.jobId,
        artifact: item.artifact,
        filename: `${item.jobId.slice(0, 8)}_${item.artifact.filename}`,
        subtitle: item.prompt
          ? item.prompt
          : `${formatBytes(item.artifact.size_bytes)} · 历史作品`,
        kind: item.kind,
        thumbUrl:
          item.kind === "image"
            ? (item.artifact.thumbnail_data_url ?? item.artifact.download_url)
            : (item.artifact.thumbnail_data_url ?? null),
        sourceLabel: "历史作品",
      }));

    return [...uploadedOpts, ...cachedOpts];
  }, [trigger?.query, uploadedItems, uploadedPreviewMap, cachedItems]);

  useEffect(() => {
    setActiveIndex(0);
  }, [trigger?.query, options.length]);

  useEffect(() => {
    if (!trigger) return;
    const handleOutsideClick = (evt: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(evt.target as Node)
      ) {
        setTrigger(null);
      }
    };
    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, [trigger]);

  useEffect(() => {
    if (!trigger) return;
    const el = itemRefs.current[activeIndex];
    if (el) {
      el.scrollIntoView({ block: "nearest" });
    }
  }, [activeIndex, trigger]);

  const hasHighlights = referencedTags.length > 0;

  useLayoutEffect(() => {
    const textarea = internalTextareaRef.current;
    const backdrop = backdropRef.current;
    if (!textarea || !backdrop) return;

    const syncScroll = () => {
      backdrop.scrollTop = textarea.scrollTop;
      backdrop.scrollLeft = textarea.scrollLeft;
    };
    const syncLayout = () => {
      // clientWidth 排除了滚动条，使标签背景和原生文本在同一位置换行。
      backdrop.style.width = `${textarea.clientWidth}px`;
      syncScroll();
    };

    syncLayout();
    const observer = new ResizeObserver(syncLayout);
    observer.observe(textarea);
    textarea.addEventListener("scroll", syncScroll);
    return () => {
      observer.disconnect();
      textarea.removeEventListener("scroll", syncScroll);
    };
  }, [hasHighlights]);

  const replaceTriggerRange = (
    replacement: string,
    snapTrigger: MentionTriggerState
  ) => {
    const before = value.slice(0, snapTrigger.startIndex);
    const after = value.slice(snapTrigger.endIndex);
    const nextValue = `${before}${replacement}${after}`;
    onChange(nextValue);
    setTrigger(null);

    const nextCaret = snapTrigger.startIndex + replacement.length;
    window.requestAnimationFrame(() => {
      const ta = internalTextareaRef.current;
      if (ta) {
        ta.focus();
        ta.setSelectionRange(nextCaret, nextCaret);
      }
    });
  };

  const toFl2vaSource = (opt: FlattenedOption): Fl2vaPickedSource =>
    opt.group === "uploaded"
      ? { group: "uploaded", file: opt.file, filename: opt.filename }
      : {
          group: "cached",
          jobId: opt.jobId,
          artifact: opt.artifact,
          kind: opt.kind,
        };

  const handleFl2vaAction = async (
    opt: FlattenedOption,
    action: "first" | "last" | "ref2va"
  ) => {
    if (!fl2vaHandlers) return;
    const currentTrigger = trigger;
    if (!currentTrigger) return;
    const key = `${opt.id}:${action}`;
    setLoadingActionKey(key);
    try {
      const src = toFl2vaSource(opt);
      if (action === "first") {
        await fl2vaHandlers.onSetFirstFrame(src);
        replaceTriggerRange("", currentTrigger);
      } else if (action === "last") {
        await fl2vaHandlers.onSetLastFrame(src);
        replaceTriggerRange("", currentTrigger);
      } else {
        const assignedTag = await fl2vaHandlers.onSwitchToRef2va(src);
        replaceTriggerRange(assignedTag ? `${assignedTag} ` : "", currentTrigger);
      }
    } finally {
      setLoadingActionKey(null);
    }
  };

  const handleSelectOption = async (opt: FlattenedOption) => {
    const currentTrigger = trigger;
    if (!currentTrigger) return;

    if (fl2vaHandlers) {
      await handleFl2vaAction(opt, "first");
      return;
    }

    if (opt.group === "uploaded") {
      replaceTriggerRange(`${opt.tag} `, currentTrigger);
      return;
    }

    setLoadingActionKey(opt.id);
    try {
      const assignedTag = await onSelectCached(
        opt.jobId,
        opt.artifact,
        opt.kind
      );
      if (assignedTag) {
        replaceTriggerRange(`${assignedTag} `, currentTrigger);
      }
    } finally {
      setLoadingActionKey(null);
    }
  };

  const handleRemoveTagFromPrompt = (tagKey: string) => {
    // 移除所有对应标签（兼容多空格），并折叠多余空白
    const escaped = tagKey.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const next = value
      .replace(new RegExp(`\\s*${escaped}\\s*`, "g"), " ")
      .replace(/^\s+/, "");
    onChange(next);
  };

  const handleTriggerButton = () => {
    const ta = internalTextareaRef.current;
    if (!ta) return;
    const start = ta.selectionStart ?? value.length;
    const end = ta.selectionEnd ?? value.length;
    const nextValue = `${value.slice(0, start)}@${value.slice(end)}`;
    onChange(nextValue);
    const nextCaret = start + 1;
    setTrigger({ startIndex: start, endIndex: nextCaret, query: "" });
    window.requestAnimationFrame(() => {
      ta.focus();
      ta.setSelectionRange(nextCaret, nextCaret);
    });
  };

  const handleTextChange = (evt: React.ChangeEvent<HTMLTextAreaElement>) => {
    const nextVal = evt.target.value;
    const caret = evt.target.selectionStart ?? nextVal.length;
    onChange(nextVal);
    setTrigger(detectMentionTrigger(nextVal, caret));
  };

  const handleKeyDown = (evt: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (!trigger) return;
    if (evt.key === "Escape") {
      evt.preventDefault();
      setTrigger(null);
      return;
    }
    if (options.length === 0) return;

    if (evt.key === "ArrowDown") {
      evt.preventDefault();
      setActiveIndex((prev) => (prev + 1) % options.length);
    } else if (evt.key === "ArrowUp") {
      evt.preventDefault();
      setActiveIndex((prev) => (prev - 1 + options.length) % options.length);
    } else if (evt.key === "Enter" || evt.key === "Tab") {
      const chosen = options[activeIndex];
      if (chosen) {
        evt.preventDefault();
        evt.stopPropagation();
        void handleSelectOption(chosen);
      }
    }
  };

  const handleCursorMove = () => {
    const ta = internalTextareaRef.current;
    if (!ta) return;
    const caret = ta.selectionStart ?? value.length;
    setTrigger(detectMentionTrigger(value, caret));
  };

  const firstCachedIdx = options.findIndex((o) => o.group === "cached");
  const hasUploaded = options.some((o) => o.group === "uploaded");
  const minHeightPx = Math.max(76, rows * 22 + 16);

  return (
    <div ref={containerRef} className="relative space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Label htmlFor={id} className="text-xs font-medium text-muted-foreground">
          {label}
        </Label>
        <div className="flex items-center gap-1">
          {headerAction}
          <Button
            type="button"
            size="xs"
            variant="ghost"
            onClick={handleTriggerButton}
            className="h-6 gap-1 px-2 text-[11px] text-primary hover:bg-primary/10 hover:text-primary"
          >
            <AtSign className="size-3" />
            <span>{fl2vaHandlers ? "引用历史图" : "引用素材"}</span>
          </Button>
        </div>
      </div>

      {/* 文字、选区和光标都由原生输入框绘制，底层只标记引用标签。 */}
      <div
        className={cn(
          "relative w-full overflow-hidden rounded-lg border border-input bg-background transition-colors",
          "focus-within:border-ring focus-within:ring-3 focus-within:ring-ring/50"
        )}
      >
        {hasHighlights && (
          <div
            ref={backdropRef}
            aria-hidden="true"
            style={{ minHeight: `${minHeightPx}px` }}
            className="pointer-events-none absolute inset-y-0 left-0 overflow-hidden px-2.5 py-2 font-sans text-base leading-relaxed break-words whitespace-pre-wrap text-transparent md:text-sm"
          >
            {parsedSegments.map((seg, idx) => {
              if (seg.type === "text") return seg.raw;
              const isMatched = Boolean(
                seg.tagKey && uploadedByTag.has(seg.tagKey)
              );
              const prefix = seg.prefix ?? "Picture";
              return (
                <mark
                  key={idx}
                  className={cn(
                    "font-normal text-transparent",
                    isMatched
                      ? matchedMarkClass(prefix)
                      : "rounded-[4px] bg-destructive/15 underline decoration-destructive decoration-wavy"
                  )}
                >
                  {seg.raw}
                </mark>
              );
            })}
            {value.endsWith("\n") ? "\u200B" : ""}
          </div>
        )}

        <textarea
          ref={assignTextareaRef}
          id={id}
          value={value}
          onChange={handleTextChange}
          onKeyDown={handleKeyDown}
          onClick={handleCursorMove}
          placeholder={placeholder}
          rows={rows}
          required={required}
          style={{ minHeight: `${minHeightPx}px` }}
          className="relative block w-full resize-y bg-transparent px-2.5 py-2 font-sans text-base leading-relaxed break-words whitespace-pre-wrap text-foreground outline-none placeholder:text-muted-foreground selection:bg-primary/25 md:text-sm"
        />
      </div>

      {/* 已命中引用缩略图条：直观展示每个 <Picture n>/<Video n>/<Audio n> 对应的素材 */}
      {hasHighlights && (
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          {referencedTags.map((ref) => {
            const isMatched = ref.matched !== null;
            const isHovered = hoveredTagKey === ref.tagKey;
            return (
              <div
                key={ref.tagKey}
                onMouseEnter={() => setHoveredTagKey(ref.tagKey)}
                onMouseLeave={() =>
                  setHoveredTagKey((prev) =>
                    prev === ref.tagKey ? null : prev
                  )
                }
                className={cn(
                  "relative inline-flex max-w-full items-center gap-1.5 rounded-lg border px-1.5 py-1 text-[11px] transition-colors",
                  isMatched
                    ? matchedPillClass(ref.prefix)
                    : "border-destructive/40 bg-destructive/[0.06] text-destructive"
                )}
              >
                {/* 缩略图或类型图标 */}
                <div className="flex size-6 shrink-0 items-center justify-center overflow-hidden rounded bg-background ring-1 ring-border/70">
                  {ref.thumbUrl ? (
                    <img
                      src={ref.thumbUrl}
                      alt={ref.matched?.filename ?? ref.tagKey}
                      className="size-full object-cover"
                    />
                  ) : !isMatched ? (
                    <AlertCircle className="size-3.5 text-destructive" />
                  ) : ref.kind === "video" ? (
                    <FileVideo className="size-3.5 text-violet-600 dark:text-violet-400" />
                  ) : ref.kind === "audio" ? (
                    <FileAudio className="size-3.5 text-amber-600 dark:text-amber-400" />
                  ) : (
                    <ImageIcon className="size-3.5 text-muted-foreground" />
                  )}
                </div>

                <span className="shrink-0 font-mono text-[11px] font-semibold whitespace-nowrap">
                  {ref.tagKey}
                </span>

                {isMatched ? (
                  <>
                    <CheckCircle2 className="size-3 shrink-0 text-emerald-500" />
                    <span className="max-w-[120px] truncate text-[10px] text-foreground/80">
                      {ref.matched?.filename}
                    </span>
                  </>
                ) : (
                  <span className="text-[10px] whitespace-nowrap">
                    未找到第 {ref.index} 个{kindLabel(ref.kind)}（当前{" "}
                    {ref.totalAvailableOfKind} 个）
                  </span>
                )}

                <button
                  type="button"
                  onClick={() => handleRemoveTagFromPrompt(ref.tagKey)}
                  title={`从描述中移除 ${ref.tagKey}`}
                  aria-label={`移除 ${ref.tagKey}`}
                  className="ml-0.5 rounded p-0.5 text-muted-foreground hover:bg-background/80 hover:text-destructive"
                >
                  <X className="size-3" />
                </button>

                {/* 鼠标悬停大图预览浮层 */}
                {isHovered && ref.thumbUrl && (
                  <div className="pointer-events-none absolute bottom-full left-0 z-50 mb-1.5 overflow-hidden rounded-lg border border-border bg-popover p-1 shadow-xl">
                    <img
                      src={ref.thumbUrl}
                      alt={ref.matched?.filename ?? ref.tagKey}
                      className="h-36 w-36 rounded object-cover"
                    />
                    <div className="mt-1 max-w-36 truncate px-1 text-[10px] font-medium text-popover-foreground">
                      {ref.tagKey} · {ref.matched?.filename}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Floating @ Mention Picker Popover */}
      <AnimatePresence>
        {trigger && (
          <motion.div
            role="listbox"
            aria-label="引用素材与历史作品列表"
            initial={{ y: -4 }}
            animate={{ y: 0 }}
            exit={{ y: -4 }}
            transition={{ duration: 0.1 }}
            style={{ backgroundColor: "var(--popover)" }}
            className="isolate absolute right-0 left-0 z-50 mt-1 overflow-hidden rounded-xl border border-border bg-popover text-popover-foreground shadow-xl ring-1 ring-foreground/10"
          >
            <div className="flex items-center justify-between border-b border-border/70 bg-muted/40 px-3 py-1.5 text-[11px] text-muted-foreground">
              <span className="inline-flex items-center gap-1.5 font-medium">
                <AtSign className="size-3 text-primary" />
                {fl2vaHandlers
                  ? "选择图片设为首尾帧，或一键转多参考编辑"
                  : "选择要引用的素材"}
                {trigger.query && (
                  <Badge
                    variant="secondary"
                    className="h-4 px-1.5 font-mono text-[10px]"
                  >
                    {trigger.query}
                  </Badge>
                )}
              </span>
              <span className="hidden font-mono text-[10px] sm:inline">
                ↑↓ · Enter · Esc
              </span>
            </div>

            {options.length === 0 ? (
              <div className="px-3.5 py-4 text-center text-xs text-muted-foreground">
                暂无可引用素材，可先上传参考文件或生成作品后再用 @ 引用
              </div>
            ) : (
              <div className="max-h-64 overflow-y-auto p-1.5">
                {options.map((opt, idx) => {
                  const isActive = idx === activeIndex;
                  const showUploadedHeader = idx === 0 && hasUploaded;
                  const showCachedHeader = idx === firstCachedIdx;

                  return (
                    <div key={opt.id}>
                      {showUploadedHeader && (
                        <div className="flex items-center gap-1.5 px-2 pt-1 pb-1 text-[10px] font-medium text-muted-foreground">
                          <Paperclip className="size-3" />
                          <span>当前素材</span>
                        </div>
                      )}
                      {showCachedHeader && (
                        <div
                          className={cn(
                            "flex items-center gap-1.5 px-2 pt-1.5 pb-1 text-[10px] font-medium text-muted-foreground",
                            hasUploaded && "mt-1 border-t border-border/60 pt-2"
                          )}
                        >
                          <History className="size-3" />
                          <span>历史作品</span>
                        </div>
                      )}

                      <div
                        ref={(el) => {
                          itemRefs.current[idx] = el;
                        }}
                        role="option"
                        aria-selected={isActive}
                        onMouseEnter={() => setActiveIndex(idx)}
                        onMouseDown={(e) => {
                          e.preventDefault();
                        }}
                        onClick={() => {
                          if (!fl2vaHandlers) {
                            void handleSelectOption(opt);
                          }
                        }}
                        className={cn(
                          "flex w-full cursor-pointer items-center gap-2.5 rounded-lg px-2 py-1.5 text-left text-xs transition-colors",
                          isActive
                            ? "bg-accent text-accent-foreground"
                            : "hover:bg-muted/70"
                        )}
                      >
                        {/* Thumbnail / Icon */}
                        <div className="flex size-8 shrink-0 items-center justify-center overflow-hidden rounded-md border border-border/70 bg-muted/60">
                          {opt.thumbUrl ? (
                            <img
                              src={opt.thumbUrl}
                              alt={opt.filename}
                              className="size-full object-cover"
                            />
                          ) : opt.kind === "video" ? (
                            <FileVideo className="size-4 text-primary" />
                          ) : opt.kind === "audio" ? (
                            <FileAudio className="size-4 text-amber-500" />
                          ) : (
                            <ImageIcon className="size-4 text-muted-foreground" />
                          )}
                        </div>

                        {/* Filename + Subtitle */}
                        <div className="min-w-0 flex-1">
                          <div className="truncate font-medium text-foreground">
                            {opt.filename}
                          </div>
                          <div className="truncate text-[11px] text-muted-foreground">
                            {opt.subtitle}
                          </div>
                        </div>

                        {/* Right Action Area */}
                        {fl2vaHandlers ? (
                          <div className="flex shrink-0 items-center gap-1">
                            <button
                              type="button"
                              disabled={loadingActionKey !== null}
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleFl2vaAction(opt, "first");
                              }}
                              className="inline-flex h-6 items-center gap-1 rounded-md border border-primary/40 bg-primary/10 px-2 text-[11px] font-medium whitespace-nowrap text-primary hover:bg-primary/20"
                            >
                              {loadingActionKey === `${opt.id}:first` && (
                                <Loader2 className="size-2.5 animate-spin" />
                              )}
                              设为首帧
                            </button>
                            <button
                              type="button"
                              disabled={loadingActionKey !== null}
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleFl2vaAction(opt, "last");
                              }}
                              className="inline-flex h-6 items-center gap-1 rounded-md border border-border bg-background px-2 text-[11px] font-medium whitespace-nowrap text-foreground hover:bg-muted"
                            >
                              {loadingActionKey === `${opt.id}:last` && (
                                <Loader2 className="size-2.5 animate-spin" />
                              )}
                              尾帧
                            </button>
                            <button
                              type="button"
                              disabled={loadingActionKey !== null}
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleFl2vaAction(opt, "ref2va");
                              }}
                              title="自动切换到 Ref2VA 多参考编辑并插入参考图标签"
                              className="inline-flex h-6 items-center gap-1 rounded-md border border-violet-500/35 bg-violet-500/10 px-2 text-[11px] font-medium whitespace-nowrap text-violet-700 hover:bg-violet-500/20 dark:text-violet-300"
                            >
                              {loadingActionKey === `${opt.id}:ref2va` && (
                                <Loader2 className="size-2.5 animate-spin" />
                              )}
                              转多参考
                            </button>
                          </div>
                        ) : (
                          <div className="flex shrink-0 items-center gap-1.5">
                            {loadingActionKey === opt.id ? (
                              <Loader2 className="size-3.5 animate-spin text-primary" />
                            ) : opt.group === "uploaded" ? (
                              <Badge
                                variant="outline"
                                className="border-primary/35 bg-primary/10 font-mono text-[10px] whitespace-nowrap text-primary"
                              >
                                {opt.sourceLabel}
                              </Badge>
                            ) : (
                              <span className="text-[11px] whitespace-nowrap text-muted-foreground">
                                {opt.sourceLabel}
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
