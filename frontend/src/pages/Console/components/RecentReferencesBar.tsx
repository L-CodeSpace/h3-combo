import { History, Loader2, Repeat2, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import {
  clearRecentReferences,
  listRecentReferences,
  removeRecentReference,
  restoreRecentReferenceFile,
  subscribeRecentReferences,
  type RecentReferenceItem,
} from "../services/recentReferences";

interface RecentReferencesBarProps {
  hint?: string;
  onPick: (item: RecentReferenceItem, file: File) => void | Promise<void>;
  onPickLoopPair?: (
    item: RecentReferenceItem,
    file: File
  ) => void | Promise<void>;
}

export function RecentReferencesBar({
  hint,
  onPick,
  onPickLoopPair,
}: RecentReferencesBarProps) {
  const [items, setItems] = useState<RecentReferenceItem[]>([]);
  const [busyId, setBusyId] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = () => {
      void listRecentReferences().then((list) => {
        if (active) setItems(list);
      });
    };
    load();
    const unsub = subscribeRecentReferences(load);
    return () => {
      active = false;
      unsub();
    };
  }, []);

  async function handleSelect(
    item: RecentReferenceItem,
    asLoopPair: boolean
  ) {
    if (busyId) return;
    setBusyId(item.id);
    try {
      const file = await restoreRecentReferenceFile(item.id);
      if (!file) {
        toast.warning("该缓存图片已失效，已自动清理");
        await removeRecentReference(item.id);
        return;
      }
      if (asLoopPair && onPickLoopPair) {
        await onPickLoopPair(item, file);
      } else {
        await onPick(item, file);
      }
    } catch (err) {
      toast.error("加载缓存参考图失败", {
        description: err instanceof Error ? err.message : "请重试",
      });
    } finally {
      setBusyId(null);
    }
  }

  async function handleRemove(id: string) {
    await removeRecentReference(id);
  }

  async function handleClearAll() {
    await clearRecentReferences();
    toast.success("已清空本地缓存的最近参考图");
  }

  if (items.length === 0) {
    return (
      <div className="flex items-center gap-1.5 rounded-lg border border-dashed border-border/70 bg-background/50 px-2.5 py-1.5 text-[11px] text-muted-foreground">
        <History className="size-3 shrink-0 opacity-75" />
        <span>
          最近参考图（本地缓存）：选图或复用作品后会自动缓存于此，支持跨模式一键秒填。
        </span>
      </div>
    );
  }

  return (
    <div className="space-y-1.5 rounded-lg border border-border/75 bg-background/70 px-2.5 py-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex min-w-0 items-center gap-1.5 text-muted-foreground">
          <History className="size-3 shrink-0 text-primary" />
          <span className="font-medium text-foreground/90">最近参考图</span>
          <span className="rounded bg-muted px-1.5 py-0.2 font-mono text-[10px] tabular-nums">
            {items.length}
          </span>
          {hint && (
            <span className="hidden truncate text-[10px] text-muted-foreground sm:inline">
              · {hint}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={() => void handleClearAll()}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-muted-foreground transition-colors hover:bg-muted hover:text-destructive"
          title="清空浏览器缓存的最近参考图"
        >
          <Trash2 className="size-2.5" />
          <span>清空</span>
        </button>
      </div>

      <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
        {items.map((item) => {
          const isLoading = busyId === item.id;
          return (
            <div
              key={item.id}
              className="group relative size-12 shrink-0 overflow-hidden rounded-lg border border-border/80 bg-muted/40 transition-all hover:border-primary"
            >
              <button
                type="button"
                disabled={busyId !== null}
                onClick={() => void handleSelect(item, false)}
                title={`点击填入：${item.name}`}
                aria-label={`填入最近参考图 ${item.name}`}
                className="block size-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
              >
                {item.thumbDataUrl ? (
                  <img
                    src={item.thumbDataUrl}
                    alt={item.name}
                    className="size-full object-cover"
                    loading="lazy"
                  />
                ) : (
                  <div className="flex size-full items-center justify-center px-1 text-center text-[9px] text-muted-foreground">
                    {item.name.slice(0, 6)}
                  </div>
                )}
              </button>

              {isLoading && (
                <div className="absolute inset-0 flex items-center justify-center bg-black/55">
                  <Loader2 className="size-4 animate-spin text-white" />
                </div>
              )}

              {onPickLoopPair && !isLoading && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleSelect(item, true);
                  }}
                  title={`首尾同图循环：${item.name}`}
                  aria-label={`将 ${item.name} 设为首尾同图循环`}
                  className="absolute bottom-0.5 left-0.5 rounded bg-black/75 p-0.5 text-white opacity-0 transition-opacity group-hover:opacity-100 hover:bg-primary"
                >
                  <Repeat2 className="size-2.5" />
                </button>
              )}

              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  void handleRemove(item.id);
                }}
                title="从最近参考图移除"
                aria-label={`移除 ${item.name}`}
                className="absolute top-0.5 right-0.5 rounded bg-black/70 p-0.5 text-white/90 opacity-0 transition-opacity group-hover:opacity-100 hover:bg-destructive hover:text-white"
              >
                <X className="size-2.5" />
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}
