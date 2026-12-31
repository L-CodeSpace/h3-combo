import {
  ArrowDown,
  ArrowUp,
  Check,
  Copy,
  Download,
  Loader2,
  RefreshCw,
  Search,
  Terminal,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import {
  querySystemLogs,
  type QuerySystemLogsArgs,
} from "@/api/generated/operations";
import type { LogEntry } from "../types";

const PAGE_SIZE = 200;
const LEVEL_OPTIONS = ["ALL", "ERROR", "WARNING", "INFO", "DEBUG"] as const;
type LevelFilter = (typeof LEVEL_OPTIONS)[number];

function buildLogQuery(params: {
  start_line?: number;
  end_line?: number;
  after_line?: number;
  tail?: number;
  level: LevelFilter;
  search: string;
}): NonNullable<QuerySystemLogsArgs["query"]> {
  const query: NonNullable<QuerySystemLogsArgs["query"]> = {};
  if (params.start_line !== undefined) query.start_line = params.start_line;
  if (params.end_line !== undefined) query.end_line = params.end_line;
  if (params.after_line !== undefined) query.after_line = params.after_line;
  if (params.tail !== undefined) query.tail = params.tail;
  if (params.level !== "ALL") query.level = params.level;
  if (params.search.trim()) query.search = params.search.trim();
  return query;
}

function levelBadgeStyle(level: string): string {
  switch (level.toUpperCase()) {
    case "ERROR":
    case "CRITICAL":
      return "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300";
    case "WARNING":
      return "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300";
    case "INFO":
      return "border-sky-500/35 bg-sky-500/12 text-sky-700 dark:text-sky-300";
    default:
      return "border-border bg-muted text-muted-foreground";
  }
}

function rowTintStyle(level: string): string {
  switch (level.toUpperCase()) {
    case "ERROR":
    case "CRITICAL":
      return "bg-rose-500/[0.06] hover:bg-rose-500/[0.11]";
    case "WARNING":
      return "bg-amber-500/[0.05] hover:bg-amber-500/[0.10]";
    default:
      return "hover:bg-muted/60";
  }
}

function messageColorStyle(level: string): string {
  switch (level.toUpperCase()) {
    case "ERROR":
    case "CRITICAL":
      return "text-rose-700 dark:text-rose-300";
    case "WARNING":
      return "text-amber-800 dark:text-amber-200";
    case "DEBUG":
      return "text-muted-foreground";
    default:
      return "text-foreground";
  }
}

export function LogsPage({ active }: { active: boolean }) {
  const [entries, setEntries] = useState<LogEntry[]>([]);
  const [totalLines, setTotalLines] = useState(0);
  const [loadedStart, setLoadedStart] = useState(0);
  const [loadedEnd, setLoadedEnd] = useState(0);
  const [hasMoreBefore, setHasMoreBefore] = useState(false);
  const [logFilePath, setLogFilePath] = useState("");

  const [startInput, setStartInput] = useState("");
  const [endInput, setEndInput] = useState("");
  const [rangeMode, setRangeMode] = useState(false);
  const [levelFilter, setLevelFilter] = useState<LevelFilter>("ALL");
  const [searchText, setSearchText] = useState("");
  const [autoRefresh, setAutoRefresh] = useState(true);

  const [isLoading, setIsLoading] = useState(false);
  const [isLoadingOlder, setIsLoadingOlder] = useState(false);
  const [copied, setCopied] = useState(false);
  const [isNearBottom, setIsNearBottom] = useState(true);
  const [unseenCount, setUnseenCount] = useState(0);

  const viewportRef = useRef<HTMLDivElement>(null);
  const loadedEndRef = useRef(0);
  const isNearBottomRef = useRef(true);
  const loadingOlderRef = useRef(false);

  const scrollToBottom = useCallback(() => {
    const el = viewportRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    setIsNearBottom(true);
    isNearBottomRef.current = true;
    setUnseenCount(0);
  }, []);

  const loadLatest = useCallback(
    async (silent = false) => {
      if (!silent) setIsLoading(true);
      try {
        const resp = await querySystemLogs({
          query: buildLogQuery({
            tail: PAGE_SIZE,
            level: levelFilter,
            search: searchText,
          }),
        }).json();
        setEntries(resp.entries);
        setTotalLines(resp.total_lines);
        setLoadedStart(resp.start_line);
        setLoadedEnd(resp.end_line);
        loadedEndRef.current = resp.end_line;
        setHasMoreBefore(resp.has_more_before);
        setLogFilePath(resp.log_file);
        setRangeMode(false);
        setUnseenCount(0);
        window.requestAnimationFrame(() => {
          scrollToBottom();
        });
      } catch (err) {
        if (!silent) {
          toast.error("加载日志失败", {
            description: err instanceof Error ? err.message : "请求失败",
          });
        }
      } finally {
        if (!silent) setIsLoading(false);
      }
    },
    [levelFilter, searchText, scrollToBottom]
  );

  const queryRange = useCallback(
    async (s: number | undefined, e: number | undefined) => {
      setIsLoading(true);
      try {
        const resp = await querySystemLogs({
          query: buildLogQuery({
            start_line: s,
            end_line: e,
            level: levelFilter,
            search: searchText,
          }),
        }).json();
        setEntries(resp.entries);
        setTotalLines(resp.total_lines);
        setLoadedStart(resp.start_line);
        setLoadedEnd(resp.end_line);
        loadedEndRef.current = resp.end_line;
        setHasMoreBefore(resp.has_more_before);
        setLogFilePath(resp.log_file);
        setRangeMode(true);
        setUnseenCount(0);
      } catch (err) {
        toast.error("按行查询日志失败", {
          description: err instanceof Error ? err.message : "请求失败",
        });
      } finally {
        setIsLoading(false);
      }
    },
    [levelFilter, searchText]
  );

  // 切换到日志页或筛选条件变化时自动刷新（兼容实时模式与指定行区间模式）
  useEffect(() => {
    if (!active) return;
    if (!rangeMode) {
      void loadLatest(false);
      return;
    }
    const s = startInput.trim() ? Number(startInput.trim()) : undefined;
    const e = endInput.trim() ? Number(endInput.trim()) : undefined;
    if (s !== undefined || e !== undefined) {
      void queryRange(s, e);
    }
  }, [active, rangeMode, loadLatest, queryRange, startInput, endInput]);

  // 自动增量刷新（仅拉取 after_line 之后的新增行，零重复传输）
  useEffect(() => {
    if (!active || !autoRefresh || rangeMode) return;
    const timer = window.setInterval(() => {
      const cursor = loadedEndRef.current;
      void querySystemLogs({
        query: buildLogQuery({
          after_line: cursor,
          level: levelFilter,
          search: searchText,
        }),
      })
        .json()
        .then((resp) => {
          setTotalLines(resp.total_lines);
          if (resp.log_file) setLogFilePath(resp.log_file);
          if (resp.end_line > loadedEndRef.current) {
            loadedEndRef.current = resp.end_line;
            setLoadedEnd(resp.end_line);
            if (resp.entries.length > 0) {
              setEntries((prev) => {
                const seen = new Set(prev.map((item) => item.line));
                const next = resp.entries.filter((item) => !seen.has(item.line));
                return next.length > 0 ? [...prev, ...next] : prev;
              });
              if (isNearBottomRef.current) {
                window.requestAnimationFrame(() => {
                  const el = viewportRef.current;
                  if (el) el.scrollTop = el.scrollHeight;
                });
              } else {
                setUnseenCount((c) => c + resp.entries.length);
              }
            }
          }
        })
        .catch(() => {
          // 静默忽略单次轮询网络抖动
        });
    }, 1500);

    return () => window.clearInterval(timer);
  }, [active, autoRefresh, rangeMode, levelFilter, searchText]);

  const loadOlderLogs = useCallback(async () => {
    if (
      loadingOlderRef.current ||
      !hasMoreBefore ||
      loadedStart <= 1 ||
      rangeMode
    ) {
      return;
    }
    loadingOlderRef.current = true;
    setIsLoadingOlder(true);
    const el = viewportRef.current;
    const prevScrollHeight = el?.scrollHeight ?? 0;
    const prevScrollTop = el?.scrollTop ?? 0;

    try {
      const nextEnd = loadedStart - 1;
      const nextStart = Math.max(1, nextEnd - PAGE_SIZE + 1);
      const resp = await querySystemLogs({
        query: buildLogQuery({
          start_line: nextStart,
          end_line: nextEnd,
          level: levelFilter,
          search: searchText,
        }),
      }).json();
      setTotalLines(resp.total_lines);
      setLoadedStart(resp.start_line > 0 ? resp.start_line : nextStart);
      setHasMoreBefore(resp.has_more_before);
      if (resp.entries.length > 0) {
        setEntries((prev) => {
          const seen = new Set(prev.map((item) => item.line));
          const older = resp.entries.filter((item) => !seen.has(item.line));
          return [...older, ...prev];
        });
        // 保持当前阅读位置不跳动
        window.requestAnimationFrame(() => {
          const box = viewportRef.current;
          if (box) {
            const delta = box.scrollHeight - prevScrollHeight;
            box.scrollTop = prevScrollTop + delta;
          }
        });
      }
    } catch (err) {
      toast.error("加载历史日志失败", {
        description: err instanceof Error ? err.message : "请求失败",
      });
    } finally {
      loadingOlderRef.current = false;
      setIsLoadingOlder(false);
    }
  }, [hasMoreBefore, loadedStart, rangeMode, levelFilter, searchText]);

  const handleRangeQuery = async (evt: React.FormEvent) => {
    evt.preventDefault();
    const s = startInput.trim() ? Number(startInput.trim()) : undefined;
    const e = endInput.trim() ? Number(endInput.trim()) : undefined;
    if (
      (s !== undefined && (!Number.isInteger(s) || s < 1)) ||
      (e !== undefined && (!Number.isInteger(e) || e < 1))
    ) {
      toast.warning("请输入有效的正整数行号（从 1 开始）");
      return;
    }
    if (s !== undefined && e !== undefined && s > e) {
      toast.warning("起始行号不能大于结束行号");
      return;
    }
    if (s === undefined && e === undefined) {
      setRangeMode(false);
      await loadLatest(false);
      return;
    }

    await queryRange(s, e);
    window.requestAnimationFrame(() => {
      if (viewportRef.current) viewportRef.current.scrollTop = 0;
    });
  };

  const handleScroll = () => {
    const el = viewportRef.current;
    if (!el) return;
    const distToBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBot = distToBottom <= 48;
    setIsNearBottom(nearBot);
    isNearBottomRef.current = nearBot;
    if (nearBot) setUnseenCount(0);

    // 向上滚动至顶部附近时自动加载更早的历史日志
    if (el.scrollTop <= 56 && hasMoreBefore && !rangeMode && !loadingOlderRef.current) {
      void loadOlderLogs();
    }
  };

  const handleCopyVisible = async () => {
    if (entries.length === 0) return;
    try {
      await navigator.clipboard.writeText(entries.map((e) => e.raw).join("\n"));
      setCopied(true);
      toast.success(`已复制 ${entries.length} 行日志`);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      toast.error("复制失败，请使用下载按钮");
    }
  };

  return (
    <Card className="shadow-xs">
      <CardHeader className="space-y-3 pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle className="flex items-center gap-2 text-sm font-semibold sm:text-base">
              <Terminal className="size-4 text-primary" />
              <span>服务实时日志</span>
            </CardTitle>
            <Badge variant="secondary" className="font-mono text-[11px] tabular-nums">
              {isLoading && totalLines === 0 ? "加载中..." : `共 ${totalLines} 行`}
            </Badge>
            {loadedStart > 0 && loadedEnd > 0 && (
              <Badge variant="outline" className="font-mono text-[11px] tabular-nums">
                当前显示 #{loadedStart} – #{loadedEnd}
              </Badge>
            )}
            {rangeMode && (
              <Badge
                variant="outline"
                className="border-amber-500/40 bg-amber-500/10 text-[11px] text-amber-700 dark:text-amber-300"
              >
                指定行区间模式
              </Badge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
              <Switch
                size="sm"
                checked={autoRefresh && !rangeMode}
                disabled={rangeMode}
                onCheckedChange={setAutoRefresh}
              />
              <span>自动刷新</span>
            </label>
            <Button
              type="button"
              size="xs"
              variant="outline"
              disabled={isLoading}
              onClick={() =>
                rangeMode
                  ? void handleRangeQuery({
                      preventDefault: () => undefined,
                    } as React.FormEvent)
                  : void loadLatest(false)
              }
              className="h-7 gap-1 px-2.5 text-xs"
            >
              <RefreshCw className={cn("size-3", isLoading && "animate-spin")} />
              刷新
            </Button>
            <Button
              type="button"
              size="xs"
              variant="outline"
              disabled={entries.length === 0}
              onClick={() => void handleCopyVisible()}
              className="h-7 gap-1 px-2.5 text-xs"
            >
              {copied ? (
                <Check className="size-3 text-emerald-500" />
              ) : (
                <Copy className="size-3" />
              )}
              复制
            </Button>
            <a
              href="/system/logs/download"
              download="h3_combo.log"
              className="inline-flex h-7 items-center gap-1 rounded-md border border-border bg-secondary px-2.5 text-xs font-medium text-secondary-foreground transition-colors hover:bg-muted"
            >
              <Download className="size-3" />
              下载文件
            </a>
          </div>
        </div>

        {/* 起止行号查询 + 级别筛选 + 关键词搜索 */}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/70 bg-[var(--surface-subtle)] p-2.5">
          <form
            onSubmit={handleRangeQuery}
            className="flex flex-wrap items-center gap-1.5"
          >
            <Input
              type="number"
              min={1}
              value={startInput}
              onChange={(e) => setStartInput(e.target.value)}
              placeholder="起始行"
              aria-label="起始行"
              className="h-7.5 w-24 bg-background font-mono text-xs tabular-nums"
            />
            <span className="text-xs text-muted-foreground">~</span>
            <Input
              type="number"
              min={1}
              value={endInput}
              onChange={(e) => setEndInput(e.target.value)}
              placeholder="结束行"
              aria-label="结束行"
              className="h-7.5 w-24 bg-background font-mono text-xs tabular-nums"
            />
            <Button
              type="submit"
              size="xs"
              variant="secondary"
              disabled={isLoading}
              className="h-7.5 px-2.5 text-xs"
            >
              按行查看
            </Button>
            {rangeMode && (
              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={() => {
                  setStartInput("");
                  setEndInput("");
                  setRangeMode(false);
                  void loadLatest(false);
                }}
                className="h-7.5 px-2.5 text-xs"
              >
                回到最新
              </Button>
            )}
          </form>

          <div className="flex flex-wrap items-center gap-1.5">
            <div className="inline-flex items-center gap-0.5 rounded-md border border-border/70 bg-background p-0.5">
              {LEVEL_OPTIONS.map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setLevelFilter(lvl)}
                  className={cn(
                    "rounded px-2 py-0.5 font-mono text-[11px] font-medium transition-colors",
                    levelFilter === lvl
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  {lvl === "ALL" ? "全部" : lvl}
                </button>
              ))}
            </div>

            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" />
              <Input
                type="text"
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder="筛选关键词..."
                aria-label="筛选日志关键词"
                className="h-7.5 w-44 bg-background pl-7 text-xs"
              />
            </div>
          </div>
        </div>
      </CardHeader>

      <CardContent className="space-y-2 pt-0">
        <div className="relative overflow-hidden rounded-xl border border-border/80 bg-background">
          {/* 顶部向上加载旧日志提示栏 */}
          <div className="flex items-center justify-between border-b border-border/60 bg-muted/40 px-3 py-1.5 text-[11px] text-muted-foreground">
            <span className="truncate font-mono">
              {logFilePath || "内存 + 文件同步记录"}
            </span>
            {!rangeMode && hasMoreBefore ? (
              <button
                type="button"
                disabled={isLoadingOlder}
                onClick={() => void loadOlderLogs()}
                className="inline-flex items-center gap-1 font-medium text-primary hover:underline"
              >
                {isLoadingOlder ? (
                  <Loader2 className="size-3 animate-spin" />
                ) : (
                  <ArrowUp className="size-3" />
                )}
                <span>向上滚动或点击加载更早日志</span>
              </button>
            ) : loadedStart === 1 ? (
              <span>已到达第 1 行</span>
            ) : null}
          </div>

          <div
            ref={viewportRef}
            onScroll={handleScroll}
            className="h-[62vh] min-h-[380px] overflow-y-auto font-mono text-xs leading-relaxed"
          >
            {isLoading && entries.length === 0 ? (
              <div className="flex h-full items-center justify-center gap-2 text-muted-foreground">
                <Loader2 className="size-4 animate-spin" />
                <span>正在加载日志...</span>
              </div>
            ) : entries.length === 0 ? (
              <div className="flex h-full items-center justify-center text-muted-foreground">
                当前条件下暂无日志记录
              </div>
            ) : (
              <div className="divide-y divide-border/30">
                {entries.map((entry) => (
                  <div
                    key={entry.line}
                    className={cn(
                      "flex items-start gap-2.5 px-3 py-1 transition-colors",
                      rowTintStyle(entry.level)
                    )}
                  >
                    <span className="w-11 shrink-0 select-none text-right text-[11px] text-muted-foreground/70 tabular-nums">
                      {entry.line}
                    </span>
                    {entry.timestamp && (
                      <span className="hidden shrink-0 text-[11px] text-muted-foreground tabular-nums sm:inline">
                        {entry.timestamp}
                      </span>
                    )}
                    <span
                      className={cn(
                        "inline-flex w-16 shrink-0 justify-center rounded border px-1 py-0 text-[10px] font-semibold",
                        levelBadgeStyle(entry.level)
                      )}
                    >
                      {entry.level}
                    </span>
                    <span className="hidden max-w-[170px] shrink-0 truncate text-[11px] text-violet-700/85 dark:text-violet-300/85 md:inline">
                      {entry.logger_name}
                    </span>
                    <span
                      className={cn(
                        "min-w-0 flex-1 break-all whitespace-pre-wrap",
                        messageColorStyle(entry.level)
                      )}
                    >
                      {entry.message}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 未贴底时浮现的回底按钮 */}
          {!rangeMode && !isNearBottom && (
            <Button
              type="button"
              size="xs"
              onClick={scrollToBottom}
              className="absolute right-4 bottom-3 h-7 gap-1 rounded-full shadow-md"
            >
              <ArrowDown className="size-3" />
              <span>
                {unseenCount > 0 ? `${unseenCount} 条新日志 · 回到底部` : "回到底部"}
              </span>
            </Button>
          )}
        </div>
      </CardContent>
    </Card>
  );
}
