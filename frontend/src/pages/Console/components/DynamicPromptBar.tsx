import {
  AlertTriangle,
  Bookmark,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Dices,
  Pencil,
  Plus,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { useMemo, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import {
  formatCombinationsCount,
  inspectDynamicPrompt,
  sampleDynamicPrompt,
} from "../services/dynamicPrompts";
import {
  deletePromptTemplate,
  deleteWildcard,
  expandWildcardsToDynamicSyntax,
  hasExpandableWildcards,
  listPromptTemplates,
  listWildcards,
  parseWildcardItemsInput,
  savePromptTemplate,
  saveWildcard,
  wildcardToDynamicGroup,
  type PromptTemplateCategory,
  type PromptTemplateItem,
  type PromptWildcardItem,
} from "../services/promptTemplates";
import type { DynamicPromptMode } from "../types";

interface DynamicPromptBarProps {
  prompt: string;
  enabled: boolean;
  mode: DynamicPromptMode;
  batchCount: number;
  unitLabel: string;
  onEnabledChange: (enabled: boolean) => void;
  onModeChange: (mode: DynamicPromptMode) => void;
  category?: PromptTemplateCategory;
  showTemplatesAlways?: boolean;
  showTemplateButton?: boolean;
  onApplyTemplate?: (nextPrompt: string) => void;
  onInsertSnippet?: (snippet: string) => void;
}

const CATEGORY_LABELS: Record<PromptTemplateCategory, string> = {
  image: "图片",
  video: "视频",
  any: "通用",
};

export function DynamicPromptBar({
  prompt,
  enabled,
  mode,
  batchCount,
  unitLabel,
  onEnabledChange,
  onModeChange,
  category = "any",
  showTemplatesAlways = false,
  showTemplateButton = false,
  onApplyTemplate,
  onInsertSnippet,
}: DynamicPromptBarProps) {
  const [rerollKey, setRerollKey] = useState(0);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<"templates" | "wildcards">(
    "templates"
  );

  const [templates, setTemplates] = useState<PromptTemplateItem[]>(() =>
    listPromptTemplates()
  );
  const [wildcards, setWildcards] = useState<PromptWildcardItem[]>(() =>
    listWildcards()
  );

  const [newTemplateName, setNewTemplateName] = useState("");
  const [editingWildcardId, setEditingWildcardId] = useState<string | null>(
    null
  );
  const [wildcardNameInput, setWildcardNameInput] = useState("");
  const [wildcardItemsInput, setWildcardItemsInput] = useState("");

  const hasWildcardRefs = useMemo(
    () => hasExpandableWildcards(prompt, wildcards),
    [prompt, wildcards]
  );

  const effectivePrompt = useMemo(
    () => expandWildcardsToDynamicSyntax(prompt, wildcards),
    [prompt, wildcards]
  );

  const info = useMemo(
    () => inspectDynamicPrompt(effectivePrompt),
    [effectivePrompt]
  );

  const sample = useMemo(() => {
    if (!enabled || !info.isDynamic || info.error || rerollKey < 0) {
      return null;
    }
    return sampleDynamicPrompt(effectivePrompt);
  }, [effectivePrompt, enabled, info.isDynamic, info.error, rerollKey]);

  const visibleTemplates = useMemo(() => {
    if (category === "any") return templates;
    return templates.filter(
      (item) => item.category === category || item.category === "any"
    );
  }, [templates, category]);

  const canManageLibrary = Boolean(onApplyTemplate || onInsertSnippet);
  const showTrigger =
    canManageLibrary &&
    (showTemplatesAlways ||
      showTemplateButton ||
      info.isDynamic ||
      Boolean(info.error));

  const isDynamicActive = info.isDynamic || Boolean(info.error);

  if (!isDynamicActive && !showTrigger) {
    return null;
  }

  function handleExpandWildcardsInPlace() {
    if (!onApplyTemplate || !hasWildcardRefs) return;
    onApplyTemplate(effectivePrompt);
    toast.success("已将 __词库__ 展开为动态提示词语法");
  }

  function handleApplySavedTemplate(item: PromptTemplateItem) {
    if (!onApplyTemplate) return;
    const expanded = expandWildcardsToDynamicSyntax(item.template, wildcards);
    onApplyTemplate(expanded);
    if (!enabled && inspectDynamicPrompt(expanded).isDynamic) {
      onEnabledChange(true);
    }
    toast.success(`已应用模板「${item.name}」`);
  }

  function handleSaveCurrentTemplate() {
    const trimmedPrompt = prompt.trim();
    const trimmedName = newTemplateName.trim();
    if (!trimmedPrompt) {
      toast.error("当前提示词为空，无法保存模板");
      return;
    }
    if (!trimmedName) {
      toast.error("请输入模板名称");
      return;
    }
    const updated = savePromptTemplate({
      name: trimmedName,
      category,
      template: trimmedPrompt,
    });
    setTemplates(updated);
    setNewTemplateName("");
    toast.success(`已保存模板「${trimmedName}」`);
  }

  function handleDeleteTemplate(item: PromptTemplateItem) {
    setTemplates(deletePromptTemplate(item.id));
    toast.success(`已删除模板「${item.name}」`);
  }

  function handleInsertWildcard(wc: PromptWildcardItem) {
    const group = wildcardToDynamicGroup(wc);
    if (!group) return;
    if (onInsertSnippet) {
      onInsertSnippet(group);
    } else if (onApplyTemplate) {
      const sep = prompt.trim().length > 0 ? " " : "";
      onApplyTemplate(`${prompt}${sep}${group}`);
    }
    if (!enabled) {
      onEnabledChange(true);
    }
    toast.success(`已插入词库「${wc.name}」`);
  }

  function handleStartEditWildcard(wc: PromptWildcardItem) {
    setEditingWildcardId(wc.id);
    setWildcardNameInput(wc.name);
    setWildcardItemsInput(wc.items.join("、"));
  }

  function handleResetWildcardForm() {
    setEditingWildcardId(null);
    setWildcardNameInput("");
    setWildcardItemsInput("");
  }

  function handleSaveWildcard() {
    const cleanedName = wildcardNameInput.trim().replace(/^__+|__+$/g, "");
    const parsedItems = parseWildcardItemsInput(wildcardItemsInput);
    if (!cleanedName) {
      toast.error("请输入词库名称");
      return;
    }
    if (parsedItems.length === 0) {
      toast.error("请至少输入 1 个候选词（用逗号、顿号或换行分隔）");
      return;
    }
    const updated = saveWildcard({
      id: editingWildcardId ?? undefined,
      name: cleanedName,
      items: parsedItems,
    });
    setWildcards(updated);
    handleResetWildcardForm();
    toast.success(`已保存词库「${cleanedName}」（${parsedItems.length} 项）`);
  }

  function handleDeleteWildcard(wc: PromptWildcardItem) {
    setWildcards(deleteWildcard(wc.id));
    if (editingWildcardId === wc.id) {
      handleResetWildcardForm();
    }
    toast.success(`已删除词库「${wc.name}」`);
  }

  const templateLibraryButton = showTrigger ? (
    <Button
      type="button"
      size="xs"
      variant={drawerOpen ? "secondary" : "outline"}
      aria-expanded={drawerOpen}
      onClick={() => setDrawerOpen((prev) => !prev)}
      className="h-6 gap-1 px-2 text-[11px]"
    >
      <BookOpen className="size-3 text-primary" />
      <span>模板 / 词库</span>
      {drawerOpen ? (
        <ChevronUp className="size-3 opacity-70" />
      ) : (
        <ChevronDown className="size-3 opacity-70" />
      )}
    </Button>
  ) : null;

  return (
    <div
      className={
        isDynamicActive || drawerOpen
          ? "space-y-2 rounded-xl border border-border/80 bg-muted/25 px-3 py-2.5"
          : "space-y-2"
      }
    >
      {isDynamicActive ? (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1.5 rounded-md bg-primary/12 px-2 py-0.5 text-[11px] font-medium text-primary">
              <Dices className="size-3.5 shrink-0" />
              {info.error ? (
                <span>动态提示词 · 语法检查</span>
              ) : (
                <span>
                  动态提示词 · {info.groupCount} 组 ·{" "}
                  {formatCombinationsCount(info.combinations)} 种组合
                </span>
              )}
            </span>

            {enabled && !info.error && batchCount > 1 && (
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                本次 {batchCount} {unitLabel}将各自独立抽卡
              </span>
            )}

            {!enabled && !info.error && (
              <span className="text-[11px] text-muted-foreground">
                已暂停展开（将按字面量发送）
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {hasWildcardRefs && onApplyTemplate && (
              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={handleExpandWildcardsInPlace}
                className="h-6 gap-1 px-2 text-[11px]"
                title="将提示词中的 __词库名__ 转为 {A|B|C} 语法"
              >
                <Sparkles className="size-3 text-primary" />
                <span>展开词库</span>
              </Button>
            )}

            {enabled && !info.error && (
              <>
                <div
                  className="inline-flex items-center rounded-md border border-border/80 bg-background p-0.5"
                  role="group"
                  aria-label="动态提示词抽取模式"
                >
                  <button
                    type="button"
                    onClick={() => onModeChange("random")}
                    aria-pressed={mode === "random"}
                    className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      mode === "random"
                        ? "bg-primary text-primary-foreground"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    随机抽取
                  </button>
                  <button
                    type="button"
                    onClick={() => onModeChange("combinatorial")}
                    aria-pressed={mode === "combinatorial"}
                    className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      mode === "combinatorial"
                        ? "bg-primary text-primary-foreground"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    顺序组合
                  </button>
                </div>

                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => setRerollKey((k) => k + 1)}
                  className="h-6 gap-1 px-2 text-[11px]"
                >
                  <RefreshCw className="size-3" />
                  <span>换一条预览</span>
                </Button>
              </>
            )}

            {templateLibraryButton}

            <label className="ml-0.5 flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-muted-foreground select-none">
              <span>启用</span>
              <Switch
                size="sm"
                aria-label="启用动态提示词"
                checked={enabled}
                onCheckedChange={onEnabledChange}
              />
            </label>
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex min-w-0 items-center gap-1.5 text-[11px] text-muted-foreground">
            <Dices className="size-3.5 shrink-0 text-primary/80" />
            <span className="truncate">
              支持 <code className="font-mono text-foreground/85">{`{A|B}`}</code>{" "}
              动态抽卡与 <code className="font-mono text-foreground/85">__词库__</code>{" "}
              快捷变量
            </span>
          </span>
          <div className="flex shrink-0 items-center gap-1.5">
            {templateLibraryButton}
          </div>
        </div>
      )}

      {info.error && (
        <div
          role="alert"
          className="flex items-start gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-800 dark:text-amber-200"
        >
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
          <span>{info.error}</span>
        </div>
      )}

      {enabled && !info.error && sample && (
        <div className="max-h-28 overflow-y-auto rounded-lg border border-border/70 bg-background/90 px-2.5 py-2 text-xs leading-relaxed break-words whitespace-pre-wrap text-muted-foreground">
          {sample.segments.length > 0 ? (
            sample.segments.map((seg, idx) =>
              seg.picked ? (
                <span
                  key={idx}
                  className="rounded bg-primary/15 px-1 font-medium text-foreground"
                >
                  {seg.text}
                </span>
              ) : (
                <span key={idx}>{seg.text}</span>
              )
            )
          ) : (
            <span className="italic opacity-70">（本次抽卡结果为空）</span>
          )}
        </div>
      )}

      {drawerOpen && canManageLibrary && (
        <div className="space-y-2.5 rounded-lg border border-border/80 bg-background/95 p-2.5 text-xs shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/60 pb-2">
            <div
              className="inline-flex items-center rounded-md border border-border/80 bg-muted/40 p-0.5"
              role="tablist"
              aria-label="模板与词库切换"
            >
              <button
                type="button"
                role="tab"
                aria-selected={drawerTab === "templates"}
                onClick={() => setDrawerTab("templates")}
                className={`inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  drawerTab === "templates"
                    ? "bg-background text-foreground shadow-2xs"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                <Bookmark className="size-3" />
                <span>常用模板 ({visibleTemplates.length})</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={drawerTab === "wildcards"}
                onClick={() => setDrawerTab("wildcards")}
                className={`inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  drawerTab === "wildcards"
                    ? "bg-background text-foreground shadow-2xs"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                <Sparkles className="size-3" />
                <span>词库 Wildcards ({wildcards.length})</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => setDrawerOpen(false)}
              aria-label="收起模板与词库面板"
              className="rounded p-1 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              <X className="size-3.5" />
            </button>
          </div>

          {drawerTab === "templates" ? (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <Input
                  value={newTemplateName}
                  onChange={(e) => setNewTemplateName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handleSaveCurrentTemplate();
                    }
                  }}
                  placeholder="输入名称，保存当前提示词为模板…"
                  className="h-7 min-w-0 flex-1 text-xs"
                  aria-label="新模板名称"
                />
                <Button
                  type="button"
                  size="xs"
                  variant="default"
                  disabled={!prompt.trim() || !newTemplateName.trim()}
                  onClick={handleSaveCurrentTemplate}
                  className="h-7 shrink-0 gap-1 px-2.5 text-[11px]"
                >
                  <Save className="size-3" />
                  <span>收藏当前</span>
                </Button>
              </div>

              {visibleTemplates.length === 0 ? (
                <p className="rounded-md border border-dashed border-border/70 px-3 py-3 text-center text-[11px] text-muted-foreground">
                  暂无已收藏模板，可在上方输入名称收藏当前提示词。
                </p>
              ) : (
                <div className="max-h-52 space-y-1.5 overflow-y-auto pr-0.5">
                  {visibleTemplates.map((item) => {
                    const tplInfo = inspectDynamicPrompt(
                      expandWildcardsToDynamicSyntax(item.template, wildcards)
                    );
                    return (
                      <div
                        key={item.id}
                        className="flex min-w-0 items-start justify-between gap-2 rounded-lg border border-border/70 bg-muted/20 p-2 transition-colors hover:border-primary/40 hover:bg-muted/35"
                      >
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="truncate text-xs font-medium text-foreground">
                              {item.name}
                            </span>
                            <span className="rounded bg-muted px-1.5 py-0.2 text-[10px] text-muted-foreground">
                              {CATEGORY_LABELS[item.category]}
                            </span>
                            {tplInfo.isDynamic && !tplInfo.error && (
                              <span className="rounded bg-primary/10 px-1.5 py-0.2 text-[10px] font-medium text-primary">
                                {formatCombinationsCount(tplInfo.combinations)}{" "}
                                组合
                              </span>
                            )}
                          </div>
                          <p className="line-clamp-2 text-[11px] leading-snug text-muted-foreground">
                            {item.template}
                          </p>
                        </div>

                        <div className="flex shrink-0 items-center gap-1">
                          {onApplyTemplate && (
                            <Button
                              type="button"
                              size="xs"
                              variant="outline"
                              onClick={() => handleApplySavedTemplate(item)}
                              className="h-6 px-2 text-[11px]"
                            >
                              应用
                            </Button>
                          )}
                          <button
                            type="button"
                            onClick={() => handleDeleteTemplate(item)}
                            aria-label={`删除模板 ${item.name}`}
                            className="rounded p-1 text-muted-foreground transition-colors hover:bg-destructive/12 hover:text-destructive"
                          >
                            <Trash2 className="size-3.5" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-2.5">
              {wildcards.length === 0 ? (
                <p className="rounded-md border border-dashed border-border/70 px-3 py-3 text-center text-[11px] text-muted-foreground">
                  暂无词库，在下方快速添加一个自定义词库列表。
                </p>
              ) : (
                <div className="max-h-44 space-y-1.5 overflow-y-auto pr-0.5">
                  {wildcards.map((wc) => (
                    <div
                      key={wc.id}
                      className="flex min-w-0 items-start justify-between gap-2 rounded-lg border border-border/70 bg-muted/20 p-2"
                    >
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <code className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[11px] font-medium text-primary">
                            __{wc.name}__
                          </code>
                          <span className="text-[10px] text-muted-foreground tabular-nums">
                            {wc.items.length} 项
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {wc.items.slice(0, 6).map((token) => (
                            <span
                              key={token}
                              className="max-w-36 truncate rounded bg-background px-1.5 py-0.5 text-[10px] text-muted-foreground ring-1 ring-border/70"
                            >
                              {token}
                            </span>
                          ))}
                          {wc.items.length > 6 && (
                            <span className="px-1 py-0.5 text-[10px] text-muted-foreground">
                              +{wc.items.length - 6}
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="flex shrink-0 items-center gap-1">
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          onClick={() => handleInsertWildcard(wc)}
                          className="h-6 gap-0.5 px-2 text-[11px]"
                          title={`一键插入 {${wc.items.slice(0, 3).join("|")}...}`}
                        >
                          <Plus className="size-3" />
                          <span>插入</span>
                        </Button>
                        <button
                          type="button"
                          onClick={() => handleStartEditWildcard(wc)}
                          aria-label={`编辑词库 ${wc.name}`}
                          className="rounded p-1 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                        >
                          <Pencil className="size-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteWildcard(wc)}
                          aria-label={`删除词库 ${wc.name}`}
                          className="rounded p-1 text-muted-foreground transition-colors hover:bg-destructive/12 hover:text-destructive"
                        >
                          <Trash2 className="size-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="space-y-1.5 rounded-lg border border-border/70 bg-muted/15 p-2">
                <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-muted-foreground">
                  <span>
                    {editingWildcardId
                      ? `编辑词库「${wildcardNameInput}」`
                      : "新增自定义词库"}
                  </span>
                  {editingWildcardId && (
                    <button
                      type="button"
                      onClick={handleResetWildcardForm}
                      className="text-[11px] text-muted-foreground hover:text-foreground"
                    >
                      取消编辑
                    </button>
                  )}
                </div>
                <div className="grid gap-1.5 sm:grid-cols-[minmax(0,0.34fr)_minmax(0,0.66fr)]">
                  <Input
                    value={wildcardNameInput}
                    onChange={(e) => setWildcardNameInput(e.target.value)}
                    placeholder="词库名（如：材质）"
                    className="h-7 text-xs"
                    aria-label="词库名称"
                  />
                  <div className="flex min-w-0 items-center gap-1.5">
                    <Input
                      value={wildcardItemsInput}
                      onChange={(e) => setWildcardItemsInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          handleSaveWildcard();
                        }
                      }}
                      placeholder="词条用顿号、逗号或 | 分隔，如：丝绒、磨砂金属、琉璃"
                      className="h-7 min-w-0 flex-1 text-xs"
                      aria-label="词库词条列表"
                    />
                    <Button
                      type="button"
                      size="xs"
                      variant="default"
                      disabled={
                        !wildcardNameInput.trim() || !wildcardItemsInput.trim()
                      }
                      onClick={handleSaveWildcard}
                      className="h-7 shrink-0 px-2.5 text-[11px]"
                    >
                      {editingWildcardId ? "更新" : "添加"}
                    </Button>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
