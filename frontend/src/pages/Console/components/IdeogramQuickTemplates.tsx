import { Layers, Shirt, Sparkles, Type, Wand2 } from "lucide-react";

export interface IdeogramQuickTemplate {
  id: string;
  label: string;
  hint: string;
  prompt: string;
  icon: typeof Wand2;
}

const IDEOGRAM_QUICK_TEMPLATES: ReadonlyArray<IdeogramQuickTemplate> = [
  {
    id: "change-bg",
    label: "换背景",
    hint: "保留 <Picture 1> 主体，替换全新场景与光影",
    prompt:
      "保持 <Picture 1> 中主体人物的五官、姿态与服装完全不变，将背景替换为日落时分的温暖海边木栈道，金色夕阳逆光勾勒发丝边缘，自然浅景深虚化",
    icon: Wand2,
  },
  {
    id: "change-outfit",
    label: "换服装",
    hint: "锁人物与背景，为 <Picture 1> 替换穿搭材质",
    prompt:
      "保持 <Picture 1> 中人物面部特征、姿态与原有背景不变，将服装替换为剪裁精致的焦糖色羊绒大衣搭配米白色高领针织衫，布料纹理与光影褶皱自然贴合",
    icon: Shirt,
  },
  {
    id: "edit-text",
    label: "改画面文字",
    hint: "保留 <Picture 1> 版式，精准修改双引号海报文字",
    prompt:
      '保持 <Picture 1> 的构图版式、色彩风格与材质不变，将画面中的主标题文字清晰替换为粗体衬线字 "AUTUMN 2026"，下方副标题替换为 "LIMITED EDITION"，居中对齐且边缘锐利',
    icon: Type,
  },
  {
    id: "multi-fusion",
    label: "多图风格融合",
    hint: "融合 <Picture 1> 主体结构与 <Picture 2> 风格色调",
    prompt:
      "将 <Picture 1> 中的主体轮廓与构图布局，与 <Picture 2> 的艺术画风、色彩氛围和材质光影自然融合，画面整体统一协调，细节精致清晰",
    icon: Layers,
  },
];

interface IdeogramQuickTemplatesProps {
  currentPrompt: string;
  refCount: number;
  onApplyPrompt: (nextPrompt: string, label: string) => void;
}

export function IdeogramQuickTemplates({
  currentPrompt,
  refCount,
  onApplyPrompt,
}: IdeogramQuickTemplatesProps) {
  function handlePick(item: IdeogramQuickTemplate) {
    const trimmed = currentPrompt.trim();
    const isReplacingPreset = IDEOGRAM_QUICK_TEMPLATES.some(
      (tpl) => tpl.prompt === trimmed
    );
    const nextPrompt =
      !trimmed || isReplacingPreset
        ? item.prompt
        : `${trimmed}\n${item.prompt}`;
    onApplyPrompt(nextPrompt, item.label);
  }

  return (
    <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-border/70 bg-muted/20 px-2.5 py-2">
      <span className="inline-flex items-center gap-1 pr-1 text-[11px] font-medium text-muted-foreground">
        <Sparkles className="size-3 text-primary" />
        <span>快捷修图模板</span>
      </span>

      {IDEOGRAM_QUICK_TEMPLATES.map((item) => {
        const Icon = item.icon;
        const needsTwoRefs = item.id === "multi-fusion" && refCount < 2;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => handlePick(item)}
            title={
              needsTwoRefs
                ? `${item.hint}（建议上传至少 2 张参考图）`
                : item.hint
            }
            className="inline-flex items-center gap-1 rounded-full border border-border/80 bg-background px-2.5 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:border-primary/60 hover:bg-primary/8 hover:text-primary"
          >
            <Icon className="size-3 shrink-0 text-primary/85" />
            <span>{item.label}</span>
          </button>
        );
      })}
    </div>
  );
}
