import { Eraser, Layers, Shirt, Sparkles, Type, Wand2 } from "lucide-react";
import type { ImageModelFamily } from "./TelaImageTab";

export interface ImageQuickTemplate {
  id: string;
  label: string;
  hint: string;
  prompt: string;
  icon: typeof Wand2;
  enableNativeRgba?: boolean;
  needsTwoRefs?: boolean;
}

function buildTemplates(
  modelFamily: ImageModelFamily,
  refCount: number
): ReadonlyArray<ImageQuickTemplate> {
  if (modelFamily === "qwen-image-2.1-turbo") {
    const ref1 = refCount >= 2 ? "<image1>" : "图片中";
    return [
      {
        id: "qwen-native-rgba",
        label: "原生透明贴纸",
        hint: "自动开启 Qwen 2.1 原生 64ch RGBA 透明直出（含半透明光影，免抠图）",
        prompt:
          "一只可爱的水彩风机械小猫贴纸，半透明发光水晶装饰，边缘干净锐利，透明背景",
        icon: Eraser,
        enableNativeRgba: true,
      },
      {
        id: "qwen-extract-rgba",
        label: "提取透明图层",
        hint: "开启原生 RGBA，将参考图主体干净提取为透明图层",
        prompt: `将${ref1}的主体完整提取到透明 RGBA 图层中，保留原始细节、发丝与半透明边缘，去除所有背景`,
        icon: Wand2,
        enableNativeRgba: true,
      },
      {
        id: "qwen-change-bg",
        label: "换背景",
        hint: "保留主体不变，替换场景与自然光影",
        prompt: `保持${ref1}主体人物的五官、姿态与服装完全不变，将背景替换为日落时分的温暖海边木栈道，金色夕阳逆光勾勒发丝边缘，自然浅景深虚化`,
        icon: Shirt,
      },
      {
        id: "qwen-edit-text",
        label: "改中英文文字",
        hint: "强中英文排版，精准替换海报标题与字体",
        prompt: `保持${ref1}的构图版式与材质不变，将主标题清晰替换为粗体中文「秋日限定」与副标题 "AUTUMN 2026"，居中对齐且边缘锐利`,
        icon: Type,
      },
      {
        id: "qwen-multi-fusion",
        label: "多图融合 (<image1>+<image2>)",
        hint: "Qwen 2.1 多图官方语法：使用 <image1> 与 <image2> 组合",
        prompt:
          "将 <image1> 中的主体人物自然融入 <image2> 的环境光影与艺术氛围中，保持人物身份与场景透视统一协调",
        icon: Layers,
        needsTwoRefs: true,
      },
    ];
  }

  if (modelFamily === "flux-3-klein") {
    return [
      {
        id: "flux-material-edit",
        label: "局部改材质保背景",
        hint: "FLUX 3 修改+保留结构：精准替换局部材质并锁定其余画面",
        prompt:
          "将 image 1 中主体的外套替换为深焦糖色羊毛大衣，完整保留 image 1 的人物五官、姿态、构图视角、光线与背景不变",
        icon: Shirt,
      },
      {
        id: "flux-change-bg",
        label: "换场景光影",
        hint: "保留 image 1 主体身份与姿态，替换自然摄影场景",
        prompt:
          "保留 image 1 中主体的五官、姿态与服装不变，将背景替换为阳光洒满的极简洞石咖啡馆窗边，自然侧逆光与 85mm 浅景深",
        icon: Wand2,
      },
      {
        id: "flux-multi-fusion",
        label: "多图融合 (image 1+2)",
        hint: "将 image 1 的主体放入 image 2 的场景或材质风格中",
        prompt:
          "保留 image 1 的主体结构与身份特征，套用 image 2 的材质纹理与自然摄影光影氛围，过渡自然真实",
        icon: Layers,
        needsTwoRefs: true,
      },
    ];
  }

  if (modelFamily === "krea-2-turbo") {
    return [
      {
        id: "krea-editorial",
        label: "杂志人像写真",
        hint: "Krea-2-Turbo 8 步写实光影与胶片质感人像",
        prompt:
          "Editorial fashion portrait of a young woman standing by a sunlit travertine window, natural warm golden hour rim light, soft 85mm depth of field, tactile linen textures, subtle 35mm film grain, candid serene expression",
        icon: Sparkles,
      },
      {
        id: "krea-product",
        label: "极简静物摄影",
        hint: "棚拍级玻璃与自然光材质细节",
        prompt:
          "Minimalist commercial still life photography of an amber glass perfume bottle resting on wet dark slate beside fresh eucalyptus sprigs, crisp directional studio lighting, delicate water droplets, clean negative space, 100mm macro lens",
        icon: Wand2,
      },
    ];
  }

  // Ideogram 4.6（Tela 原生 <Picture 1..4> 语法）
  return [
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
      needsTwoRefs: true,
    },
  ];
}

interface IdeogramQuickTemplatesProps {
  modelFamily: ImageModelFamily;
  currentPrompt: string;
  refCount: number;
  onApplyPrompt: (
    nextPrompt: string,
    label: string,
    options?: { enableNativeRgba?: boolean }
  ) => void;
}

export function IdeogramQuickTemplates({
  modelFamily,
  currentPrompt,
  refCount,
  onApplyPrompt,
}: IdeogramQuickTemplatesProps) {
  const templates = buildTemplates(modelFamily, refCount);

  function handlePick(item: ImageQuickTemplate) {
    const trimmed = currentPrompt.trim();
    const isReplacingPreset = templates.some((tpl) => tpl.prompt === trimmed);
    const nextPrompt =
      !trimmed || isReplacingPreset
        ? item.prompt
        : `${trimmed}\n${item.prompt}`;
    onApplyPrompt(nextPrompt, item.label, {
      enableNativeRgba: item.enableNativeRgba,
    });
  }

  return (
    <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-border/70 bg-muted/20 px-2.5 py-2">
      <span className="inline-flex items-center gap-1 pr-1 text-[11px] font-medium text-muted-foreground">
        <Sparkles className="size-3 text-primary" />
        <span>快捷模板</span>
      </span>

      {templates.map((item) => {
        const Icon = item.icon;
        const warnTwoRefs = Boolean(item.needsTwoRefs && refCount < 2);
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => handlePick(item)}
            title={
              warnTwoRefs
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
