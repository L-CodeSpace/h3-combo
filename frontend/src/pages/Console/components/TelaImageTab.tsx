import {
  ArrowLeft,
  ArrowRight,
  Clock,
  Eraser,
  GripVertical,
  ImagePlus,
  Info,
  Plus,
  Sparkles,
  Wand2,
  X,
  Zap,
} from "lucide-react";
import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { TabsContent } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import {
  DIMENSION_STEP,
  formatBytes,
  IDEOGRAM_DIMENSION_STEP,
  IDEOGRAM_DIM_MAX,
  IDEOGRAM_RESOLUTION_OPTIONS,
  IMAGE_DIM_MAX,
  inferImageQualityPreset,
  snapToStep,
} from "../constants";
import {
  releaseTelaSession,
  submitTelaImages,
} from "@/api/generated/operations";
import { readDynamicPrompt, readNoise } from "../services/jobStorage";
import {
  recordRecentReferenceFiles,
  type RecentReferenceItem,
} from "../services/recentReferences";
import type {
  CachedArtifactSummary,
  DynamicPromptMode,
  ImageRecipe,
  JobProgressSnapshot,
  MattingModelId,
} from "../types";
import {
  BackboneSwitchNotice,
  imageRecipeToSwitchTarget,
} from "./BackboneSwitchNotice";
import { DynamicPromptBar } from "./DynamicPromptBar";
import { IdeogramQuickTemplates } from "./IdeogramQuickTemplates";
import { ParameterSlider } from "./ParameterSlider";
import {
  PromptMentionTextarea,
  type CachedMentionSource,
  type MentionMediaKind,
  type UploadedMentionSource,
} from "./PromptMentionTextarea";
import { RecentReferencesBar } from "./RecentReferencesBar";
import { ResolutionControl } from "./ResolutionControl";
import {
  type NoiseDraft,
  noiseParams,
  noiseProblem,
  TelaNoise,
} from "./TelaNoise";
import type { TelaControls } from "./TelaTab";
import {
  AdvancedParamsCollapsible,
  BatchCountPicker,
} from "./WorkbenchPrimitives";

export type ImageModelFamily =
  | "tela-image"
  | "ideogram-4.6"
  | "z-image-turbo"
  | "krea-2-turbo"
  | "qwen-image-2.1-turbo"
  | "flux-3-klein";

export interface TelaImageDraft extends NoiseDraft {
  modelFamily: ImageModelFamily;
  imageQuant: "int8" | "int4";
  prompt: string;
  dynamicPrompts: boolean;
  dynamicPromptMode: DynamicPromptMode;
  width: number;
  height: number;
  count: number;
  steps: number | null;
  mode: "fast" | "balanced" | "quality" | "custom";
  custom?: ImageRecipe;
  snapback: boolean;
  matchRefSize: boolean;
  removeBackground: boolean;
  mattingModel: MattingModelId;
  refFiles: File[];
}

interface Props extends TelaControls {
  draft: TelaImageDraft;
  onChange: (next: TelaImageDraft) => void;
  resolveAssetId: (file: File) => Promise<string>;
  onPrepareRecentRef?: (
    item: RecentReferenceItem,
    file: File
  ) => Promise<File>;
  enhanceAction?: ReactNode;
  ideogramUploadedMentions: UploadedMentionSource[];
  cachedImageMentions: CachedMentionSource[];
  onSelectCachedForIdeogram: (
    jobId: string,
    artifact: CachedArtifactSummary,
    kind: MentionMediaKind
  ) => Promise<string | null>;
}

const H3_MODES = [
  ["quality", "高质量"],
  ["balanced", "均衡"],
  ["fast", "极速"],
  ["custom", "自定义"],
] as const;

export function TelaImageTab({
  draft,
  onChange,
  catalog,
  error,
  system,
  onSubmit,
  refresh,
  onUseResidentModel,
  submitEstimateHint,
  resolveAssetId,
  onPrepareRecentRef,
  enhanceAction,
  ideogramUploadedMentions,
  cachedImageMentions,
  onSelectCachedForIdeogram,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [isDroppingRefFiles, setIsDroppingRefFiles] = useState(false);
  const [draggedRefIdx, setDraggedRefIdx] = useState<number | null>(null);
  const [dragOverRefIdx, setDragOverRefIdx] = useState<number | null>(null);
  const promptRef = useRef<HTMLTextAreaElement>(null);
  const ideogramInputRef = useRef<HTMLInputElement>(null);
  const ideogramInputId = useId();
  const {
    modelFamily,
    imageQuant,
    width,
    height,
    count,
    steps,
    mode,
    snapback,
    matchRefSize,
    removeBackground,
    mattingModel,
    refFiles,
  } = draft;

  const refPreviews = useMemo(
    () =>
      refFiles.map((file) => ({
        file,
        url: file.type.startsWith("image/") ? URL.createObjectURL(file) : null,
      })),
    [refFiles]
  );

  useEffect(() => {
    return () => {
      for (const item of refPreviews) {
        if (item.url) URL.revokeObjectURL(item.url);
      }
    };
  }, [refPreviews]);
  const isIdeogram = modelFamily === "ideogram-4.6";
  const isZImage = modelFamily === "z-image-turbo";
  const isKrea2 = modelFamily === "krea-2-turbo";
  const isQwen21 = modelFamily === "qwen-image-2.1-turbo";
  const isFlux3 = modelFamily === "flux-3-klein";
  const isDiffusers = isZImage || isKrea2 || isQwen21 || isFlux3;
  const supportsRefEditing = isIdeogram || isQwen21 || isFlux3;
  const maxRefCount = isIdeogram ? 4 : 8;
  const queue = system?.queue;
  const pixels = width * height;
  const canSpark = Boolean(catalog && pixels >= catalog.image_spark_min_pixels);
  const fast =
    catalog && pixels >= catalog.image_fast_large_pixels
      ? catalog.image_fast_large
      : catalog?.image_fast;

  let recipe: ImageRecipe | undefined;
  if (isIdeogram) {
    recipe = catalog?.image_ideogram
      ? {
          ...catalog.image_ideogram,
          snapback: snapback ? "on" : "off",
        }
      : undefined;
  } else if (isZImage) {
    recipe = catalog?.image_z_image_turbo;
  } else if (isKrea2) {
    recipe = catalog?.image_krea2_turbo;
  } else if (isQwen21) {
    recipe = catalog?.image_qwen_image_21_turbo;
  } else if (isFlux3) {
    recipe = catalog?.image_flux3_klein;
  } else {
    const baseFast = fast;
    const targetModel = imageQuant === "int4" ? "tela-image-w4a8" : "tela-image";
    if (mode === "quality") {
      recipe =
        imageQuant === "int4" && catalog?.image_int4_quality
          ? catalog.image_int4_quality
          : catalog?.image_quality;
    } else if (mode === "balanced") {
      recipe =
        imageQuant === "int4" && catalog?.image_int4_balanced
          ? catalog.image_int4_balanced
          : catalog?.image_balanced;
    } else if (mode === "custom") {
      const baseCustom = draft.custom ?? baseFast;
      recipe = baseCustom ? { ...baseCustom, model: targetModel } : undefined;
    } else {
      recipe = baseFast ? { ...baseFast, model: targetModel } : undefined;
    }
  }

  const prompt = draft.prompt.trim();
  const hasRefs = supportsRefEditing && refFiles.length > 0;
  const defaultDiffusersSteps = isZImage ? 9 : isFlux3 ? 16 : 8;
  const effectiveSteps = isIdeogram
    ? (steps ?? 12)
    : isDiffusers
      ? (steps ?? defaultDiffusersSteps)
      : 6;

  let problem = "";
  if (!recipe || !catalog) {
    problem = error || "正在获取生图配方…";
  } else if (prompt.length > 16000 || prompt.includes("\0")) {
    problem = "提示词最多 16000 字，不支持空字符";
  } else if (isIdeogram) {
    if (!(matchRefSize && hasRefs)) {
      if (width > IDEOGRAM_DIM_MAX || height > IDEOGRAM_DIM_MAX) {
        problem = "Ideogram 4.6 单边尺寸上限为 4096 px";
      } else if (width % 16 !== 0 || height % 16 !== 0) {
        problem = "Ideogram 4.6 宽高必须为 16 的倍数";
      } else if (Math.max(width, height) / Math.min(width, height) > 6.0) {
        problem = "Ideogram 4.6 长宽比不能超过 6:1";
      }
    }
    if (!problem) {
      problem = noiseProblem(draft, system?.hardware, count, false);
    }
  } else if (isDiffusers) {
    const label = isZImage
      ? "Z-Image Turbo"
      : isKrea2
        ? "Krea-2 Turbo"
        : isQwen21
          ? "Qwen-Image 2.1"
          : "FLUX 3 Klein";
    if (!(supportsRefEditing && matchRefSize && hasRefs)) {
      if (width < 512 || height < 512 || width > 2048 || height > 2048) {
        problem = `${label} 单边尺寸范围 512～2048 px`;
      } else if (width % 16 !== 0 || height % 16 !== 0) {
        problem = `${label} 宽高必须为 16 的倍数`;
      }
    }
    if (!problem) {
      problem = noiseProblem(draft, system?.hardware, count, false);
    }
  } else {
    if (pixels > 3552 * 4736) {
      problem = "MiniMax H3-Image 最大支持 16.82 MP，请缩小尺寸";
    } else if (width % 32 !== 0 || height % 32 !== 0) {
      problem = "MiniMax H3-Image 宽高必须为 32 的倍数";
    } else if (recipe.attention === "spark" && !canSpark) {
      problem = "当前尺寸不满足 Spark 最低块数，请选择 Dense 或增大尺寸";
    } else {
      problem = noiseProblem(draft, system?.hardware, count, true);
    }
  }

  function switchFamily(nextFamily: ImageModelFamily) {
    if (nextFamily === modelFamily) return;
    const nextIsDiffusers =
      nextFamily === "z-image-turbo" ||
      nextFamily === "krea-2-turbo" ||
      nextFamily === "qwen-image-2.1-turbo" ||
      nextFamily === "flux-3-klein";
    const nextStep =
      nextFamily === "ideogram-4.6" || nextIsDiffusers
        ? IDEOGRAM_DIMENSION_STEP
        : DIMENSION_STEP;
    const nextMin = nextIsDiffusers ? 512 : 256;
    const nextMax =
      nextFamily === "ideogram-4.6"
        ? IDEOGRAM_DIM_MAX
        : nextIsDiffusers
          ? 2048
          : IMAGE_DIM_MAX;
    const nextW = snapToStep(width, nextStep, nextMin, nextMax);
    const nextH = snapToStep(height, nextStep, nextMin, nextMax);
    const nextStrength =
      nextFamily !== "tela-image" && draft.strength > 0 && draft.strength < 100
        ? 0
        : draft.strength;
    const nextMaxRefs = nextFamily === "ideogram-4.6" ? 4 : 8;
    onChange({
      ...draft,
      modelFamily: nextFamily,
      width: nextW,
      height: nextH,
      steps: null,
      strength: nextStrength,
      refFiles:
        nextFamily === "ideogram-4.6"
          ? draft.refFiles.slice(0, nextMaxRefs)
          : draft.refFiles,
    });
  }

  function insertPromptTag(tag: string) {
    const el = promptRef.current;
    const current = draft.prompt;
    if (el && typeof el.selectionStart === "number") {
      const start = el.selectionStart;
      const end = el.selectionEnd ?? start;
      const prefix = current.slice(0, start);
      const suffix = current.slice(end);
      const padLeft = prefix.length > 0 && !/\s$/.test(prefix) ? " " : "";
      const padRight = suffix.length > 0 && !/^\s/.test(suffix) ? " " : " ";
      const inserted = `${prefix}${padLeft}${tag}${padRight}${suffix}`;
      onChange({ ...draft, prompt: inserted });
      window.requestAnimationFrame(() => {
        el.focus();
        const pos = start + padLeft.length + tag.length + padRight.length;
        el.setSelectionRange(pos, pos);
      });
      return;
    }
    const sep = current.trim().length > 0 ? " " : "";
    onChange({ ...draft, prompt: `${current}${sep}${tag} ` });
  }

  function updateRefFiles(nextFiles: File[]) {
    onChange({
      ...draft,
      refFiles: nextFiles.slice(0, maxRefCount),
      matchRefSize: nextFiles.length > 0 ? matchRefSize : false,
    });
  }

  function addIdeogramRefFiles(incoming: FileList | null) {
    if (!incoming || incoming.length === 0) return;
    const picked = Array.from(incoming).filter(
      (f) => !f.type || f.type.startsWith("image/")
    );
    if (picked.length === 0) return;
    void recordRecentReferenceFiles(picked);
    updateRefFiles([...refFiles, ...picked].slice(0, maxRefCount));
    if (ideogramInputRef.current) {
      ideogramInputRef.current.value = "";
    }
  }

  function reorderRefFiles(fromIdx: number, toIdx: number) {
    if (
      fromIdx === toIdx ||
      fromIdx < 0 ||
      toIdx < 0 ||
      fromIdx >= refFiles.length ||
      toIdx >= refFiles.length
    ) {
      return;
    }
    const next = [...refFiles];
    const [moved] = next.splice(fromIdx, 1);
    if (!moved) return;
    next.splice(toIdx, 0, moved);
    updateRefFiles(next);
  }

  function removeRefFileAt(index: number) {
    updateRefFiles(refFiles.filter((_, idx) => idx !== index));
  }

  async function submit() {
    if (busy || !recipe || !prompt || problem) return;
    setBusy(true);
    try {
      const refAssetIds: string[] = [];
      if (supportsRefEditing && refFiles.length > 0) {
        for (const f of refFiles.slice(0, maxRefCount)) {
          refAssetIds.push(await resolveAssetId(f));
        }
      }
      const noise = noiseParams(draft, count);
      const useMatchRef = Boolean(
        supportsRefEditing && matchRefSize && refAssetIds.length > 0
      );
      const jobs = await submitTelaImages({
        body: {
          prompt,
          ...noise,
          count,
          width,
          height,
          steps: isIdeogram || isDiffusers ? steps : null,
          reference_asset_ids: refAssetIds,
          match_ref_size: useMatchRef,
          remove_background: removeBackground,
          matting_model: mattingModel,
          dynamic_prompts: draft.dynamicPrompts,
          dynamic_prompt_mode: draft.dynamicPromptMode,
          recipe,
        },
      }).json<JobProgressSnapshot[]>();
      jobs.forEach((job) =>
        onSubmit(job, job.prompt_preview || prompt, {
          tab: "image_tela",
          image_recipe: recipe,
          width: useMatchRef ? 0 : width,
          height: useMatchRef ? 0 : height,
          steps: effectiveSteps,
          match_ref_size: useMatchRef,
          remove_background: removeBackground,
          matting_model: removeBackground ? mattingModel : undefined,
          ref_count: refAssetIds.length,
          ...readNoise(job.params_summary),
          ...readDynamicPrompt(job.params_summary),
          quality_preset: inferImageQualityPreset(width, height),
        })
      );
      toast.success(`已提交 ${jobs.length} 张图片任务，可继续输入新提示词`);
    } catch (e) {
      toast.error(
        e instanceof Error ? e.message : "提交图片失败，请核对任务列表"
      );
    } finally {
      setBusy(false);
    }
  }

  async function unload(mode: "vram" | "full" = "vram") {
    setBusy(true);
    try {
      const res = await releaseTelaSession({ body: { mode } }).json<{
        message: string;
      }>();
      toast.success(res.message);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "释放失败");
    } finally {
      setBusy(false);
      refresh();
    }
  }

  function applyImageDraftMode() {
    const aspect = width > 0 && height > 0 ? width / height : 1;
    const targetArea = 768 * 768;
    const dw = snapToStep(
      Math.sqrt(targetArea * aspect),
      DIMENSION_STEP,
      512,
      1024
    );
    const dh = snapToStep(
      Math.sqrt(targetArea / aspect),
      DIMENSION_STEP,
      512,
      1024
    );
    const nextCount = count < 4 ? 4 : count;
    onChange({
      ...draft,
      modelFamily: "tela-image",
      mode: "balanced",
      width: dw,
      height: dh,
      count: nextCount,
      steps: null,
    });
    toast.success(`已切换草图快筛（${dw}×${dh} · 原分辨率 ~4s/张）`, {
      description: "选好满意构图后，可在作品卡片一键同 Seed「2K / 4K 精绘」",
    });
  }

  function h3OptionRow<
    K extends "attention" | "spectral" | "canvas" | "cleanup",
  >(key: K, title: string, values: ReadonlyArray<ImageRecipe[K]>) {
    if (
      !recipe ||
      !catalog ||
      recipe.model === "ideogram-4.6" ||
      recipe.model === "z-image-turbo" ||
      recipe.model === "krea-2-turbo" ||
      recipe.model === "qwen-image-2.1-turbo" ||
      recipe.model === "flux-3-klein"
    )
      return null;
    const currentRecipe = recipe;
    return (
      <div className="flex items-start gap-2">
        <span className="w-16 shrink-0 pt-1 text-xs text-muted-foreground">
          {title}
        </span>
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
          {values.map((value) => (
            <Button
              key={String(value)}
              type="button"
              size="xs"
              variant={currentRecipe[key] === value ? "default" : "outline"}
              aria-pressed={currentRecipe[key] === value}
              disabled={value === "spark" && !canSpark}
              onClick={() =>
                onChange({
                  ...draft,
                  custom: { ...currentRecipe, [key]: value },
                })
              }
            >
              {catalog.labels[String(value)] ?? String(value)}
            </Button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <TabsContent value="image_tela">
      <fieldset
        disabled={busy}
        className="grid min-w-0 items-start gap-5 lg:grid-cols-[minmax(0,1.22fr)_minmax(320px,0.78fr)]"
      >
        {/* 左侧：模型切换 + 配方 / 多图参考区 + 提示词 */}
        <div className="min-w-0 space-y-4">
          <div
            className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3"
            role="radiogroup"
            aria-label="图像模型选择"
          >
            <button
              type="button"
              role="radio"
              aria-checked={modelFamily === "tela-image"}
              onClick={() => switchFamily("tela-image")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-3 text-left transition-colors ${
                modelFamily === "tela-image"
                  ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-sm font-semibold">MiniMax H3-Image</span>
                <span className="rounded bg-primary/15 px-1.5 py-0.5 text-[10px] font-medium text-primary">
                  6 步 · 4K
                </span>
              </div>
              <span className="text-[11px] text-muted-foreground">
                Tela PDD 6 步极速 · 最高 16.82 MP · 支持 SLERP 变体
              </span>
            </button>

            <button
              type="button"
              role="radio"
              aria-checked={isFlux3}
              onClick={() => switchFamily("flux-3-klein")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-3 text-left transition-colors ${
                isFlux3
                  ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-sm font-semibold">FLUX 3 Klein</span>
                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                  4-bit · 6.2G · 修图
                </span>
              </div>
              <span className="text-[11px] text-muted-foreground">
                SDNQ 4-bit 轻量常驻内存 · 16 步摄影质感 + 1–8 图无遮罩编辑
              </span>
            </button>

            <button
              type="button"
              role="radio"
              aria-checked={isQwen21}
              onClick={() => switchFamily("qwen-image-2.1-turbo")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-3 text-left transition-colors ${
                isQwen21
                  ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-sm font-semibold">Qwen-Image 2.1</span>
                <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:text-amber-300">
                  4-bit · 10.7G · 编辑
                </span>
              </div>
              <span className="text-[11px] text-muted-foreground">
                SDNQ 4-bit 8 步 Turbo · 强中英文排版 + 1–8 图编辑 · 内存秒切
              </span>
            </button>

            <button
              type="button"
              role="radio"
              aria-checked={isIdeogram}
              onClick={() => switchFamily("ideogram-4.6")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-3 text-left transition-colors ${
                isIdeogram
                  ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-sm font-semibold">Ideogram 4.6 dev</span>
                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                  Tela · 排版+修图
                </span>
              </div>
              <span className="text-[11px] text-muted-foreground">
                Tela 9.3B INT8 · 精准海报文字 + 1–4 张参考图 --snapback 编辑
              </span>
            </button>

            <button
              type="button"
              role="radio"
              aria-checked={isZImage}
              onClick={() => switchFamily("z-image-turbo")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-3 text-left transition-colors ${
                isZImage
                  ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-sm font-semibold">Z-Image Turbo</span>
                <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 dark:text-sky-300">
                  6B · 免 Token
                </span>
              </div>
              <span className="text-[11px] text-muted-foreground">
                通义 S3-DiT + Qwen3-4B · 9 步极速 + 强中英文排版 · Apache 2.0
              </span>
            </button>

            <button
              type="button"
              role="radio"
              aria-checked={isKrea2}
              onClick={() => switchFamily("krea-2-turbo")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-3 text-left transition-colors ${
                isKrea2
                  ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-sm font-semibold">Krea-2 Turbo FP8</span>
                <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] font-medium text-violet-700 dark:text-violet-300">
                  12B FP8 · 免 Token
                </span>
              </div>
              <span className="text-[11px] text-muted-foreground">
                TorchAO FP8 W8A8 · 8 步高商业设计审美 · L4 原生 FP8 加速
              </span>
            </button>
          </div>

          {isDiffusers && (
            <div className="flex items-start gap-2 rounded-xl border border-sky-500/30 bg-sky-500/[0.06] px-3 py-2.5 text-[11px] leading-relaxed text-sky-900 dark:text-sky-200">
              <Info className="mt-0.5 size-3.5 shrink-0 text-sky-600 dark:text-sky-400" />
              <div className="space-y-0.5">
                <p className="font-medium">
                  {isQwen21 || isFlux3
                    ? "轻量 4-bit 内存热停泊池（可与轻量 Tela INT4 视频共存，约 2–3 秒切回）"
                    : "隔离 PyTorch/Diffusers 子进程运行（主服务保持零 PyTorch）"}
                </p>
                <p className="text-[10px] opacity-85">
                  {isFlux3
                    ? "默认拉取 OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit（免 HF_TOKEN，仅 6.19 GiB）；支持文生图与 1–8 张参考图无遮罩编辑，建议配合右上角「AI 润色」生成完整场景描述。"
                    : isQwen21
                      ? "默认拉取 SamuelTallet/Qwen-Image-2.1-Turbo-SDNQ-4bit-dynamic-hadamard256（免 HF_TOKEN，10.74 GiB，含 Texture-Fix VAE）；8 步直出，原生支持文生图、中英文排版与 1–8 张参考图编辑。"
                      : isZImage
                        ? "默认拉取 Tongyi-MAI/Z-Image-Turbo（免 HF_TOKEN，~16 GB BF16）；运行前自动热停泊 Tela 显存，切回 Tela 或空闲 180s 后自动结束子进程 100% 归还显存。"
                        : "默认拉取 kavi-labs/Krea-2-Turbo-Diffusers-FP8（免 HF_TOKEN，~16.7 GiB TorchAO FP8 W8A8）；首次自动在隔离目录引导 diffusers/torchao>=0.15，退出即 100% 归还显存。"}
                </p>
              </div>
            </div>
          )}

          {!isDiffusers && !isIdeogram && (
            <div className="space-y-3 rounded-xl border bg-muted/20 p-3">
              <div className="flex flex-wrap items-center gap-2">
                <div
                  className="inline-flex items-center rounded-lg border border-border/80 bg-background p-0.5"
                  role="group"
                  aria-label="H3-Image 主干精度"
                >
                  <button
                    type="button"
                    aria-pressed={imageQuant === "int8"}
                    onClick={() =>
                      onChange({
                        ...draft,
                        imageQuant: "int8",
                        custom: draft.custom
                          ? { ...draft.custom, model: "tela-image" }
                          : draft.custom,
                      })
                    }
                    className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors ${
                      imageQuant === "int8"
                        ? "bg-primary text-primary-foreground"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    INT8 原版 (19.5G)
                  </button>
                  <button
                    type="button"
                    aria-pressed={imageQuant === "int4"}
                    onClick={() =>
                      onChange({
                        ...draft,
                        imageQuant: "int4",
                        custom: draft.custom
                          ? { ...draft.custom, model: "tela-image-w4a8" }
                          : draft.custom,
                      })
                    }
                    title="10.97 GiB W4A8 轻量主干：53 GB 内存可同时热停泊 3 套 INT4 模型秒切"
                    className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors ${
                      imageQuant === "int4"
                        ? "bg-primary text-primary-foreground"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    INT4 轻量秒切 (11G)
                  </button>
                </div>
                {H3_MODES.map(([id, label]) => (
                  <Button
                    key={id}
                    type="button"
                    size="sm"
                    aria-pressed={mode === id}
                    variant={mode === id ? "default" : "outline"}
                    onClick={() =>
                      onChange({
                        ...draft,
                        mode: id,
                        custom:
                          id === "custom" ? (draft.custom ?? recipe) : draft.custom,
                      })
                    }
                  >
                    {label}
                  </Button>
                ))}
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={applyImageDraftMode}
                  title="切换为 ~768px native 原分辨率 4 连抽（约 4s/张），选好构图后再一键 2K/4K 精绘"
                  className="ml-auto gap-1 border-amber-500/40 bg-amber-500/10 text-amber-800 hover:bg-amber-500/20 dark:text-amber-300"
                >
                  <Zap className="size-3.5" />
                  <span>草图快筛</span>
                </Button>
              </div>
              {mode === "custom" ? (
                <div className="space-y-2">
                  {h3OptionRow("attention", "注意力", ["dense", "spark"])}
                  {h3OptionRow("spectral", "空间调度", ["off", "on"])}
                  {h3OptionRow("canvas", "生成尺寸", ["native", "min-4mp"])}
                  {h3OptionRow("cleanup", "图像降噪", ["raw", "flat"])}
                  {!canSpark && (
                    <p className="text-xs text-muted-foreground">
                      当前尺寸不足 17 个稀疏块，建议使用 Dense。
                    </p>
                  )}
                </div>
              ) : (
                recipe &&
                catalog && (
                  <p className="text-xs text-muted-foreground">
                    {[recipe.encoder, recipe.attention, recipe.spectral]
                      .map((k) => catalog.labels[k])
                      .join(" · ")}
                    {mode === "fast"
                      ? " · 按尺寸选用加速组合"
                      : " · " + catalog.labels[recipe.canvas]}
                    {recipe.cleanup === "flat" && " · 平坦区降噪"}
                  </p>
                )
              )}
            </div>
          )}

          {supportsRefEditing && (
            <div className="space-y-3 rounded-xl border bg-muted/20 p-3">
              <div className="min-w-0 space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor={ideogramInputId}
                    className="truncate text-xs font-medium text-muted-foreground"
                  >
                    {`参考图片（可选 · 最多 ${maxRefCount} 张，上传后自动进入多图无遮罩编辑/融合）`}
                  </label>
                  <span className="shrink-0 text-[11px] text-muted-foreground/80">
                    {`最多 ${maxRefCount} 张${isIdeogram ? " · <Picture 1..4>" : ""}`}
                  </span>
                </div>

                <div
                  onDragOver={(e) => {
                    if (draggedRefIdx !== null) return;
                    e.preventDefault();
                    setIsDroppingRefFiles(true);
                  }}
                  onDragLeave={() => setIsDroppingRefFiles(false)}
                  onDrop={(e) => {
                    if (draggedRefIdx !== null) return;
                    e.preventDefault();
                    setIsDroppingRefFiles(false);
                    addIdeogramRefFiles(e.dataTransfer.files);
                  }}
                  className={`min-w-0 rounded-lg border border-dashed p-2.5 transition-colors ${
                    isDroppingRefFiles
                      ? "border-primary bg-primary/5"
                      : "border-input bg-[var(--surface-subtle)] hover:border-primary/50"
                  }`}
                >
                  <input
                    ref={ideogramInputRef}
                    id={ideogramInputId}
                    type="file"
                    accept="image/*"
                    multiple
                    onChange={(e) => addIdeogramRefFiles(e.target.files)}
                    className="sr-only"
                  />

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => ideogramInputRef.current?.click()}
                      disabled={refFiles.length >= maxRefCount}
                      className="inline-flex items-center gap-1.5 rounded-md bg-background px-2.5 py-1.5 text-xs font-medium whitespace-nowrap text-foreground shadow-2xs ring-1 ring-border transition-colors hover:bg-muted disabled:opacity-50"
                    >
                      <ImagePlus className="size-3.5 text-primary" />
                      <span>
                        {refFiles.length > 0 ? "继续添加参考图" : "选择或拖拽参考图"}
                      </span>
                    </button>

                    <span className="text-[11px] whitespace-nowrap text-muted-foreground tabular-nums">
                      {refFiles.length > 0
                        ? `已选 ${refFiles.length} / ${maxRefCount} 张${
                            refFiles.length > 1 ? " · 支持拖拽或 ←/→ 排序" : ""
                          }`
                        : `最多 ${maxRefCount} 张`}
                    </span>
                  </div>

                  {refPreviews.length > 0 && (
                    <div className="mt-2.5 grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {refPreviews.map((item, idx) => {
                        const tag = `<Picture ${idx + 1}>`;
                        const isBeingDragged = draggedRefIdx === idx;
                        const isDropTarget =
                          dragOverRefIdx === idx &&
                          draggedRefIdx !== null &&
                          draggedRefIdx !== idx;
                        return (
                          <div
                            key={`${item.file.name}-${item.file.size}-${idx}`}
                            draggable={refPreviews.length > 1}
                            onDragStart={(e) => {
                              setDraggedRefIdx(idx);
                              setDragOverRefIdx(idx);
                              e.dataTransfer.effectAllowed = "move";
                              e.dataTransfer.setData(
                                "application/x-h3-ideogram-ref",
                                String(idx)
                              );
                            }}
                            onDragOver={(e) => {
                              if (draggedRefIdx === null) return;
                              e.preventDefault();
                              e.dataTransfer.dropEffect = "move";
                              if (dragOverRefIdx !== idx) {
                                setDragOverRefIdx(idx);
                              }
                            }}
                            onDrop={(e) => {
                              if (draggedRefIdx === null) return;
                              e.preventDefault();
                              e.stopPropagation();
                              reorderRefFiles(draggedRefIdx, idx);
                              setDraggedRefIdx(null);
                              setDragOverRefIdx(null);
                            }}
                            onDragEnd={() => {
                              setDraggedRefIdx(null);
                              setDragOverRefIdx(null);
                            }}
                            className={`group relative flex min-w-0 flex-col gap-1.5 rounded-lg border bg-background p-1.5 text-xs shadow-2xs transition-all ${
                              refPreviews.length > 1 ? "cursor-grab active:cursor-grabbing" : ""
                            } ${
                              isBeingDragged
                                ? "border-primary/60 opacity-50"
                                : isDropTarget
                                  ? "border-primary ring-2 ring-primary/40"
                                  : "border-border"
                            }`}
                          >
                            <div className="relative aspect-square w-full overflow-hidden rounded-md bg-muted/40 ring-1 ring-border/60">
                              {item.url ? (
                                <img
                                  src={item.url}
                                  alt={item.file.name}
                                  draggable={false}
                                  className="size-full object-cover"
                                />
                              ) : (
                                <div className="flex size-full items-center justify-center text-[10px] text-muted-foreground">
                                  图片
                                </div>
                              )}
                              <span className="absolute top-1 left-1 inline-flex items-center gap-0.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                                {refPreviews.length > 1 && (
                                  <GripVertical className="size-2.5 opacity-80" />
                                )}
                                #{idx + 1}
                              </span>
                              <button
                                type="button"
                                onClick={() => removeRefFileAt(idx)}
                                aria-label={`移除 ${item.file.name}`}
                                className="absolute top-1 right-1 rounded bg-black/70 p-0.5 text-white/90 transition-colors hover:bg-destructive hover:text-white"
                              >
                                <X className="size-3" />
                              </button>
                            </div>

                            <div className="min-w-0 space-y-1">
                              <div className="flex items-center justify-between gap-1">
                                <span
                                  className="min-w-0 flex-1 truncate text-[10px] font-medium text-foreground"
                                  title={`${item.file.name} (${formatBytes(item.file.size)})`}
                                >
                                  {item.file.name}
                                </span>
                              </div>

                              <div className="flex items-center justify-between gap-1">
                                <button
                                  type="button"
                                  onClick={() => insertPromptTag(tag)}
                                  title={`点击插入 ${tag} 到提示词`}
                                  className="inline-flex min-w-0 items-center gap-0.5 rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[10px] font-medium whitespace-nowrap text-primary transition-colors hover:bg-primary/20"
                                >
                                  <Plus className="size-2.5 shrink-0" />
                                  <span className="truncate">{tag}</span>
                                </button>

                                {refPreviews.length > 1 && (
                                  <div className="flex shrink-0 items-center gap-0.5">
                                    <button
                                      type="button"
                                      disabled={idx === 0}
                                      onClick={() => reorderRefFiles(idx, idx - 1)}
                                      aria-label={`将 ${tag} 前移`}
                                      title={`前移为 <Picture ${idx}>`}
                                      className="rounded p-0.5 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground disabled:opacity-30"
                                    >
                                      <ArrowLeft className="size-3" />
                                    </button>
                                    <button
                                      type="button"
                                      disabled={idx === refPreviews.length - 1}
                                      onClick={() => reorderRefFiles(idx, idx + 1)}
                                      aria-label={`将 ${tag} 后移`}
                                      title={`后移为 <Picture ${idx + 2}>`}
                                      className="rounded p-0.5 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground disabled:opacity-30"
                                    >
                                      <ArrowRight className="size-3" />
                                    </button>
                                  </div>
                                )}
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                <RecentReferencesBar
                  hint={
                    isIdeogram
                      ? "点击追加为下一张 <Picture N>"
                      : "点击追加为下一张参考图"
                  }
                  onPick={async (item, rawFile) => {
                    if (refFiles.length >= maxRefCount) {
                      toast.warning(`当前模型最多支持 ${maxRefCount} 张参考图`);
                      return;
                    }
                    const file = onPrepareRecentRef
                      ? await onPrepareRecentRef(item, rawFile)
                      : rawFile;
                    updateRefFiles([...refFiles, file].slice(0, maxRefCount));
                    toast.success(
                      isIdeogram
                        ? `已填入最近参考图作为 <Picture ${refFiles.length + 1}>`
                        : `已加入第 ${refFiles.length + 1} 张参考图`
                    );
                  }}
                />
              </div>

              {hasRefs && (
                <div className={`grid gap-2 ${isIdeogram ? "sm:grid-cols-2" : ""}`}>
                  {isIdeogram && (
                    <div className="flex items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-2.5 py-2">
                      <div className="min-w-0">
                        <span className="flex items-center gap-1 text-xs font-medium">
                          <Wand2 className="size-3 text-primary" />
                          锁背景 (--snapback)
                        </span>
                        <p className="text-[10px] text-muted-foreground">
                          精确保留未修改区域与背景
                        </p>
                      </div>
                      <Switch
                        size="sm"
                        aria-label="锁定原图背景"
                        checked={snapback}
                        onCheckedChange={(checked) =>
                          onChange({ ...draft, snapback: checked })
                        }
                      />
                    </div>
                  )}

                  <div className="flex items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-2.5 py-2">
                    <div className="min-w-0">
                      <span className="text-xs font-medium">跟随首图尺寸</span>
                      <p className="text-[10px] text-muted-foreground">
                        输出分辨率与第 1 张图一致
                      </p>
                    </div>
                    <Switch
                      size="sm"
                      aria-label="跟随首图尺寸"
                      checked={matchRefSize}
                      onCheckedChange={(checked) =>
                        onChange({ ...draft, matchRefSize: checked })
                      }
                    />
                  </div>
                </div>
              )}

              {isIdeogram && (
                <div className="flex items-start gap-1.5 rounded-lg border border-sky-500/30 bg-sky-500/[0.06] px-2.5 py-1.5 text-[11px] text-sky-800 dark:text-sky-300">
                  <Info className="mt-0.5 size-3.5 shrink-0" />
                  <span>
                    Ideogram 4.6 dev 为门控权重，首次使用需先在 Hugging Face 同意协议并在
                    Colab Cell 1 配置 <code className="font-mono">HF_TOKEN</code>。
                  </span>
                </div>
              )}
            </div>
          )}

          {isIdeogram && (
            <IdeogramQuickTemplates
              currentPrompt={draft.prompt}
              refCount={refFiles.length}
              onApplyPrompt={(nextPrompt, label) => {
                onChange({ ...draft, prompt: nextPrompt });
                toast.success(`已插入「${label}」修图模板`);
              }}
            />
          )}

          {supportsRefEditing ? (
            <PromptMentionTextarea
              id="tela-image-prompt-ideogram"
              label={
                hasRefs
                  ? isIdeogram
                    ? "编辑指令（输入 @ 引用素材或历史图片，支持 <Picture 1..4>，文字请用双引号括起）"
                    : "无遮罩编辑指令（输入 @ 引用历史生成图，直接描述需要修改或融合的内容）"
                  : isIdeogram
                    ? "画面与文字排版描述（输入 @ 可引用历史图片进入修图，文字请用双引号括起）"
                    : "画面描述或修图指令（输入 @ 可直接引用历史图片进入多图编辑）"
              }
              value={draft.prompt}
              onChange={(next) => onChange({ ...draft, prompt: next })}
              placeholder={
                hasRefs
                  ? isIdeogram
                    ? '例如：将 <Picture 1> 中人物的外套改为焦糖色羊绒大衣，背景保持不变，右下角加上白色衬线字 "AUTUMN 2026"…'
                    : "例如：把第一张参考图中的人物换上深海军蓝羊毛大衣，置于黄昏雨后的东京街头，保持人物五官与自然光影一致…"
                  : isFlux3
                    ? "例如：电影级自然光摄影，透明棱纹玻璃杯里的冰抹茶拿铁放在阳光洒满的洞石桌面上，浅景深，85mm 镜头…（输入 @ 引用历史图片进入修图）"
                    : '例如：极简咖啡馆复古海报，居中粗体无衬线文字 "MORNING ROAST"，暖木质感与自然窗光…（输入 @ 可引用历史图片）'
              }
              rows={6}
              headerAction={enhanceAction}
              textareaRef={promptRef}
              uploadedItems={ideogramUploadedMentions}
              cachedItems={cachedImageMentions}
              onSelectCached={onSelectCachedForIdeogram}
              enableTagHighlight={isIdeogram}
            />
          ) : (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-muted-foreground">
                  画面描述提示词
                </span>
                {enhanceAction}
              </div>
              <Textarea
                ref={promptRef}
                aria-label="Tela 生图提示词"
                className="min-h-40 bg-background text-sm leading-6"
                placeholder="描述画面主体、构图比例、材质细节、光线氛围与摄影风格…"
                value={draft.prompt}
                onChange={(e) => onChange({ ...draft, prompt: e.target.value })}
              />
            </div>
          )}

          <DynamicPromptBar
            prompt={draft.prompt}
            enabled={draft.dynamicPrompts}
            mode={draft.dynamicPromptMode}
            batchCount={count}
            unitLabel="张"
            onEnabledChange={(enabled) =>
              onChange({ ...draft, dynamicPrompts: enabled })
            }
            onModeChange={(nextMode) =>
              onChange({ ...draft, dynamicPromptMode: nextMode })
            }
          />
        </div>

        {/* 右侧：完整灵活参数面板 */}
        <div className="min-w-0 space-y-3 rounded-xl border bg-muted/20 p-3.5">
          <ResolutionControl
            mode="image"
            width={width}
            height={height}
            step={
              isIdeogram || isDiffusers
                ? IDEOGRAM_DIMENSION_STEP
                : DIMENSION_STEP
            }
            maxDimOverride={
              isIdeogram
                ? IDEOGRAM_DIM_MAX
                : isDiffusers
                  ? 2048
                  : IMAGE_DIM_MAX
            }
            presetsOverride={
              isIdeogram || isDiffusers
                ? IDEOGRAM_RESOLUTION_OPTIONS
                : undefined
            }
            disabled={supportsRefEditing && matchRefSize && hasRefs}
            disabledHint="已开启「跟随首图尺寸」，将自动匹配第 1 张参考图的分辨率输出。"
            onChange={(w, h) => onChange({ ...draft, width: w, height: h })}
          />

          <BatchCountPicker
            unit="张"
            max={10}
            value={count}
            onChange={(n) => onChange({ ...draft, count: n })}
          />

          <div className="space-y-2 rounded-lg border border-border/80 bg-background px-3 py-2">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 text-xs font-medium text-foreground">
                <Eraser className="size-3.5 text-primary" />
                <span>输出透明背景（RGBA PNG）</span>
              </span>
              <Switch
                size="sm"
                aria-label="输出透明背景"
                checked={removeBackground}
                onCheckedChange={(checked) =>
                  onChange({ ...draft, removeBackground: checked })
                }
              />
            </div>
            {removeBackground && (
              <div className="space-y-1.5 pt-0.5">
                <div className="grid grid-cols-2 gap-1.5">
                  <Button
                    type="button"
                    size="xs"
                    variant={mattingModel === "ben2" ? "default" : "outline"}
                    onClick={() =>
                      onChange({ ...draft, mattingModel: "ben2" })
                    }
                    className="h-7 text-[11px]"
                  >
                    BEN2 极速 · 213MB
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant={
                      mattingModel === "birefnet" ? "default" : "outline"
                    }
                    onClick={() =>
                      onChange({ ...draft, mattingModel: "birefnet" })
                    }
                    className="h-7 text-[11px]"
                  >
                    BiRefNet 精细 · 897MB
                  </Button>
                </div>
                <p className="text-[10px] text-muted-foreground">
                  ONNX CPU 独立抠图，不抢占 Tela 显存，出图同时保留原图与透明 PNG。
                </p>
              </div>
            )}
          </div>

          <AdvancedParamsCollapsible
            open={advancedOpen}
            onOpenChange={setAdvancedOpen}
          >
            {(isIdeogram || isDiffusers) && (
              <ParameterSlider
                label="画面精细度（步数）"
                value={steps}
                autoValue={isIdeogram ? 12 : defaultDiffusersSteps}
                autoLabel={`自动 (${isIdeogram ? 12 : defaultDiffusersSteps})`}
                min={4}
                max={isIdeogram ? 24 : supportsRefEditing ? 50 : 16}
                step={1}
                snapStep
                onChange={(nextSteps) =>
                  onChange({ ...draft, steps: Math.round(nextSteps) })
                }
                onResetAuto={() => onChange({ ...draft, steps: null })}
              />
            )}

            <TelaNoise
              value={draft}
              count={count}
              slerpSupported={!isIdeogram && !isDiffusers}
              onChange={(patch) => onChange({ ...draft, ...patch })}
            />
          </AdvancedParamsCollapsible>

          {problem && (
            <p role="alert" className="text-xs text-destructive">
              {problem}
            </p>
          )}

          <BackboneSwitchNotice
            resident={queue?.resident_model}
            parked={Boolean(queue?.tela_parked)}
            target={imageRecipeToSwitchTarget(recipe)}
            onUseResidentModel={onUseResidentModel}
          />

          {submitEstimateHint && (
            <div className="flex items-center gap-1.5 rounded-lg border border-border/75 bg-background/85 px-2.5 py-1.5 text-[11px] text-muted-foreground tabular-nums">
              <Clock className="size-3.5 shrink-0 text-primary/80" />
              <span className="min-w-0 flex-1 truncate" title={submitEstimateHint}>
                {submitEstimateHint}
              </span>
            </div>
          )}

          <Button
            type="button"
            className="w-full gap-1.5"
            disabled={busy || !!problem || !prompt}
            onClick={() => void submit()}
          >
            <Sparkles className="size-4" />
            <span>
              {isIdeogram && hasRefs
                ? `生成 ${count} 张编辑图`
                : `生成 ${count} 张图片`}
            </span>
          </Button>

          {queue && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
              {queue.tela_resident && !queue.tela_parked && (
                <>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={queue.tela_idle_remaining_s == null}
                    onClick={() => void unload("vram")}
                    title="显存归零，权重热停泊在主机内存以便下次秒恢复"
                  >
                    释放显存（热停泊）
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    disabled={queue.tela_idle_remaining_s == null}
                    onClick={() => void unload("full")}
                  >
                    彻底释放
                  </Button>
                </>
              )}
              {queue.tela_resident && queue.tela_parked && (
                <>
                  <span className="rounded bg-emerald-500/12 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                    显存已归零 · 内存热停泊
                  </span>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={queue.tela_idle_remaining_s == null}
                    onClick={() => void unload("full")}
                  >
                    彻底释放内存
                  </Button>
                </>
              )}
              <span>
                {queue.tela_idle_s
                  ? `同家族热复用，空闲 ${queue.tela_idle_s}s 后自动停泊显存。`
                  : "队列空闲时自动释放显存。"}
              </span>
            </div>
          )}
        </div>
      </fieldset>
    </TabsContent>
  );
}
