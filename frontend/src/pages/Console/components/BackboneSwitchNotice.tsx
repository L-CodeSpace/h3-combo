import { ArrowRightLeft, Info, Zap } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { ImageRecipe, ResidentModelInfo, VideoRecipe } from "../types";

export interface BackboneSwitchTarget {
  modelId: string;
  shortLabel: string;
  isIdeogram?: boolean;
  upscaler?: string;
  sampler?: string;
  decoder?: string;
}

interface SwitchAnalysis {
  severity: "warning" | "info";
  title: string;
  detail: string;
  showQuickUseResident: boolean;
}

function estimateBackboneEta(modelId: string, sampler?: string): string {
  if (modelId === "ideogram-4.6") return "30–35 秒";
  if (modelId === "tela-image-w4a8") return "20–35 秒";
  if (modelId === "tela-image") return "22–55 秒";
  if (
    modelId === "tela-ref2va-w4a8" ||
    modelId === "tela-viggle-swap-w4a8" ||
    modelId === "tela-viggle-edit-w4a8"
  ) {
    return "25–40 秒";
  }
  if (
    modelId === "tela-ref2va-int8" ||
    modelId === "tela-ref2va-singularity-v3"
  ) {
    return "50–65 秒";
  }
  if (modelId === "tela-w4a8") return "20–35 秒";
  if (sampler === "piflow2" || sampler === "piflow4") return "60–75 秒";
  return "40–65 秒";
}

function isBranchVideoRecipe(
  modelId: string,
  sampler?: string,
  decoder?: string
): boolean {
  if (decoder === "dwd") return false;
  if (modelId === "tela-w4a8" || modelId === "tela-ref2va-w4a8") return true;
  return sampler !== "piflow2" && sampler !== "piflow4";
}

function analyzeBackboneSwitch(
  resident: ResidentModelInfo | null | undefined,
  target: BackboneSwitchTarget | null,
  parked: boolean
): SwitchAnalysis | null {
  if (!resident || !target) return null;

  const resIsIdeogram = resident.model_id === "ideogram-4.6";
  const tgtIsIdeogram =
    Boolean(target.isIdeogram) || target.modelId === "ideogram-4.6";
  const resUpscaler =
    typeof resident.recipe?.upscaler === "string"
      ? resident.recipe.upscaler
      : "none";
  const tgtUpscaler = target.upscaler ?? "none";

  // 1) 跨家族切换（H3 家族 <-> Ideogram 4.6）或 RelayVSR x2 句柄变化
  if (resIsIdeogram !== tgtIsIdeogram || resUpscaler !== tgtUpscaler) {
    const eta = estimateBackboneEta(target.modelId, target.sampler);
    return {
      severity: "warning",
      title: `将切换引擎家族：${resident.short_label} → ${target.shortLabel}`,
      detail: `需卸载旧进程并重新载入新主干，预计约 ${eta}`,
      showQuickUseResident: true,
    };
  }

  // 2) 同 H3 家族内部切换 DiT 主干（如 H3-Image <-> π-H3 1.5 <-> Ref2VA / INT8 <-> W4A8）
  if (resident.model_id !== target.modelId) {
    const eta = estimateBackboneEta(target.modelId, target.sampler);
    return {
      severity: "warning",
      title: `将切换 DiT 主干：${resident.short_label} → ${target.shortLabel}`,
      detail: `需重新载入新主干权重（约 ${eta}），32B 文本编码器与提示词缓存将复用`,
      showQuickUseResident: true,
    };
  }

  // 3) 同视频主干切换 LoRA / DWD 适配器
  if (resident.tab === "tela") {
    const resSampler =
      typeof resident.recipe?.sampler === "string"
        ? resident.recipe.sampler
        : undefined;
    const resDecoder =
      typeof resident.recipe?.decoder === "string"
        ? resident.recipe.decoder
        : undefined;
    const adapterChanged =
      (target.sampler !== undefined &&
        resSampler !== undefined &&
        target.sampler !== resSampler) ||
      (target.decoder !== undefined &&
        resDecoder !== undefined &&
        (target.decoder === "dwd") !== (resDecoder === "dwd"));

    if (adapterChanged) {
      const bothBranch =
        isBranchVideoRecipe(resident.model_id, resSampler, resDecoder) &&
        isBranchVideoRecipe(target.modelId, target.sampler, target.decoder);
      return {
        severity: "info",
        title: bothBranch
          ? `同主干热切换 LoRA：${resident.short_label} → ${target.shortLabel}`
          : `同主干切换加速适配器：${resident.short_label} → ${target.shortLabel}`,
        detail: bothBranch
          ? "分支热切不重载 DiT 主干，预计约 6 秒"
          : "需在同主干上重新融合适配器，预计约 20–40 秒",
        showQuickUseResident: false,
      };
    }
  }

  // 4) 同主干同适配器，但当前处于主机内存热停泊状态
  if (parked) {
    return {
      severity: "info",
      title: `当前 ${resident.short_label} 已热停泊在主机内存`,
      detail: "提交后约 4–5 秒即可从内存恢复显存，无需读盘",
      showQuickUseResident: false,
    };
  }

  return null;
}

export function videoRecipeToSwitchTarget(
  recipe: VideoRecipe | undefined
): BackboneSwitchTarget | null {
  if (!recipe) return null;
  let shortLabel = "π-H3 1.5";
  if (recipe.model === "tela-viggle-swap-w4a8") {
    shortLabel = "Viggle 换人";
  } else if (recipe.model === "tela-viggle-edit-w4a8") {
    shortLabel = "Viggle 编辑";
  } else if (recipe.model === "tela-ref2va-singularity-v3") {
    shortLabel = "Singularity V3";
  } else if (
    recipe.model === "tela-ref2va-int8" ||
    recipe.model === "tela-ref2va-w4a8"
  ) {
    const prefix =
      recipe.model === "tela-ref2va-w4a8" ? "Ref2VA INT4" : "Ref2VA";
    shortLabel =
      recipe.sampler === "pika6"
        ? `${prefix} · Pika Flex`
        : `${prefix} · AnyFlow`;
  } else if (recipe.decoder === "dwd") {
    shortLabel = `π-H3 1.5 DWD ${recipe.sampler === "piflow2" ? "2" : "4"}步`;
  } else if (recipe.sampler === "piflow2") {
    shortLabel = "π-H3 1.5 2步";
  } else if (recipe.sampler === "piflow4") {
    shortLabel = "π-H3 1.5 4步";
  } else if (recipe.sampler === "anyflow4") {
    shortLabel = "AnyFlow 4步";
  } else if (recipe.sampler === "anyflow6") {
    shortLabel = "AnyFlow 6步";
  } else if (recipe.sampler === "turbo4") {
    shortLabel = "Turbo 4步";
  }
  return {
    modelId: recipe.model,
    shortLabel,
    isIdeogram: false,
    upscaler: recipe.upscaler,
    sampler: recipe.sampler,
    decoder: recipe.decoder,
  };
}

export function imageRecipeToSwitchTarget(
  recipe: ImageRecipe | undefined
): BackboneSwitchTarget | null {
  if (!recipe) return null;
  const isIdeogram = recipe.model === "ideogram-4.6";
  return {
    modelId: recipe.model,
    shortLabel: isIdeogram
      ? "Ideogram 4.6"
      : recipe.model === "tela-image-w4a8"
        ? "H3-Image INT4"
        : "H3-Image",
    isIdeogram,
    upscaler: "none",
  };
}

export function BackboneSwitchNotice({
  resident,
  parked = false,
  target,
  onUseResidentModel,
}: {
  resident: ResidentModelInfo | null | undefined;
  parked?: boolean;
  target: BackboneSwitchTarget | null;
  onUseResidentModel?: (model: ResidentModelInfo) => void;
}) {
  const analysis = analyzeBackboneSwitch(resident, target, parked);
  if (!analysis || !resident) return null;

  const isWarning = analysis.severity === "warning";

  return (
    <div
      role="status"
      className={cn(
        "flex flex-wrap items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-[11px] leading-snug",
        isWarning
          ? "border-amber-500/40 bg-amber-500/10 text-amber-900 dark:text-amber-200"
          : "border-sky-500/35 bg-sky-500/8 text-sky-900 dark:text-sky-200"
      )}
    >
      <div className="flex min-w-0 flex-1 items-start gap-1.5">
        {isWarning ? (
          <ArrowRightLeft className="mt-0.5 size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
        ) : (
          <Info className="mt-0.5 size-3.5 shrink-0 text-sky-600 dark:text-sky-400" />
        )}
        <div className="min-w-0 space-y-0.5">
          <p className="font-medium">{analysis.title}</p>
          <p className="text-[10px] opacity-85">{analysis.detail}</p>
        </div>
      </div>

      {analysis.showQuickUseResident && onUseResidentModel && (
        <Button
          type="button"
          size="xs"
          variant="outline"
          onClick={() => onUseResidentModel(resident)}
          className="h-6 shrink-0 gap-1 border-amber-500/45 bg-background/80 px-2 text-[10px] font-medium text-amber-900 hover:bg-background dark:text-amber-200"
        >
          <Zap className="size-2.5 fill-current text-emerald-600 dark:text-emerald-400" />
          <span>改用 {resident.short_label}</span>
        </Button>
      )}
    </div>
  );
}
