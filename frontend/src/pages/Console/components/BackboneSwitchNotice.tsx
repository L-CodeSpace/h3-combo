import { ArrowRightLeft, Info, Zap } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type {
  ImageRecipe,
  QueueEstimateResponse,
  ResidentModelInfo,
  VideoRecipe,
} from "../types";

export interface BackboneSwitchTarget {
  modelId: string;
  shortLabel: string;
}

interface SwitchAnalysis {
  severity: "warning" | "info";
  title: string;
  detail: string;
  showQuickUseResident: boolean;
}

function formatApproxSec(seconds: number): string {
  const s = Math.max(1, Math.round(seconds));
  if (s < 60) return `约 ${s} 秒`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem > 0 ? `约 ${m} 分 ${rem} 秒` : `约 ${m} 分钟`;
}

/**
 * 统一消费后端 `/system/queue/estimate`（含实跑 EMA 与内存热停泊池感知）生成切模提示，
 * 彻底消除前端硬编码静态耗时表与底部预估条自相矛盾的问题。
 */
function analyzeBackboneSwitch(
  resident: ResidentModelInfo | null | undefined,
  target: BackboneSwitchTarget | null,
  parked: boolean,
  estimate: QueueEstimateResponse | null | undefined
): SwitchAnalysis | null {
  if (!resident || !target) return null;

  if (estimate) {
    const loadLabel = formatApproxSec(estimate.estimated_load_seconds);
    const missingHint =
      estimate.missing_weights_gib !== null && estimate.missing_weights_gib > 0.01
        ? `（另需首次下载约 ${estimate.missing_weights_gib.toFixed(1)} GiB 权重）`
        : "";

    if (estimate.transition === "reuse") {
      return null;
    }

    if (estimate.transition === "park_resume") {
      const sameModel = resident.model_id === target.modelId;
      return {
        severity: "info",
        title: sameModel
          ? `当前 ${resident.short_label} 已热停泊在主机内存`
          : `命中内存热停泊池：${resident.short_label} → ${target.shortLabel}`,
        detail: `提交后 ${loadLabel} 从主机内存恢复至显存，无需读盘${missingHint}`,
        showQuickUseResident: !sameModel && !parked,
      };
    }

    if (estimate.transition === "lora_switch") {
      return {
        severity: "info",
        title: `同主干热切换适配器：${resident.short_label} → ${target.shortLabel}`,
        detail: `免重载 DiT 主干，预计切参 ${loadLabel}${missingHint}`,
        showQuickUseResident: false,
      };
    }

    if (estimate.transition === "cold_diffusers") {
      const isWan22Target = target.modelId.startsWith("wan2.2-");
      return {
        severity: isWan22Target ? "warning" : "info",
        title: isWan22Target
          ? `将切入 Wan 2.2 A14B 独占进程：${resident.short_label} → ${target.shortLabel}`
          : `将切入轻量 Diffusers 进程：${resident.short_label} → ${target.shortLabel}`,
        detail: isWan22Target
          ? `将自动释放当前显存与内存池以防 OOM，并载入 4-bit MoE 视频引擎（预计 ${loadLabel}）${missingHint}`
          : `自动热停泊现有显存并载入 4-bit 轻量模型（预计 ${loadLabel}）${missingHint}`,
        showQuickUseResident: !parked,
      };
    }

    return {
      severity: "warning",
      title: `将切换模型主干：${resident.short_label} → ${target.shortLabel}`,
      detail: `后端预估载入耗时 ${loadLabel}（已综合实跑 EMA 与内存页缓存热度）${missingHint}`,
      showQuickUseResident: !parked,
    };
  }

  // estimate 尚未返回时仅在热停泊同模型或异模型时给轻量中性提示（不硬编码静态秒数）
  if (resident.model_id === target.modelId) {
    if (parked) {
      return {
        severity: "info",
        title: `当前 ${resident.short_label} 已热停泊在主机内存`,
        detail: "提交后将直接从主机内存热恢复至显存，无需读盘",
        showQuickUseResident: false,
      };
    }
    return null;
  }

  return {
    severity: "info",
    title: `将切换模型：${resident.short_label} → ${target.shortLabel}`,
    detail: "正在根据当前显存与内存热停泊池计算切换耗时…",
    showQuickUseResident: !parked,
  };
}

export function videoRecipeToSwitchTarget(
  recipe: VideoRecipe | undefined
): BackboneSwitchTarget | null {
  if (!recipe) return null;
  let shortLabel = "π-H3 1.5";
  if (recipe.model === "wan2.2-t2v-a14b") {
    shortLabel = "Wan 2.2 T2V";
  } else if (recipe.model === "wan2.2-i2v-a14b") {
    shortLabel = "Wan 2.2 I2V";
  } else if (recipe.model === "tela-viggle-swap-w4a8") {
    shortLabel = "Viggle 换人";
  } else if (recipe.model === "tela-viggle-edit-w4a8") {
    shortLabel = "Viggle 编辑";
  } else if (recipe.model === "tela-ref2va-singularity-v3") {
    shortLabel =
      recipe.sampler === "base25"
        ? "Singularity V3 · 未蒸馏"
        : "Singularity V3";
  } else if (
    recipe.model === "tela-ref2va-int8" ||
    recipe.model === "tela-ref2va-w4a8"
  ) {
    const prefix =
      recipe.model === "tela-ref2va-w4a8" ? "Ref2VA INT4" : "Ref2VA";
    shortLabel =
      recipe.sampler === "base25"
        ? `${prefix} · 未蒸馏 25步`
        : recipe.sampler === "pika6"
          ? `${prefix} · Pika Flex`
          : `${prefix} · AnyFlow`;
  } else if (recipe.sampler === "base25") {
    shortLabel =
      recipe.model === "tela-w4a8" ? "H3 INT4 未蒸馏 25步" : "H3 未蒸馏 25步";
  } else if (recipe.model === "tela-w4a8") {
    shortLabel = "AnyFlow INT4";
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
  }
  return {
    modelId: recipe.model ?? "tela-int8",
    shortLabel,
  };
}

export function imageRecipeToSwitchTarget(
  recipe: ImageRecipe | undefined
): BackboneSwitchTarget | null {
  if (!recipe) return null;
  let shortLabel = "FLUX 3 Klein";
  if (recipe.model === "ideogram-4.6") {
    shortLabel = "Ideogram 4.6";
  } else if (recipe.model === "qwen-image-2.1-turbo") {
    shortLabel = "Qwen-Image 2.1";
  } else if (recipe.model === "krea-2-turbo") {
    shortLabel = "Krea-2-Turbo";
  }
  return {
    modelId: recipe.model ?? "flux-3-klein",
    shortLabel,
  };
}

export function BackboneSwitchNotice({
  resident,
  parked = false,
  target,
  estimate,
  onUseResidentModel,
}: {
  resident: ResidentModelInfo | null | undefined;
  parked?: boolean;
  target: BackboneSwitchTarget | null;
  estimate?: QueueEstimateResponse | null;
  onUseResidentModel?: (model: ResidentModelInfo) => void;
}) {
  const analysis = analyzeBackboneSwitch(resident, target, parked, estimate);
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
