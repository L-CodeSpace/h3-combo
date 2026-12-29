import type { ReactNode } from "react";
import type {
  CachedArtifactSummary,
  FeatureId,
  FeatureReadinessItem,
  FeatureRuntimeInfo,
  LoraAdapterSpec,
  PromptEnhanceMode,
  VideoGenModelId,
  VideoModelId,
} from "../types";
import type {
  CachedMentionSource,
  MentionMediaKind,
} from "./PromptMentionTextarea";

export interface WorkbenchTabCommonProps {
  batchCount: number;
  setBatchCount: (count: number) => void;
  advancedOpen: boolean;
  setAdvancedOpen: (open: boolean) => void;
  isSubmitting: boolean;
  featureMap: Map<FeatureId, FeatureRuntimeInfo>;
  readinessMap: Map<FeatureId, FeatureReadinessItem>;
  busyFeatureId: FeatureId | null;
  anyPrefetchActive: boolean;
  prefetchBusyId: FeatureId | null;
  onSmartLoad: (
    featureId: FeatureId,
    onReadySubmit?: () => Promise<void>
  ) => Promise<boolean>;
  onPrefetchFeature?: (featureId: FeatureId) => Promise<void>;
  onOpenModelsModal?: () => void;
  onSubmit: (evt: React.FormEvent) => void;
  renderEnhanceButton: (
    mode: PromptEnhanceMode,
    currentPrompt: string,
    setter: React.Dispatch<React.SetStateAction<string>>
  ) => ReactNode;
  appendTag: (
    setter: React.Dispatch<React.SetStateAction<string>>,
    tag: string
  ) => void;
  cachedImageMentions: CachedMentionSource[];
  addFileToReferenceAndGetTag: (
    jobId: string,
    artifact: CachedArtifactSummary,
    kind: MentionMediaKind,
    scope: "image" | "video"
  ) => Promise<string | null>;
}

const VIDEO_GEN_IDS = new Set<VideoGenModelId>([
  "video_flash_fl2va",
  "video_pruned_fl2va",
  "video_pro_fl2va",
  "video_wan22_t2v_a14b",
  "video_wan22_i2v_a14b",
]);

export function isVideoGenModel(id: VideoModelId): id is VideoGenModelId {
  return VIDEO_GEN_IDS.has(id as VideoGenModelId);
}

export function isWan22Model(id: VideoModelId): boolean {
  return id === "video_wan22_t2v_a14b" || id === "video_wan22_i2v_a14b";
}

export function isViggleModel(id: VideoModelId): boolean {
  return id === "video_viggle_animate" || id === "video_viggle_remake";
}

export function isRef2vaModel(id: VideoModelId): boolean {
  return (
    id === "video_flash_ref2va" ||
    id === "video_pruned_ref2va" ||
    id === "video_pro_ref2va"
  );
}

export function getFallbackVideoDurationSpec(id: VideoModelId): {
  minSec: number;
  nativeMaxSec: number;
  fps: number;
  supportsLongVideo: boolean;
  supportsAudio: boolean;
} {
  if (id === "video_wan22_t2v_a14b" || id === "video_wan22_i2v_a14b") {
    return {
      minSec: 2,
      nativeMaxSec: 5,
      fps: 16,
      supportsLongVideo: true,
      supportsAudio: false,
    };
  }
  const isFl2va =
    id === "video_flash_fl2va" ||
    id === "video_pruned_fl2va" ||
    id === "video_pro_fl2va";
  return {
    minSec: 5,
    nativeMaxSec: 15,
    fps: 24,
    supportsLongVideo: isFl2va,
    supportsAudio: true,
  };
}

export function planLongVideoSegments(
  totalSec: number,
  chunkSec = 15,
  minSeg = 5
): number[] {
  const total = Math.max(minSeg, Math.round(totalSec));
  if (total <= chunkSec) return [total];
  const segs: number[] = [];
  let rem = total;
  while (rem > chunkSec) {
    segs.push(chunkSec);
    rem -= chunkSec;
  }
  if (rem > 0) {
    if (rem < minSeg && segs.length > 0) {
      const deficit = minSeg - rem;
      const last = segs[segs.length - 1];
      if (last !== undefined) {
        segs[segs.length - 1] = last - deficit;
      }
      rem = minSeg;
    }
    segs.push(rem);
  }
  return segs;
}


export function turboSteps(loras: LoraAdapterSpec[]): number | null {
  for (const item of loras) {
    const match = item.weight_name?.match(/minimax_h3_fl2v_turbo_(4|8)step_/);
    if (match && ["lightx2v/Minimax-h3-Turbo", "Comfy-Org/MiniMax-H3"].includes(item.repo_or_path)) {
      return Number(match[1]);
    }
  }
  return null;
}
