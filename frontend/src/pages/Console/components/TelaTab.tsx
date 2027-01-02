import {
  Clapperboard,
  Clock,
  FastForward,
  Film,
  Image as ImageIcon,
  Info,
  Paintbrush,
  Repeat2,
  Sparkles,
  UserRoundCheck,
  Volume2,
  Zap,
} from "lucide-react";
import {
  useRef,
  useState,
  type ClipboardEvent as ReactClipboardEvent,
  type ReactNode,
} from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { TabsContent } from "@/components/ui/tabs";
import {
  inferVideoQualityPreset,
  snapToStep,
  WAN22_ASPECT_SHORTCUTS,
  WAN22_RESOLUTION_OPTIONS,
} from "../constants";
import {
  releaseTelaSession,
  submitTelaVideo,
} from "@/api/generated/operations";
import { extractClipboardFiles } from "../services/clipboard";
import { readDynamicPrompt, readNoise } from "../services/jobStorage";
import {
  recordRecentReferenceFiles,
  type RecentReferenceItem,
} from "../services/recentReferences";
import type {
  CachedArtifactSummary,
  DynamicPromptMode,
  JobProgressSnapshot,
  QueueEstimateResponse,
  RecipeCatalog,
  ResidentModelInfo,
  StoredJobParams,
  SystemStatusResponse,
  VideoAudioMode,
  VideoCreationMode,
  VideoRecipe,
} from "../types";
import {
  BackboneSwitchNotice,
  videoRecipeToSwitchTarget,
} from "./BackboneSwitchNotice";
import { DynamicPromptBar } from "./DynamicPromptBar";
import { FileDropZone } from "./FileDropZone";
import { ParameterSlider } from "./ParameterSlider";
import {
  PromptMentionTextarea,
  type CachedMentionSource,
  type Fl2vaMentionHandlers,
  type MentionMediaKind,
  type UploadedMentionSource,
} from "./PromptMentionTextarea";
import { RecentReferencesBar } from "./RecentReferencesBar";
import { ResolutionControl } from "./ResolutionControl";
import { matches, StageSelectors } from "./StageSelectors";
import {
  type NoiseDraft,
  noiseParams,
  noiseProblem,
  TelaNoise,
} from "./TelaNoise";
import {
  AdvancedParamsCollapsible,
  BatchCountPicker,
} from "./WorkbenchPrimitives";

export type VideoEngineFamily = "tela" | "wan22";
export type Wan22PresetId = "lightning4" | "lightning8" | "native";

export interface TelaDraft extends NoiseDraft {
  videoEngine: VideoEngineFamily;
  wanPreset: Wan22PresetId;
  negativePrompt: string;
  guidanceScale: number;
  guidanceScale2: number;
  telaGuidanceScale: number;
  videoMode: VideoCreationMode;
  prompt: string;
  dynamicPrompts: boolean;
  dynamicPromptMode: DynamicPromptMode;
  width: number;
  height: number;
  durationSec: number;
  generateAudio: boolean;
  audioMode: VideoAudioMode;
  steps: number | null;
  count: number;
  recipe?: VideoRecipe;
  customRecipe?: VideoRecipe;
  ref2vaRecipe?: VideoRecipe;
  ref2vaCustomRecipe?: VideoRecipe;
  remakeRecipe?: VideoRecipe;
  remakePins: string;
  firstFrameFiles: File[];
  lastFrameFiles: File[];
  refImageFiles: File[];
  refVideoFiles: File[];
  refAudioFiles: File[];
  extendVideoFiles: File[];
  extendAnchor: "tail" | "head";
  extendSoft: boolean;
  dubVideoFiles: File[];
  canvasVideoFiles: File[];
  maskFiles: File[];
  denoise: number;
  maskFeather: number;
  maskInvert: boolean;
  facefix: boolean;
  batch: boolean;
}

export interface TelaControls {
  catalog?: RecipeCatalog;
  error: string;
  system: SystemStatusResponse | null;
  refresh: () => void;
  onUseResidentModel?: (model: ResidentModelInfo) => void;
  submitEstimate?: QueueEstimateResponse | null;
  submitEstimateHint?: string | null;
  onSubmit: (
    job: JobProgressSnapshot,
    prompt: string,
    params: StoredJobParams
  ) => void;
}

interface Props extends TelaControls {
  draft: TelaDraft;
  onChange: (next: TelaDraft) => void;
  resolveAssetId: (file: File) => Promise<string>;
  onPrepareRecentRef?: (
    item: RecentReferenceItem,
    file: File
  ) => Promise<File>;
  enhanceAction?: ReactNode;
  ref2vaUploadedMentions: UploadedMentionSource[];
  fl2vaUploadedMentions: UploadedMentionSource[];
  cachedAllMentions: CachedMentionSource[];
  cachedImageMentions: CachedMentionSource[];
  fl2vaMentionHandlers: Fl2vaMentionHandlers;
  onSelectCachedForRef2va: (
    jobId: string,
    artifact: CachedArtifactSummary,
    kind: MentionMediaKind
  ) => Promise<string | null>;
}

const VIDEO_MODES: ReadonlyArray<{
  id: VideoCreationMode;
  label: string;
  badge: string;
  desc: string;
  icon: typeof Film;
}> = [
  {
    id: "t2v",
    label: "文生视频",
    badge: "π-H3 1.5",
    desc: "纯提示词直出音画同步视频",
    icon: Film,
  },
  {
    id: "fl2va",
    label: "首尾帧图生",
    badge: "FL2VA",
    desc: "锁定首帧 / 首尾帧驱动画面与音效",
    icon: ImageIcon,
  },
  {
    id: "ref2va",
    label: "多图与视频参考",
    badge: "Ref2VA",
    desc: "1–8 图 · 1–4 视频 · 1–4 音频参考编辑",
    icon: Clapperboard,
  },
  {
    id: "remake",
    label: "角色换人 / 编辑",
    badge: "Viggle INT4",
    desc: "1 段源视频 + 1–4 角色图，动作与原声直迁",
    icon: UserRoundCheck,
  },
  {
    id: "extend",
    label: "视音频续写",
    badge: "Extend",
    desc: "从已有视频尾部/开头无缝续写画面与立体声",
    icon: FastForward,
  },
  {
    id: "dub",
    label: "无损 AI 配音",
    badge: "Dub",
    desc: "100% 锁定原视频画质，原生合成 32kHz 立体声",
    icon: Volume2,
  },
];

const WAN22_MODES: ReadonlyArray<{
  id: "t2v" | "fl2va";
  label: string;
  badge: string;
  desc: string;
  icon: typeof Film;
}> = [
  {
    id: "t2v",
    label: "文生视频",
    badge: "Wan 2.2 T2V",
    desc: "27B MoE 双专家纯文生 16fps 电影级视频",
    icon: Film,
  },
  {
    id: "fl2va",
    label: "首尾帧图生",
    badge: "Wan 2.2 I2V",
    desc: "锁定首帧（可选尾帧）自然运动驱动",
    icon: ImageIcon,
  },
];

const WAN22_PRESETS: ReadonlyArray<{
  id: Wan22PresetId;
  name: string;
  sub: string;
}> = [
  { id: "lightning4", name: "极速 4 步", sub: "LightX2V · 免 CFG" },
  { id: "lightning8", name: "高质量 8 步", sub: "LightX2V · 细节更稳" },
  { id: "native", name: "原生 CFG 精绘", sub: "无 LoRA · 28 步 · 负向词" },
];

const AUDIO_MODE_OPTIONS: ReadonlyArray<{
  value: VideoAudioMode;
  label: string;
}> = [
  { value: "auto", label: "自动（保留原声）" },
  { value: "forced", label: "强制保留原声" },
  { value: "generate", label: "重配立体声" },
  { value: "none", label: "静音输出" },
];

export function TelaTab({
  draft,
  onChange,
  system,
  refresh,
  onUseResidentModel,
  submitEstimate,
  submitEstimateHint,
  onSubmit,
  catalog,
  error,
  resolveAssetId,
  onPrepareRecentRef,
  enhanceAction,
  ref2vaUploadedMentions,
  fl2vaUploadedMentions,
  cachedAllMentions,
  cachedImageMentions,
  fl2vaMentionHandlers,
  onSelectCachedForRef2va,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const promptRef = useRef<HTMLTextAreaElement>(null);
  const queue = system?.queue;

  const {
    videoEngine,
    wanPreset,
    negativePrompt,
    guidanceScale,
    guidanceScale2,
    telaGuidanceScale,
    videoMode,
    prompt,
    width,
    height,
    durationSec,
    generateAudio,
    audioMode,
    steps,
    count,
    firstFrameFiles,
    lastFrameFiles,
    refImageFiles,
    refVideoFiles,
    refAudioFiles,
    extendVideoFiles,
    extendAnchor,
    extendSoft,
    dubVideoFiles,
    canvasVideoFiles,
    maskFiles,
    denoise,
    maskFeather,
    maskInvert,
    facefix,
    batch,
  } = draft;

  const isWan22 = videoEngine === "wan22";
  const effectiveVideoMode: VideoCreationMode = isWan22
    ? videoMode === "fl2va"
      ? "fl2va"
      : "t2v"
    : videoMode;
  const isRef2va = !isWan22 && effectiveVideoMode === "ref2va";
  const isFl2va = effectiveVideoMode === "fl2va";
  const isRemake = !isWan22 && effectiveVideoMode === "remake";
  const isExtend = !isWan22 && effectiveVideoMode === "extend";
  const isDub = !isWan22 && effectiveVideoMode === "dub";
  const supportsVideoInpaint =
    !isWan22 && (effectiveVideoMode === "t2v" || isRef2va);
  const hasCanvasVideo = supportsVideoInpaint && canvasVideoFiles.length > 0;
  const hasVideoMask = hasCanvasVideo && maskFiles.length > 0;
  const isSingleRefVideo =
    isRef2va && refVideoFiles.length === 1 && refAudioFiles.length === 0;
  const isSingleStandaloneAudio =
    isRef2va && refVideoFiles.length === 0 && refAudioFiles.length === 1;
  const showAudioStrategy = isSingleRefVideo || isSingleStandaloneAudio;

  const fl2vaChoices = (catalog?.choices ?? []).filter(
    (r) => r.decoder !== "dwd"
  );
  const viggleChoices = catalog?.viggle_choices ?? [];
  const activeChoices: VideoRecipe[] = !catalog
    ? []
    : isWan22
      ? (catalog.wan22_choices ?? [])
      : isRemake
        ? viggleChoices
        : isRef2va
          ? (catalog.ref2va_choices ?? [])
          : isFl2va || isExtend || isDub || hasCanvasVideo
            ? fl2vaChoices
            : (catalog.choices ?? []);

  const rawRecipe = isWan22
    ? isFl2va
      ? wanPreset === "lightning8"
        ? catalog?.wan22_i2v_quality
        : wanPreset === "native"
          ? catalog?.wan22_i2v_native
          : catalog?.wan22_i2v_default
      : wanPreset === "lightning8"
        ? catalog?.wan22_t2v_quality
        : wanPreset === "native"
          ? catalog?.wan22_t2v_native
          : catalog?.wan22_t2v_default
    : isRemake
      ? (draft.remakeRecipe ?? catalog?.viggle_swap_default)
      : isRef2va
        ? (draft.ref2vaRecipe ?? catalog?.ref2va_default)
        : (draft.recipe ?? catalog?.default_tela);
  let recipe =
    !isWan22 &&
    rawRecipe &&
    (isFl2va || isExtend || isDub || hasCanvasVideo) &&
    rawRecipe.decoder === "dwd"
      ? (catalog?.quality_tela ?? rawRecipe)
      : rawRecipe;
  if (!isWan22 && recipe && hasCanvasVideo && recipe.spectral === "on") {
    recipe = { ...recipe, spectral: "off" };
  }

  const presets: Array<{ name: string; sub: string; value: VideoRecipe }> = (
    !catalog
      ? []
      : isRemake
        ? [
            ...(catalog.viggle_swap_default
              ? [
                  {
                    name: "角色换人 (Swap)",
                    sub: "6 步 INT4 · 替换视频主角",
                    value: catalog.viggle_swap_default,
                  },
                ]
              : []),
            ...(catalog.viggle_edit_default
              ? [
                  {
                    name: "局部编辑 (Edit)",
                    sub: "6 步 INT4 · 换装/改景",
                    value: catalog.viggle_edit_default,
                  },
                ]
              : []),
          ]
        : isRef2va
          ? [
              ...(catalog.ref2va_default
                ? [
                    {
                      name: "AnyFlow 2.0",
                      sub: "4 步 · INT8 推荐",
                      value: catalog.ref2va_default,
                    },
                  ]
                : []),
              ...(catalog.ref2va_singularity_v3
                ? [
                    {
                      name: "Singularity V3",
                      sub: "4 步 · 电影动感 INT8",
                      value: catalog.ref2va_singularity_v3,
                    },
                  ]
                : []),
              ...(catalog.ref2va_fast
                ? [
                    {
                      name: "轻量极速",
                      sub: "Singularity INT4 · 省44%",
                      value: catalog.ref2va_fast,
                    },
                  ]
                : []),
              ...(catalog.ref2va_pika
                ? [
                    {
                      name: "Pika Flex",
                      sub: "6 步 · 强参考",
                      value: catalog.ref2va_pika,
                    },
                  ]
                : []),
              ...(catalog.ref2va_base25
                ? [
                    {
                      name: "未蒸馏精绘",
                      sub: "25 步 · 原版 CFG",
                      value: catalog.ref2va_base25,
                    },
                  ]
                : []),
            ]
          : isFl2va || isExtend || isDub
            ? [
                ...(catalog.quality_tela
                  ? [
                      {
                        name: "高质量",
                        sub: "π-H3 1.5 · 4步 VAE",
                        value: catalog.quality_tela,
                      },
                    ]
                  : []),
                ...(catalog.quality_int4_tela
                  ? [
                      {
                        name: "INT4 轻量",
                        sub: "AnyFlow 2.0 · 4步 · 11G",
                        value: catalog.quality_int4_tela,
                      },
                    ]
                  : []),
                ...(catalog.anyflow_tela
                  ? [
                      {
                        name: "电影对照",
                        sub: "AnyFlow 2.0 · 4步",
                        value: catalog.anyflow_tela,
                      },
                    ]
                  : []),
                ...(catalog.base25_tela
                  ? [
                      {
                        name: "未蒸馏精绘",
                        sub: "25 步 · 原版 CFG",
                        value: catalog.base25_tela,
                      },
                    ]
                  : []),
              ]
            : [
                ...(catalog.quality_tela
                  ? [
                      {
                        name: "高质量",
                        sub: "π-H3 1.5 · 4步 VAE",
                        value: catalog.quality_tela,
                      },
                    ]
                  : []),
                ...(catalog.balanced_tela
                  ? [
                      {
                        name: "均衡",
                        sub: "π-H3 1.5 · 4步 DWD",
                        value: catalog.balanced_tela,
                      },
                    ]
                  : []),
                ...(catalog.fast_tela
                  ? [
                      {
                        name: "极速",
                        sub: "π-H3 1.5 · 2步",
                        value: catalog.fast_tela,
                      },
                    ]
                  : []),
                ...(catalog.quality_int4_tela
                  ? [
                      {
                        name: "INT4 轻量",
                        sub: "AnyFlow 2.0 · 4步 · 11G",
                        value: catalog.quality_int4_tela,
                      },
                    ]
                  : []),
                ...(catalog.anyflow_tela
                  ? [
                      {
                        name: "电影对照",
                        sub: "AnyFlow 2.0 · 4步",
                        value: catalog.anyflow_tela,
                      },
                    ]
                  : []),
                ...(catalog.base25_tela
                  ? [
                      {
                        name: "未蒸馏精绘",
                        sub: "25 步 · 原版 CFG",
                        value: catalog.base25_tela,
                      },
                    ]
                  : []),
              ]
  );

  const savedCustom = isRemake
    ? undefined
    : isRef2va
      ? draft.ref2vaCustomRecipe
      : draft.customRecipe;
  const custom =
    !isRemake && recipe && !presets.some(({ value }) => matches(value, recipe))
      ? recipe
      : savedCustom;

  const effectiveBatch =
    !isRef2va && !isFl2va && !isRemake && !isExtend && !isDub && batch;
  const prompts = (effectiveBatch ? prompt.split("\n") : [prompt])
    .map((s) => s.trim())
    .filter(Boolean);

  const isTelaBase25 = !isWan22 && recipe?.sampler === "base25";
  const defaultSteps = isWan22
    ? wanPreset === "lightning4"
      ? 4
      : wanPreset === "lightning8"
        ? 8
        : 28
    : recipe?.sampler === "base25"
      ? 25
      : recipe?.sampler === "piflow2"
        ? 2
        : recipe?.sampler === "anyflow6" ||
            recipe?.sampler === "pika6" ||
            recipe?.sampler === "viggle6"
          ? 6
          : 4;
  const wan22Frames = Math.max(
    33,
    Math.min(97, Math.floor((Math.round(durationSec * 16) + 2) / 4) * 4 + 1)
  );
  const totalJobs = effectiveBatch ? prompts.length * count : count;

  const effectiveAudioMode: VideoAudioMode = isWan22
    ? "none"
    : isDub
      ? "generate"
      : isRemake
        ? "auto"
        : showAudioStrategy
          ? audioMode
          : generateAudio
            ? "generate"
            : "none";

  let problem = "";
  if (!catalog || !recipe) {
    problem = error || "正在获取 Tela 配方目录…";
  } else if (!activeChoices.some((r) => matches(r, recipe))) {
    problem = "当前技术组合不可用，请恢复默认组合";
  } else if (isExtend && extendVideoFiles.length !== 1) {
    problem = "视频续写模式请上传 1 段源视频";
  } else if (isDub && dubVideoFiles.length !== 1) {
    problem = "无损 AI 配音模式请上传 1 段需要配音的源视频";
  } else if (supportsVideoInpaint && maskFiles.length > 0 && !hasCanvasVideo) {
    problem = "视频局部重绘遮罩需要先上传底图视频";
  } else if (supportsVideoInpaint && facefix && (!hasCanvasVideo || !hasVideoMask)) {
    problem = "视频 FaceFix 精修需要同时提供底图视频与遮罩图";
  } else if (isRemake && refVideoFiles.length !== 1) {
    problem = "Viggle 角色换人/编辑模式请上传且仅上传 1 段驱动源视频";
  } else if (
    isRemake &&
    (refImageFiles.length < 1 || refImageFiles.length > 4)
  ) {
    problem = "Viggle 角色换人/编辑模式请上传 1～4 张新角色/场景参考图";
  } else if (isFl2va && firstFrameFiles.length === 0) {
    problem = "首尾帧图生模式请先上传首帧图片";
  } else if (
    isRef2va &&
    refImageFiles.length === 0 &&
    refVideoFiles.length === 0 &&
    refAudioFiles.length === 0 &&
    !hasCanvasVideo
  ) {
    problem =
      "多图与视频参考模式请至少上传 1 张参考图片、1 段参考视频或 1 段参考音频";
  } else if (
    prompts.length > 10 ||
    prompts.some((s) => s.length > 16000 || s.includes("\0"))
  ) {
    problem = "每批最多 10 行提示词，每条最多 16000 字，不支持空字符";
  } else {
    problem = noiseProblem(draft, system?.hardware, count, !isWan22);
  }

  function switchVideoEngine(nextEngine: VideoEngineFamily) {
    if (nextEngine === videoEngine) return;
    if (nextEngine === "wan22") {
      const nextMode: VideoCreationMode =
        videoMode === "fl2va" ? "fl2va" : "t2v";
      const isDefaultTelaSize = width === 1280 && height === 768;
      const nextW = isDefaultTelaSize
        ? 832
        : snapToStep(width, 16, 480, 1280);
      const nextH = isDefaultTelaSize
        ? 480
        : snapToStep(height, 16, 480, 1280);
      const nextDur = Math.min(6, Math.max(2, Math.round(durationSec)));
      const nextStrength =
        draft.strength > 0 && draft.strength < 100 ? 100 : draft.strength;
      onChange({
        ...draft,
        videoEngine: "wan22",
        videoMode: nextMode,
        width: nextW,
        height: nextH,
        durationSec: nextDur,
        steps: null,
        strength: nextStrength,
        batch: false,
      });
      return;
    }
    const isDefaultWanSize = width === 832 && height === 480;
    const nextW = isDefaultWanSize
      ? 1280
      : snapToStep(width, 32, 256, 1920);
    const nextH = isDefaultWanSize
      ? 768
      : snapToStep(height, 32, 256, 1920);
    const nextDur = Math.min(15, Math.max(3, Math.round(durationSec)));
    onChange({
      ...draft,
      videoEngine: "tela",
      width: nextW,
      height: nextH,
      durationSec: nextDur,
      steps: null,
    });
  }

  function updateActiveRecipe(nextRecipe: VideoRecipe) {
    if (isRemake) {
      onChange({
        ...draft,
        remakeRecipe: nextRecipe,
        steps: null,
      });
    } else if (isRef2va) {
      onChange({
        ...draft,
        ref2vaRecipe: nextRecipe,
        steps: null,
        ref2vaCustomRecipe: custom,
      });
    } else {
      onChange({
        ...draft,
        recipe: nextRecipe,
        steps: null,
        customRecipe: custom,
      });
    }
  }

  function switchVideoMode(nextMode: VideoCreationMode) {
    if (nextMode === videoMode) return;
    let nextRecipe = draft.recipe;
    if (
      (nextMode === "fl2va" || nextMode === "extend" || nextMode === "dub") &&
      nextRecipe?.decoder === "dwd" &&
      catalog?.quality_tela
    ) {
      nextRecipe = catalog.quality_tela;
    }
    onChange({
      ...draft,
      videoMode: nextMode,
      recipe: nextRecipe,
      steps: null,
      batch: nextMode === "t2v" ? draft.batch : false,
    });
  }

  function handleTabPaste(e: ReactClipboardEvent<HTMLElement>) {
    const pasted = extractClipboardFiles(e.clipboardData, "image/*");
    if (pasted.length === 0) return;
    e.preventDefault();
    void recordRecentReferenceFiles(pasted);
    if (isFl2va) {
      const first = pasted[0];
      if (!first) return;
      if (firstFrameFiles.length === 0) {
        onChange({ ...draft, firstFrameFiles: [first] });
        toast.success("已从剪贴板粘贴首帧图片");
      } else {
        onChange({ ...draft, lastFrameFiles: [first] });
        toast.success("已从剪贴板粘贴尾帧图片");
      }
      return;
    }
    if (isRef2va || isRemake) {
      const limit = isRemake ? 4 : 8;
      if (refImageFiles.length >= limit) {
        toast.warning(`当前模式最多支持 ${limit} 张参考图`);
        return;
      }
      onChange({
        ...draft,
        refImageFiles: [...refImageFiles, ...pasted].slice(0, limit),
      });
      toast.success(`已从剪贴板粘贴 ${pasted.length} 张参考图`);
      return;
    }
    if (videoMode === "t2v") {
      const first = pasted[0];
      if (!first) return;
      const nextRecipe =
        draft.recipe?.decoder === "dwd" && catalog?.quality_tela
          ? catalog.quality_tela
          : draft.recipe;
      onChange({
        ...draft,
        videoMode: "fl2va",
        recipe: nextRecipe,
        firstFrameFiles: [first],
        batch: false,
      });
      toast.success("已从剪贴板粘贴首帧图片并切换至首尾帧图生模式");
    }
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

  async function submit() {
    if (!recipe || busy || problem || !prompts.length) return;
    setBusy(true);
    let submitted = 0;
    try {
      let firstFrameAssetId: string | null = null;
      let lastFrameAssetId: string | null = null;
      const refImageAssetIds: string[] = [];
      const refVideoAssetIds: string[] = [];
      const refAudioAssetIds: string[] = [];
      let extendVideoAssetId: string | null = null;
      let dubVideoAssetId: string | null = null;
      let canvasVideoAssetId: string | null = null;
      let maskAssetId: string | null = null;

      if (isExtend) {
        const srcVid = extendVideoFiles[0];
        if (srcVid) {
          extendVideoAssetId = await resolveAssetId(srcVid);
        }
      } else if (isDub) {
        const srcVid = dubVideoFiles[0];
        if (srcVid) {
          dubVideoAssetId = await resolveAssetId(srcVid);
        }
      } else if (isFl2va) {
        const first = firstFrameFiles[0];
        if (first) {
          firstFrameAssetId = await resolveAssetId(first);
        }
        const last = lastFrameFiles[0];
        if (last) {
          lastFrameAssetId =
            last === first && firstFrameAssetId
              ? firstFrameAssetId
              : await resolveAssetId(last);
        }
      } else if (isRemake) {
        for (const f of refImageFiles.slice(0, 4)) {
          refImageAssetIds.push(await resolveAssetId(f));
        }
        const guideVid = refVideoFiles[0];
        if (guideVid) {
          refVideoAssetIds.push(await resolveAssetId(guideVid));
        }
      } else if (isRef2va) {
        for (const f of refImageFiles.slice(0, 8)) {
          refImageAssetIds.push(await resolveAssetId(f));
        }
        for (const vf of refVideoFiles.slice(0, 4)) {
          refVideoAssetIds.push(await resolveAssetId(vf));
        }
        for (const af of refAudioFiles.slice(0, 4)) {
          refAudioAssetIds.push(await resolveAssetId(af));
        }
      }

      if (supportsVideoInpaint && canvasVideoFiles[0]) {
        canvasVideoAssetId = await resolveAssetId(canvasVideoFiles[0]);
        if (maskFiles[0]) {
          maskAssetId = await resolveAssetId(maskFiles[0]);
        }
      }

      for (const text of prompts) {
        const noise = noiseParams(draft, count);
        const jobs = await submitTelaVideo({
          body: {
            prompt: text,
            mode: effectiveVideoMode,
            recipe,
            width,
            height,
            duration_sec: durationSec,
            generate_audio: !isWan22 && effectiveAudioMode !== "none",
            audio_mode: isWan22 ? "none" : effectiveAudioMode,
            negative_prompt:
              ((isWan22 && wanPreset === "native") ||
                (isTelaBase25 && telaGuidanceScale > 1.0)) &&
              negativePrompt.trim()
                ? negativePrompt.trim()
                : undefined,
            guidance_scale:
              isWan22 && wanPreset === "native"
                ? guidanceScale
                : isTelaBase25
                  ? telaGuidanceScale
                  : null,
            guidance_scale_2:
              isWan22 && wanPreset === "native" ? guidanceScale2 : null,
            first_frame_asset_id: firstFrameAssetId,
            last_frame_asset_id: lastFrameAssetId,
            reference_image_asset_ids: refImageAssetIds,
            reference_video_asset_ids: refVideoAssetIds,
            reference_audio_asset_ids: refAudioAssetIds,
            extend_video_asset_id: extendVideoAssetId,
            extend_anchor: extendAnchor,
            extend_soft: extendSoft,
            dub_video_asset_id: dubVideoAssetId,
            canvas_video_asset_id: canvasVideoAssetId,
            mask_asset_id: maskAssetId,
            denoise: canvasVideoAssetId ? denoise : 1.0,
            mask_feather: maskAssetId ? maskFeather : 8,
            mask_invert: maskAssetId ? maskInvert : false,
            facefix: Boolean(canvasVideoAssetId && maskAssetId && facefix),
            remake_pins:
              isRemake && draft.remakePins.trim()
                ? draft.remakePins.trim()
                : null,
            steps,
            count,
            dynamic_prompts: draft.dynamicPrompts,
            dynamic_prompt_mode: draft.dynamicPromptMode,
            ...noise,
          },
        }).json();
        for (const job of jobs) {
          submitted++;
          onSubmit(job, job.prompt_preview || text, {
            tab: "tela",
            video_mode: effectiveVideoMode,
            audio_mode: isWan22 ? "none" : effectiveAudioMode,
            tela_recipe: recipe,
            width,
            height,
            duration_sec: durationSec,
            steps: job.total_steps,
            generate_audio: !isWan22 && effectiveAudioMode !== "none",
            negative_prompt:
              ((isWan22 && wanPreset === "native") ||
                (isTelaBase25 && telaGuidanceScale > 1.0)) &&
              negativePrompt.trim()
                ? negativePrompt.trim()
                : undefined,
            guidance_scale:
              isWan22 && wanPreset === "native"
                ? guidanceScale
                : isTelaBase25
                  ? telaGuidanceScale
                  : undefined,
            guidance_scale_2:
              isWan22 && wanPreset === "native" ? guidanceScale2 : undefined,
            ref_count: refImageAssetIds.length,
            ref_video_count: refVideoAssetIds.length,
            ref_audio_count: refAudioAssetIds.length,
            has_first_frame: firstFrameAssetId !== null,
            has_last_frame: lastFrameAssetId !== null,
            has_canvas: canvasVideoAssetId !== null,
            has_mask: maskAssetId !== null,
            denoise: canvasVideoAssetId ? denoise : undefined,
            facefix: Boolean(canvasVideoAssetId && maskAssetId && facefix),
            extend_anchor: isExtend ? extendAnchor : undefined,
            remake_pins:
              isRemake && draft.remakePins.trim()
                ? draft.remakePins.trim()
                : undefined,
            ...readNoise(job.params_summary),
            ...readDynamicPrompt(job.params_summary),
            quality_preset: inferVideoQualityPreset(width, height),
          });
        }
      }
      toast.success(`已提交 ${submitted} 条视频任务，可继续输入新提示词`);
    } catch (e) {
      if (submitted) {
        const donePrompts = Math.floor(submitted / count);
        if (donePrompts > 0 && donePrompts < prompts.length) {
          onChange({ ...draft, prompt: prompts.slice(donePrompts).join("\n") });
        }
      }
      toast.error(
        submitted ? `已提交 ${submitted} 条，后续提交停止` : "提交视频失败",
        {
          description: e instanceof Error ? e.message : "请核对任务列表",
        }
      );
    } finally {
      setBusy(false);
    }
  }

  async function unload(mode: "vram" | "full" = "vram") {
    setBusy(true);
    try {
      const result = await releaseTelaSession({ body: { mode } }).json();
      toast.success(result.message);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "释放失败");
    } finally {
      refresh();
      setBusy(false);
    }
  }

  return (
    <TabsContent value="tela" onPaste={handleTabPaste}>
      <fieldset
        disabled={busy}
        className="grid min-w-0 items-start gap-5 lg:grid-cols-[minmax(0,1.22fr)_minmax(320px,0.78fr)]"
      >
        {/* 左侧：视频引擎家族、创作模式、参考素材、配方档位与提示词 */}
        <div className="min-w-0 space-y-4">
          {/* 顶层视频引擎切换：MiniMax H3 (Tela 原生) vs Wan 2.2 A14B (Diffusers 4-bit) */}
          <div
            className="grid gap-2 sm:grid-cols-2"
            role="radiogroup"
            aria-label="视频模型引擎"
          >
            <button
              type="button"
              role="radio"
              aria-checked={!isWan22}
              onClick={() => switchVideoEngine("tela")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-2.5 text-left transition-colors ${
                !isWan22
                  ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-1.5">
                <span className="flex items-center gap-1.5 text-xs font-semibold sm:text-sm">
                  <Film className="size-3.5 shrink-0 text-primary" />
                  MiniMax H3
                </span>
                <span className="rounded bg-primary/12 px-1.5 py-0.5 text-[10px] font-medium text-primary">
                  Tela 原生 · 24fps 音画同步
                </span>
              </div>
              <span className="text-[11px] leading-snug text-muted-foreground">
                文生 / 首尾帧 / 多参考 / Viggle 换人 / 续写 / 无损配音 · 热停泊秒切
              </span>
            </button>

            <button
              type="button"
              role="radio"
              aria-checked={isWan22}
              onClick={() => switchVideoEngine("wan22")}
              className={`flex flex-col items-start gap-1 rounded-xl border p-2.5 text-left transition-colors ${
                isWan22
                  ? "border-indigo-500 bg-indigo-500/10 ring-1 ring-indigo-500/35"
                  : "border-border bg-muted/20 hover:bg-muted/40"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-1.5">
                <span className="flex items-center gap-1.5 text-xs font-semibold sm:text-sm">
                  <Sparkles className="size-3.5 shrink-0 text-indigo-500" />
                  Wan 2.2 A14B
                </span>
                <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 text-[10px] font-medium text-indigo-700 dark:text-indigo-300">
                  Diffusers 4-bit · 免 Token
                </span>
              </div>
              <span className="text-[11px] leading-snug text-muted-foreground">
                阿里 27B MoE 双专家 · LightX2V 4/8步加速 + 原生 CFG · 16fps 无声直出
              </span>
            </button>
          </div>

          {/* 视频创作模式切换 */}
          {isWan22 ? (
            <div
              className="grid gap-2 sm:grid-cols-2"
              role="radiogroup"
              aria-label="Wan 2.2 创作模式"
            >
              {WAN22_MODES.map(({ id, label, badge, desc, icon: Icon }) => {
                const active = effectiveVideoMode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => switchVideoMode(id)}
                    className={`flex flex-col items-start gap-1 rounded-xl border p-2.5 text-left transition-colors ${
                      active
                        ? "border-indigo-500 bg-indigo-500/8 ring-1 ring-indigo-500/30"
                        : "border-border bg-muted/20 hover:bg-muted/40"
                    }`}
                  >
                    <div className="flex w-full items-center justify-between gap-1.5">
                      <span className="flex items-center gap-1.5 text-xs font-semibold sm:text-sm">
                        <Icon className="size-3.5 shrink-0 text-indigo-500" />
                        {label}
                      </span>
                      <span className="rounded bg-indigo-500/12 px-1.5 py-0.5 text-[10px] font-medium text-indigo-700 dark:text-indigo-300">
                        {badge}
                      </span>
                    </div>
                    <span className="text-[11px] leading-snug text-muted-foreground">
                      {desc}
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div
              className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3"
              role="radiogroup"
              aria-label="视频创作模式"
            >
              {VIDEO_MODES.map(({ id, label, badge, desc, icon: Icon }) => {
                const active = videoMode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => switchVideoMode(id)}
                    className={`flex flex-col items-start gap-1 rounded-xl border p-2.5 text-left transition-colors ${
                      active
                        ? "border-primary bg-primary/8 ring-1 ring-primary/30"
                        : "border-border bg-muted/20 hover:bg-muted/40"
                    }`}
                  >
                    <div className="flex w-full items-center justify-between gap-1.5">
                      <span className="flex items-center gap-1.5 text-xs font-semibold sm:text-sm">
                        <Icon className="size-3.5 shrink-0 text-primary" />
                        {label}
                      </span>
                      <span className="rounded bg-primary/12 px-1.5 py-0.5 text-[10px] font-medium text-primary">
                        {badge}
                      </span>
                    </div>
                    <span className="text-[11px] leading-snug text-muted-foreground">
                      {desc}
                    </span>
                  </button>
                );
              })}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-muted-foreground">
              <span
                className={`rounded-md px-2 py-0.5 font-medium ${
                  isWan22
                    ? "bg-indigo-500/12 text-indigo-700 dark:text-indigo-300"
                    : "bg-primary/10 text-primary"
                }`}
              >
                {isWan22
                  ? `Wan 2.2 ${isFl2va ? "I2V" : "T2V"} A14B · ${
                      wanPreset === "lightning4"
                        ? "LightX2V 4步"
                        : wanPreset === "lightning8"
                          ? "LightX2V 8步"
                          : "原生 CFG"
                    }`
                  : recipe && catalog
                    ? `${catalog.labels?.[recipe.sampler] ?? recipe.sampler} · ${catalog.labels?.[recipe.decoder] ?? recipe.decoder}`
                    : "π-H3 1.5"}
              </span>
              <span>
                {isWan22
                  ? `${durationSec} 秒 · 16 fps (${wan22Frames} 帧) · 无声直出`
                  : `${durationSec} 秒 · 24 fps · ${
                      effectiveAudioMode === "none"
                        ? "静音"
                        : effectiveAudioMode === "forced"
                          ? "保留原声"
                          : effectiveAudioMode === "auto" && isSingleRefVideo
                            ? "自动保留原声"
                            : "立体声"
                    }`}
              </span>
            </div>
            {effectiveVideoMode === "t2v" && (
              <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground select-none">
                <input
                  type="checkbox"
                  checked={batch}
                  onChange={(e) =>
                    onChange({ ...draft, batch: e.target.checked })
                  }
                />
                <span>每行生成一条</span>
              </label>
            )}
          </div>

          {/* 视频无缝续写上传区 (Extend) */}
          {isExtend && (
            <div className="space-y-2.5 rounded-xl border bg-muted/20 p-3">
              <FileDropZone
                label="待续写源视频（必填 · 1 段）"
                hint="原生 --extend，承接画面运动与立体声音轨"
                accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
                required
                files={extendVideoFiles.slice(0, 1)}
                onChange={(files) =>
                  onChange({ ...draft, extendVideoFiles: files.slice(0, 1) })
                }
              />
              <div className="grid gap-2 sm:grid-cols-2">
                <div className="flex items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-2.5 py-2">
                  <span className="text-xs font-medium">续写衔接方向</span>
                  <div className="flex items-center gap-1">
                    <Button
                      type="button"
                      size="xs"
                      variant={extendAnchor === "tail" ? "default" : "outline"}
                      onClick={() =>
                        onChange({ ...draft, extendAnchor: "tail" })
                      }
                    >
                      尾部向后 (tail)
                    </Button>
                    <Button
                      type="button"
                      size="xs"
                      variant={extendAnchor === "head" ? "default" : "outline"}
                      onClick={() =>
                        onChange({ ...draft, extendAnchor: "head" })
                      }
                    >
                      开头向前 (head)
                    </Button>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-2.5 py-2">
                  <div className="min-w-0">
                    <span className="text-xs font-medium">柔和边界过渡 (:soft)</span>
                    <p className="text-[10px] text-muted-foreground">
                      减少接缝硬切感，衔接更丝滑
                    </p>
                  </div>
                  <Switch
                    size="sm"
                    aria-label="柔和边界过渡"
                    checked={extendSoft}
                    onCheckedChange={(checked) =>
                      onChange({ ...draft, extendSoft: checked })
                    }
                  />
                </div>
              </div>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                原生 Tela <code className="font-mono">--extend</code>：自动继承源视频纵横比，在隐空间锚定源视频尾部/开头潜变量无缝续写新镜头与连贯音效。
              </p>
            </div>
          )}

          {/* 无损视频 AI 配音上传区 (Dub) */}
          {isDub && (
            <div className="space-y-2.5 rounded-xl border bg-muted/20 p-3">
              <FileDropZone
                label="待配音源视频（必填 · 1 段）"
                hint="原生 --dub，100% 锁定原视频画质"
                accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
                required
                files={dubVideoFiles.slice(0, 1)}
                onChange={(files) =>
                  onChange({ ...draft, dubVideoFiles: files.slice(0, 1) })
                }
              />
              <div className="flex items-start gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-2 text-[11px] text-amber-900 dark:text-amber-200">
                <Info className="mt-0.5 size-3.5 shrink-0" />
                <span>
                  原生 Tela <code className="font-mono">--dub</code> 会跳过视频 VAE 解码并通过{" "}
                  <code className="font-mono">-c:v copy</code> 无损保留原视频每一帧画质，仅依据下方提示词生成同步 32kHz 立体声环境音、音效、配乐或对白。
                </span>
              </div>
            </div>
          )}

          {/* 首尾帧图生上传区 */}
          {isFl2va && (
            <div className="space-y-2.5 rounded-xl border bg-muted/20 p-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <FileDropZone
                  label="首帧图片"
                  hint="必填 · 锁定开场画面"
                  accept="image/*"
                  required
                  files={firstFrameFiles}
                  onChange={(files) => {
                    if (files.length > 0) {
                      void recordRecentReferenceFiles(files);
                    }
                    onChange({ ...draft, firstFrameFiles: files });
                  }}
                />
                <FileDropZone
                  label="尾帧图片（可选）"
                  hint="锁定结尾过渡"
                  accept="image/*"
                  files={lastFrameFiles}
                  onChange={(files) => {
                    if (files.length > 0) {
                      void recordRecentReferenceFiles(files);
                    }
                    onChange({ ...draft, lastFrameFiles: files });
                  }}
                />
              </div>
              <RecentReferencesBar
                hint="点击设为首帧，悬停循环图标设为首尾同图"
                onPick={async (item, rawFile) => {
                  const file = onPrepareRecentRef
                    ? await onPrepareRecentRef(item, rawFile)
                    : rawFile;
                  onChange({ ...draft, firstFrameFiles: [file] });
                  toast.success(`已填入首帧：${item.name}`);
                }}
                onPickLoopPair={async (item, rawFile) => {
                  const file = onPrepareRecentRef
                    ? await onPrepareRecentRef(item, rawFile)
                    : rawFile;
                  onChange({
                    ...draft,
                    firstFrameFiles: [file],
                    lastFrameFiles: [file],
                  });
                  toast.success(`已设为首尾同图无缝循环：${item.name}`);
                }}
              />
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <span>
                  {isWan22
                    ? "Wan 2.2 I2V A14B（SDNQ 4-bit · 23.55 GiB）：锁定首帧（可选尾帧），原生 16fps 无声高清直出，同模型连跑零重载。"
                    : "复用 FL2VA INT8 + π-H3 1.5 4 步（Video VAE），首次使用会自动补齐 2.62 GiB Video VAE 编码器。"}
                </span>
                {firstFrameFiles.length === 1 && lastFrameFiles.length === 0 && (
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    className="h-6 gap-1 text-[11px]"
                    onClick={() =>
                      onChange({
                        ...draft,
                        lastFrameFiles: [...firstFrameFiles],
                      })
                    }
                  >
                    <Repeat2 className="size-3" />
                    首尾同图（无缝循环）
                  </Button>
                )}
              </div>
            </div>
          )}

          {/* Viggle Remake 驱动视频 + 角色参考图上传区 */}
          {isRemake && (
            <div className="space-y-2.5 rounded-xl border bg-muted/20 p-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <FileDropZone
                  label="驱动源视频（必填 · 1 段）"
                  hint="保留动作轨迹、镜头与原声"
                  accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
                  required
                  files={refVideoFiles.slice(0, 1)}
                  onChange={(files) =>
                    onChange({ ...draft, refVideoFiles: files.slice(0, 1) })
                  }
                />
                <FileDropZone
                  label="新角色 / 场景参考图（1～4 张）"
                  hint="支持 <Picture 1..4>"
                  accept="image/*"
                  multiple
                  maxFiles={4}
                  tagPrefix="Picture"
                  onInsertTag={insertPromptTag}
                  files={refImageFiles.slice(0, 4)}
                  onChange={(files) => {
                    const sliced = files.slice(0, 4);
                    if (sliced.length > refImageFiles.length) {
                      void recordRecentReferenceFiles(
                        sliced.slice(refImageFiles.length)
                      );
                    }
                    onChange({ ...draft, refImageFiles: sliced });
                  }}
                />
              </div>
              <RecentReferencesBar
                hint="点击追加为新角色参考图 <Picture N>"
                onPick={async (item, rawFile) => {
                  if (refImageFiles.length >= 4) {
                    toast.warning("Viggle Remake 最多支持 4 张参考图");
                    return;
                  }
                  const file = onPrepareRecentRef
                    ? await onPrepareRecentRef(item, rawFile)
                    : rawFile;
                  onChange({
                    ...draft,
                    refImageFiles: [...refImageFiles, file].slice(0, 4),
                  });
                  toast.success(
                    `已填入最近参考图作为 <Picture ${refImageFiles.length + 1}>`
                  );
                }}
              />
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <label
                  htmlFor="viggle-remake-pins"
                  className="shrink-0 text-[11px] font-medium text-muted-foreground"
                >
                  锚点帧 (pins，可选)：
                </label>
                <input
                  id="viggle-remake-pins"
                  type="text"
                  value={draft.remakePins}
                  onChange={(e) =>
                    onChange({ ...draft, remakePins: e.target.value })
                  }
                  placeholder="留空自动锚点，或填 0 / 12,190 / none"
                  className="h-7 min-w-[200px] flex-1 rounded-md border border-input bg-background px-2 font-mono text-[11px] focus:ring-1 focus:ring-primary focus:outline-none"
                />
              </div>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                原生 Viggle-Remake-INT4（10.96 GiB · 6 步 W4A8）：自动跟随源视频比例与时长（0.38 MP 去噪），自动保留源视频原声；完成后可对成片点「SeedVR2 2×」一键超分提清。
              </p>
            </div>
          )}

          {/* Ref2VA 多图 + 参考视频 + 参考音频上传区 */}
          {isRef2va && (
            <div className="space-y-2.5 rounded-xl border bg-muted/20 p-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <FileDropZone
                  label="参考图片（主体 / 场景）"
                  hint="最多 8 张 · <Picture 1..8>"
                  accept="image/*"
                  multiple
                  maxFiles={8}
                  tagPrefix="Picture"
                  onInsertTag={insertPromptTag}
                  files={refImageFiles}
                  onChange={(files) => {
                    if (files.length > refImageFiles.length) {
                      void recordRecentReferenceFiles(
                        files.slice(refImageFiles.length)
                      );
                    }
                    onChange({ ...draft, refImageFiles: files });
                  }}
                />
                <FileDropZone
                  label="参考视频（动作 / 重拍）"
                  hint="最多 4 段 · <Video 1..4>"
                  accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
                  multiple
                  maxFiles={4}
                  tagPrefix="Video"
                  onInsertTag={insertPromptTag}
                  files={refVideoFiles}
                  onChange={(files) =>
                    onChange({ ...draft, refVideoFiles: files })
                  }
                />
              </div>
              <FileDropZone
                label="参考音频（角色音色 / 克隆配音，可选）"
                hint="最多 4 段 · <Audio 1..4>"
                accept="audio/wav,audio/mpeg,audio/mp4,audio/ogg,audio/flac,.wav,.mp3,.m4a,.ogg,.flac"
                multiple
                maxFiles={4}
                tagPrefix="Audio"
                onInsertTag={insertPromptTag}
                files={refAudioFiles}
                onChange={(files) =>
                  onChange({ ...draft, refAudioFiles: files })
                }
              />
              <RecentReferencesBar
                hint="点击追加为下一张 <Picture N>"
                onPick={async (item, rawFile) => {
                  if (refImageFiles.length >= 8) {
                    toast.warning("Ref2VA 最多支持 8 张参考图片");
                    return;
                  }
                  const file = onPrepareRecentRef
                    ? await onPrepareRecentRef(item, rawFile)
                    : rawFile;
                  onChange({
                    ...draft,
                    refImageFiles: [...refImageFiles, file].slice(0, 8),
                  });
                  toast.success(
                    `已填入最近参考图作为 <Picture ${refImageFiles.length + 1}>`
                  );
                }}
              />
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                点击素材上的{" "}
                <code className="font-mono text-primary">&lt;Picture N&gt;</code>{" "}
                /{" "}
                <code className="font-mono text-primary">&lt;Video K&gt;</code>{" "}
                /{" "}
                <code className="font-mono text-primary">&lt;Audio M&gt;</code>{" "}
                可快速插入提示词（例如：&lt;Picture 1&gt; 用 &lt;Audio 1&gt; 的声音对话，并沿用 &lt;Video 1&gt; 的运镜）。视频与音频均自动按 24fps / 32kHz、≤15s 安全解码。
              </p>
            </div>
          )}

          {catalog && recipe && isWan22 && (
            <div className="space-y-2.5 rounded-xl border border-indigo-500/30 bg-indigo-500/5 p-3">
              <div
                className="flex flex-wrap items-center gap-1.5"
                role="group"
                aria-label="Wan 2.2 采样加速档位"
              >
                {WAN22_PRESETS.map(({ id, name, sub }) => {
                  const active = wanPreset === id;
                  return (
                    <Button
                      key={id}
                      type="button"
                      size="sm"
                      variant={active ? "default" : "outline"}
                      aria-pressed={active}
                      onClick={() =>
                        onChange({
                          ...draft,
                          wanPreset: id,
                          steps: null,
                        })
                      }
                      className="h-8 gap-1.5 text-xs"
                    >
                      <span>{name}</span>
                      <span
                        className={
                          active
                            ? "text-[10px] opacity-85"
                            : "text-[10px] text-muted-foreground"
                        }
                      >
                        {sub}
                      </span>
                    </Button>
                  );
                })}
              </div>
              <p className="text-[11px] text-muted-foreground">
                {wanPreset === "native"
                  ? "原生非蒸馏模式（卸载 LoRA · 双阶段 CFG 引导，默认 28 步，支持负向提示词），与 LightX2V 之间支持 0 秒原地切换 LoRA。"
                  : "默认挂载 lightx2v/Wan2.2-Lightning 高/低噪双专家 LoRA（4/8 步免 CFG），在 NVIDIA L4 22.5G 显存上采用 CPU Offload + VAE Tiling 安全运行。"}
              </p>

              {wanPreset === "native" && (
                <div className="space-y-2.5 rounded-lg border border-border/80 bg-background/85 p-2.5">
                  <div className="space-y-1">
                    <label
                      htmlFor="wan22-negative-prompt"
                      className="text-[11px] font-medium text-muted-foreground"
                    >
                      负向提示词（Negative Prompt，可选）
                    </label>
                    <textarea
                      id="wan22-negative-prompt"
                      rows={2}
                      value={negativePrompt}
                      onChange={(e) =>
                        onChange({ ...draft, negativePrompt: e.target.value })
                      }
                      placeholder="例如：blurry, low quality, distorted hands, static, watermark, oversaturated…"
                      className="w-full rounded-md border border-input bg-background px-2.5 py-1.5 text-xs focus:ring-1 focus:ring-primary focus:outline-none"
                    />
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <ParameterSlider
                      label="高噪阶段 CFG (guidance_scale)"
                      value={guidanceScale}
                      min={1.0}
                      max={10.0}
                      step={0.5}
                      onChange={(v) =>
                        onChange({
                          ...draft,
                          guidanceScale: Number(v.toFixed(1)),
                        })
                      }
                    />
                    <ParameterSlider
                      label="低噪阶段 CFG (guidance_scale_2)"
                      value={guidanceScale2}
                      min={1.0}
                      max={10.0}
                      step={0.5}
                      onChange={(v) =>
                        onChange({
                          ...draft,
                          guidanceScale2: Number(v.toFixed(1)),
                        })
                      }
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {catalog && recipe && !isWan22 && (
            <div className="space-y-2 rounded-xl border bg-muted/20 p-3">
              <div
                className="flex flex-wrap items-center gap-1.5"
                role="group"
                aria-label="视频生成档位"
              >
                {presets.map(({ name, sub, value }) => {
                  const active = matches(value, recipe);
                  return (
                    <Button
                      key={name}
                      type="button"
                      size="sm"
                      variant={active ? "default" : "outline"}
                      aria-pressed={active}
                      onClick={() => updateActiveRecipe(value)}
                      className="h-8 gap-1.5 text-xs"
                    >
                      <span>{name}</span>
                      <span
                        className={
                          active
                            ? "text-[10px] opacity-85"
                            : "text-[10px] text-muted-foreground"
                        }
                      >
                        {sub}
                      </span>
                    </Button>
                  );
                })}
                {custom && (
                  <Button
                    type="button"
                    size="sm"
                    variant={matches(custom, recipe) ? "default" : "outline"}
                    aria-pressed={matches(custom, recipe)}
                    onClick={() => updateActiveRecipe(custom)}
                    className="h-8 text-xs"
                  >
                    我的组合
                  </Button>
                )}
                {videoMode === "t2v" && catalog.fast_tela && (
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      onChange({
                        ...draft,
                        recipe: catalog.fast_tela,
                        width: 832,
                        height: 480,
                        durationSec: 3,
                        generateAudio: false,
                        audioMode: "none",
                        steps: null,
                      });
                      toast.success("已切换 2 步 DWD 草图快筛（832×480 · 3s 静音）", {
                        description: "确认运镜构图满意后，可在作品卡片一键同 Seed「720p 精拍」",
                      });
                    }}
                    title="2 步 DWD · 480p · 3 秒静音极速验证构图与运镜，满意后再同 Seed 升 720p 4 步 VAE"
                    className="ml-auto h-8 gap-1 border-amber-500/40 bg-amber-500/10 text-xs text-amber-800 hover:bg-amber-500/20 dark:text-amber-300"
                  >
                    <Zap className="size-3.5" />
                    <span>草图快筛 (2步)</span>
                  </Button>
                )}
              </div>
              <p className="text-[11px] text-muted-foreground">
                {isRemake
                  ? "Swap 用于整体替换视频中的人物/角色；Edit 用于保留人物动作仅修改服饰、道具或环境。可在顶部「权重预下载」提前拉取 Viggle Remake INT4。"
                  : isTelaBase25
                    ? "未蒸馏原版 MiniMax-H3（lora=none · Euler 25 步 · shift=6/3 · 零新增下载）：复用现有 19.5 GiB INT8 / 11 GiB INT4 主干直出最高物理一致性与细节上限。"
                    : isRef2va
                      ? "Ref2VA 与文生视频共享 32B W4A8 编码器与 VAE；在顶部「权重预下载」弹窗中可提前拉取 Ref2VA / Singularity V3 权重包。"
                      : recipe.decoder === "dwd"
                        ? "DWD 免视频 VAE 直出速度极快，偶尔可能出现额外人声或背景配乐；追求最佳音画质量推荐「高质量 · VAE FP16」。"
                        : "同配方变更分辨率或时长无需重新装载权重，直接热复用驻留引擎。"}
              </p>

              {isTelaBase25 && (
                <div className="space-y-2.5 rounded-lg border border-border/80 bg-background/85 p-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="text-[11px] font-medium text-foreground">
                      未蒸馏 CFG 引导与负向提示词
                    </span>
                    <div className="flex flex-wrap items-center gap-1">
                      {(
                        [
                          { val: 1.0, label: "1.0 裸跑 (1×)" },
                          { val: 2.5, label: "2.5 轻 CFG" },
                          { val: 4.5, label: "4.5 官方精绘 (2×)" },
                        ] as const
                      ).map((opt) => (
                        <Button
                          key={opt.val}
                          type="button"
                          size="xs"
                          variant={
                            Math.abs(telaGuidanceScale - opt.val) < 0.05
                              ? "default"
                              : "outline"
                          }
                          onClick={() =>
                            onChange({ ...draft, telaGuidanceScale: opt.val })
                          }
                          className="h-6 px-2 text-[10px]"
                        >
                          {opt.label}
                        </Button>
                      ))}
                    </div>
                  </div>
                  <ParameterSlider
                    label="CFG 引导强度 (guidance_scale)"
                    value={telaGuidanceScale}
                    min={1.0}
                    max={10.0}
                    step={0.5}
                    hint={
                      telaGuidanceScale > 1.0
                        ? "双路 CFG（2× DiT 计算，配合下方负向提示词）"
                        : "单路裸跑（1× 计算，无须负向提示词）"
                    }
                    onChange={(v) =>
                      onChange({
                        ...draft,
                        telaGuidanceScale: Number(v.toFixed(1)),
                      })
                    }
                  />
                  <div className="space-y-1">
                    <label
                      htmlFor="tela-base25-negative-prompt"
                      className="text-[11px] font-medium text-muted-foreground"
                    >
                      负向提示词（Negative Prompt，CFG &gt; 1.0 时生效）
                    </label>
                    <textarea
                      id="tela-base25-negative-prompt"
                      rows={2}
                      value={negativePrompt}
                      disabled={telaGuidanceScale <= 1.0}
                      onChange={(e) =>
                        onChange({ ...draft, negativePrompt: e.target.value })
                      }
                      placeholder={
                        telaGuidanceScale > 1.0
                          ? "例如：blurry, deformed, low quality, jitter, artifacts…"
                          : "当前 CFG = 1.0（单路裸跑）；将上方 CFG 调至 > 1.0 后可输入负向提示词…"
                      }
                      className="w-full rounded-md border border-input bg-background px-2.5 py-1.5 text-xs focus:ring-1 focus:ring-primary focus:outline-none disabled:cursor-not-allowed disabled:opacity-55"
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {isRef2va || isRemake ? (
            <PromptMentionTextarea
              id="tela-video-prompt-ref2va"
              label={
                isRemake
                  ? "换人 / 场景编辑描述（可引用 <Picture 1..4> 描述替换后的角色服饰与氛围）"
                  : "参考编排提示词（输入 @ 引用素材或历史作品，支持 <Picture 1..8>、<Video 1..4>、<Audio 1..4>）"
              }
              value={prompt}
              onChange={(next) => onChange({ ...draft, prompt: next })}
              placeholder={
                isRemake
                  ? "例如：将源视频中的主角替换为 <Picture 1> 的黄金迦楼罗战士，自然融入原场景光影与镜头运动…"
                  : "例如：将 <Video 1> 中的主角替换为 <Picture 1> 的人物，保持原本的运镜轨迹、光影与现场声…（输入 @ 可快速引用历史作品）"
              }
              rows={6}
              headerAction={enhanceAction}
              textareaRef={promptRef}
              uploadedItems={ref2vaUploadedMentions}
              cachedItems={cachedAllMentions}
              onSelectCached={onSelectCachedForRef2va}
              enableTagHighlight
            />
          ) : (
            <PromptMentionTextarea
              id="tela-video-prompt"
              label={
                isFl2va
                  ? "画面动作、镜头演变与音效描述（输入 @ 可引用历史图设为首尾帧或转多参考）"
                  : "画面、镜头与声音描述（输入 @ 可引用历史图设为首尾帧或转多参考）"
              }
              value={prompt}
              onChange={(next) => onChange({ ...draft, prompt: next })}
              placeholder={
                isFl2va
                  ? "描述从首帧开始的动作发展、镜头推进与环境声（如有尾帧可描述自然过渡过程）…"
                  : effectiveBatch
                    ? "每行描述一个视频场景（最多 10 行），按顺序排队生成…"
                    : "描述画面主体、动作节奏、运镜方式、光影氛围与立体声音效；输入 @ 可引用历史图…"
              }
              rows={6}
              headerAction={enhanceAction}
              textareaRef={promptRef}
              uploadedItems={fl2vaUploadedMentions}
              cachedItems={cachedImageMentions}
              onSelectCached={async () => null}
              enableTagHighlight={false}
              fl2vaHandlers={fl2vaMentionHandlers}
            />
          )}

          <DynamicPromptBar
            prompt={draft.prompt}
            enabled={draft.dynamicPrompts}
            mode={draft.dynamicPromptMode}
            batchCount={totalJobs}
            unitLabel="条"
            onEnabledChange={(enabled) =>
              onChange({ ...draft, dynamicPrompts: enabled })
            }
            onModeChange={(nextMode) =>
              onChange({ ...draft, dynamicPromptMode: nextMode })
            }
          />

          {/* 视频局部重绘 / FaceFix（可选 · 开放给 t2v / ref2va） */}
          {supportsVideoInpaint && (
            <details className="rounded-xl border bg-muted/20 p-3 text-xs">
              <summary className="flex cursor-pointer items-center justify-between gap-2 font-medium select-none">
                <span className="flex items-center gap-1.5">
                  <Paintbrush className="size-3.5 text-primary" />
                  <span>高级：视频局部重绘 / FaceFix（可选）</span>
                </span>
                {hasCanvasVideo && (
                  <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-medium text-rose-700 dark:text-rose-300">
                    {hasVideoMask
                      ? facefix
                        ? "遮罩重绘 + FaceFix"
                        : "遮罩局部重绘"
                      : `视频重绘 · 去噪 ${denoise.toFixed(2)}`}
                  </span>
                )}
              </summary>
              <div className="mt-3 space-y-2.5">
                <div className="grid gap-3 sm:grid-cols-2">
                  <FileDropZone
                    label="底图视频 Canvas（可选 · 1 段）"
                    hint="原视频像素锁定"
                    accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
                    files={canvasVideoFiles.slice(0, 1)}
                    onChange={(files) =>
                      onChange({
                        ...draft,
                        canvasVideoFiles: files.slice(0, 1),
                        maskFiles: files.length > 0 ? draft.maskFiles : [],
                        facefix: files.length > 0 ? draft.facefix : false,
                      })
                    }
                  />
                  <FileDropZone
                    label="黑白遮罩图 Mask（可选 · 白重绘/黑保留）"
                    hint="支持 Ctrl+V 粘贴"
                    accept="image/*"
                    files={maskFiles.slice(0, 1)}
                    onChange={(files) =>
                      onChange({
                        ...draft,
                        maskFiles: files.slice(0, 1),
                        facefix: files.length > 0 ? draft.facefix : false,
                      })
                    }
                  />
                </div>
                {hasCanvasVideo && (
                  <div className="space-y-2 rounded-lg border border-border/80 bg-background/80 p-2.5">
                    <ParameterSlider
                      label="去噪重绘强度 (denoise)"
                      value={denoise}
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      onChange={(v) =>
                        onChange({ ...draft, denoise: Number(v.toFixed(2)) })
                      }
                    />
                    {hasVideoMask && (
                      <>
                        <ParameterSlider
                          label="遮罩羽化半径 (feather)"
                          value={maskFeather}
                          min={0}
                          max={64}
                          step={2}
                          snapStep
                          unit="px"
                          onChange={(v) =>
                            onChange({ ...draft, maskFeather: Math.round(v) })
                          }
                        />
                        <div className="grid gap-2 sm:grid-cols-2">
                          <div className="flex items-center justify-between gap-2 rounded-lg border border-border/70 bg-muted/20 px-2.5 py-1.5">
                            <span className="text-[11px] font-medium">
                              反转遮罩 (:invert)
                            </span>
                            <Switch
                              size="sm"
                              aria-label="反转视频遮罩"
                              checked={maskInvert}
                              onCheckedChange={(checked) =>
                                onChange({ ...draft, maskInvert: checked })
                              }
                            />
                          </div>
                          <div className="flex items-center justify-between gap-2 rounded-lg border border-border/70 bg-muted/20 px-2.5 py-1.5">
                            <span className="text-[11px] font-medium">
                              FaceFix 人脸精修
                            </span>
                            <Switch
                              size="sm"
                              aria-label="开启视频 FaceFix"
                              checked={facefix}
                              onCheckedChange={(checked) =>
                                onChange({ ...draft, facefix: checked })
                              }
                            />
                          </div>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </div>
            </details>
          )}

          {catalog && recipe && !isWan22 && (
            <details className="rounded-xl border bg-muted/20 p-3 text-xs">
              <summary className="cursor-pointer font-medium">
                自定义技术组合 · {catalog.labels?.[recipe.model] ?? recipe.model} ·{" "}
                {catalog.labels?.[recipe.sampler] ?? recipe.sampler} ·{" "}
                {catalog.labels?.[recipe.attention] ?? recipe.attention} ·{" "}
                {catalog.labels?.[recipe.decoder] ?? recipe.decoder}
              </summary>
              <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
                <StageSelectors
                  catalog={catalog}
                  recipe={recipe}
                  choicesOverride={activeChoices}
                  onChange={(r) => updateActiveRecipe(r)}
                />
              </div>
              <Button
                type="button"
                className="mt-2.5"
                variant="outline"
                size="xs"
                onClick={() => {
                  const fallback = isRef2va
                    ? catalog.ref2va_default
                    : catalog.default_tela;
                  if (fallback) updateActiveRecipe(fallback);
                }}
              >
                {isRef2va
                  ? "恢复 Ref2VA 默认（AnyFlow 2.0 · 4步）"
                  : "恢复默认组合（π-H3 1.5 · 4步 VAE）"}
              </Button>
            </details>
          )}
        </div>

        {/* 右侧：完整灵活参数面板（分辨率、时长、音频、批量、步数与随机度） */}
        <div className="min-w-0 space-y-3 rounded-xl border bg-muted/20 p-3.5">
          <ResolutionControl
            mode="video"
            width={width}
            height={height}
            step={isWan22 ? 16 : 32}
            minDimOverride={isWan22 ? 480 : undefined}
            maxDimOverride={isWan22 ? 1280 : undefined}
            presetsOverride={isWan22 ? WAN22_RESOLUTION_OPTIONS : undefined}
            shortcutsOverride={isWan22 ? WAN22_ASPECT_SHORTCUTS : undefined}
            disabled={!isWan22 && (isDub || isExtend || isRemake)}
            disabledHint={
              isDub
                ? "无损配音模式自动保留源视频原始分辨率与画质。"
                : isExtend
                  ? "视频续写模式自动继承源视频的纵横比与分辨率。"
                  : "Viggle Remake 自动跟随源视频比例（0.38 MP 去噪）。"
            }
            onChange={(w, h) => onChange({ ...draft, width: w, height: h })}
          />

          {!isDub && (
            <ParameterSlider
              label={isExtend ? "续写新增时长" : "视频时长"}
              value={durationSec}
              min={isWan22 ? 2 : 3}
              max={isWan22 ? 6 : 15}
              step={1}
              snapStep
              unit="秒"
              hint={
                isWan22
                  ? `16 帧/秒 · 共 ${wan22Frames} 帧 · 独占显存防 OOM`
                  : "24 帧/秒 · 单段原生直出"
              }
              onChange={(nextDur) =>
                onChange({ ...draft, durationSec: Math.round(nextDur) })
              }
            />
          )}

          {isWan22 ? (
            <div className="flex items-start gap-2 rounded-lg border border-indigo-500/30 bg-indigo-500/8 px-3 py-2 text-[11px] leading-relaxed text-indigo-900 dark:text-indigo-200">
              <Info className="mt-0.5 size-3.5 shrink-0" />
              <span>
                Wan 2.2 A14B 输出 16fps 无声 MP4；成片后可在作品卡片一键
                <strong>「无损 AI 配音 (Tela Dub)」</strong>、
                <strong>「2× 补帧 (32fps)」</strong>或
                <strong>「SeedVR2 超分」</strong>。
              </span>
            </div>
          ) : isDub ? (
            <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-900 dark:text-amber-200">
              音轨策略：强制生成 32kHz 立体声并与原视频无损封装（-c:v copy）。
            </div>
          ) : showAudioStrategy ? (
            <div className="space-y-1.5 rounded-lg border border-border/80 bg-background px-3 py-2">
              <div className="flex items-center gap-1.5 text-xs font-medium text-foreground">
                <Volume2 className="size-3.5 text-primary" />
                <span>
                  {isSingleRefVideo ? "参考视频音轨策略" : "参考音频音轨策略"}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {AUDIO_MODE_OPTIONS.map((opt) => (
                  <Button
                    key={opt.value}
                    type="button"
                    size="xs"
                    variant={audioMode === opt.value ? "default" : "outline"}
                    onClick={() =>
                      onChange({
                        ...draft,
                        audioMode: opt.value,
                        generateAudio: opt.value !== "none",
                      })
                    }
                    className="h-7 text-[11px]"
                  >
                    {opt.value === "auto" && isSingleStandaloneAudio
                      ? "自动（克隆音色）"
                      : opt.label}
                  </Button>
                ))}
              </div>
              <p className="text-[10px] text-muted-foreground">
                {isSingleRefVideo
                  ? "单段含声参考视频默认保留原声；若原视频无声会自动降级为重配立体声。"
                  : "单段参考音频默认作为音色参考生成新对白；如需原样锁定该音轨（对口型）请选「强制保留原声」。"}
              </p>
            </div>
          ) : (
            <div className="flex items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-3 py-2">
              <span className="flex items-center gap-2 text-xs font-medium text-foreground">
                <Volume2 className="size-3.5 text-primary" />
                <span>同步立体声配音与音效</span>
              </span>
              <Switch
                size="sm"
                aria-label="同步立体声配音与音效"
                checked={generateAudio}
                onCheckedChange={(checked) =>
                  onChange({ ...draft, generateAudio: checked })
                }
              />
            </div>
          )}

          <BatchCountPicker
            unit="条"
            max={4}
            value={count}
            onChange={(n) => onChange({ ...draft, count: n })}
          />

          <AdvancedParamsCollapsible
            open={advancedOpen}
            onOpenChange={setAdvancedOpen}
          >
            <ParameterSlider
              label="画面精细度（步数）"
              value={steps}
              autoValue={defaultSteps}
              autoLabel={`自动 (${defaultSteps})`}
              min={(isWan22 && wanPreset === "native") || isTelaBase25 ? 8 : 1}
              max={(isWan22 && wanPreset === "native") || isTelaBase25 ? 50 : 32}
              step={1}
              snapStep
              onChange={(nextSteps) =>
                onChange({ ...draft, steps: Math.round(nextSteps) })
              }
              onResetAuto={() => onChange({ ...draft, steps: null })}
            />

            <TelaNoise
              value={draft}
              count={count}
              slerpSupported={!isWan22}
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
            target={videoRecipeToSwitchTarget(recipe)}
            estimate={submitEstimate}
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
            disabled={busy || !!problem || !prompts.length}
            onClick={() => void submit()}
          >
            <Sparkles className="size-4" />
            <span>
              {totalJobs > 1
                ? `开始生成 ${totalJobs} 条${isWan22 ? " Wan 2.2 " : ""}视频`
                : isWan22
                  ? isFl2va
                    ? "开始 Wan 2.2 图生视频"
                    : "开始 Wan 2.2 文生视频"
                  : isDub
                    ? "开始无损 AI 配音"
                    : isExtend
                      ? "开始视音频无缝续写"
                      : isRemake
                        ? "开始 Viggle 角色换人/编辑"
                        : isRef2va
                          ? "开始生成参考视频"
                          : isFl2va
                            ? "开始图生视频"
                            : "开始生成视频"}
            </span>
          </Button>

          {queue && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
              {queue.tela_resident && !queue.tela_parked && (
                <>
                  <Button
                    type="button"
                    disabled={queue.tela_idle_remaining_s == null}
                    variant="outline"
                    size="xs"
                    onClick={() => void unload("vram")}
                    title="显存归零，权重热停泊在主机内存以便下次秒恢复"
                  >
                    释放显存（热停泊）
                  </Button>
                  <Button
                    type="button"
                    disabled={queue.tela_idle_remaining_s == null}
                    variant="ghost"
                    size="xs"
                    onClick={() => void unload("full")}
                    title="彻底关闭引擎子进程并释放全部主机内存"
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
                    disabled={queue.tela_idle_remaining_s == null}
                    variant="outline"
                    size="xs"
                    onClick={() => void unload("full")}
                  >
                    彻底释放内存
                  </Button>
                </>
              )}
              <span>
                {(queue.tela_idle_s ?? 0) > 0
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
