import {
  Clapperboard,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  Mic,
  Send,
  Volume2,
  Zap,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import {
  DIMENSION_STEP,
  IMAGE_DIM_MAX,
  IMAGE_DIM_MIN,
  IMAGE_MODEL_CATALOG,
  VIDEO_DIM_MAX,
  VIDEO_DIM_MIN,
  VIDEO_MODEL_CATALOG,
  inferImageQualityPreset,
  inferVideoQualityPreset,
  snapToStep,
} from "../constants";
import {
  createAssetFromArtifact,
  enhancePrompt,
  submitImageEdit,
  submitImageGenerate,
  submitVideoEdit,
  submitVideoGenerate,
  uploadReferenceAsset,
} from "../services/h3Api";
import {
  compressImageFileForVision,
  extractVideoKeyframeForVision,
  fetchArtifactAsFile,
} from "../services/thumbnailCache";
import type {
  AccelerationConfig,
  ArtifactReuseTarget,
  BBoxRegionSpec,
  CachedArtifactSummary,
  FeatureId,
  FeatureReadinessItem,
  FeatureRuntimeInfo,
  ImageModelId,
  JobProgressSnapshot,
  LoraAdapterSpec,
  PromptEnhanceMode,
  PromptEnhanceVisualItem,
  PromptLlmConfigPublic,
  QwenLayerMode,
  StoredJobEntry,
  StoredJobParams,
  VideoEditModelId,
  VideoGenModelId,
  VideoModelId,
  WorkbenchTab,
} from "../types";
import { FileDropZone } from "./FileDropZone";
import { ImageSpecialPanels } from "./ImageSpecialPanels";
import { LoraPluginPicker } from "./LoraPluginPicker";
import { ModelSelectorPanel } from "./ModelSelectorPanel";
import { ParameterSlider, SeedField } from "./ParameterSlider";
import {
  PromptMentionTextarea,
  type CachedMentionSource,
  type Fl2vaMentionHandlers,
  type Fl2vaPickedSource,
  type MentionMediaKind,
  type UploadedMentionSource,
} from "./PromptMentionTextarea";
import { ResolutionControl } from "./ResolutionControl";
import { StoryboardBuilder } from "./StoryboardBuilder";
import {
  AdvancedParamsCollapsible,
  BatchCountPicker,
  EnhancePromptAction,
  ModelReadinessBanner,
  TabReadinessPill,
} from "./WorkbenchPrimitives";

export interface WorkbenchHandle {
  selectFeature: (featureId: FeatureId) => void;
  applyReuseJob: (entry: StoredJobEntry, randomizeSeed?: boolean) => void;
  addArtifactToReference: (
    jobId: string,
    artifact: CachedArtifactSummary,
    target: ArtifactReuseTarget
  ) => Promise<void>;
}

interface WorkbenchCardProps {
  features: FeatureRuntimeInfo[];
  readinessItems?: FeatureReadinessItem[];
  anyPrefetchActive?: boolean;
  storedJobs: StoredJobEntry[];
  busyFeatureId: FeatureId | null;
  prefetchBusyId?: FeatureId | null;
  promptLlmConfig?: PromptLlmConfigPublic | null;
  accelConfig?: AccelerationConfig | null;
  workbenchRef?: RefObject<WorkbenchHandle | null>;
  onSmartLoad: (
    featureId: FeatureId,
    onReadySubmit?: () => Promise<void>
  ) => Promise<boolean>;
  onPrefetchFeature?: (featureId: FeatureId) => Promise<void>;
  onToggleLightVae?: (enabled: boolean) => Promise<void>;
  onOpenModelsModal?: () => void;
  onOpenPromptLlmSettings?: () => void;
  onJobSubmitted: (
    snapshot: JobProgressSnapshot,
    prompt: string,
    params: StoredJobParams
  ) => void;
}

const VIDEO_GEN_IDS = new Set<VideoGenModelId>([
  "video_flash_fl2va",
  "video_pruned_fl2va",
  "video_pro_fl2va",
  "video_wan22_t2v_a14b",
  "video_wan22_i2v_a14b",
]);

function isVideoGenModel(id: VideoModelId): id is VideoGenModelId {
  return VIDEO_GEN_IDS.has(id as VideoGenModelId);
}

function isWan22Model(id: VideoModelId): boolean {
  return id === "video_wan22_t2v_a14b" || id === "video_wan22_i2v_a14b";
}

function getFallbackVideoDurationSpec(id: VideoModelId): {
  minSec: number;
  nativeMaxSec: number;
  fps: number;
  supportsLongVideo: boolean;
  supportsAudio: boolean;
} {
  if (id === "video_wan22_t2v_a14b") {
    return {
      minSec: 2,
      nativeMaxSec: 5,
      fps: 16,
      supportsLongVideo: true,
      supportsAudio: false,
    };
  }
  if (id === "video_wan22_i2v_a14b") {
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

function planLongVideoSegments(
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

function isViggleModel(id: VideoModelId): boolean {
  return id === "video_viggle_animate" || id === "video_viggle_remake";
}

function isRef2vaModel(id: VideoModelId): boolean {
  return (
    id === "video_flash_ref2va" ||
    id === "video_pruned_ref2va" ||
    id === "video_pro_ref2va"
  );
}

export function WorkbenchCard({
  features,
  readinessItems = [],
  anyPrefetchActive = false,
  storedJobs,
  busyFeatureId,
  prefetchBusyId = null,
  promptLlmConfig = null,
  accelConfig = null,
  workbenchRef,
  onSmartLoad,
  onPrefetchFeature,
  onToggleLightVae,
  onOpenModelsModal,
  onOpenPromptLlmSettings,
  onJobSubmitted,
}: WorkbenchCardProps) {
  const cardRef = useRef<HTMLDivElement>(null);
  const serverAssetMapRef = useRef<WeakMap<File, string>>(new WeakMap());
  const pendingArtifactRefsRef = useRef<Set<string>>(new Set());

  const [activeTab, setActiveTab] = useState<WorkbenchTab>("video");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [enhancingMode, setEnhancingMode] = useState<PromptEnhanceMode | null>(
    null
  );
  const [batchCount, setBatchCount] = useState<number>(1);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  // =========================================================================
  // 视频统一工作区状态（FL2VA / Ref2VA / Viggle 动态共享参数 + 专属素材槽）
  // =========================================================================
  const [videoModel, setVideoModel] =
    useState<VideoModelId>("video_flash_fl2va");
  const [vPrompt, setVPrompt] = useState("");
  const [vNegPrompt, setVNegPrompt] = useState("");
  const [vWidth, setVWidth] = useState(1280);
  const [vHeight, setVHeight] = useState(768);
  const [vDuration, setVDuration] = useState(5);
  const [vSteps, setVSteps] = useState<number | null>(null);
  const [vSeed, setVSeed] = useState("42");
  const [vAudio, setVAudio] = useState(true);
  // Wan 2.2 4 步极速蒸馏 LoRA（LightX2V 官方双专家，免 CFG 提速 10 倍，默认开启）
  const [vWanLightning, setVWanLightning] = useState(true);
  // FL2VA 输入模式：默认纯文字生视频（隐藏首尾帧区域），切换为首尾帧时才展开
  const [vGenInputMode, setVGenInputMode] = useState<"text" | "frames">("text");
  // FL2VA 首尾帧
  const [vFirstFrame, setVFirstFrame] = useState<File[]>([]);
  const [vLastFrame, setVLastFrame] = useState<File[]>([]);
  // Ref2VA & Viggle 参考素材
  const [vRefImages, setVRefImages] = useState<File[]>([]);
  const [vRefVideos, setVRefVideos] = useState<File[]>([]);
  const [vRefAudios, setVRefAudios] = useState<File[]>([]);
  // 创作者进阶模式：对口型口播/唱歌、分镜短片、LoRA 插件、LightVAE
  const [lipSyncMode, setLipSyncMode] = useState(false);
  const [vPromptMode, setVPromptMode] = useState<"single" | "storyboard">(
    "single"
  );
  const [vLoras, setVLoras] = useState<LoraAdapterSpec[]>([]);
  const [isTogglingLightVae, setIsTogglingLightVae] = useState(false);

  // =========================================================================
  // 图片统一工作区状态（H3-Image / Qwen-Image 2.1 / FLUX.3 Klein）
  // =========================================================================
  const [imageModel, setImageModel] = useState<ImageModelId>("image_t2i");
  const [iPrompt, setIPrompt] = useState("");
  const [iNegPrompt, setINegPrompt] = useState("");
  const [iStylePreset, setIStylePreset] = useState("");
  const [iWidth, setIWidth] = useState(1024);
  const [iHeight, setIHeight] = useState(1024);
  const [iSteps, setISteps] = useState(6);
  const [iCfg, setICfg] = useState(1.0);
  const [iSeed, setISeed] = useState("42");
  const [iRefImages, setIRefImages] = useState<File[]>([]);
  const [iMaskEnabled, setIMaskEnabled] = useState(false);
  const [iMaskFile, setIMaskFile] = useState<File | null>(null);
  const [iLoras, setILoras] = useState<LoraAdapterSpec[]>([]);
  // Qwen-Image 2.1 原生透明通道 / 抠图 / 文字海报
  const [iTransparentBg, setITransparentBg] = useState(false);
  const [iQwenLayerMode, setIQwenLayerMode] = useState<QwenLayerMode>("none");
  const [iPosterText, setIPosterText] = useState("");
  // FLUX.3 Image Klein 0-1000 坐标框精准排版/改移删
  const [iBBoxEnabled, setIBBoxEnabled] = useState(false);
  const [iBoundingBoxes, setIBoundingBoxes] = useState<BBoxRegionSpec[]>([]);

  const isQwenImageModel =
    imageModel === "image_qwen_21" || imageModel === "image_qwen_21_turbo";
  const isFlux3ImageModel = imageModel === "image_flux3_klein";
  const supportsMaskPaint = !isFlux3ImageModel;
  const imageMaxRefs = isQwenImageModel || isFlux3ImageModel ? 10 : 16;

  const handleSelectImageModel = (nextModel: ImageModelId) => {
    setImageModel(nextModel);
    const meta = IMAGE_MODEL_CATALOG.find((m) => m.id === nextModel);
    if (meta) {
      setISteps(meta.defaultSteps);
      if (typeof meta.defaultCfg === "number") {
        setICfg(meta.defaultCfg);
      }
    }
    const nextIsQwen =
      nextModel === "image_qwen_21" || nextModel === "image_qwen_21_turbo";
    const nextIsFlux3 = nextModel === "image_flux3_klein";
    if (!nextIsQwen) {
      setITransparentBg(false);
      setIQwenLayerMode("none");
      setIPosterText("");
    }
    if (!nextIsFlux3) {
      setIBBoxEnabled(false);
    } else {
      setIMaskEnabled(false);
      setIMaskFile(null);
    }
    const maxRefs = nextIsQwen || nextIsFlux3 ? 10 : 16;
    setIRefImages((prev) =>
      prev.length > maxRefs ? prev.slice(0, maxRefs) : prev
    );
  };

  const handleSelectQwenLayerMode = (mode: QwenLayerMode) => {
    setIQwenLayerMode(mode);
    setITransparentBg(mode === "rgba_generate" || mode === "extract_subject");
  };

  const handleSelectVideoModel = (nextModel: VideoModelId) => {
    setVideoModel(nextModel);
    if (!isRef2vaModel(nextModel) && lipSyncMode) {
      setLipSyncMode(false);
    }
    if (nextModel === "video_wan22_i2v_a14b") {
      setVGenInputMode("frames");
    } else if (nextModel === "video_wan22_t2v_a14b") {
      setVGenInputMode("text");
    }
    const spec = getFallbackVideoDurationSpec(nextModel);
    const rItem = readinessMap.get(nextModel);
    const minSec = Math.round(rItem?.native_min_duration_sec ?? spec.minSec);
    const nativeMax = Math.round(
      rItem?.native_max_duration_sec ?? spec.nativeMaxSec
    );
    const maxSec = (rItem?.supports_long_video ?? spec.supportsLongVideo)
      ? 60
      : nativeMax;
    if (vDuration < minSec) {
      setVDuration(minSec);
    } else if (vDuration > maxSec) {
      setVDuration(maxSec);
    }
  };

  const handleToggleLipSyncMode = () => {
    if (lipSyncMode) {
      setLipSyncMode(false);
      return;
    }
    if (!isRef2vaModel(videoModel)) {
      setVideoModel("video_flash_ref2va");
    }
    setVPromptMode("single");
    setLipSyncMode(true);
  };

  // 对口型模式下上传人声/歌曲音频后，自动探测时长并同步到视频时长滑块（5–15s）
  useEffect(() => {
    if (!lipSyncMode || vRefAudios.length === 0) return;
    const audioFile = vRefAudios[0];
    if (!audioFile) return;
    const url = URL.createObjectURL(audioFile);
    const audio = new Audio();
    const handleMeta = () => {
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        const clamped = Math.min(15, Math.max(5, Math.round(audio.duration)));
        setVDuration(clamped);
        toast.info(`已按音频时长自动设为 ${clamped} 秒`);
      }
    };
    audio.addEventListener("loadedmetadata", handleMeta);
    audio.src = url;
    return () => {
      audio.removeEventListener("loadedmetadata", handleMeta);
      URL.revokeObjectURL(url);
    };
  }, [lipSyncMode, vRefAudios]);

  // 关闭局部涂抹或清空参考图时自动清理蒙版文件
  useEffect(() => {
    if (!supportsMaskPaint || !iMaskEnabled || iRefImages.length === 0) {
      setIMaskFile(null);
    }
  }, [supportsMaskPaint, iMaskEnabled, iRefImages.length]);

  const handleStoryboardPrompt = useCallback((synthesized: string) => {
    setVPrompt(synthesized);
  }, []);

  const handleMaskChange = useCallback((maskFile: File | null) => {
    setIMaskFile(maskFile);
  }, []);

  const handleLightVaeSwitch = async (checked: boolean) => {
    if (!onToggleLightVae) return;
    setIsTogglingLightVae(true);
    try {
      await onToggleLightVae(checked);
    } finally {
      setIsTogglingLightVae(false);
    }
  };

  const featureMap = new Map(features.map((f) => [f.feature_id, f]));
  const readinessMap = new Map(readinessItems.map((r) => [r.feature_id, r]));

  const selectedVideoSpec =
    VIDEO_MODEL_CATALOG.find((m) => m.id === videoModel) ??
    VIDEO_MODEL_CATALOG[0]!;
  const isVideoEditKind = !isVideoGenModel(videoModel);
  const isViggle = isViggleModel(videoModel);
  const isViggleAnimate = videoModel === "video_viggle_animate";
  const effectiveImageFeatureId: FeatureId =
    imageModel === "image_qwen_21"
      ? "image_qwen_21"
      : imageModel === "image_qwen_21_turbo"
        ? "image_qwen_21_turbo"
        : imageModel === "image_flux3_klein"
          ? "image_flux3_klein"
          : iRefImages.length > 0
            ? "image_edit"
            : "image_t2i";

  // 历史缓存产物列表（供 @ 提及引用）
  const cachedAllMentions = useMemo<CachedMentionSource[]>(() => {
    const list: CachedMentionSource[] = [];
    for (const job of storedJobs) {
      for (const art of job.artifacts ?? []) {
        const kind: MentionMediaKind | null = art.content_type.startsWith(
          "image/"
        )
          ? "image"
          : art.content_type.startsWith("video/")
            ? "video"
            : art.content_type.startsWith("audio/")
              ? "audio"
              : null;
        if (!kind) continue;
        list.push({
          id: `${job.job_id}:${art.filename}`,
          jobId: job.job_id,
          artifact: art,
          prompt: job.prompt,
          kind,
        });
      }
    }
    return list;
  }, [storedJobs]);

  const cachedImageMentions = useMemo(
    () => cachedAllMentions.filter((item) => item.kind === "image"),
    [cachedAllMentions]
  );

  const imageUploadedMentions = useMemo<UploadedMentionSource[]>(
    () =>
      iRefImages.map((file, idx) => ({
        id: `img-ref-${idx}-${file.name}-${file.size}`,
        tag: `<Picture ${idx + 1}>`,
        filename: file.name,
        kind: "image",
        file,
      })),
    [iRefImages]
  );

  const videoUploadedMentions = useMemo<UploadedMentionSource[]>(
    () => [
      ...vRefImages.map((file, idx) => ({
        id: `vid-img-${idx}-${file.name}-${file.size}`,
        tag: `<Picture ${idx + 1}>`,
        filename: file.name,
        kind: "image" as const,
        file,
      })),
      ...vRefVideos.map((file, idx) => ({
        id: `vid-vid-${idx}-${file.name}-${file.size}`,
        tag: `<Video ${idx + 1}>`,
        filename: file.name,
        kind: "video" as const,
        file,
      })),
      ...vRefAudios.map((file, idx) => ({
        id: `vid-aud-${idx}-${file.name}-${file.size}`,
        tag: `<Audio ${idx + 1}>`,
        filename: file.name,
        kind: "audio" as const,
        file,
      })),
    ],
    [vRefImages, vRefVideos, vRefAudios]
  );

  const fl2vaUploadedMentions = useMemo<UploadedMentionSource[]>(
    () => [
      ...vFirstFrame.map((file, idx) => ({
        id: `fl2va-first-${idx}-${file.name}-${file.size}`,
        tag: "首帧",
        filename: file.name,
        kind: "image" as const,
        file,
      })),
      ...vLastFrame.map((file, idx) => ({
        id: `fl2va-last-${idx}-${file.name}-${file.size}`,
        tag: "尾帧",
        filename: file.name,
        kind: "image" as const,
        file,
      })),
    ],
    [vFirstFrame, vLastFrame]
  );

  const resolveFl2vaPickedFile = useCallback(
    async (src: Fl2vaPickedSource): Promise<File | null> => {
      if (src.group === "uploaded") {
        return src.file;
      }
      try {
        let zeroUploadAssetId: string | null = null;
        try {
          const rec = await createAssetFromArtifact(
            src.jobId,
            src.artifact.filename,
            "none"
          );
          zeroUploadAssetId = rec.asset_id;
        } catch {
          // 服务端已清理旧产物时回退本地缩略图
        }
        const { file, usedFallbackThumbnail } = await fetchArtifactAsFile(
          src.artifact,
          src.jobId
        );
        if (zeroUploadAssetId) {
          serverAssetMapRef.current.set(file, zeroUploadAssetId);
        } else if (usedFallbackThumbnail) {
          toast.warning("原成片已不在服务端，已使用本地缩略图引用");
        }
        return file;
      } catch (err) {
        const msg = err instanceof Error ? err.message : "引用图片失败";
        toast.error("引用图片失败", { description: msg });
        return null;
      }
    },
    []
  );

  const fl2vaMentionHandlers = useMemo<Fl2vaMentionHandlers>(
    () => ({
      async onSetFirstFrame(src) {
        const file = await resolveFl2vaPickedFile(src);
        if (!file) return;
        setVFirstFrame([file]);
        setVGenInputMode("frames");
        toast.success("已设为首帧画面并展开首尾帧区");
      },
      async onSetLastFrame(src) {
        const file = await resolveFl2vaPickedFile(src);
        if (!file) return;
        setVLastFrame([file]);
        setVGenInputMode("frames");
        toast.success("已设为尾帧画面并展开首尾帧区");
      },
      async onSwitchToRef2va(src) {
        const file = await resolveFl2vaPickedFile(src);
        if (!file) return null;
        const targetRefModel: VideoModelId =
          videoModel === "video_pro_fl2va"
            ? "video_pro_ref2va"
            : videoModel === "video_pruned_fl2va"
              ? "video_pruned_ref2va"
              : "video_flash_ref2va";
        const nextIdx = Math.min(vRefImages.length + 1, 9);
        setVRefImages((prev) => [...prev, file].slice(0, 9));
        setVideoModel(targetRefModel);
        const tag = `<Picture ${nextIdx}>`;
        toast.success(`已切换到多参考视频编辑并插入 ${tag}`);
        return tag;
      },
    }),
    [resolveFl2vaPickedFile, videoModel, vRefImages.length]
  );

  const scrollIntoViewSmooth = () => {
    cardRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const resolveAssetId = async (file: File): Promise<string> => {
    const existingId = serverAssetMapRef.current.get(file);
    if (existingId) return existingId;
    const uploaded = await uploadReferenceAsset(file);
    serverAssetMapRef.current.set(file, uploaded.asset_id);
    return uploaded.asset_id;
  };

  const isExternalLlmReady = Boolean(
    promptLlmConfig?.configured && promptLlmConfig.enabled
  );

  const collectVisionInputs = async (
    mode: PromptEnhanceMode
  ): Promise<PromptEnhanceVisualItem[]> => {
    const items: PromptEnhanceVisualItem[] = [];
    const pushImg = async (label: string, file: File | undefined) => {
      if (!file || items.length >= 8) return;
      const dataUrl = await compressImageFileForVision(file);
      if (dataUrl) items.push({ label, data_url: dataUrl });
    };
    const pushVid = async (label: string, file: File | undefined) => {
      if (!file || items.length >= 8) return;
      const dataUrl = await extractVideoKeyframeForVision(file);
      if (dataUrl) items.push({ label, data_url: dataUrl });
    };

    if (mode === "video_gen") {
      if (vFirstFrame[0] && vLastFrame[0]) {
        await pushImg("First Frame / Picture 1", vFirstFrame[0]);
        await pushImg("Last Frame / Picture 2", vLastFrame[0]);
      } else if (vFirstFrame[0]) {
        await pushImg("First Frame / <Picture 1>", vFirstFrame[0]);
      } else if (vLastFrame[0]) {
        await pushImg("Last Frame / <Picture 1>", vLastFrame[0]);
      }
      return items;
    }

    if (mode === "video_edit") {
      for (let i = 0; i < vRefImages.length && items.length < 8; i += 1) {
        await pushImg(`<Picture ${i + 1}>`, vRefImages[i]);
      }
      for (let i = 0; i < vRefVideos.length && items.length < 8; i += 1) {
        await pushVid(`<Video ${i + 1}> Keyframe`, vRefVideos[i]);
      }
      return items;
    }

    // image_t2i / image_edit
    for (let i = 0; i < iRefImages.length && items.length < 8; i += 1) {
      await pushImg(`<Picture ${i + 1}>`, iRefImages[i]);
    }
    if (iMaskEnabled && iMaskFile) {
      await pushImg("Inpaint Mask (white=redraw)", iMaskFile);
    }
    return items;
  };

  const handleEnhancePrompt = async (
    mode: PromptEnhanceMode,
    currentPrompt: string,
    setter: React.Dispatch<React.SetStateAction<string>>
  ) => {
    const trimmed = currentPrompt.trim();
    if (!trimmed) {
      toast.warning("请先输入简短的画面想法再润色");
      return;
    }
    setEnhancingMode(mode);
    try {
      const isVideoMode = mode === "video_gen" || mode === "video_edit";
      const visualInputs = isExternalLlmReady
        ? await collectVisionInputs(mode)
        : [];
      const resp = await enhancePrompt(
        isVideoMode
          ? {
              prompt: trimmed,
              mode,
              language: "auto",
              feature_id: videoModel,
              width: vWidth,
              height: vHeight,
              duration_sec: vDuration,
              generate_audio: vAudio,
              has_first_frame: vFirstFrame.length > 0,
              has_last_frame: vLastFrame.length > 0,
              ref_image_count: vRefImages.length,
              ref_video_count: vRefVideos.length,
              ref_audio_count: vRefAudios.length,
              existing_negative_prompt: vNegPrompt.trim(),
              visual_inputs: visualInputs,
            }
          : {
              prompt: trimmed,
              mode,
              language: "auto",
              feature_id: effectiveImageFeatureId,
              width: iWidth,
              height: iHeight,
              has_mask: Boolean(iMaskEnabled && iMaskFile),
              ref_image_count: iRefImages.length,
              existing_negative_prompt: iNegPrompt.trim(),
              visual_inputs: visualInputs,
            }
      );
      setter(resp.enhanced_prompt);

      let filledNeg = false;
      const nextNeg = resp.negative_prompt?.trim() ?? "";
      if (nextNeg) {
        if (isVideoMode && !vNegPrompt.trim()) {
          setVNegPrompt(nextNeg);
          filledNeg = true;
        } else if (!isVideoMode && !iNegPrompt.trim()) {
          setINegPrompt(nextNeg);
          filledNeg = true;
        }
      }

      const title = resp.used_model
        ? resp.scene_label
          ? `已润色 · ${resp.scene_label}`
          : resp.model_name
            ? `已用 ${resp.model_name} 润色`
            : "外接模型润色完成"
        : "已按模板补全画面细节";
      const desc = filledNeg
        ? `${resp.note} 已自动补全负向提示词。`
        : resp.note;
      toast.success(title, { description: desc });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "提示词润色失败";
      toast.error("提示词润色失败", { description: msg });
    } finally {
      setEnhancingMode(null);
    }
  };

  const renderEnhanceButton = (
    mode: PromptEnhanceMode,
    currentPrompt: string,
    setter: React.Dispatch<React.SetStateAction<string>>
  ) => (
    <EnhancePromptAction
      mode={mode}
      enhancingMode={enhancingMode}
      isExternalLlmReady={isExternalLlmReady}
      promptLlmConfig={promptLlmConfig}
      onEnhance={() => void handleEnhancePrompt(mode, currentPrompt, setter)}
      onOpenSettings={onOpenPromptLlmSettings}
    />
  );

  const appendTag = (
    setter: React.Dispatch<React.SetStateAction<string>>,
    tag: string
  ) => {
    setter((prev) => (prev.trim() ? `${prev.trim()} ${tag} ` : `${tag} `));
  };

  const addFileToReferenceAndGetTag = async (
    jobId: string,
    artifact: CachedArtifactSummary,
    kind: MentionMediaKind,
    mode: "image" | "video"
  ): Promise<string | null> => {
    try {
      let zeroUploadAssetId: string | null = null;
      try {
        const rec = await createAssetFromArtifact(
          jobId,
          artifact.filename,
          "none"
        );
        zeroUploadAssetId = rec.asset_id;
      } catch {
        // 服务端若已清理旧产物，回退本地缩略图上传
      }
      const { file, usedFallbackThumbnail } = await fetchArtifactAsFile(
        artifact,
        jobId
      );
      if (zeroUploadAssetId) {
        serverAssetMapRef.current.set(file, zeroUploadAssetId);
      } else if (usedFallbackThumbnail) {
        toast.warning("原产物已不在服务端，已使用本地缓存缩略图加入参考");
      }

      if (mode === "image") {
        if (iRefImages.length >= imageMaxRefs) {
          toast.warning(`当前图片模型最多支持 ${imageMaxRefs} 张参考图`);
          return null;
        }
        const nextIdx = iRefImages.length + 1;
        setIRefImages((prev) => [...prev, file].slice(0, imageMaxRefs));
        return `<Picture ${nextIdx}>`;
      }

      if (kind === "image") {
        if (vRefImages.length >= 9) {
          toast.warning("视频编辑最多支持 9 张参考图片");
          return null;
        }
        const nextIdx = vRefImages.length + 1;
        setVRefImages((prev) => [...prev, file].slice(0, 9));
        return `<Picture ${nextIdx}>`;
      }
      if (kind === "video") {
        if (vRefVideos.length >= 3) {
          toast.warning("视频编辑最多支持 3 个参考视频");
          return null;
        }
        const nextIdx = vRefVideos.length + 1;
        setVRefVideos((prev) => [...prev, file].slice(0, 3));
        return `<Video ${nextIdx}>`;
      }
      if (vRefAudios.length >= 2) {
        toast.warning("视频编辑最多支持 2 个参考音频");
        return null;
      }
      const nextIdx = vRefAudios.length + 1;
      setVRefAudios((prev) => [...prev, file].slice(0, 2));
      return `<Audio ${nextIdx}>`;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "引用参考产物失败";
      toast.error("引用产物失败", { description: msg });
      return null;
    }
  };

  useImperativeHandle(
    workbenchRef,
    () => ({
      selectFeature(featureId: FeatureId) {
        if (
          featureId === "image_t2i" ||
          featureId === "image_edit" ||
          featureId === "image_qwen_21" ||
          featureId === "image_qwen_21_turbo" ||
          featureId === "image_flux3_klein"
        ) {
          const targetImgModel: ImageModelId =
            featureId === "image_edit" ? "image_t2i" : featureId;
          handleSelectImageModel(targetImgModel);
          setActiveTab("image");
        } else {
          setVideoModel(featureId as VideoModelId);
          setActiveTab("video");
        }
        scrollIntoViewSmooth();
      },

      applyReuseJob(entry: StoredJobEntry, randomizeSeed = false) {
        const isImg =
          entry.feature_id.startsWith("image") ||
          String(entry.params?.tab ?? "").startsWith("image");
        const p = entry.params;
        const nextSeed = randomizeSeed
          ? String(Math.floor(Math.random() * 999999))
          : typeof p?.seed === "number"
            ? String(p.seed)
            : undefined;

        if (isImg) {
          setActiveTab("image");
          const nextImgModel: ImageModelId =
            entry.feature_id === "image_qwen_21" ||
            entry.feature_id === "image_qwen_21_turbo" ||
            entry.feature_id === "image_flux3_klein"
              ? entry.feature_id
              : "image_t2i";
          handleSelectImageModel(nextImgModel);
          if (entry.prompt) setIPrompt(entry.prompt);
          setINegPrompt(p?.negative_prompt ?? "");
          setIStylePreset(p?.style_preset ?? "");
          setITransparentBg(Boolean(p?.transparent_background));
          setIQwenLayerMode(p?.qwen_layer_mode ?? "none");
          setIPosterText(p?.poster_text ?? "");
          if (p?.bounding_boxes && p.bounding_boxes.length > 0) {
            setIBBoxEnabled(true);
            setIBoundingBoxes([...p.bounding_boxes]);
          } else {
            setIBoundingBoxes([]);
          }
          if (typeof p?.width === "number" && typeof p?.height === "number") {
            setIWidth(
              snapToStep(p.width, DIMENSION_STEP, IMAGE_DIM_MIN, IMAGE_DIM_MAX)
            );
            setIHeight(
              snapToStep(p.height, DIMENSION_STEP, IMAGE_DIM_MIN, IMAGE_DIM_MAX)
            );
          }
          if (typeof p?.steps === "number") setISteps(p.steps);
          if (typeof p?.guidance_scale === "number") setICfg(p.guidance_scale);
          if (nextSeed) setISeed(nextSeed);
        } else {
          setActiveTab("video");
          const candidate = (p?.model_variant ??
            entry.feature_id) as VideoModelId;
          if (VIDEO_MODEL_CATALOG.some((m) => m.id === candidate)) {
            setVideoModel(candidate);
          }
          if (entry.prompt) setVPrompt(entry.prompt);
          setVNegPrompt(p?.negative_prompt ?? "");
          if (typeof p?.width === "number" && typeof p?.height === "number") {
            setVWidth(
              snapToStep(p.width, DIMENSION_STEP, VIDEO_DIM_MIN, VIDEO_DIM_MAX)
            );
            setVHeight(
              snapToStep(p.height, DIMENSION_STEP, VIDEO_DIM_MIN, VIDEO_DIM_MAX)
            );
          }
          if (typeof p?.duration_sec === "number")
            setVDuration(Math.max(5, p.duration_sec));
          if (p && "steps" in p) setVSteps(p.steps ?? null);
          if (nextSeed) setVSeed(nextSeed);
          if (typeof p?.generate_audio === "boolean")
            setVAudio(p.generate_audio);
        }

        scrollIntoViewSmooth();
        toast.success(
          randomizeSeed
            ? `已带入同款设置并换新灵感种子 (${nextSeed})`
            : "已带入同款设置到创作台"
        );
      },

      async addArtifactToReference(
        jobId: string,
        artifact: CachedArtifactSummary,
        target: ArtifactReuseTarget
      ) {
        const dedupeKey = `${jobId}:${artifact.filename}:${target}`;
        if (pendingArtifactRefsRef.current.has(dedupeKey)) {
          return;
        }
        pendingArtifactRefsRef.current.add(dedupeKey);
        try {
          const extractFrame =
            target === "video-last-frame-continue" ? "last" : "none";
          let zeroUploadAssetId: string | null = null;
          try {
            const rec = await createAssetFromArtifact(
              jobId,
              artifact.filename,
              extractFrame
            );
            zeroUploadAssetId = rec.asset_id;
          } catch {
            if (target === "video-last-frame-continue") {
              toast.error("抽取视频尾帧失败，请确认原成片仍在服务端");
              return;
            }
          }

          if (target === "video-last-frame-continue") {
            const previewArt: CachedArtifactSummary = {
              filename: `${jobId.slice(0, 8)}_last_frame.png`,
              content_type: "image/webp",
              size_bytes: 0,
              download_url: `/jobs/${encodeURIComponent(jobId)}/artifacts/thumb.webp`,
              thumbnail_data_url: artifact.thumbnail_data_url,
            };
            let file: File;
            try {
              const fetched = await fetchArtifactAsFile(previewArt, jobId);
              file = new File(
                [fetched.file],
                `${jobId.slice(0, 8)}_last_frame.png`,
                { type: fetched.file.type || "image/png" }
              );
            } catch {
              file = new File(
                [new Uint8Array([0])],
                `${jobId.slice(0, 8)}_last_frame.png`,
                { type: "image/png" }
              );
            }
            if (zeroUploadAssetId) {
              serverAssetMapRef.current.set(file, zeroUploadAssetId);
            }
            setVFirstFrame([file]);
            setVGenInputMode("frames");
            if (!isVideoGenModel(videoModel)) {
              setVideoModel("video_flash_fl2va");
            }
            setActiveTab("video");
            scrollIntoViewSmooth();
            toast.success("已截取视频尾帧并设为下一段首帧（零上传）");
            return;
          }

          const { file, usedFallbackThumbnail } = await fetchArtifactAsFile(
            artifact,
            jobId
          );
          if (zeroUploadAssetId) {
            serverAssetMapRef.current.set(file, zeroUploadAssetId);
          } else if (usedFallbackThumbnail) {
            toast.warning("原成片已不在服务端，已使用本地缩略图加入参考");
          }

          if (target === "image-edit") {
            let duplicated = false;
            setIRefImages((prev) => {
              if (prev.some((f) => f.name === file.name)) {
                duplicated = true;
                return prev;
              }
              return [...prev, file].slice(0, imageMaxRefs);
            });
            setActiveTab("image");
            toast.success(
              duplicated
                ? "该产物已在图片修图参考列表中"
                : "已加入图片修图参考"
            );
          } else if (target === "video-viggle-animate") {
            if (artifact.content_type.startsWith("video/")) {
              setVRefVideos([file]);
            } else {
              setVRefImages([file]);
            }
            setVideoModel("video_viggle_animate");
            setActiveTab("video");
            toast.success("已带入 Viggle 一键换角");
          } else if (target === "video-viggle-remake") {
            if (artifact.content_type.startsWith("video/")) {
              setVRefVideos([file]);
            } else {
              setVRefImages((prev) =>
                prev.some((f) => f.name === file.name)
                  ? prev
                  : [...prev, file].slice(0, 4)
              );
            }
            setVideoModel("video_viggle_remake");
            setActiveTab("video");
            toast.success("已带入 Viggle 全景重拍");
          } else if (target === "video-edit") {
            let duplicated = false;
            if (artifact.content_type.startsWith("video/")) {
              setVRefVideos((prev) => {
                if (prev.some((f) => f.name === file.name)) {
                  duplicated = true;
                  return prev;
                }
                return [...prev, file].slice(0, 3);
              });
            } else if (artifact.content_type.startsWith("audio/")) {
              setVRefAudios((prev) => {
                if (prev.some((f) => f.name === file.name)) {
                  duplicated = true;
                  return prev;
                }
                return [...prev, file].slice(0, 2);
              });
            } else {
              setVRefImages((prev) => {
                if (prev.some((f) => f.name === file.name)) {
                  duplicated = true;
                  return prev;
                }
                return [...prev, file].slice(0, 9);
              });
            }
            if (isVideoGenModel(videoModel)) {
              setVideoModel("video_flash_ref2va");
            }
            setActiveTab("video");
            toast.success(
              duplicated
                ? "该产物已在视频编辑参考列表中"
                : "已加入视频编辑参考素材"
            );
          } else if (target === "video-first-frame") {
            setVFirstFrame([file]);
            setVGenInputMode("frames");
            if (!isVideoGenModel(videoModel)) {
              setVideoModel("video_flash_fl2va");
            }
            setActiveTab("video");
            toast.success("已设为视频首帧画面");
          } else {
            setVLastFrame([file]);
            setVGenInputMode("frames");
            if (!isVideoGenModel(videoModel)) {
              setVideoModel("video_flash_fl2va");
            }
            setActiveTab("video");
            toast.success("已设为视频尾帧画面");
          }
          scrollIntoViewSmooth();
        } catch (err) {
          const msg = err instanceof Error ? err.message : "引用产物失败";
          toast.error("引用产物失败", { description: msg });
        } finally {
          pendingArtifactRefsRef.current.delete(dedupeKey);
        }
      },
    }),
    [videoModel, imageMaxRefs]
  );

  const runOrSmartLoad = async (
    featureId: FeatureId,
    submitAction: () => Promise<void>
  ) => {
    const feat = featureMap.get(featureId);
    if (feat && feat.state === "LOADED_VRAM") {
      await submitAction();
      return;
    }
    await onSmartLoad(featureId, submitAction);
  };

  // =========================================================================
  // 统一视频提交（自动按所选模型路由至 FL2VA / Ref2VA / Viggle）
  // =========================================================================
  const handleVideoSubmit = async (evt: React.FormEvent) => {
    evt.preventDefault();
    const prompt = vPrompt.trim();

    if (isVideoGenModel(videoModel)) {
      if (!prompt) {
        toast.warning("请先描述想要生成的视频画面");
        return;
      }
      if (videoModel === "video_wan22_i2v_a14b" && vFirstFrame.length === 0) {
        toast.warning(
          "Wan 2.2 I2V A14B 图生视频请先上传首帧画面（纯文字生视频请选 Wan 2.2 T2V A14B）"
        );
        return;
      }
      const doSubmit = async () => {
        setIsSubmitting(true);
        try {
          const qualityPreset = inferVideoQualityPreset(vWidth, vHeight);
          const includeFrames =
            videoModel === "video_wan22_i2v_a14b" ||
            (videoModel !== "video_wan22_t2v_a14b" &&
              vGenInputMode === "frames");
          const firstId =
            includeFrames && vFirstFrame[0]
              ? await resolveAssetId(vFirstFrame[0])
              : null;
          const lastId =
            includeFrames && vLastFrame[0]
              ? await resolveAssetId(vLastFrame[0])
              : null;
          const fallbackSpec = getFallbackVideoDurationSpec(videoModel);
          const rItem = readinessMap.get(videoModel);
          const minSec = Math.round(
            rItem?.native_min_duration_sec ?? fallbackSpec.minSec
          );
          const nativeMaxSec = Math.round(
            rItem?.native_max_duration_sec ?? fallbackSpec.nativeMaxSec
          );
          const supportsLongVideo =
            rItem?.supports_long_video ?? fallbackSpec.supportsLongVideo;
          const maxSec = supportsLongVideo ? 60 : nativeMaxSec;
          const effectiveDuration = Math.min(
            maxSec,
            Math.max(minSec, vDuration)
          );
          const effectiveAudio = isWan22Model(videoModel) ? false : vAudio;
          const useWanLightning = isWan22Model(videoModel) && vWanLightning;
          const effectiveSteps = vSteps ?? (useWanLightning ? 4 : null);
          const baseSeed = Number(vSeed) || 42;
          const neg = vNegPrompt.trim();
          let lastJobId = "";
          for (let i = 0; i < batchCount; i += 1) {
            const seedNum = baseSeed + i;
            const snap = await submitVideoGenerate({
              model_variant: videoModel,
              prompt,
              negative_prompt: neg,
              first_frame_asset_id: firstId,
              last_frame_asset_id: lastId,
              loras: vLoras,
              width: vWidth,
              height: vHeight,
              duration_sec: effectiveDuration,
              steps: effectiveSteps,
              guidance_scale: null,
              generate_audio: effectiveAudio,
              wan_lightning: useWanLightning,
              seed: seedNum,
              quality_preset: qualityPreset,
            });
            lastJobId = snap.job_id;
            onJobSubmitted(snap, prompt, {
              tab: "video",
              model_variant: videoModel,
              negative_prompt: neg || undefined,
              width: vWidth,
              height: vHeight,
              duration_sec: effectiveDuration,
              steps: effectiveSteps,
              generate_audio: effectiveAudio,
              seed: seedNum,
              quality_preset: qualityPreset,
            });
          }
          toast.success(
            batchCount > 1
              ? `已提交 ${batchCount} 条视频创作任务`
              : "视频创作已开始",
            {
              description:
                batchCount === 1
                  ? `作品编号 #${lastJobId.slice(0, 8)}`
                  : undefined,
            }
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : "提交失败";
          toast.error("开始生成视频失败", { description: msg });
        } finally {
          setIsSubmitting(false);
        }
      };
      await runOrSmartLoad(videoModel, doSubmit);
      return;
    }

    // Ref2VA / 对口型口播 / Viggle Animate / Viggle Remake
    const editModel = videoModel as VideoEditModelId;
    if (lipSyncMode) {
      if (vRefImages.length === 0 || vRefAudios.length === 0) {
        toast.warning("对口型模式请同时上传「人物照片」和「人声/歌曲音频」");
        return;
      }
    } else if (editModel === "video_viggle_animate") {
      if (vRefVideos.length === 0 || vRefImages.length === 0) {
        toast.warning(
          "Viggle 一键换角请同时上传「原动作视频」和「目标人物图」"
        );
        return;
      }
    } else if (editModel === "video_viggle_remake") {
      if (vRefVideos.length === 0) {
        toast.warning("Viggle 全景重拍请先上传原视频");
        return;
      }
      if (!prompt && vRefImages.length === 0) {
        toast.warning("请填写重拍修改说明或上传替换参考图");
        return;
      }
    } else {
      if (!prompt) {
        toast.warning("请填写视频编辑描述");
        return;
      }
      if (
        vRefImages.length === 0 &&
        vRefVideos.length === 0 &&
        vRefAudios.length === 0
      ) {
        toast.warning("请至少上传 1 个参考图片、参考视频或参考音频");
        return;
      }
    }

    const doEditSubmit = async () => {
      setIsSubmitting(true);
      try {
        const qualityPreset = inferVideoQualityPreset(vWidth, vHeight);
        const [imgIds, vidIds, audIds] = await Promise.all([
          Promise.all(vRefImages.map(resolveAssetId)),
          Promise.all((lipSyncMode ? [] : vRefVideos).map(resolveAssetId)),
          Promise.all(vRefAudios.map(resolveAssetId)),
        ]);
        const baseSeed = Number(vSeed) || 42;
        const neg = vNegPrompt.trim();
        let lastJobId = "";
        for (let i = 0; i < batchCount; i += 1) {
          const seedNum = baseSeed + i;
          const snap = await submitVideoEdit({
            model_variant: editModel,
            prompt,
            negative_prompt: neg,
            reference_image_asset_ids: imgIds,
            reference_video_asset_ids: vidIds,
            reference_audio_asset_ids: audIds,
            lip_sync_mode: lipSyncMode,
            loras: vLoras,
            width: vWidth,
            height: vHeight,
            duration_sec: vDuration,
            steps: vSteps,
            guidance_scale: null,
            generate_audio: vAudio,
            seed: seedNum,
            quality_preset: qualityPreset,
          });
          lastJobId = snap.job_id;
          onJobSubmitted(
            snap,
            prompt ||
              (lipSyncMode
                ? "对口型口播 / 唱歌视频"
                : editModel === "video_viggle_animate"
                  ? "Viggle 角色一键换角"
                  : "Viggle 全景重拍"),
            {
              tab: "video",
              model_variant: editModel,
              negative_prompt: neg || undefined,
              width: vWidth,
              height: vHeight,
              duration_sec: vDuration,
              steps: vSteps,
              generate_audio: vAudio,
              seed: seedNum,
              quality_preset: qualityPreset,
            }
          );
        }
        toast.success(
          batchCount > 1
            ? `已提交 ${batchCount} 条视频任务`
            : "视频任务已加入创作队列",
          {
            description:
              batchCount === 1
                ? `作品编号 #${lastJobId.slice(0, 8)}`
                : undefined,
          }
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : "提交失败";
        toast.error("提交视频任务失败", { description: msg });
      } finally {
        setIsSubmitting(false);
      }
    };
    await runOrSmartLoad(editModel, doEditSubmit);
  };

  // =========================================================================
  // 统一图片提交（H3-Image / Qwen-Image 2.1 / FLUX.3 Klein）
  // =========================================================================
  const handleImageSubmit = async (evt: React.FormEvent) => {
    evt.preventDefault();
    const prompt = iPrompt.trim();
    const isExtractSubject =
      isQwenImageModel && iQwenLayerMode === "extract_subject";
    const activeBoxes =
      isFlux3ImageModel && iBBoxEnabled ? iBoundingBoxes : [];

    if (isExtractSubject && iRefImages.length === 0) {
      toast.warning("主体一键抠图模式请先上传至少 1 张需要抠图的原图");
      return;
    }
    if (!prompt && !isExtractSubject && activeBoxes.length === 0) {
      toast.warning("请先描述你想要生成的图片或修改要求");
      return;
    }

    const doSubmit = async () => {
      setIsSubmitting(true);
      try {
        const qualityPreset = inferImageQualityPreset(iWidth, iHeight);
        const refAssetIds = await Promise.all(iRefImages.map(resolveAssetId));
        const maskImgId =
          supportsMaskPaint && iMaskEnabled && iMaskFile && refAssetIds.length > 0
            ? await resolveAssetId(iMaskFile)
            : null;
        const baseSeed = Number(iSeed) || 42;
        const neg = iNegPrompt.trim();
        const effectiveTransparent =
          isQwenImageModel &&
          (iTransparentBg ||
            iQwenLayerMode === "rgba_generate" ||
            iQwenLayerMode === "extract_subject");
        const effectiveLayerMode: QwenLayerMode = isQwenImageModel
          ? iQwenLayerMode
          : "none";
        const effectivePosterText =
          isQwenImageModel && iQwenLayerMode === "poster_text"
            ? iPosterText.trim()
            : "";
        const stylePresetVal = iStylePreset.trim() || null;

        let lastJobId = "";
        for (let i = 0; i < batchCount; i += 1) {
          const seedNum = baseSeed + i;
          const commonExtra = {
            model_variant: effectiveImageFeatureId,
            style_preset: stylePresetVal,
            transparent_background: effectiveTransparent,
            qwen_layer_mode: effectiveLayerMode,
            poster_text: effectivePosterText,
            bounding_boxes: activeBoxes,
          };
          const snap =
            refAssetIds.length > 0
              ? await submitImageEdit({
                  ...commonExtra,
                  prompt,
                  negative_prompt: neg,
                  reference_asset_ids: refAssetIds,
                  mask_image_asset_id: maskImgId,
                  loras: iLoras,
                  width: iWidth,
                  height: iHeight,
                  steps: iSteps,
                  guidance_scale: iCfg,
                  seed: seedNum,
                  quality_preset: qualityPreset,
                })
              : await submitImageGenerate({
                  ...commonExtra,
                  prompt,
                  negative_prompt: neg,
                  mask_image_asset_id: maskImgId,
                  loras: iLoras,
                  width: iWidth,
                  height: iHeight,
                  steps: iSteps,
                  guidance_scale: iCfg,
                  seed: seedNum,
                  quality_preset: qualityPreset,
                });
          lastJobId = snap.job_id;
          onJobSubmitted(
            snap,
            prompt ||
              (isExtractSubject
                ? "主体一键抠图（RGBA 透明通道）"
                : "FLUX.3 坐标框精准排版编辑"),
            {
              tab: "image",
              model_variant: effectiveImageFeatureId,
              negative_prompt: neg || undefined,
              style_preset: stylePresetVal || undefined,
              transparent_background: effectiveTransparent || undefined,
              qwen_layer_mode:
                effectiveLayerMode !== "none" ? effectiveLayerMode : undefined,
              poster_text: effectivePosterText || undefined,
              bounding_boxes: activeBoxes.length > 0 ? activeBoxes : undefined,
              width: iWidth,
              height: iHeight,
              steps: iSteps,
              guidance_scale: iCfg,
              seed: seedNum,
              quality_preset: qualityPreset,
            }
          );
        }
        toast.success(
          batchCount > 1
            ? `已提交 ${batchCount} 张图片创作`
            : refAssetIds.length > 0
              ? "图片编辑已开始"
              : "图片生成已开始",
          {
            description:
              batchCount === 1
                ? `作品编号 #${lastJobId.slice(0, 8)}`
                : undefined,
          }
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : "提交失败";
        toast.error("图片创作提交失败", { description: msg });
      } finally {
        setIsSubmitting(false);
      }
    };
    await runOrSmartLoad(effectiveImageFeatureId, doSubmit);
  };

  const videoSubmitLabel = (() => {
    const suffix = batchCount > 1 ? ` (${batchCount}条)` : "";
    if (lipSyncMode) return `开始对口型拍片${suffix}`;
    if (videoModel === "video_viggle_animate") return `开始一键换角${suffix}`;
    if (videoModel === "video_viggle_remake") return `开始全景重拍${suffix}`;
    if (isVideoEditKind) return `开始编辑视频${suffix}`;
    return `开始生成视频${suffix}`;
  })();

  const imageSubmitLabel = (() => {
    const suffix = batchCount > 1 ? ` (${batchCount}张)` : "";
    if (isQwenImageModel && iQwenLayerMode === "extract_subject") {
      return `开始一键抠图${suffix}`;
    }
    if (isQwenImageModel && iTransparentBg) {
      return `生成透明底 PNG${suffix}`;
    }
    if (isFlux3ImageModel && iBBoxEnabled && iBoundingBoxes.length > 0) {
      return `按坐标框精修出图${suffix}`;
    }
    if (iRefImages.length > 0) return `开始多图修图${suffix}`;
    return `开始生成图片${suffix}`;
  })();

  return (
    <Card ref={cardRef} className="scroll-mt-20 shadow-xs">
      <CardContent className="p-4 sm:p-5">
        <Tabs
          value={activeTab}
          onValueChange={(val) => setActiveTab(val as WorkbenchTab)}
          className="gap-4"
        >
          {/* 顶部 2 大创作者入口：视频 ｜ 图片 */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <TabsList className="grid w-full max-w-md grid-cols-2 gap-1 p-1 group-data-horizontal/tabs:h-auto">
              <TabsTrigger
                value="video"
                className="h-9 gap-1.5 text-sm font-medium"
              >
                <Film className="size-4" />
                <span>视频</span>
                <TabReadinessPill item={readinessMap.get(videoModel)} />
              </TabsTrigger>
              <TabsTrigger
                value="image"
                className="h-9 gap-1.5 text-sm font-medium"
              >
                <ImageIcon className="size-4" />
                <span>图片</span>
                <TabReadinessPill
                  item={readinessMap.get(effectiveImageFeatureId)}
                />
              </TabsTrigger>
            </TabsList>

            {onOpenModelsModal && (
              <Button
                type="button"
                size="xs"
                variant="ghost"
                onClick={onOpenModelsModal}
                className="h-7 gap-1 text-xs text-muted-foreground hover:text-foreground"
              >
                <Layers className="size-3.5" />
                <span>查看全部模型与空间</span>
              </Button>
            )}
          </div>

          {/* =============================================================== */}
          {/* Tab 1: 🎬 视频（8 款模型统一入口 + 快捷场景 + 左右双栏 Studio） */}
          {/* =============================================================== */}
          <TabsContent value="video" className="space-y-4">
            <ModelSelectorPanel
              models={VIDEO_MODEL_CATALOG}
              selectedId={videoModel}
              onSelect={handleSelectVideoModel}
              readinessMap={readinessMap}
              anyPrefetchActive={anyPrefetchActive}
              prefetchBusyId={prefetchBusyId}
              onPrefetchFeature={onPrefetchFeature}
            />

            {/* 创作者特色快捷模式栏：纯文字/首尾帧 ｜ 对口型口播/唱歌 ｜ 分镜短片 */}
            <div className="flex flex-wrap items-center gap-2">
              {isVideoGenModel(videoModel) &&
                !lipSyncMode &&
                !isWan22Model(videoModel) && (
                  <div className="inline-flex items-center rounded-full border border-border bg-muted/40 p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setVGenInputMode("text")}
                    className={cn(
                      "rounded-full px-3 py-0.5 text-xs font-medium transition-colors",
                      vGenInputMode === "text"
                        ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    纯文字生视频
                  </button>
                  <button
                    type="button"
                    onClick={() => setVGenInputMode("frames")}
                    className={cn(
                      "inline-flex items-center gap-1 rounded-full px-3 py-0.5 text-xs font-medium transition-colors",
                      vGenInputMode === "frames"
                        ? "bg-background text-foreground shadow-2xs ring-1 ring-border/70"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <span>首尾帧图生视频</span>
                    {vFirstFrame.length + vLastFrame.length > 0 && (
                      <span className="rounded-full bg-primary/15 px-1.5 font-mono text-[10px] text-primary">
                        {vFirstFrame.length + vLastFrame.length}
                      </span>
                    )}
                  </button>
                </div>
              )}

              <button
                type="button"
                onClick={handleToggleLipSyncMode}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors",
                  lipSyncMode
                    ? "border-primary bg-primary text-primary-foreground shadow-2xs"
                    : "border-border bg-background text-muted-foreground hover:border-primary/40 hover:text-foreground"
                )}
              >
                <Mic className="size-3.5" />
                <span>对口型口播 / 唱歌</span>
                {lipSyncMode && (
                  <span className="rounded bg-white/20 px-1 text-[10px]">
                    已开启
                  </span>
                )}
              </button>

              {!lipSyncMode && !isViggleAnimate && (
                <button
                  type="button"
                  onClick={() =>
                    setVPromptMode((prev) =>
                      prev === "storyboard" ? "single" : "storyboard"
                    )
                  }
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors",
                    vPromptMode === "storyboard"
                      ? "border-primary bg-primary text-primary-foreground shadow-2xs"
                      : "border-border bg-background text-muted-foreground hover:border-primary/40 hover:text-foreground"
                  )}
                >
                  <Clapperboard className="size-3.5" />
                  <span>分镜短片模式（多镜头自动剪辑）</span>
                  {vPromptMode === "storyboard" && (
                    <span className="rounded bg-white/20 px-1 text-[10px]">
                      已开启
                    </span>
                  )}
                </button>
              )}
            </div>

            <ModelReadinessBanner
              feature={featureMap.get(videoModel)}
              readiness={readinessMap.get(videoModel)}
              featureId={videoModel}
              isBusy={busyFeatureId === videoModel}
              anyPrefetchActive={anyPrefetchActive}
              prefetchBusyId={prefetchBusyId}
              onSmartLoad={(fid) => onSmartLoad(fid)}
              onPrefetchFeature={onPrefetchFeature}
              onOpenModelsModal={onOpenModelsModal}
            />

            <form
              onSubmit={handleVideoSubmit}
              className="grid items-start gap-5 lg:grid-cols-[minmax(0,1.22fr)_minmax(310px,0.78fr)]"
            >
              {/* 左栏：描述 / 分镜脚本与专属素材槽 */}
              <div className="min-w-0 space-y-4">
                {lipSyncMode ? (
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <Label
                        htmlFor="v-lipsync-prompt"
                        className="text-xs font-medium"
                      >
                        表情与镜头说明（可选 · 留空即可自动自然对口型）
                      </Label>
                      <Badge
                        variant="secondary"
                        className="h-5 text-[10px] font-normal"
                      >
                        自动匹配音频时长 · 0 额外显存
                      </Badge>
                    </div>
                    <Textarea
                      id="v-lipsync-prompt"
                      value={vPrompt}
                      onChange={(e) => setVPrompt(e.target.value)}
                      placeholder="可不填；例如：人物面带微笑眼神交流，在暖光咖啡厅自然讲述，镜头轻微缓慢推进..."
                      rows={2}
                      className="bg-background"
                    />
                  </div>
                ) : vPromptMode === "storyboard" && !isViggleAnimate ? (
                  <StoryboardBuilder
                    durationSec={vDuration}
                    onPromptSynthesized={handleStoryboardPrompt}
                  />
                ) : isVideoEditKind && !isViggleAnimate ? (
                  <PromptMentionTextarea
                    id="v-prompt-mention"
                    label={
                      videoModel === "video_viggle_remake"
                        ? "重拍修改说明（输入 @ 可引用素材或历史成片）"
                        : "视频修改说明（输入 @ 可引用素材或历史成片）"
                    }
                    value={vPrompt}
                    onChange={setVPrompt}
                    placeholder={
                      videoModel === "video_viggle_remake"
                        ? "例如：保留原视频人物动作，把背景换成飘雪的东京街头，主角换成 <Picture 1> 的造型..."
                        : "例如：保持 <Picture 1> 人物外观，跟着 <Video 1> 的动作在霓虹雨夜奔跑..."
                    }
                    rows={4}
                    required={videoModel !== "video_viggle_remake"}
                    headerAction={renderEnhanceButton(
                      "video_edit",
                      vPrompt,
                      setVPrompt
                    )}
                    uploadedItems={videoUploadedMentions}
                    cachedItems={cachedAllMentions}
                    onSelectCached={(jobId, art, kind) =>
                      addFileToReferenceAndGetTag(jobId, art, kind, "video")
                    }
                  />
                ) : !isViggleAnimate ? (
                  <PromptMentionTextarea
                    id="v-prompt"
                    label="画面与声音描述（输入 @ 可引用历史图片设为首尾帧或转多参考）"
                    value={vPrompt}
                    onChange={setVPrompt}
                    placeholder="描述画面构图、人物动作、运镜方向与环境音效（如雨声、车流、风声）；输入 @ 可快速引用历史图片..."
                    rows={4}
                    required
                    headerAction={renderEnhanceButton(
                      "video_gen",
                      vPrompt,
                      setVPrompt
                    )}
                    uploadedItems={fl2vaUploadedMentions}
                    cachedItems={cachedImageMentions}
                    onSelectCached={async () => null}
                    enableTagHighlight={false}
                    fl2vaHandlers={fl2vaMentionHandlers}
                  />
                ) : (
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <Label htmlFor="v-prompt" className="text-xs font-medium">
                        补充说明（可选 · 留空即可直接无缝换角）
                      </Label>
                    </div>
                    <Textarea
                      id="v-prompt"
                      value={vPrompt}
                      onChange={(e) => setVPrompt(e.target.value)}
                      placeholder="可不填；如需调整光影氛围或细节可在此补充..."
                      rows={2}
                      className="bg-background"
                    />
                  </div>
                )}

                {/* 按所选模型动态切换素材槽 */}
                {lipSyncMode ? (
                  <div className="grid gap-3 sm:grid-cols-2">
                    <FileDropZone
                      label="人物照片（正脸或半身，必填）"
                      accept="image/*"
                      maxFiles={1}
                      files={vRefImages}
                      onChange={setVRefImages}
                      required
                    />
                    <FileDropZone
                      label="人声 / 歌曲音频（必填 · 自动适配时长）"
                      accept="audio/*"
                      maxFiles={1}
                      files={vRefAudios}
                      onChange={setVRefAudios}
                      required
                    />
                  </div>
                ) : videoModel === "video_viggle_animate" ? (
                  <div className="grid gap-3 sm:grid-cols-2">
                    <FileDropZone
                      label="原动作视频（保留动作与镜头）"
                      accept="video/*"
                      maxFiles={1}
                      files={vRefVideos}
                      onChange={setVRefVideos}
                      required
                    />
                    <FileDropZone
                      label="目标人物图（要替换成谁）"
                      accept="image/*"
                      maxFiles={1}
                      files={vRefImages}
                      onChange={setVRefImages}
                      required
                    />
                  </div>
                ) : videoModel === "video_viggle_remake" ? (
                  <div className="grid gap-3 sm:grid-cols-2">
                    <FileDropZone
                      label="原视频（保留动作与物理运动）"
                      accept="video/*"
                      maxFiles={1}
                      files={vRefVideos}
                      onChange={setVRefVideos}
                      required
                    />
                    <FileDropZone
                      label="替换参考图（角色 / 道具 / 场景，可选）"
                      accept="image/*"
                      multiple
                      maxFiles={4}
                      files={vRefImages}
                      onChange={setVRefImages}
                      tagPrefix="Picture"
                      onInsertTag={(tag) => appendTag(setVPrompt, tag)}
                    />
                  </div>
                ) : isVideoEditKind ? (
                  <div className="grid gap-3 sm:grid-cols-3">
                    <FileDropZone
                      label="参考图片（人物/道具）"
                      accept="image/*"
                      multiple
                      maxFiles={9}
                      files={vRefImages}
                      onChange={setVRefImages}
                      tagPrefix="Picture"
                      onInsertTag={(tag) => appendTag(setVPrompt, tag)}
                    />
                    <FileDropZone
                      label="参考视频（动作/镜头）"
                      accept="video/*"
                      multiple
                      maxFiles={3}
                      files={vRefVideos}
                      onChange={setVRefVideos}
                      tagPrefix="Video"
                      onInsertTag={(tag) => appendTag(setVPrompt, tag)}
                    />
                    <FileDropZone
                      label="参考音频（人声/配乐）"
                      accept="audio/*"
                      multiple
                      maxFiles={2}
                      files={vRefAudios}
                      onChange={setVRefAudios}
                      tagPrefix="Audio"
                      onInsertTag={(tag) => appendTag(setVPrompt, tag)}
                    />
                  </div>
                ) : videoModel === "video_wan22_i2v_a14b" ||
                  (!isWan22Model(videoModel) && vGenInputMode === "frames") ? (
                  <div className="grid gap-3 sm:grid-cols-2">
                    <FileDropZone
                      label={
                        videoModel === "video_wan22_i2v_a14b"
                          ? "首帧画面（Wan 2.2 I2V 必填）"
                          : "首帧画面（图生视频起点）"
                      }
                      accept="image/*"
                      files={vFirstFrame}
                      onChange={setVFirstFrame}
                      required={videoModel === "video_wan22_i2v_a14b"}
                    />
                    <FileDropZone
                      label="尾帧画面（可选 · 首尾帧过渡）"
                      accept="image/*"
                      files={vLastFrame}
                      onChange={setVLastFrame}
                    />
                  </div>
                ) : null}
              </div>

              {/* 右栏：出片参数面板 + 主提交按钮 */}
              <div className="space-y-3.5 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3.5">
                <ResolutionControl
                  mode="video"
                  width={vWidth}
                  height={vHeight}
                  onChange={(w, h) => {
                    setVWidth(w);
                    setVHeight(h);
                  }}
                />

                {(() => {
                  const fallbackSpec = getFallbackVideoDurationSpec(videoModel);
                  const rItem = readinessMap.get(videoModel);
                  const minSec = Math.round(
                    rItem?.native_min_duration_sec ?? fallbackSpec.minSec
                  );
                  const nativeMaxSec = Math.round(
                    rItem?.native_max_duration_sec ?? fallbackSpec.nativeMaxSec
                  );
                  const fps = rItem?.native_fps ?? fallbackSpec.fps;
                  const supportsLongVideo =
                    rItem?.supports_long_video ?? fallbackSpec.supportsLongVideo;
                  const maxSec = supportsLongVideo ? 60 : nativeMaxSec;
                  const clampedDur = Math.min(
                    maxSec,
                    Math.max(minSec, vDuration)
                  );
                  const segs =
                    supportsLongVideo && clampedDur > nativeMaxSec
                      ? planLongVideoSegments(clampedDur, nativeMaxSec, minSec)
                      : null;
                  const segHint = segs
                    ? `自动分 ${segs.length} 段（${segs.map((s) => `${s}s`).join("+")}）· 边出片边预览`
                    : `${fps} 帧/秒 · ≤${nativeMaxSec}s 原生不分段`;
                  return (
                    <ParameterSlider
                      label="视频时长"
                      value={clampedDur}
                      min={minSec}
                      max={maxSec}
                      step={1}
                      unit="秒"
                      hint={segHint}
                      onChange={setVDuration}
                    />
                  );
                })()}

                {isWan22Model(videoModel) && (
                  <label
                    title="开启后自动挂载官方 lightx2v 4 步蒸馏 LoRA（免 CFG，速度提升约 10 倍；首次使用自动下载约 2.4 GB）"
                    className="flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-primary/35 bg-primary/[0.06] px-3 py-2 text-xs"
                  >
                    <span className="inline-flex items-center gap-2">
                      <Zap className="size-3.5 text-primary" />
                      <span>极速 4 步蒸馏（Lightning · 10× 提速）</span>
                    </span>
                    <Switch
                      size="sm"
                      checked={vWanLightning}
                      onCheckedChange={(checked) => {
                        setVWanLightning(checked);
                        if (checked && vSteps !== null && vSteps > 8) {
                          setVSteps(4);
                        }
                      }}
                    />
                  </label>
                )}

                {!isWan22Model(videoModel) && (
                  <label className="flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-3 py-2 text-xs">
                    <span className="inline-flex items-center gap-2">
                      <Volume2 className="size-3.5 text-primary" />
                      <span>同步立体声配音与音效</span>
                    </span>
                    <Switch
                      size="sm"
                      checked={vAudio}
                      onCheckedChange={setVAudio}
                    />
                  </label>
                )}

                {onToggleLightVae && !isWan22Model(videoModel) && (
                  <label
                    title="开启后启用轻量极速视频解码（LightVAE），大幅缩短成片出图时间"
                    className="flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-3 py-2 text-xs"
                  >
                    <span className="inline-flex items-center gap-2">
                      <Zap className="size-3.5 text-amber-500" />
                      <span>极速解码（LightVAE）</span>
                    </span>
                    <Switch
                      size="sm"
                      disabled={isTogglingLightVae}
                      checked={Boolean(accelConfig?.use_light_vae)}
                      onCheckedChange={(checked) =>
                        void handleLightVaeSwitch(checked)
                      }
                    />
                  </label>
                )}

                <LoraPluginPicker
                  modality="video"
                  value={vLoras}
                  onChange={setVLoras}
                />

                <BatchCountPicker
                  unit="条"
                  value={batchCount}
                  onChange={setBatchCount}
                />

                <AdvancedParamsCollapsible
                  open={advancedOpen}
                  onOpenChange={setAdvancedOpen}
                >
                  <ParameterSlider
                    label="画面精细度（步数）"
                    value={vSteps}
                    autoValue={selectedVideoSpec.defaultSteps}
                    autoLabel={`自动 (${selectedVideoSpec.defaultSteps})`}
                    min={1}
                    max={60}
                    step={1}
                    onChange={setVSteps}
                    onResetAuto={() => setVSteps(null)}
                  />
                  <SeedField value={vSeed} onChange={setVSeed} />
                  {!selectedVideoSpec.isDistilled && !isViggle && (
                    <div className="space-y-1">
                      <Label
                        htmlFor="v-neg-prompt"
                        className="text-[11px] text-muted-foreground"
                      >
                        不希望出现的元素（可选）
                      </Label>
                      <Input
                        id="v-neg-prompt"
                        value={vNegPrompt}
                        onChange={(e) => setVNegPrompt(e.target.value)}
                        placeholder="例如：模糊、变形、文字水印、闪烁..."
                        className="h-8 bg-background text-xs"
                      />
                    </div>
                  )}
                </AdvancedParamsCollapsible>

                <Button
                  type="submit"
                  disabled={isSubmitting}
                  className="h-10 w-full gap-2 text-sm font-medium"
                >
                  {isSubmitting ? (
                    <Loader2 className="size-4 animate-spin" />
                  ) : (
                    <Send className="size-4" />
                  )}
                  <span>{videoSubmitLabel}</span>
                </Button>
              </div>
            </form>
          </TabsContent>

          {/* =============================================================== */}
          {/* Tab 2: 🖼️ 图片（H3-Image / Qwen-Image 2.1 / FLUX.3 Klein）       */}
          {/* =============================================================== */}
          <TabsContent value="image" className="space-y-4">
            <ModelSelectorPanel
              models={IMAGE_MODEL_CATALOG}
              selectedId={imageModel}
              onSelect={handleSelectImageModel}
              readinessMap={readinessMap}
              anyPrefetchActive={anyPrefetchActive}
              prefetchBusyId={prefetchBusyId}
              onPrefetchFeature={onPrefetchFeature}
            />

            <ModelReadinessBanner
              feature={featureMap.get(effectiveImageFeatureId)}
              readiness={readinessMap.get(effectiveImageFeatureId)}
              featureId={effectiveImageFeatureId}
              isBusy={busyFeatureId === effectiveImageFeatureId}
              anyPrefetchActive={anyPrefetchActive}
              prefetchBusyId={prefetchBusyId}
              onSmartLoad={(fid) => onSmartLoad(fid)}
              onPrefetchFeature={onPrefetchFeature}
              onOpenModelsModal={onOpenModelsModal}
            />

            <form
              onSubmit={handleImageSubmit}
              className="grid items-start gap-5 lg:grid-cols-[minmax(0,1.22fr)_minmax(310px,0.78fr)]"
            >
              {/* 左栏：描述 + 画风预设 + 专属能力控制区 + 智能参考图区 */}
              <div className="min-w-0 space-y-4">
                <PromptMentionTextarea
                  id="i-prompt-mention"
                  label={
                    iRefImages.length > 0
                      ? "修图与融合说明（输入 @ 可直接选图或引用历史作品）"
                      : "画面描述（不传图直接生图，传图后自动切换为多图修图）"
                  }
                  value={iPrompt}
                  onChange={setIPrompt}
                  placeholder={
                    isQwenImageModel && iQwenLayerMode === "extract_subject"
                      ? "可留空（默认完整抠出主体并透明化背景），也可指定需保留的主体，如：仅保留画面中央的橘猫..."
                      : isFlux3ImageModel
                        ? "例如：极简咖啡品牌海报，可开启下方坐标框精准画框排版、局部改写或消除物体..."
                        : iRefImages.length > 0
                          ? "例如：保持 <Picture 1> 人物长相不变，把背景换成日落雪山并增加暖色逆光..."
                          : "例如：清晨阳光洒进木质咖啡馆窗边，热拿铁冒着轻烟，胶片电影质感，浅景深构图..."
                  }
                  rows={4}
                  required={
                    !(
                      isQwenImageModel && iQwenLayerMode === "extract_subject"
                    ) &&
                    !(
                      isFlux3ImageModel &&
                      iBBoxEnabled &&
                      iBoundingBoxes.length > 0
                    )
                  }
                  headerAction={renderEnhanceButton(
                    iRefImages.length > 0 ? "image_edit" : "image_t2i",
                    iPrompt,
                    setIPrompt
                  )}
                  uploadedItems={imageUploadedMentions}
                  cachedItems={cachedImageMentions}
                  onSelectCached={(jobId, art, kind) =>
                    addFileToReferenceAndGetTag(jobId, art, kind, "image")
                  }
                />

                <ImageSpecialPanels
                  isQwenImageModel={isQwenImageModel}
                  isFlux3ImageModel={isFlux3ImageModel}
                  supportsMaskPaint={supportsMaskPaint}
                  stylePreset={iStylePreset}
                  onStylePresetChange={setIStylePreset}
                  transparentBg={iTransparentBg}
                  onTransparentBgChange={setITransparentBg}
                  qwenLayerMode={iQwenLayerMode}
                  onSelectQwenLayerMode={handleSelectQwenLayerMode}
                  posterText={iPosterText}
                  onPosterTextChange={setIPosterText}
                  bboxEnabled={iBBoxEnabled}
                  onBBoxEnabledChange={setIBBoxEnabled}
                  boundingBoxes={iBoundingBoxes}
                  onBoundingBoxesChange={setIBoundingBoxes}
                  maskEnabled={iMaskEnabled}
                  onMaskEnabledChange={setIMaskEnabled}
                  onMaskChange={handleMaskChange}
                  hasMask={Boolean(iMaskFile)}
                  width={iWidth}
                  height={iHeight}
                  refImages={iRefImages}
                />

                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Badge
                      variant="outline"
                      className={cn(
                        "h-5.5 text-[11px] font-normal",
                        iRefImages.length > 0
                          ? "border-primary/40 bg-primary/8 text-primary"
                          : "text-muted-foreground"
                      )}
                    >
                      {iRefImages.length > 0
                        ? `当前自动模式：多图修图与融合（已选 ${iRefImages.length} / ${imageMaxRefs} 张）`
                        : "当前自动模式：文字生图（上传图片后自动变为修图）"}
                    </Badge>
                  </div>

                  <FileDropZone
                    label={`参考图片（可选 · 最多 ${imageMaxRefs} 张）`}
                    hint="点缩略图插入 <Picture N>，支持左右调序"
                    accept="image/*"
                    multiple
                    maxFiles={imageMaxRefs}
                    files={iRefImages}
                    onChange={setIRefImages}
                    tagPrefix="Picture"
                    onInsertTag={(tag) => appendTag(setIPrompt, tag)}
                  />
                </div>
              </div>

              {/* 右栏：出片参数面板 + 主提交按钮 */}
              <div className="space-y-3.5 rounded-xl border border-border/80 bg-[var(--surface-subtle)] p-3.5">
                <ResolutionControl
                  mode="image"
                  width={iWidth}
                  height={iHeight}
                  onChange={(w, h) => {
                    setIWidth(w);
                    setIHeight(h);
                  }}
                />

                <LoraPluginPicker
                  modality="image"
                  value={iLoras}
                  onChange={setILoras}
                />

                <BatchCountPicker
                  unit="张"
                  value={batchCount}
                  onChange={setBatchCount}
                />

                <AdvancedParamsCollapsible
                  open={advancedOpen}
                  onOpenChange={setAdvancedOpen}
                >
                  <ParameterSlider
                    label="画面精细度（步数）"
                    value={iSteps}
                    min={1}
                    max={80}
                    step={1}
                    onChange={setISteps}
                  />
                  <ParameterSlider
                    label="文字贴合度"
                    value={iCfg}
                    min={1.0}
                    max={15.0}
                    step={0.5}
                    onChange={setICfg}
                  />
                  <SeedField value={iSeed} onChange={setISeed} />
                  <div className="space-y-1">
                    <Label
                      htmlFor="i-neg-prompt"
                      className="text-[11px] text-muted-foreground"
                    >
                      不希望出现的元素（可选）
                    </Label>
                    <Input
                      id="i-neg-prompt"
                      value={iNegPrompt}
                      onChange={(e) => setINegPrompt(e.target.value)}
                      placeholder="例如：低画质、模糊、水印、畸形手指..."
                      className="h-8 bg-background text-xs"
                    />
                  </div>
                </AdvancedParamsCollapsible>

                <Button
                  type="submit"
                  disabled={isSubmitting}
                  className="h-10 w-full gap-2 text-sm font-medium"
                >
                  {isSubmitting ? (
                    <Loader2 className="size-4 animate-spin" />
                  ) : (
                    <Send className="size-4" />
                  )}
                  <span>{imageSubmitLabel}</span>
                </Button>
              </div>
            </form>
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  );
}
