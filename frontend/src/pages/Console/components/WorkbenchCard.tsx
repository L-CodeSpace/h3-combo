import { Film, Image as ImageIcon, Layers } from "lucide-react";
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
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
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
  getRecipeCatalog,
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
  RecipeCatalog,
  SmartLoadContext,
  StoredJobEntry,
  StoredJobParams,
  SystemStatusResponse,
  VideoEditModelId,
  VideoModelId,
  WorkbenchTab,
} from "../types";
import { ImageWorkbenchTab } from "./ImageWorkbenchTab";
import {
  type CachedMentionSource,
  type Fl2vaMentionHandlers,
  type Fl2vaPickedSource,
  type MentionMediaKind,
  type UploadedMentionSource,
} from "./PromptMentionTextarea";
import { TelaTab, type TelaDraft } from "./TelaTab";
import { noiseDraft } from "./TelaNoise";
import { TelaImageTab, type TelaImageDraft } from "./TelaImageTab";
import { VideoWorkbenchTab } from "./VideoWorkbenchTab";
import { EnhancePromptAction, TabReadinessPill } from "./WorkbenchPrimitives";
import {
  getFallbackVideoDurationSpec,
  turboSteps,
  isRef2vaModel,
  isVideoGenModel,
  isViggleModel,
  isWan22Model,
} from "./workbenchHelpers";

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
  system: SystemStatusResponse | null;
  refresh: () => void;
  features: FeatureRuntimeInfo[];
  readinessItems?: FeatureReadinessItem[];
  anyPrefetchActive?: boolean;
  storedJobs: StoredJobEntry[];
  busyFeatureId: FeatureId | null;
  prefetchBusyId?: FeatureId | null;
  promptLlmConfig?: PromptLlmConfigPublic | null;
  workbenchRef?: RefObject<WorkbenchHandle | null>;
  onSmartLoad: (
    featureId: FeatureId,
    onReadySubmit?: () => Promise<void>,
    context?: SmartLoadContext
  ) => Promise<boolean>;
  onPrefetchFeature?: (featureId: FeatureId) => Promise<void>;
  onOpenModelsModal?: () => void;
  onOpenPromptLlmSettings?: () => void;
  onJobSubmitted: (
    snapshot: JobProgressSnapshot,
    prompt: string,
    params: StoredJobParams
  ) => void;
}

export function WorkbenchCard({
  system,
  refresh,
  features,
  readinessItems = [],
  anyPrefetchActive = false,
  storedJobs,
  busyFeatureId,
  prefetchBusyId = null,
  promptLlmConfig = null,
  workbenchRef,
  onSmartLoad,
  onPrefetchFeature,
  onOpenModelsModal,
  onOpenPromptLlmSettings,
  onJobSubmitted,
}: WorkbenchCardProps) {
  const cardRef = useRef<HTMLDivElement>(null);
  const serverAssetMapRef = useRef<WeakMap<File, string>>(new WeakMap());
  const pendingArtifactRefsRef = useRef<Set<string>>(new Set());

  const [activeTab, setActiveTab] = useState<WorkbenchTab>("tela");
  const [tela, setTela] = useState<TelaDraft>({
    prompt: "", ...noiseDraft(), resolution: "720p", batch: false,
  });
  const mock = system?.hardware.effective_engine === "mock";
  const cuda = system?.hardware.effective_engine === "cuda";
  const [telaImage, setTelaImage] = useState<TelaImageDraft>({
    prompt: "", ...noiseDraft(), width: 1024, height: 1024, mode: "quality", count: 1,
  });
  const [catalog, setCatalog] = useState<RecipeCatalog>();
  const [catalogError, setCatalogError] = useState("");
  useEffect(() => {
    if (!cuda) return;
    let live = true;
    setCatalogError("");
    getRecipeCatalog().then((data) => {
      if (live) setCatalog({ ...data, choices: data.choices.filter((r) => r.model !== "hyperflow") });
    }).catch((e: unknown) => {
      if (live) setCatalogError(e instanceof Error ? e.message : "读取组合失败");
    });
    return () => { live = false; };
  }, [cuda]);
  const telaControls = { catalog, error: catalogError, system, refresh, onSubmit: onJobSubmitted };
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
  const [vCreativity, setVCreativity] = useState<number>(0);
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
  const [iCreativity, setICreativity] = useState<number>(0);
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

        if (p?.tab === "image_tela") {
          setActiveTab("image_tela");
          setTelaImage({
            prompt: entry.prompt ?? "", ...noiseDraft(p, randomizeSeed), count: 1,
            width: p.width ?? 1024, height: p.height ?? 1024,
            mode: "custom", custom: p.image_recipe,
          });
        } else if (p?.tab === "tela") {
          setActiveTab("tela");
          setTela({
            prompt: entry.prompt ?? "", ...noiseDraft(p, randomizeSeed), recipe: p.tela_recipe,
            resolution: p.quality_preset === "480p" ? "480p" : "720p", batch: false,
          });
        } else if (isImg) {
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
          setICreativity(
            typeof p?.creativity === "number" ? p.creativity : 0
          );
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
          setVCreativity(
            typeof p?.creativity === "number" ? p.creativity : 0
          );
          if (nextSeed) setVSeed(nextSeed);
          if (typeof p?.generate_audio === "boolean")
            setVAudio(p.generate_audio);
        }

        scrollIntoViewSmooth();
        toast.success(
          randomizeSeed
            ? "已带入同款设置并更换随机种子"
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
    if (featureId.startsWith("video_")) {
      const spec = getFallbackVideoDurationSpec(videoModel);
      const item = readinessMap.get(featureId);
      const min = item?.native_min_duration_sec ?? spec.minSec;
      const max = item?.native_max_duration_sec ?? spec.nativeMaxSec;
      const duration = Math.max(min, Math.min(vDuration, 60));
      const remainder = duration % max;
      // 尾段不足最短时长时，从上一段借时长。按最长实际分段预估。
      const longest = duration > max && duration < 2 * max && remainder < min
        ? duration - min
        : Math.min(duration, max);
      await onSmartLoad(featureId, submitAction, {
        quality_preset: inferVideoQualityPreset(vWidth, vHeight),
        video_duration_sec: longest,
      });
      return;
    }
    await onSmartLoad(featureId, submitAction, {
      quality_preset: inferImageQualityPreset(iWidth, iHeight),
      video_duration_sec: 5,
    });
  };

  // =========================================================================
  // 统一视频提交（自动按所选模型路由至 FL2VA / Ref2VA / Viggle）
  // =========================================================================
  const handleVideoSubmit = async (evt: React.FormEvent) => {
    evt.preventDefault();
    const prompt = vPrompt.trim();

    if (turboSteps(vLoras) && !["video_pruned_fl2va", "video_pro_fl2va"].includes(videoModel)) {
      toast.error("请移除 FL2VA Turbo 插件，或切换到 20B / 33B FL2VA 模型");
      return;
    }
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
          const effectiveSteps = turboSteps(vLoras) ?? vSteps ?? (useWanLightning ? 4 : null);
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
              creativity: vCreativity,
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
              creativity: vCreativity > 0 ? vCreativity : undefined,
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
            creativity: vCreativity,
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
              creativity: vCreativity > 0 ? vCreativity : undefined,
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
                  creativity: iCreativity,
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
                  creativity: iCreativity,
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
              creativity: iCreativity > 0 ? iCreativity : undefined,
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
          value={mock && activeTab === "tela" ? "video" : activeTab}
          onValueChange={(val) => setActiveTab(val as WorkbenchTab)}
          className="gap-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <TabsList className={`grid w-full max-w-2xl gap-1 p-1 group-data-horizontal/tabs:h-auto grid-cols-2 ${mock ? "" : "sm:grid-cols-4"}`}>
              {!mock && (
                <TabsTrigger value="tela" className="h-9 gap-1.5 text-sm font-medium">
                  <Film className="hidden size-4 sm:block" />
                  Tela 视频
                </TabsTrigger>
              )}
              {!mock && (
                <TabsTrigger value="image_tela" className="h-9 gap-1.5 text-sm font-medium">
                  <ImageIcon className="hidden size-4 sm:block" />
                  Tela 生图
                </TabsTrigger>
              )}
              <TabsTrigger
                value="video"
                className="h-9 gap-1.5 text-sm font-medium"
              >
                <Film className="size-4" />
                <span>{mock ? "视频" : "更多视频"}</span>
                <span className="hidden sm:contents"><TabReadinessPill item={readinessMap.get(videoModel)} /></span>
              </TabsTrigger>
              <TabsTrigger
                value="image"
                className="h-9 gap-1.5 text-sm font-medium"
              >
                <ImageIcon className="size-4" />
                <span>{mock ? "图片" : "更多图片"}</span>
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

          {!mock && (
            <>
              <TelaTab {...telaControls} draft={tela} onChange={setTela} />
              <TelaImageTab {...telaControls} draft={telaImage} onChange={setTelaImage} />
            </>
          )}
          <VideoWorkbenchTab
            videoModel={videoModel}
            onSelectVideoModel={handleSelectVideoModel}
            vPrompt={vPrompt}
            setVPrompt={setVPrompt}
            vNegPrompt={vNegPrompt}
            setVNegPrompt={setVNegPrompt}
            vWidth={vWidth}
            vHeight={vHeight}
            setVWidth={setVWidth}
            setVHeight={setVHeight}
            vDuration={vDuration}
            setVDuration={setVDuration}
            vSteps={vSteps}
            setVSteps={setVSteps}
            vCreativity={vCreativity}
            setVCreativity={setVCreativity}
            vSeed={vSeed}
            setVSeed={setVSeed}
            vAudio={vAudio}
            setVAudio={setVAudio}
            vWanLightning={vWanLightning}
            setVWanLightning={setVWanLightning}
            vGenInputMode={vGenInputMode}
            setVGenInputMode={setVGenInputMode}
            vFirstFrame={vFirstFrame}
            setVFirstFrame={setVFirstFrame}
            vLastFrame={vLastFrame}
            setVLastFrame={setVLastFrame}
            vRefImages={vRefImages}
            setVRefImages={setVRefImages}
            vRefVideos={vRefVideos}
            setVRefVideos={setVRefVideos}
            vRefAudios={vRefAudios}
            setVRefAudios={setVRefAudios}
            lipSyncMode={lipSyncMode}
            onToggleLipSyncMode={handleToggleLipSyncMode}
            vPromptMode={vPromptMode}
            setVPromptMode={setVPromptMode}
            onStoryboardPrompt={handleStoryboardPrompt}
            vLoras={vLoras}
            setVLoras={setVLoras}
            batchCount={batchCount}
            setBatchCount={setBatchCount}
            advancedOpen={advancedOpen}
            setAdvancedOpen={setAdvancedOpen}
            isSubmitting={isSubmitting}
            videoSubmitLabel={videoSubmitLabel}
            isVideoEditKind={isVideoEditKind}
            isViggle={isViggle}
            isViggleAnimate={isViggleAnimate}
            selectedVideoSpec={selectedVideoSpec}
            featureMap={featureMap}
            readinessMap={readinessMap}
            busyFeatureId={busyFeatureId}
            anyPrefetchActive={anyPrefetchActive}
            prefetchBusyId={prefetchBusyId}
            onSmartLoad={onSmartLoad}
            onPrefetchFeature={onPrefetchFeature}
            onOpenModelsModal={onOpenModelsModal}
            onSubmit={handleVideoSubmit}
            renderEnhanceButton={renderEnhanceButton}
            appendTag={appendTag}
            videoUploadedMentions={videoUploadedMentions}
            fl2vaUploadedMentions={fl2vaUploadedMentions}
            cachedAllMentions={cachedAllMentions}
            cachedImageMentions={cachedImageMentions}
            fl2vaMentionHandlers={fl2vaMentionHandlers}
            addFileToReferenceAndGetTag={addFileToReferenceAndGetTag}
          />

          <ImageWorkbenchTab
            imageModel={imageModel}
            effectiveImageFeatureId={effectiveImageFeatureId}
            onSelectImageModel={handleSelectImageModel}
            iPrompt={iPrompt}
            setIPrompt={setIPrompt}
            iNegPrompt={iNegPrompt}
            setINegPrompt={setINegPrompt}
            iStylePreset={iStylePreset}
            setIStylePreset={setIStylePreset}
            iWidth={iWidth}
            iHeight={iHeight}
            setIWidth={setIWidth}
            setIHeight={setIHeight}
            iSteps={iSteps}
            setISteps={setISteps}
            iCfg={iCfg}
            setICfg={setICfg}
            iCreativity={iCreativity}
            setICreativity={setICreativity}
            iSeed={iSeed}
            setISeed={setISeed}
            iRefImages={iRefImages}
            setIRefImages={setIRefImages}
            iMaskEnabled={iMaskEnabled}
            setIMaskEnabled={setIMaskEnabled}
            hasMask={Boolean(iMaskFile)}
            onMaskChange={handleMaskChange}
            iLoras={iLoras}
            setILoras={setILoras}
            iTransparentBg={iTransparentBg}
            setITransparentBg={setITransparentBg}
            iQwenLayerMode={iQwenLayerMode}
            onSelectQwenLayerMode={handleSelectQwenLayerMode}
            iPosterText={iPosterText}
            setIPosterText={setIPosterText}
            iBBoxEnabled={iBBoxEnabled}
            setIBBoxEnabled={setIBBoxEnabled}
            iBoundingBoxes={iBoundingBoxes}
            setIBoundingBoxes={setIBoundingBoxes}
            isQwenImageModel={isQwenImageModel}
            isFlux3ImageModel={isFlux3ImageModel}
            supportsMaskPaint={supportsMaskPaint}
            imageMaxRefs={imageMaxRefs}
            batchCount={batchCount}
            setBatchCount={setBatchCount}
            advancedOpen={advancedOpen}
            setAdvancedOpen={setAdvancedOpen}
            isSubmitting={isSubmitting}
            imageSubmitLabel={imageSubmitLabel}
            featureMap={featureMap}
            readinessMap={readinessMap}
            busyFeatureId={busyFeatureId}
            anyPrefetchActive={anyPrefetchActive}
            prefetchBusyId={prefetchBusyId}
            onSmartLoad={onSmartLoad}
            onPrefetchFeature={onPrefetchFeature}
            onOpenModelsModal={onOpenModelsModal}
            onSubmit={handleImageSubmit}
            renderEnhanceButton={renderEnhanceButton}
            appendTag={appendTag}
            imageUploadedMentions={imageUploadedMentions}
            cachedImageMentions={cachedImageMentions}
            addFileToReferenceAndGetTag={addFileToReferenceAndGetTag}
          />
        </Tabs>
      </CardContent>
    </Card>
  );
}
