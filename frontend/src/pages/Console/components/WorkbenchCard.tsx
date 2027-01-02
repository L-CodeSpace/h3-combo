import {
  AlertTriangle,
  Clock,
  Film,
  Image as ImageIcon,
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
import { Card, CardContent } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  createAssetFromArtifact,
  enhancePrompt,
  estimateSubmission,
  listBenchmarkOptions,
  uploadReferenceAsset,
} from "@/api/generated/operations";
import {
  fetchAssetAsFile,
  fetchJobReferenceAsFile,
} from "../services/h3Api";
import {
  readImageRecipe,
  readTelaRecipe,
} from "../services/jobStorage";
import {
  recordRecentReferenceFiles,
  type RecentReferenceItem,
} from "../services/recentReferences";
import {
  compressImageFileForVision,
  fetchArtifactAsFile,
} from "../services/thumbnailCache";
import type {
  ArtifactReuseTarget,
  AssetRecord,
  CachedArtifactSummary,
  HdRefineTier,
  JobProgressSnapshot,
  PromptEnhanceMode,
  PromptEnhanceVisualItem,
  PromptLlmConfigPublic,
  QueueEstimateResponse,
  RecipeCatalog,
  ResidentModelInfo,
  StoredJobEntry,
  StoredJobParams,
  SystemStatusResponse,
  WorkbenchTab,
} from "../types";
import {
  type CachedMentionSource,
  type Fl2vaMentionHandlers,
  type Fl2vaPickedSource,
  type MentionMediaKind,
  type UploadedMentionSource,
} from "./PromptMentionTextarea";
import { TelaImageTab, type TelaImageDraft } from "./TelaImageTab";
import { noiseDraft } from "./TelaNoise";
import { TelaTab, type TelaDraft } from "./TelaTab";
import { EnhancePromptAction } from "./WorkbenchPrimitives";

export interface WorkbenchHandle {
  applyResidentModel: (
    model: ResidentModelInfo,
    parked?: boolean,
    customToast?: string
  ) => void;
  applyReuseJob: (entry: StoredJobEntry, randomizeSeed?: boolean) => void;
  applyHdRefineJob: (entry: StoredJobEntry, tier: HdRefineTier) => void;
  addArtifactToReference: (
    jobId: string,
    artifact: CachedArtifactSummary,
    target: ArtifactReuseTarget
  ) => Promise<void>;
}

interface WorkbenchCardProps {
  system: SystemStatusResponse | null;
  refresh: () => void;
  storedJobs?: StoredJobEntry[];
  promptLlmConfig?: PromptLlmConfigPublic | null;
  workbenchRef?: RefObject<WorkbenchHandle | null>;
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
  storedJobs = [],
  promptLlmConfig = null,
  workbenchRef,
  onOpenPromptLlmSettings,
  onJobSubmitted,
}: WorkbenchCardProps) {
  const cardRef = useRef<HTMLDivElement>(null);
  const serverAssetMapRef = useRef<WeakMap<File, string>>(new WeakMap());

  const [activeTab, setActiveTab] = useState<WorkbenchTab>("tela");
  const [tela, setTela] = useState<TelaDraft>({
    videoEngine: "tela",
    wanPreset: "lightning4",
    negativePrompt: "",
    guidanceScale: 4.0,
    guidanceScale2: 3.0,
    videoMode: "t2v",
    prompt: "",
    dynamicPrompts: true,
    dynamicPromptMode: "random",
    ...noiseDraft(),
    width: 1280,
    height: 768,
    durationSec: 5,
    generateAudio: true,
    audioMode: "auto",
    steps: null,
    count: 1,
    firstFrameFiles: [],
    lastFrameFiles: [],
    refImageFiles: [],
    refVideoFiles: [],
    refAudioFiles: [],
    extendVideoFiles: [],
    extendAnchor: "tail",
    extendSoft: true,
    dubVideoFiles: [],
    canvasVideoFiles: [],
    maskFiles: [],
    denoise: 1.0,
    maskFeather: 8,
    maskInvert: false,
    facefix: false,
    remakePins: "",
    batch: false,
  });

  const [telaImage, setTelaImage] = useState<TelaImageDraft>({
    modelFamily: "tela-image",
    imageQuant: "int8",
    prompt: "",
    dynamicPrompts: true,
    dynamicPromptMode: "random",
    ...noiseDraft(),
    width: 1024,
    height: 1024,
    count: 1,
    steps: null,
    mode: "quality",
    snapback: true,
    matchRefSize: false,
    removeBackground: false,
    nativeRgba: false,
    mattingModel: "ben2",
    refFiles: [],
    canvasFile: null,
    maskFile: null,
    denoise: 1.0,
    maskFeather: 8,
    maskInvert: false,
    facefix: false,
  });

  const [maskEditorTrigger, setMaskEditorTrigger] = useState(0);

  const [catalog, setCatalog] = useState<RecipeCatalog>();
  const [catalogError, setCatalogError] = useState("");
  const [enhancingMode, setEnhancingMode] = useState<PromptEnhanceMode | null>(
    null
  );
  const [submitEstimate, setSubmitEstimate] =
    useState<QueueEstimateResponse | null>(null);
  const estimateSeqRef = useRef(0);

  const telaRef = useRef(tela);
  telaRef.current = tela;
  const telaImageRef = useRef(telaImage);
  telaImageRef.current = telaImage;
  const catalogRef = useRef(catalog);
  catalogRef.current = catalog;

  useEffect(() => {
    let live = true;
    setCatalogError("");
    listBenchmarkOptions()
      .json()
      .then((data) => {
        if (live) setCatalog(data);
      })
      .catch((e: unknown) => {
        if (live) {
          setCatalogError(e instanceof Error ? e.message : "读取配方目录失败");
        }
      });
    return () => {
      live = false;
    };
  }, []);

  const cachedAllMentions = useMemo<CachedMentionSource[]>(() => {
    const list: CachedMentionSource[] = [];
    for (const job of storedJobs) {
      for (const art of job.artifacts ?? []) {
        if (art.filename === "thumb.webp") continue;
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

  const ref2vaUploadedMentions = useMemo<UploadedMentionSource[]>(
    () => [
      ...tela.refImageFiles.map((file, idx) => ({
        id: `ref2va-img-${idx}-${file.name}-${file.size}`,
        tag: `<Picture ${idx + 1}>`,
        filename: file.name,
        kind: "image" as const,
        file,
      })),
      ...tela.refVideoFiles.map((file, idx) => ({
        id: `ref2va-vid-${idx}-${file.name}-${file.size}`,
        tag: `<Video ${idx + 1}>`,
        filename: file.name,
        kind: "video" as const,
        file,
      })),
      ...tela.refAudioFiles.map((file, idx) => ({
        id: `ref2va-aud-${idx}-${file.name}-${file.size}`,
        tag: `<Audio ${idx + 1}>`,
        filename: file.name,
        kind: "audio" as const,
        file,
      })),
    ],
    [tela.refImageFiles, tela.refVideoFiles, tela.refAudioFiles]
  );

  const fl2vaUploadedMentions = useMemo<UploadedMentionSource[]>(
    () => [
      ...tela.firstFrameFiles.map((file, idx) => ({
        id: `fl2va-first-${idx}-${file.name}-${file.size}`,
        tag: "首帧",
        filename: file.name,
        kind: "image" as const,
        file,
      })),
      ...tela.lastFrameFiles.map((file, idx) => ({
        id: `fl2va-last-${idx}-${file.name}-${file.size}`,
        tag: "尾帧",
        filename: file.name,
        kind: "image" as const,
        file,
      })),
    ],
    [tela.firstFrameFiles, tela.lastFrameFiles]
  );

  const ideogramUploadedMentions = useMemo<UploadedMentionSource[]>(
    () =>
      telaImage.refFiles.map((file, idx) => ({
        id: `ideogram-ref-${idx}-${file.name}-${file.size}`,
        tag:
          telaImage.modelFamily === "qwen-image-2.1-turbo"
            ? `<image${idx + 1}>`
            : telaImage.modelFamily === "flux-3-klein"
              ? `image ${idx + 1}`
              : `<Picture ${idx + 1}>`,
        filename: file.name,
        kind: "image" as const,
        file,
      })),
    [telaImage.refFiles, telaImage.modelFamily]
  );

  const resolveCachedArtifactZeroUpload = useCallback(
    async (
      jobId: string,
      artifact: CachedArtifactSummary
    ): Promise<File | null> => {
      try {
        let zeroUploadAssetId: string | null = null;
        try {
          const rec = await createAssetFromArtifact({
            body: {
              job_id: jobId,
              filename: artifact.filename,
              source: "artifact",
              extract_frame: "none",
            },
          }).json();
          zeroUploadAssetId = rec.asset_id;
        } catch {
          // 服务端已清理旧产物时回退本地缩略图上传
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
        if (artifact.content_type.startsWith("image/")) {
          void recordRecentReferenceFiles([file], {
            sourceJobId: jobId,
            sourceFilename: artifact.filename,
            sourceKind: "artifact",
          });
        }
        return file;
      } catch (err) {
        toast.error("引用产物失败", {
          description: err instanceof Error ? err.message : "请稍后重试",
        });
        return null;
      }
    },
    []
  );

  const resolveFl2vaPickedFile = useCallback(
    async (src: Fl2vaPickedSource): Promise<File | null> => {
      if (src.group === "uploaded") {
        return src.file;
      }
      return resolveCachedArtifactZeroUpload(src.jobId, src.artifact);
    },
    [resolveCachedArtifactZeroUpload]
  );

  const fl2vaMentionHandlers = useMemo<Fl2vaMentionHandlers>(
    () => ({
      async onSetFirstFrame(src) {
        const file = await resolveFl2vaPickedFile(src);
        if (!file) return;
        setTela((prev) => ({
          ...prev,
          videoMode: "fl2va",
          recipe:
            prev.recipe?.decoder === "dwd" && catalogRef.current?.quality_tela
              ? catalogRef.current.quality_tela
              : prev.recipe,
          firstFrameFiles: [file],
          batch: false,
        }));
        toast.success("已设为首帧画面并切换到首尾帧图生模式");
      },
      async onSetLastFrame(src) {
        const file = await resolveFl2vaPickedFile(src);
        if (!file) return;
        setTela((prev) => ({
          ...prev,
          videoMode: "fl2va",
          recipe:
            prev.recipe?.decoder === "dwd" && catalogRef.current?.quality_tela
              ? catalogRef.current.quality_tela
              : prev.recipe,
          lastFrameFiles: [file],
          batch: false,
        }));
        toast.success("已设为尾帧画面并切换到首尾帧图生模式");
      },
      async onSwitchToRef2va(src) {
        const file = await resolveFl2vaPickedFile(src);
        if (!file) return null;
        const currentCount = telaRef.current.refImageFiles.length;
        if (currentCount >= 8) {
          toast.warning("Ref2VA 最多支持 8 张参考图片");
          return null;
        }
        const nextIdx = currentCount + 1;
        setTela((prev) => ({
          ...prev,
          videoMode: "ref2va",
          refImageFiles: [...prev.refImageFiles, file].slice(0, 8),
          batch: false,
        }));
        const tag = `<Picture ${nextIdx}>`;
        toast.success(`已切换到 Ref2VA 多参考模式并插入 ${tag}`);
        return tag;
      },
    }),
    [resolveFl2vaPickedFile]
  );

  const handleSelectCachedForRef2va = useCallback(
    async (
      jobId: string,
      artifact: CachedArtifactSummary,
      kind: MentionMediaKind
    ): Promise<string | null> => {
      const current = telaRef.current;
      if (kind === "image" && current.refImageFiles.length >= 8) {
        toast.warning("Ref2VA 最多支持 8 张参考图片");
        return null;
      }
      if (kind === "video" && current.refVideoFiles.length >= 4) {
        toast.warning("Ref2VA 最多支持 4 段参考视频");
        return null;
      }
      if (kind === "audio" && current.refAudioFiles.length >= 4) {
        toast.warning("Ref2VA 最多支持 4 段参考音频");
        return null;
      }

      const file = await resolveCachedArtifactZeroUpload(jobId, artifact);
      if (!file) return null;

      if (kind === "image") {
        const nextIdx = telaRef.current.refImageFiles.length + 1;
        if (nextIdx > 8) {
          toast.warning("Ref2VA 最多支持 8 张参考图片");
          return null;
        }
        setTela((prev) => ({
          ...prev,
          refImageFiles: [...prev.refImageFiles, file].slice(0, 8),
        }));
        return `<Picture ${nextIdx}>`;
      }
      if (kind === "video") {
        const nextIdx = telaRef.current.refVideoFiles.length + 1;
        if (nextIdx > 4) {
          toast.warning("Ref2VA 最多支持 4 段参考视频");
          return null;
        }
        setTela((prev) => ({
          ...prev,
          refVideoFiles: [...prev.refVideoFiles, file].slice(0, 4),
        }));
        return `<Video ${nextIdx}>`;
      }
      const nextIdx = telaRef.current.refAudioFiles.length + 1;
      if (nextIdx > 4) {
        toast.warning("Ref2VA 最多支持 4 段参考音频");
        return null;
      }
      setTela((prev) => ({
        ...prev,
        refAudioFiles: [...prev.refAudioFiles, file].slice(0, 4),
      }));
      return `<Audio ${nextIdx}>`;
    },
    [resolveCachedArtifactZeroUpload]
  );

  const handleSelectCachedForIdeogram = useCallback(
    async (
      jobId: string,
      artifact: CachedArtifactSummary,
      kind: MentionMediaKind
    ): Promise<string | null> => {
      if (kind !== "image") return null;
      const curFam = telaImageRef.current.modelFamily;
      const maxRefs = curFam === "ideogram-4.6" ? 4 : 8;
      if (telaImageRef.current.refFiles.length >= maxRefs) {
        toast.warning(`当前模型最多支持 ${maxRefs} 张参考图`);
        return null;
      }
      const file = await resolveCachedArtifactZeroUpload(jobId, artifact);
      if (!file) return null;
      const nextIdx = telaImageRef.current.refFiles.length + 1;
      if (nextIdx > maxRefs) {
        toast.warning(`当前模型最多支持 ${maxRefs} 张参考图`);
        return null;
      }
      setTelaImage((prev) => ({
        ...prev,
        refFiles: [...prev.refFiles, file].slice(0, maxRefs),
      }));
      return curFam === "tela-image" || curFam === "ideogram-4.6"
        ? `<Picture ${nextIdx}>`
        : curFam === "qwen-image-2.1-turbo"
          ? `<image${nextIdx}>`
          : `image ${nextIdx}`;
    },
    [resolveCachedArtifactZeroUpload]
  );

  const scrollIntoViewSmooth = () => {
    cardRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const resolveAssetId = async (file: File): Promise<string> => {
    const existingId = serverAssetMapRef.current.get(file);
    if (existingId) return existingId;
    const uploaded = await uploadReferenceAsset({ body: { file } }).json();
    serverAssetMapRef.current.set(file, uploaded.asset_id);
    return uploaded.asset_id;
  };

  const prepareRecentReferenceFile = useCallback(
    async (item: RecentReferenceItem, file: File): Promise<File> => {
      if (item.sourceJobId && item.sourceFilename) {
        try {
          const rec = await createAssetFromArtifact({
            body: {
              job_id: item.sourceJobId,
              filename: item.sourceFilename,
              source: item.sourceKind ?? "artifact",
              extract_frame: "none",
            },
          }).json();
          serverAssetMapRef.current.set(file, rec.asset_id);
        } catch {
          // 服务端旧任务若已删除，提交时自动回退上传本地缓存的 File
        }
      }
      void recordRecentReferenceFiles([file], {
        sourceJobId: item.sourceJobId,
        sourceFilename: item.sourceFilename,
        sourceKind: item.sourceKind,
      });
      return file;
    },
    []
  );

  const effectiveVideoRecipe = useMemo(() => {
    if (tela.videoEngine === "wan22") {
      const isI2v = tela.videoMode === "fl2va";
      if (isI2v) {
        return tela.wanPreset === "lightning8"
          ? catalog?.wan22_i2v_quality
          : tela.wanPreset === "native"
            ? catalog?.wan22_i2v_native
            : catalog?.wan22_i2v_default;
      }
      return tela.wanPreset === "lightning8"
        ? catalog?.wan22_t2v_quality
        : tela.wanPreset === "native"
          ? catalog?.wan22_t2v_native
          : catalog?.wan22_t2v_default;
    }
    const isRemake = tela.videoMode === "remake";
    const isRef2va = tela.videoMode === "ref2va";
    const isFl2va = tela.videoMode === "fl2va";
    const isExtendOrDub =
      tela.videoMode === "extend" || tela.videoMode === "dub";
    const raw = isRemake
      ? (tela.remakeRecipe ?? catalog?.viggle_swap_default)
      : isRef2va
        ? (tela.ref2vaRecipe ?? catalog?.ref2va_default)
        : (tela.recipe ?? catalog?.default_tela);
    if (raw && (isFl2va || isExtendOrDub) && raw.decoder === "dwd") {
      return catalog?.quality_tela ?? raw;
    }
    return raw;
  }, [
    tela.videoEngine,
    tela.wanPreset,
    tela.videoMode,
    tela.remakeRecipe,
    tela.ref2vaRecipe,
    tela.recipe,
    catalog,
  ]);

  const effectiveImageRecipe = useMemo(() => {
    if (telaImage.modelFamily === "ideogram-4.6") {
      return catalog?.image_ideogram
        ? {
            ...catalog.image_ideogram,
            snapback: (telaImage.snapback ? "on" : "off") as "on" | "off",
          }
        : undefined;
    }
    if (telaImage.modelFamily === "qwen-image-2.1-turbo") {
      return catalog?.image_qwen_image_21_turbo;
    }
    if (telaImage.modelFamily === "flux-3-klein") {
      return catalog?.image_flux3_klein;
    }
    if (telaImage.modelFamily === "krea-2-turbo") {
      return catalog?.image_krea2_turbo;
    }
    const targetModel: "tela-image" | "tela-image-w4a8" =
      telaImage.imageQuant === "int4" ? "tela-image-w4a8" : "tela-image";
    const pixels = telaImage.width * telaImage.height;
    const fast =
      catalog && pixels >= (catalog.image_fast_large_pixels ?? 0)
        ? catalog.image_fast_large
        : catalog?.image_fast;
    if (telaImage.mode === "quality") {
      const base =
        telaImage.imageQuant === "int4" && catalog?.image_int4_quality
          ? catalog.image_int4_quality
          : (catalog?.image_quality ?? fast);
      return base ? { ...base, model: targetModel } : undefined;
    }
    if (telaImage.mode === "balanced") {
      const base =
        telaImage.imageQuant === "int4" && catalog?.image_int4_balanced
          ? catalog.image_int4_balanced
          : (catalog?.image_balanced ?? fast);
      return base ? { ...base, model: targetModel } : undefined;
    }
    if (telaImage.mode === "custom") {
      const base = telaImage.custom ?? fast;
      return base ? { ...base, model: targetModel } : undefined;
    }
    return fast ? { ...fast, model: targetModel } : undefined;
  }, [
    telaImage.modelFamily,
    telaImage.imageQuant,
    telaImage.snapback,
    telaImage.width,
    telaImage.height,
    telaImage.mode,
    telaImage.custom,
    catalog,
  ]);

  const queueTotalQueued = system?.queue.total_queued ?? 0;
  const queueRunningFeature = system?.queue.running_feature ?? null;
  const queueResidentModelId = system?.queue.resident_model?.model_id ?? null;
  const queueParked = Boolean(system?.queue.tela_parked);

  useEffect(() => {
    if (!catalog) return;
    const activeRecipe =
      activeTab === "image_tela" ? effectiveImageRecipe : effectiveVideoRecipe;
    if (!activeRecipe) return;

    const seq = ++estimateSeqRef.current;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      const payload =
        activeTab === "image_tela"
          ? {
              tab: "image_tela" as const,
              recipe: { ...activeRecipe },
              width: telaImage.width,
              height: telaImage.height,
              steps:
                telaImage.modelFamily === "ideogram-4.6"
                  ? (telaImage.steps ?? 12)
                  : telaImage.modelFamily === "qwen-image-2.1-turbo" ||
                      telaImage.modelFamily === "krea-2-turbo"
                    ? (telaImage.steps ?? 8)
                    : telaImage.modelFamily === "flux-3-klein"
                      ? (telaImage.steps ?? 16)
                      : 6,
              count: telaImage.count,
              remove_background: telaImage.removeBackground,
              matting_model: telaImage.mattingModel,
            }
          : {
              tab: "tela" as const,
              recipe: { ...activeRecipe },
              video_mode: tela.videoMode,
              width: tela.width,
              height: tela.height,
              duration_sec: tela.durationSec,
              steps: tela.steps,
              count: tela.count,
            };
      void estimateSubmission({ body: payload })
        .json()
        .then((res) => {
          if (!cancelled && seq === estimateSeqRef.current) {
            setSubmitEstimate(res);
          }
        })
        .catch(() => {
          if (!cancelled && seq === estimateSeqRef.current) {
            setSubmitEstimate(null);
          }
        });
    }, 400);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    catalog,
    activeTab,
    effectiveImageRecipe,
    effectiveVideoRecipe,
    tela.videoMode,
    tela.width,
    tela.height,
    tela.durationSec,
    tela.steps,
    tela.count,
    telaImage.modelFamily,
    telaImage.width,
    telaImage.height,
    telaImage.steps,
    telaImage.count,
    telaImage.removeBackground,
    telaImage.mattingModel,
    queueTotalQueued,
    queueRunningFeature,
    queueResidentModelId,
    queueParked,
  ]);

  const submitEstimateHint = submitEstimate?.summary?.trim() ?? "";

  const isExternalLlmReady = Boolean(
    promptLlmConfig?.configured && promptLlmConfig.enabled
  );

  const handleEnhanceVideoPrompt = async () => {
    const trimmed = tela.prompt.trim();
    if (!trimmed) {
      toast.warning("请先输入简短的画面想法再润色");
      return;
    }
    const mode: PromptEnhanceMode =
      tela.videoMode === "t2v" ? "video_gen" : "video_edit";
    setEnhancingMode(mode);
    try {
      const visualInputs: PromptEnhanceVisualItem[] = [];
      const refImages =
        tela.videoMode === "fl2va"
          ? [...tela.firstFrameFiles, ...tela.lastFrameFiles]
          : tela.videoMode === "ref2va" || tela.videoMode === "remake"
            ? tela.refImageFiles
            : [];
      if (isExternalLlmReady && refImages.length > 0) {
        for (let i = 0; i < Math.min(refImages.length, 4); i++) {
          const file = refImages[i];
          if (!file) continue;
          const dataUrl = await compressImageFileForVision(file);
          if (dataUrl) {
            const label =
              tela.videoMode === "fl2va"
                ? i === 0
                  ? "First Frame"
                  : "Last Frame"
                : `<Picture ${i + 1}>`;
            visualInputs.push({ label, data_url: dataUrl });
          }
        }
      }
      const isWan22Engine = tela.videoEngine === "wan22";
      const targetModel =
        effectiveVideoRecipe?.model ??
        (isWan22Engine
          ? tela.videoMode === "fl2va"
            ? "wan2.2-i2v-a14b"
            : "wan2.2-t2v-a14b"
          : tela.videoMode === "ref2va"
            ? "tela-ref2va-int8"
            : "tela-pih3");
      const resp = await enhancePrompt({
        body: {
          prompt: trimmed,
          mode,
          language: "auto",
          feature_id: isWan22Engine ? "video_diffusers" : "video_tela",
          target_model: targetModel,
          video_mode: isWan22Engine
            ? tela.videoMode === "fl2va"
              ? "fl2va"
              : "t2v"
            : tela.videoMode,
          width: tela.width,
          height: tela.height,
          duration_sec: tela.durationSec,
          steps: tela.steps,
          generate_audio: isWan22Engine ? false : tela.generateAudio,
          audio_mode: isWan22Engine ? "none" : tela.audioMode,
          has_first_frame:
            tela.videoMode === "fl2va" && tela.firstFrameFiles.length > 0,
          has_last_frame:
            tela.videoMode === "fl2va" && tela.lastFrameFiles.length > 0,
          ref_image_count: refImages.length,
          ref_video_count:
            !isWan22Engine &&
            (tela.videoMode === "ref2va" || tela.videoMode === "remake")
              ? tela.refVideoFiles.length
              : 0,
          ref_audio_count:
            !isWan22Engine && tela.videoMode === "ref2va"
              ? tela.refAudioFiles.length
              : 0,
          recipe: effectiveVideoRecipe ? { ...effectiveVideoRecipe } : null,
          visual_inputs: visualInputs,
        },
      }).json();
      setTela((prev) => ({
        ...prev,
        prompt: resp.enhanced_prompt,
        negativePrompt:
          prev.videoEngine === "wan22" &&
          prev.wanPreset === "native" &&
          resp.negative_prompt
            ? resp.negative_prompt
            : prev.negativePrompt,
      }));
      toast.success(
        resp.used_model
          ? `已润色 · ${resp.scene_label || resp.model_name || "外接模型"}`
          : "已按模板补全视频描述",
        { description: resp.note }
      );
    } catch (err) {
      toast.error("提示词润色失败", {
        description: err instanceof Error ? err.message : "请求失败",
      });
    } finally {
      setEnhancingMode(null);
    }
  };

  const handleEnhanceImagePrompt = async () => {
    const trimmed = telaImage.prompt.trim();
    if (!trimmed) {
      toast.warning("请先输入简短的画面想法再润色");
      return;
    }
    const isIdeogram = telaImage.modelFamily === "ideogram-4.6";
    const isDiffusersFam =
      telaImage.modelFamily === "qwen-image-2.1-turbo" ||
      telaImage.modelFamily === "flux-3-klein" ||
      telaImage.modelFamily === "krea-2-turbo";
    const isKrea2 = telaImage.modelFamily === "krea-2-turbo";
    const hasEditInputs =
      !isKrea2 &&
      (telaImage.refFiles.length > 0 || telaImage.canvasFile !== null);
    const mode: PromptEnhanceMode = hasEditInputs ? "image_edit" : "image_t2i";
    setEnhancingMode(mode);
    try {
      const visualInputs: PromptEnhanceVisualItem[] = [];
      if (isExternalLlmReady && hasEditInputs) {
        const visionFiles = [
          ...(telaImage.canvasFile ? [telaImage.canvasFile] : []),
          ...telaImage.refFiles,
        ];
        for (let i = 0; i < Math.min(visionFiles.length, 4); i++) {
          const file = visionFiles[i];
          if (!file) continue;
          const dataUrl = await compressImageFileForVision(file);
          if (dataUrl) {
            visualInputs.push({
              label:
                telaImage.canvasFile && i === 0
                  ? "Canvas Image"
                  : `Reference Image ${telaImage.canvasFile ? i : i + 1}`,
              data_url: dataUrl,
            });
          }
        }
      }
      const resp = await enhancePrompt({
        body: {
          prompt: trimmed,
          mode,
          language: "auto",
          feature_id: isIdeogram
            ? "image_ideogram"
            : isDiffusersFam
              ? "image_diffusers"
              : "image_t2i",
          target_model: telaImage.modelFamily,
          width: telaImage.width,
          height: telaImage.height,
          steps: isIdeogram
            ? (telaImage.steps ?? 12)
            : telaImage.modelFamily === "qwen-image-2.1-turbo" ||
                telaImage.modelFamily === "krea-2-turbo"
              ? (telaImage.steps ?? 8)
              : telaImage.modelFamily === "flux-3-klein"
                ? (telaImage.steps ?? 16)
                : 6,
          ref_image_count: isKrea2 ? 0 : telaImage.refFiles.length,
          remove_background: telaImage.removeBackground,
          native_rgba:
            telaImage.modelFamily === "qwen-image-2.1-turbo" &&
            telaImage.nativeRgba,
          has_canvas: telaImage.canvasFile !== null,
          has_mask:
            telaImage.canvasFile !== null && telaImage.maskFile !== null,
          denoise: telaImage.canvasFile !== null ? telaImage.denoise : null,
          facefix: Boolean(
            telaImage.canvasFile && telaImage.maskFile && telaImage.facefix
          ),
          recipe: effectiveImageRecipe ? { ...effectiveImageRecipe } : null,
          visual_inputs: visualInputs,
        },
      }).json();
      setTelaImage((prev) => ({ ...prev, prompt: resp.enhanced_prompt }));
      toast.success(
        resp.used_model
          ? `已润色 · ${resp.scene_label || resp.model_name || "外接模型"}`
          : "已按模板补全画面细节",
        { description: resp.note }
      );
    } catch (err) {
      toast.error("提示词润色失败", {
        description: err instanceof Error ? err.message : "请求失败",
      });
    } finally {
      setEnhancingMode(null);
    }
  };

  const applyResidentModel = useCallback(
    (model: ResidentModelInfo, parked = false, customToast?: string) => {
      if (model.tab === "image_tela") {
        const isIdeogram = model.model_id === "ideogram-4.6";
        const isQwen21 = model.model_id === "qwen-image-2.1-turbo";
        const isFlux3 = model.model_id === "flux-3-klein";
        const isKrea2 = model.model_id === "krea-2-turbo";
        const isDiffusers = isQwen21 || isFlux3 || isKrea2;
        const isImgInt4 = model.model_id === "tela-image-w4a8";
        const parsedImg = readImageRecipe(model.recipe);
        setActiveTab("image_tela");
        setTelaImage((prev) => {
          const nextStep = isIdeogram || isFlux3 || isKrea2 ? 16 : 32;
          const nextMin = isDiffusers ? 512 : 256;
          const nextMax = isIdeogram ? 4096 : isDiffusers ? 2048 : 3552;
          const snap = (v: number) =>
            Math.min(
              nextMax,
              Math.max(nextMin, Math.round(v / nextStep) * nextStep)
            );
          return {
            ...prev,
            modelFamily: isIdeogram
              ? "ideogram-4.6"
              : isQwen21
                ? "qwen-image-2.1-turbo"
                : isFlux3
                  ? "flux-3-klein"
                  : isKrea2
                    ? "krea-2-turbo"
                    : "tela-image",
            width: snap(prev.width),
            height: snap(prev.height),
            nativeRgba: isQwen21 ? prev.nativeRgba : false,
            removeBackground:
              !isQwen21 && prev.nativeRgba ? true : prev.removeBackground,
            imageQuant:
              isIdeogram || isDiffusers
                ? prev.imageQuant
                : isImgInt4
                  ? "int4"
                  : "int8",
            steps:
              isIdeogram || isDiffusers
                ? (parsedImg?.steps ?? prev.steps)
                : null,
            snapback: isIdeogram
              ? parsedImg?.snapback !== "off"
              : prev.snapback,
            mode:
              !isIdeogram && !isDiffusers && parsedImg ? "custom" : prev.mode,
            custom:
              !isIdeogram && !isDiffusers && parsedImg
                ? parsedImg
                : prev.custom,
          };
        });
      } else {
        const parsedVid = readTelaRecipe(model.recipe);
        const isWan22Model =
          model.model_id === "wan2.2-t2v-a14b" ||
          model.model_id === "wan2.2-i2v-a14b";
        if (isWan22Model) {
          const isI2v = model.model_id === "wan2.2-i2v-a14b";
          const nextWanPreset =
            parsedVid?.sampler === "wan-lightning8"
              ? "lightning8"
              : parsedVid?.sampler === "wan-native"
                ? "native"
                : "lightning4";
          setActiveTab("tela");
          setTela((prev) => {
            const snapWan = (v: number) =>
              Math.min(1280, Math.max(480, Math.round(v / 16) * 16));
            const useDefault = prev.width === 1280 && prev.height === 768;
            return {
              ...prev,
              videoEngine: "wan22",
              wanPreset: nextWanPreset,
              videoMode: isI2v ? "fl2va" : "t2v",
              width: useDefault ? 832 : snapWan(prev.width),
              height: useDefault ? 480 : snapWan(prev.height),
              durationSec: Math.min(6, Math.max(2, Math.round(prev.durationSec))),
              strength:
                prev.strength > 0 && prev.strength < 100 ? 100 : prev.strength,
              steps: null,
              batch: false,
            };
          });
        } else {
          const isRemake =
            model.model_id === "tela-viggle-swap-w4a8" ||
            model.model_id === "tela-viggle-edit-w4a8" ||
            model.video_mode === "remake";
          const isRef2va =
            !isRemake &&
            (model.model_id === "tela-ref2va-int8" ||
              model.model_id === "tela-ref2va-w4a8" ||
              model.model_id === "tela-ref2va-singularity-v3" ||
              model.video_mode === "ref2va");
          const nextMode = isRemake
            ? "remake"
            : isRef2va
              ? "ref2va"
              : model.video_mode === "fl2va"
                ? "fl2va"
                : "t2v";
          setActiveTab("tela");
          setTela((prev) => ({
            ...prev,
            videoEngine: "tela",
            videoMode: nextMode,
            width:
              prev.videoEngine === "wan22"
                ? Math.min(1920, Math.max(256, Math.round(prev.width / 32) * 32))
                : prev.width,
            height:
              prev.videoEngine === "wan22"
                ? Math.min(
                    1920,
                    Math.max(256, Math.round(prev.height / 32) * 32)
                  )
                : prev.height,
            durationSec: Math.min(15, Math.max(3, Math.round(prev.durationSec))),
            steps: null,
            recipe: !isRef2va && !isRemake && parsedVid ? parsedVid : prev.recipe,
            ref2vaRecipe: isRef2va && parsedVid ? parsedVid : prev.ref2vaRecipe,
            remakeRecipe: isRemake && parsedVid ? parsedVid : prev.remakeRecipe,
            batch: false,
          }));
        }
      }
      toast.success(
        customToast ??
          (parked
            ? `已切换至热停泊模型：${model.short_label}（秒级恢复）`
            : `已切换至显存驻留模型：${model.short_label}（零重载直出）`)
      );
      scrollIntoViewSmooth();
    },
    []
  );

  useImperativeHandle(
    workbenchRef,
    () => ({
      applyResidentModel,

      applyReuseJob(entry: StoredJobEntry, randomizeSeed = false) {
        const p = entry.params;
        const refs = entry.references ?? [];
        const isImg =
          entry.feature_id.startsWith("image") || p?.tab === "image_tela";
        const dynamicTemplate = p?.dynamic_prompt_template?.trim() ?? "";
        const reuseDynamicTemplate = Boolean(randomizeSeed && dynamicTemplate);
        const nextPrompt = reuseDynamicTemplate
          ? p!.dynamic_prompt_template!
          : entry.prompt;

        const loadRefsZeroUpload = async () => {
          const loaded = await Promise.all(
            refs.map(async (ref) => {
              try {
                let zeroUploadAssetId: string | null = null;
                try {
                  const rec = await createAssetFromArtifact({
                    body: {
                      job_id: entry.job_id,
                      filename: ref.filename,
                      source: "reference",
                      extract_frame: "none",
                    },
                  }).json();
                  zeroUploadAssetId = rec.asset_id;
                } catch {
                  // 服务端不可零上传时回退前端上传
                }
                const file = await fetchJobReferenceAsFile(ref);
                if (zeroUploadAssetId) {
                  serverAssetMapRef.current.set(file, zeroUploadAssetId);
                }
                if (
                  ref.role === "image" ||
                  ref.role === "first_frame" ||
                  ref.role === "last_frame"
                ) {
                  void recordRecentReferenceFiles([file], {
                    sourceJobId: entry.job_id,
                    sourceFilename: ref.filename,
                    sourceKind: "reference",
                  });
                }
                return { ref, file };
              } catch {
                return null;
              }
            })
          );
          return loaded.filter(
            (item): item is { ref: (typeof refs)[number]; file: File } =>
              item !== null
          );
        };

        if (isImg) {
          const isIdeogram =
            entry.feature_id === "image_ideogram" ||
            p?.image_recipe?.model === "ideogram-4.6";
          const isQwen21 = p?.image_recipe?.model === "qwen-image-2.1-turbo";
          const isFlux3 = p?.image_recipe?.model === "flux-3-klein";
          const isKrea2 = p?.image_recipe?.model === "krea-2-turbo";
          const isDiffusersImg = isQwen21 || isFlux3 || isKrea2;
          setActiveTab("image_tela");
          setTelaImage((prev) => ({
            ...prev,
            modelFamily: isIdeogram
              ? "ideogram-4.6"
              : isQwen21
                ? "qwen-image-2.1-turbo"
                : isFlux3
                  ? "flux-3-klein"
                  : isKrea2
                    ? "krea-2-turbo"
                    : "tela-image",
            imageQuant:
              p?.image_recipe?.model === "tela-image-w4a8" ? "int4" : "int8",
            prompt: nextPrompt || prev.prompt,
            dynamicPrompts: reuseDynamicTemplate ? true : prev.dynamicPrompts,
            dynamicPromptMode: reuseDynamicTemplate
              ? (p?.dynamic_prompt_mode ?? "random")
              : prev.dynamicPromptMode,
            ...noiseDraft(p, randomizeSeed),
            width: p?.width && p.width >= 256 ? p.width : prev.width,
            height: p?.height && p.height >= 256 ? p.height : prev.height,
            steps: isIdeogram || isDiffusersImg ? (p?.steps ?? null) : null,
            mode:
              !isIdeogram && !isDiffusersImg && p?.image_recipe
                ? "custom"
                : "quality",
            custom:
              !isIdeogram && !isDiffusersImg && p?.image_recipe
                ? p.image_recipe
                : prev.custom,
            snapback: p?.image_recipe?.snapback !== "off",
            matchRefSize: Boolean(p?.match_ref_size),
            removeBackground: Boolean(p?.remove_background),
            mattingModel: p?.matting_model ?? prev.mattingModel,
            refFiles: [],
            canvasFile: null,
            maskFile: null,
            denoise: typeof p?.denoise === "number" ? p.denoise : 1.0,
            facefix: Boolean(p?.facefix),
          }));
          scrollIntoViewSmooth();
          if (refs.length > 0) {
            const maxRefRestore = isIdeogram ? 4 : 8;
            void loadRefsZeroUpload().then((items) => {
              const refFiles = items
                .filter((it) => it.ref.role === "image")
                .map((it) => it.file)
                .slice(0, maxRefRestore);
              const canvasItem = items.find((it) => it.ref.role === "canvas");
              const maskItem = items.find((it) => it.ref.role === "mask");
              const totalRestored =
                refFiles.length + (canvasItem ? 1 : 0) + (maskItem ? 1 : 0);
              if (totalRestored > 0) {
                setTelaImage((prev) => ({
                  ...prev,
                  refFiles,
                  canvasFile: canvasItem?.file ?? prev.canvasFile,
                  maskFile: maskItem?.file ?? prev.maskFile,
                }));
                if (reuseDynamicTemplate) {
                  toast.success("已按原动态模板换种子抽卡", {
                    description: `已回填 ${totalRestored} 份参考/底图素材`,
                  });
                } else {
                  toast.success(
                    randomizeSeed
                      ? `已填入同款设置并回填 ${totalRestored} 份素材（已换种子）`
                      : `已填入同款设置并回填 ${totalRestored} 份素材`
                  );
                }
              } else {
                toast.warning("已填入同款设置，但参考图回填失败");
              }
            });
          } else {
            toast.success(
              reuseDynamicTemplate
                ? "已按原动态模板换种子抽卡"
                : randomizeSeed
                  ? "已填入同款设置并换随机种子"
                  : "已填入同款图片设置"
            );
          }
          return;
        }

        setActiveTab("tela");
        const isWan22Job =
          entry.feature_id === "video_diffusers" ||
          p?.tela_recipe?.model === "wan2.2-t2v-a14b" ||
          p?.tela_recipe?.model === "wan2.2-i2v-a14b";
        const isRemakeRecipe =
          p?.tela_recipe?.model === "tela-viggle-swap-w4a8" ||
          p?.tela_recipe?.model === "tela-viggle-edit-w4a8";
        const isRef2vaRecipe =
          p?.tela_recipe?.model === "tela-ref2va-int8" ||
          p?.tela_recipe?.model === "tela-ref2va-w4a8" ||
          p?.tela_recipe?.model === "tela-ref2va-singularity-v3";
        const hasFl2vaRefs = refs.some(
          (r) => r.role === "first_frame" || r.role === "last_frame"
        );
        const hasRef2vaRefs = refs.some(
          (r) => r.role === "image" || r.role === "video" || r.role === "audio"
        );
        const nextVideoMode = isWan22Job
          ? p?.tela_recipe?.model === "wan2.2-i2v-a14b" || hasFl2vaRefs
            ? "fl2va"
            : "t2v"
          : (p?.video_mode ??
            (isRemakeRecipe
              ? "remake"
              : isRef2vaRecipe || hasRef2vaRefs
                ? "ref2va"
                : hasFl2vaRefs
                  ? "fl2va"
                  : "t2v"));
        const nextWanPreset =
          p?.tela_recipe?.sampler === "wan-lightning8"
            ? "lightning8"
            : p?.tela_recipe?.sampler === "wan-native"
              ? "native"
              : "lightning4";
        setTela((prev) => ({
          ...prev,
          videoEngine: isWan22Job ? "wan22" : "tela",
          wanPreset: isWan22Job ? nextWanPreset : prev.wanPreset,
          negativePrompt: isWan22Job
            ? (p?.negative_prompt ?? "")
            : prev.negativePrompt,
          guidanceScale:
            isWan22Job && typeof p?.guidance_scale === "number"
              ? p.guidance_scale
              : prev.guidanceScale,
          guidanceScale2:
            isWan22Job && typeof p?.guidance_scale_2 === "number"
              ? p.guidance_scale_2
              : prev.guidanceScale2,
          videoMode: nextVideoMode,
          remakePins: p?.remake_pins ?? "",
          prompt: nextPrompt || prev.prompt,
          dynamicPrompts: reuseDynamicTemplate ? true : prev.dynamicPrompts,
          dynamicPromptMode: reuseDynamicTemplate
            ? (p?.dynamic_prompt_mode ?? "random")
            : prev.dynamicPromptMode,
          ...noiseDraft(p, randomizeSeed),
          width: p?.width && p.width >= 256 ? p.width : prev.width,
          height: p?.height && p.height >= 256 ? p.height : prev.height,
          durationSec:
            typeof p?.duration_sec === "number" &&
            p.duration_sec >= (isWan22Job ? 2 : 3) &&
            p.duration_sec <= (isWan22Job ? 6 : 15)
              ? Math.round(p.duration_sec)
              : prev.durationSec,
          generateAudio:
            typeof p?.generate_audio === "boolean"
              ? p.generate_audio
              : prev.generateAudio,
          audioMode: p?.audio_mode ?? prev.audioMode,
          steps: typeof p?.steps === "number" ? p.steps : null,
          recipe:
            !isWan22Job && !isRef2vaRecipe && !isRemakeRecipe && p?.tela_recipe
              ? p.tela_recipe
              : prev.recipe,
          ref2vaRecipe:
            !isWan22Job && isRef2vaRecipe && p?.tela_recipe
              ? p.tela_recipe
              : prev.ref2vaRecipe,
          remakeRecipe:
            !isWan22Job && isRemakeRecipe && p?.tela_recipe
              ? p.tela_recipe
              : prev.remakeRecipe,
          firstFrameFiles: nextVideoMode === "fl2va" ? [] : prev.firstFrameFiles,
          lastFrameFiles: nextVideoMode === "fl2va" ? [] : prev.lastFrameFiles,
          refImageFiles:
            nextVideoMode === "ref2va" || nextVideoMode === "remake"
              ? []
              : prev.refImageFiles,
          refVideoFiles:
            nextVideoMode === "ref2va" || nextVideoMode === "remake"
              ? []
              : prev.refVideoFiles,
          refAudioFiles: nextVideoMode === "ref2va" ? [] : prev.refAudioFiles,
          extendVideoFiles:
            nextVideoMode === "extend" ? [] : prev.extendVideoFiles,
          extendAnchor: p?.extend_anchor ?? prev.extendAnchor,
          dubVideoFiles: nextVideoMode === "dub" ? [] : prev.dubVideoFiles,
          canvasVideoFiles: [],
          maskFiles: [],
          denoise: typeof p?.denoise === "number" ? p.denoise : 1.0,
          facefix: Boolean(p?.facefix),
          batch: false,
        }));
        scrollIntoViewSmooth();
        if (refs.length > 0) {
          void loadRefsZeroUpload().then((items) => {
            const firstFrame = items
              .filter((it) => it.ref.role === "first_frame")
              .map((it) => it.file)
              .slice(0, 1);
            const lastFrame = items
              .filter((it) => it.ref.role === "last_frame")
              .map((it) => it.file)
              .slice(0, 1);
            const refImages = items
              .filter((it) => it.ref.role === "image")
              .map((it) => it.file)
              .slice(0, 8);
            const refVideos = items
              .filter((it) => it.ref.role === "video")
              .map((it) => it.file)
              .slice(0, 4);
            const refAudios = items
              .filter((it) => it.ref.role === "audio")
              .map((it) => it.file)
              .slice(0, 4);
            const extendVideos = items
              .filter((it) => it.ref.role === "extend_video")
              .map((it) => it.file)
              .slice(0, 1);
            const dubVideos = items
              .filter((it) => it.ref.role === "dub_video")
              .map((it) => it.file)
              .slice(0, 1);
            const canvasVideos = items
              .filter((it) => it.ref.role === "canvas")
              .map((it) => it.file)
              .slice(0, 1);
            const masks = items
              .filter((it) => it.ref.role === "mask")
              .map((it) => it.file)
              .slice(0, 1);
            const restoredCount =
              firstFrame.length +
              lastFrame.length +
              refImages.length +
              refVideos.length +
              refAudios.length +
              extendVideos.length +
              dubVideos.length +
              canvasVideos.length +
              masks.length;
            if (restoredCount > 0) {
              setTela((prev) => ({
                ...prev,
                firstFrameFiles:
                  firstFrame.length > 0 ? firstFrame : prev.firstFrameFiles,
                lastFrameFiles:
                  lastFrame.length > 0 ? lastFrame : prev.lastFrameFiles,
                refImageFiles:
                  refImages.length > 0 ? refImages : prev.refImageFiles,
                refVideoFiles:
                  refVideos.length > 0 ? refVideos : prev.refVideoFiles,
                refAudioFiles:
                  refAudios.length > 0 ? refAudios : prev.refAudioFiles,
                extendVideoFiles:
                  extendVideos.length > 0
                    ? extendVideos
                    : prev.extendVideoFiles,
                dubVideoFiles:
                  dubVideos.length > 0 ? dubVideos : prev.dubVideoFiles,
                canvasVideoFiles:
                  canvasVideos.length > 0
                    ? canvasVideos
                    : prev.canvasVideoFiles,
                maskFiles: masks.length > 0 ? masks : prev.maskFiles,
              }));
              if (reuseDynamicTemplate) {
                toast.success("已按原动态模板换种子抽卡", {
                  description: `已回填 ${restoredCount} 份参考素材`,
                });
              } else {
                toast.success(
                  randomizeSeed
                    ? `已填入同款设置并回填 ${restoredCount} 份参考素材（已换种子）`
                    : `已填入同款设置并回填 ${restoredCount} 份参考素材`
                );
              }
            } else {
              toast.warning("已填入同款设置，但参考素材回填失败");
            }
          });
        } else {
          toast.success(
            reuseDynamicTemplate
              ? "已按原动态模板换种子抽卡"
              : randomizeSeed
                ? "已填入同款设置并换随机种子"
                : "已填入同款视频设置"
          );
        }
      },

      applyHdRefineJob(entry: StoredJobEntry, tier: HdRefineTier) {
        const p = entry.params;
        const refs = entry.references ?? [];
        const srcW = p?.width && p.width >= 256 ? p.width : 1024;
        const srcH = p?.height && p.height >= 256 ? p.height : 1024;
        const aspect = srcW / srcH;

        const scaleToArea = (
          targetArea: number,
          align: number,
          minDim: number,
          maxDim: number,
          maxPixels: number
        ): [number, number] => {
          const effArea = Math.min(targetArea, maxPixels);
          let w = Math.round(Math.sqrt(effArea * aspect) / align) * align;
          let h = Math.round(Math.sqrt(effArea / aspect) / align) * align;
          w = Math.max(minDim, Math.min(maxDim, w));
          h = Math.max(minDim, Math.min(maxDim, h));
          while (w * h > maxPixels && Math.max(w, h) > minDim) {
            if (w >= h) w -= align;
            else h -= align;
          }
          return [w, h];
        };

        // 同 Seed 高清精绘时精确继承原草图实际使用的种子：
        // 若草图在默认 100% 创意度下由 variation_seed 驱动，将其提升为锁定主种子（strength=0）。
        const refineNoise =
          p?.variation_strength === 100 && p.variation_seed != null
            ? {
                seed: String(p.variation_seed),
                locked: true,
                strength: 0,
                variation: "",
                variationLocked: false,
              }
            : noiseDraft(p, false);

        if (tier === "2k" || tier === "4k") {
          const [nextW, nextH] = scaleToArea(
            tier === "4k" ? 3072 * 3072 : 2048 * 2048,
            32,
            512,
            4736,
            3552 * 4736
          );
          setActiveTab("image_tela");
          setTelaImage((prev) => ({
            ...prev,
            modelFamily: "tela-image",
            prompt: entry.prompt || prev.prompt,
            dynamicPrompts: false,
            ...refineNoise,
            width: nextW,
            height: nextH,
            count: 1,
            steps: null,
            mode: "quality",
            removeBackground: Boolean(p?.remove_background),
            mattingModel: p?.matting_model ?? prev.mattingModel,
          }));
          scrollIntoViewSmooth();
          toast.success(
            `已载入同 Seed ${tier.toUpperCase()} 高清精绘（${nextW}×${nextH} · 高质量档）`,
            { description: "已锁定原构图提示词与 Seed，直接点击生成即可出高清终版" }
          );
          return;
        }

        const [nextW, nextH] = scaleToArea(
          1280 * 768,
          32,
          512,
          1920,
          1920 * 1280
        );
        const cat = catalogRef.current;
        const upgradedRecipe = cat?.quality_tela ?? cat?.default_tela;
        const hasFl2vaRefs = refs.some(
          (r) => r.role === "first_frame" || r.role === "last_frame"
        );
        const nextMode =
          p?.video_mode === "fl2va" || hasFl2vaRefs ? "fl2va" : "t2v";

        setActiveTab("tela");
        setTela((prev) => ({
          ...prev,
          videoMode: nextMode,
          prompt: entry.prompt || prev.prompt,
          dynamicPrompts: false,
          ...refineNoise,
          width: nextW,
          height: nextH,
          durationSec: Math.max(5, Math.round(p?.duration_sec ?? 5)),
          generateAudio: true,
          audioMode: "generate",
          count: 1,
          steps: null,
          recipe: upgradedRecipe ?? prev.recipe,
          firstFrameFiles: nextMode === "fl2va" ? [] : prev.firstFrameFiles,
          lastFrameFiles: nextMode === "fl2va" ? [] : prev.lastFrameFiles,
          batch: false,
        }));
        scrollIntoViewSmooth();

        if (nextMode === "fl2va" && refs.length > 0) {
          void Promise.all(
            refs
              .filter((r) => r.role === "first_frame" || r.role === "last_frame")
              .map(async (ref) => {
                try {
                  let assetId: string | null = null;
                  try {
                    const rec = await createAssetFromArtifact({
                      body: {
                        job_id: entry.job_id,
                        filename: ref.filename,
                        source: "reference",
                        extract_frame: "none",
                      },
                    }).json();
                    assetId = rec.asset_id;
                  } catch {
                    // fallback to direct upload
                  }
                  const file = await fetchJobReferenceAsFile(ref);
                  if (assetId) {
                    serverAssetMapRef.current.set(file, assetId);
                  }
                  return { role: ref.role, file };
                } catch {
                  return null;
                }
              })
          ).then((items) => {
            const valid = items.filter(
              (x): x is { role: (typeof refs)[number]["role"]; file: File } =>
                x !== null
            );
            const first = valid.find((x) => x.role === "first_frame")?.file;
            const last = valid.find((x) => x.role === "last_frame")?.file;
            setTela((prev) => ({
              ...prev,
              firstFrameFiles: first ? [first] : prev.firstFrameFiles,
              lastFrameFiles: last ? [last] : prev.lastFrameFiles,
            }));
          });
        }
        toast.success(
          `已载入同 Seed 720p 精拍（${nextW}×${nextH} · 4 步 Video VAE FP16）`,
          { description: "已保留原构图 Seed 与提示词，直接点击生成出高清终版" }
        );
      },

      async addArtifactToReference(
        jobId: string,
        artifact: CachedArtifactSummary,
        target: ArtifactReuseTarget
      ) {
        try {
          const isVideoArtifact = artifact.content_type.startsWith("video/");
          const needsLastFrame =
            target === "ideogram-ref-frame" ||
            (isVideoArtifact &&
              (target === "video-first-frame" ||
                target === "video-last-frame" ||
                target === "video-ref-image"));
          const extractFrame = needsLastFrame ? "last" : "none";
          let file: File;

          if (extractFrame !== "none") {
            let rec: AssetRecord;
            try {
              rec = await createAssetFromArtifact({
                body: {
                  job_id: jobId,
                  filename: artifact.filename,
                  source: "artifact",
                  extract_frame: extractFrame,
                },
              }).json();
            } catch {
              toast.error("抽取视频尾帧失败，请稍后重试");
              return;
            }
            try {
              file = await fetchAssetAsFile(
                rec.asset_id,
                rec.filename,
                rec.content_type
              );
            } catch {
              toast.error("抽取视频尾帧失败，请稍后重试");
              return;
            }
            serverAssetMapRef.current.set(file, rec.asset_id);
            void recordRecentReferenceFiles([file]);
          } else {
            let zeroUploadAssetId: string | null = null;
            try {
              const rec = await createAssetFromArtifact({
                body: {
                  job_id: jobId,
                  filename: artifact.filename,
                  source: "artifact",
                  extract_frame: "none",
                },
              }).json();
              zeroUploadAssetId = rec.asset_id;
            } catch {
              // 服务端未命中时回退前端下载
            }

            const fetched = await fetchArtifactAsFile(artifact, jobId);
            file = fetched.file;

            if (zeroUploadAssetId) {
              serverAssetMapRef.current.set(file, zeroUploadAssetId);
            }
            if (artifact.content_type.startsWith("image/")) {
              void recordRecentReferenceFiles([file], {
                sourceJobId: jobId,
                sourceFilename: artifact.filename,
                sourceKind: "artifact",
              });
            }
          }

          if (target === "ideogram-ref" || target === "ideogram-ref-frame") {
            setActiveTab("image_tela");
            let chosenLabel = "MiniMax H3-Image";
            let switchedFromKrea2 = false;
            setTelaImage((prev) => {
              const targetFamily =
                prev.modelFamily === "krea-2-turbo"
                  ? "tela-image"
                  : prev.modelFamily;
              if (prev.modelFamily === "krea-2-turbo") {
                switchedFromKrea2 = true;
              }
              const maxRefs = targetFamily === "ideogram-4.6" ? 4 : 8;
              chosenLabel =
                targetFamily === "qwen-image-2.1-turbo"
                  ? "Qwen-Image 2.1"
                  : targetFamily === "flux-3-klein"
                    ? "FLUX 3 Klein"
                    : targetFamily === "ideogram-4.6"
                      ? "Ideogram 4.6"
                      : "MiniMax H3-Image";
              if (prev.refFiles.length >= maxRefs) {
                toast.warning(`${chosenLabel} 最多支持 ${maxRefs} 张参考图`);
                return prev;
              }
              return {
                ...prev,
                modelFamily: targetFamily,
                refFiles: [...prev.refFiles, file].slice(0, maxRefs),
              };
            });
            toast.success(
              switchedFromKrea2
                ? `Krea-2-Turbo 暂仅支持文生图，已自动切回 ${chosenLabel} 并加入参考图`
                : extractFrame === "last"
                  ? `已抽取视频尾帧并加入 ${chosenLabel} 参考图`
                  : `已零上传加入 ${chosenLabel} 参考图`
            );
            scrollIntoViewSmooth();
            return;
          }

          if (target === "image-canvas-inpaint") {
            setActiveTab("image_tela");
            setTelaImage((prev) => {
              const supportsInpaint =
                prev.modelFamily === "tela-image" ||
                prev.modelFamily === "ideogram-4.6";
              return {
                ...prev,
                modelFamily: supportsInpaint ? prev.modelFamily : "tela-image",
                canvasFile: file,
                maskFile: null,
                denoise: 1.0,
                facefix: false,
              };
            });
            setMaskEditorTrigger((n) => n + 1);
            toast.success("已载入底图，请直接涂抹需要局部重绘的区域");
            scrollIntoViewSmooth();
            return;
          }

          setActiveTab("tela");
          if (target === "wan22-i2v") {
            setTela((prev) => ({
              ...prev,
              videoEngine: "wan22",
              videoMode: "fl2va",
              width:
                prev.videoEngine === "wan22"
                  ? prev.width
                  : 832,
              height:
                prev.videoEngine === "wan22"
                  ? prev.height
                  : 480,
              durationSec: Math.min(6, Math.max(2, Math.round(prev.durationSec))),
              strength:
                prev.strength > 0 && prev.strength < 100 ? 100 : prev.strength,
              steps: null,
              firstFrameFiles: [file],
              batch: false,
            }));
            toast.success("已零上传载入 Wan 2.2 A14B 图生视频首帧");
          } else if (target === "video-extend") {
            setTela((prev) => ({
              ...prev,
              videoEngine: "tela",
              videoMode: "extend",
              recipe:
                prev.recipe?.decoder === "dwd" && catalogRef.current?.quality_tela
                  ? catalogRef.current.quality_tela
                  : prev.recipe,
              extendVideoFiles: [file],
              batch: false,
            }));
            toast.success("已零上传载入视频续写 (Extend) 源视频");
          } else if (target === "video-dub") {
            setTela((prev) => ({
              ...prev,
              videoEngine: "tela",
              videoMode: "dub",
              recipe:
                prev.recipe?.decoder === "dwd" && catalogRef.current?.quality_tela
                  ? catalogRef.current.quality_tela
                  : prev.recipe,
              dubVideoFiles: [file],
              batch: false,
            }));
            toast.success("已零上传载入无损 AI 配音 (Dub) 源视频");
          } else if (target === "video-first-frame") {
            setTela((prev) => ({
              ...prev,
              videoEngine: "tela",
              videoMode: "fl2va",
              recipe:
                prev.recipe?.decoder === "dwd" && catalogRef.current?.quality_tela
                  ? catalogRef.current.quality_tela
                  : prev.recipe,
              firstFrameFiles: [file],
              batch: false,
            }));
            toast.success(
              isVideoArtifact
                ? "已抽取视频尾帧设为首帧（续写）"
                : "已零上传设为图生视频首帧"
            );
          } else if (target === "video-last-frame") {
            setTela((prev) => ({
              ...prev,
              videoEngine: "tela",
              videoMode: "fl2va",
              recipe:
                prev.recipe?.decoder === "dwd" && catalogRef.current?.quality_tela
                  ? catalogRef.current.quality_tela
                  : prev.recipe,
              lastFrameFiles: [file],
              batch: false,
            }));
            toast.success("已零上传设为图生视频尾帧");
          } else if (target === "video-ref-image") {
            setTela((prev) => {
              if (prev.refImageFiles.length >= 8) {
                toast.warning("Ref2VA 最多支持 8 张参考图");
                return { ...prev, videoEngine: "tela", videoMode: "ref2va" };
              }
              return {
                ...prev,
                videoEngine: "tela",
                videoMode: "ref2va",
                refImageFiles: [...prev.refImageFiles, file].slice(0, 8),
              };
            });
            toast.success("已加入 Ref2VA 参考图片槽位");
          } else if (target === "video-ref-video") {
            setTela((prev) => {
              if (prev.refVideoFiles.length >= 4) {
                toast.warning("Ref2VA 最多支持 4 段参考视频");
                return { ...prev, videoEngine: "tela", videoMode: "ref2va" };
              }
              return {
                ...prev,
                videoEngine: "tela",
                videoMode: "ref2va",
                refVideoFiles: [...prev.refVideoFiles, file].slice(0, 4),
              };
            });
            toast.success("已零上传加入 Ref2VA 参考视频槽位");
          }
          scrollIntoViewSmooth();
        } catch (err) {
          toast.error("引用产物失败", {
            description: err instanceof Error ? err.message : "请重试",
          });
        }
      },
    }),
    []
  );

  const telaControls = {
    catalog,
    error: catalogError,
    system,
    refresh,
    submitEstimate,
    submitEstimateHint,
    onUseResidentModel: (model: ResidentModelInfo) =>
      applyResidentModel(model, Boolean(system?.queue.tela_parked)),
    onSubmit: onJobSubmitted,
  };

  return (
    <Card ref={cardRef} className="shadow-xs">
      <CardContent className="p-4 sm:p-5">
        <Tabs
          value={activeTab}
          onValueChange={(val) => setActiveTab(val as WorkbenchTab)}
          className="space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <TabsList className="grid w-full max-w-sm grid-cols-2">
              <TabsTrigger value="tela" className="gap-1.5">
                <Film className="size-3.5" />
                <span>视频生成</span>
              </TabsTrigger>
              <TabsTrigger value="image_tela" className="gap-1.5">
                <ImageIcon className="size-3.5" />
                <span>图片生成</span>
              </TabsTrigger>
            </TabsList>
          </div>

          <TelaTab
            {...telaControls}
            draft={tela}
            onChange={setTela}
            resolveAssetId={resolveAssetId}
            onPrepareRecentRef={prepareRecentReferenceFile}
            ref2vaUploadedMentions={ref2vaUploadedMentions}
            fl2vaUploadedMentions={fl2vaUploadedMentions}
            cachedAllMentions={cachedAllMentions}
            cachedImageMentions={cachedImageMentions}
            fl2vaMentionHandlers={fl2vaMentionHandlers}
            onSelectCachedForRef2va={handleSelectCachedForRef2va}
            enhanceAction={
              <EnhancePromptAction
                mode={tela.videoMode === "t2v" ? "video_gen" : "video_edit"}
                enhancingMode={enhancingMode}
                isExternalLlmReady={isExternalLlmReady}
                promptLlmConfig={promptLlmConfig}
                onEnhance={() => void handleEnhanceVideoPrompt()}
                onOpenSettings={onOpenPromptLlmSettings}
              />
            }
          />

          <TelaImageTab
            {...telaControls}
            draft={telaImage}
            onChange={setTelaImage}
            resolveAssetId={resolveAssetId}
            onPrepareRecentRef={prepareRecentReferenceFile}
            ideogramUploadedMentions={ideogramUploadedMentions}
            cachedImageMentions={cachedImageMentions}
            onSelectCachedForIdeogram={handleSelectCachedForIdeogram}
            openMaskEditorSeq={maskEditorTrigger}
            enhanceAction={
              <EnhancePromptAction
                mode={
                  telaImage.refFiles.length > 0 || telaImage.canvasFile !== null
                    ? "image_edit"
                    : "image_t2i"
                }
                enhancingMode={enhancingMode}
                isExternalLlmReady={isExternalLlmReady}
                promptLlmConfig={promptLlmConfig}
                onEnhance={() => void handleEnhanceImagePrompt()}
                onOpenSettings={onOpenPromptLlmSettings}
              />
            }
          />
        </Tabs>

        {submitEstimate && submitEstimateHint && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/70 bg-muted/30 px-3 py-1.5 text-[11px] text-muted-foreground tabular-nums">
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              <Clock className="size-3.5 shrink-0 text-primary" />
              <span className="text-foreground/90">{submitEstimateHint}</span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {submitEstimate.will_switch_model ? (
                <Badge
                  variant="outline"
                  className="h-5 border-amber-500/45 bg-amber-500/10 px-1.5 text-[10px] font-normal text-amber-700 dark:text-amber-300"
                >
                  含约 {Math.round(submitEstimate.estimated_load_seconds)}s 切模
                </Badge>
              ) : (
                <Badge
                  variant="outline"
                  className="h-5 gap-1 border-emerald-500/45 bg-emerald-500/10 px-1.5 text-[10px] font-normal text-emerald-700 dark:text-emerald-300"
                >
                  <Zap className="size-2.5 fill-current" />
                  免换模
                </Badge>
              )}
              {submitEstimate.missing_weights_gib !== null &&
                submitEstimate.missing_weights_gib > 0 && (
                  <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400">
                    <AlertTriangle className="size-3 shrink-0" />
                    缺 {submitEstimate.missing_weights_gib.toFixed(2)} GiB 权重
                  </span>
                )}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
