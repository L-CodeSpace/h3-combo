import { Film, Image as ImageIcon } from "lucide-react";
import {
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type RefObject,
} from "react";
import { toast } from "sonner";
import { Card, CardContent } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  createAssetFromArtifact,
  enhancePrompt,
  getRecipeCatalog,
  uploadReferenceAsset,
} from "../services/h3Api";
import {
  compressImageFileForVision,
  fetchArtifactAsFile,
} from "../services/thumbnailCache";
import type {
  ArtifactReuseTarget,
  CachedArtifactSummary,
  JobProgressSnapshot,
  PromptEnhanceMode,
  PromptEnhanceVisualItem,
  PromptLlmConfigPublic,
  RecipeCatalog,
  StoredJobEntry,
  StoredJobParams,
  SystemStatusResponse,
  WorkbenchTab,
} from "../types";
import { TelaImageTab, type TelaImageDraft } from "./TelaImageTab";
import { noiseDraft } from "./TelaNoise";
import { TelaTab, type TelaDraft } from "./TelaTab";
import { EnhancePromptAction } from "./WorkbenchPrimitives";

export interface WorkbenchHandle {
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
  promptLlmConfig = null,
  workbenchRef,
  onOpenPromptLlmSettings,
  onJobSubmitted,
}: WorkbenchCardProps) {
  const cardRef = useRef<HTMLDivElement>(null);
  const serverAssetMapRef = useRef<WeakMap<File, string>>(new WeakMap());

  const [activeTab, setActiveTab] = useState<WorkbenchTab>("tela");
  const [tela, setTela] = useState<TelaDraft>({
    videoMode: "t2v",
    prompt: "",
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
    batch: false,
  });

  const [telaImage, setTelaImage] = useState<TelaImageDraft>({
    modelFamily: "tela-image",
    prompt: "",
    ...noiseDraft(),
    width: 1024,
    height: 1024,
    count: 1,
    steps: null,
    mode: "quality",
    snapback: true,
    matchRefSize: false,
    removeBackground: false,
    mattingModel: "ben2",
    refFiles: [],
  });

  const [catalog, setCatalog] = useState<RecipeCatalog>();
  const [catalogError, setCatalogError] = useState("");
  const [enhancingMode, setEnhancingMode] = useState<PromptEnhanceMode | null>(
    null
  );

  useEffect(() => {
    let live = true;
    setCatalogError("");
    getRecipeCatalog()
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
          : tela.videoMode === "ref2va"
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
      const resp = await enhancePrompt({
        prompt: trimmed,
        mode,
        language: "auto",
        feature_id: "video_tela",
        width: tela.width,
        height: tela.height,
        duration_sec: tela.durationSec,
        generate_audio: tela.generateAudio,
        ref_image_count: refImages.length,
        visual_inputs: visualInputs,
      });
      setTela((prev) => ({ ...prev, prompt: resp.enhanced_prompt }));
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
    const mode: PromptEnhanceMode =
      isIdeogram && telaImage.refFiles.length > 0 ? "image_edit" : "image_t2i";
    setEnhancingMode(mode);
    try {
      const visualInputs: PromptEnhanceVisualItem[] = [];
      if (isExternalLlmReady && isIdeogram && telaImage.refFiles.length > 0) {
        for (let i = 0; i < Math.min(telaImage.refFiles.length, 4); i++) {
          const file = telaImage.refFiles[i];
          if (!file) continue;
          const dataUrl = await compressImageFileForVision(file);
          if (dataUrl) {
            visualInputs.push({
              label: `Reference Image ${i + 1}`,
              data_url: dataUrl,
            });
          }
        }
      }
      const resp = await enhancePrompt({
        prompt: trimmed,
        mode,
        language: "auto",
        feature_id: isIdeogram ? "image_ideogram" : "image_t2i",
        width: telaImage.width,
        height: telaImage.height,
        ref_image_count: isIdeogram ? telaImage.refFiles.length : 0,
        visual_inputs: visualInputs,
      });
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

  useImperativeHandle(
    workbenchRef,
    () => ({
      applyReuseJob(entry: StoredJobEntry, randomizeSeed = false) {
        const p = entry.params;
        const isImg =
          entry.feature_id.startsWith("image") || p?.tab === "image_tela";
        if (isImg) {
          const isIdeogram =
            entry.feature_id === "image_ideogram" ||
            p?.image_recipe?.model === "ideogram-4.6";
          setActiveTab("image_tela");
          setTelaImage((prev) => ({
            ...prev,
            modelFamily: isIdeogram ? "ideogram-4.6" : "tela-image",
            prompt: entry.prompt || prev.prompt,
            ...noiseDraft(p, randomizeSeed),
            width: p?.width && p.width >= 256 ? p.width : prev.width,
            height: p?.height && p.height >= 256 ? p.height : prev.height,
            steps: isIdeogram ? (p?.steps ?? null) : null,
            mode: !isIdeogram && p?.image_recipe ? "custom" : "quality",
            custom:
              !isIdeogram && p?.image_recipe ? p.image_recipe : prev.custom,
            snapback: p?.image_recipe?.snapback !== "off",
            matchRefSize: Boolean(p?.match_ref_size),
            removeBackground: Boolean(p?.remove_background),
            mattingModel: p?.matting_model ?? prev.mattingModel,
          }));
          toast.success(
            randomizeSeed ? "已填入同款设置并换随机种子" : "已填入同款图片设置"
          );
          scrollIntoViewSmooth();
          return;
        }

        setActiveTab("tela");
        const isRef2vaRecipe = p?.tela_recipe?.model === "tela-ref2va-int8";
        const nextVideoMode =
          p?.video_mode ?? (isRef2vaRecipe ? "ref2va" : "t2v");
        setTela((prev) => ({
          ...prev,
          videoMode: nextVideoMode,
          prompt: entry.prompt || prev.prompt,
          ...noiseDraft(p, randomizeSeed),
          width: p?.width && p.width >= 256 ? p.width : prev.width,
          height: p?.height && p.height >= 256 ? p.height : prev.height,
          durationSec:
            typeof p?.duration_sec === "number" &&
            p.duration_sec >= 3 &&
            p.duration_sec <= 15
              ? Math.round(p.duration_sec)
              : prev.durationSec,
          generateAudio:
            typeof p?.generate_audio === "boolean"
              ? p.generate_audio
              : prev.generateAudio,
          audioMode: p?.audio_mode ?? prev.audioMode,
          steps: typeof p?.steps === "number" ? p.steps : null,
          recipe: !isRef2vaRecipe && p?.tela_recipe ? p.tela_recipe : prev.recipe,
          ref2vaRecipe:
            isRef2vaRecipe && p?.tela_recipe
              ? p.tela_recipe
              : prev.ref2vaRecipe,
          batch: false,
        }));
        toast.success(
          randomizeSeed ? "已填入同款设置并换随机种子" : "已填入同款视频设置"
        );
        scrollIntoViewSmooth();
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
          let zeroUploadAssetId: string | null = null;
          try {
            const rec = await createAssetFromArtifact(
              jobId,
              artifact.filename,
              extractFrame
            );
            zeroUploadAssetId = rec.asset_id;
          } catch {
            // 服务端未命中时回退前端下载
          }

          const fetched = await fetchArtifactAsFile(artifact, jobId);
          const file = fetched.file;

          if (zeroUploadAssetId) {
            serverAssetMapRef.current.set(file, zeroUploadAssetId);
          }

          if (target === "ideogram-ref" || target === "ideogram-ref-frame") {
            setActiveTab("image_tela");
            setTelaImage((prev) => {
              if (prev.refFiles.length >= 4) {
                toast.warning("Ideogram 4.6 最多支持 4 张参考图");
                return { ...prev, modelFamily: "ideogram-4.6" };
              }
              return {
                ...prev,
                modelFamily: "ideogram-4.6",
                refFiles: [...prev.refFiles, file].slice(0, 4),
              };
            });
            toast.success(
              extractFrame === "last"
                ? "已抽取视频尾帧并加入 Ideogram 4.6 参考图"
                : "已零上传加入 Ideogram 4.6 参考图"
            );
            scrollIntoViewSmooth();
            return;
          }

          setActiveTab("tela");
          if (target === "video-first-frame") {
            setTela((prev) => ({
              ...prev,
              videoMode: "fl2va",
              firstFrameFiles: [file],
            }));
            toast.success(
              isVideoArtifact
                ? "已抽取视频尾帧设为首帧（续写）"
                : "已零上传设为图生视频首帧"
            );
          } else if (target === "video-last-frame") {
            setTela((prev) => ({
              ...prev,
              videoMode: "fl2va",
              lastFrameFiles: [file],
            }));
            toast.success("已零上传设为图生视频尾帧");
          } else if (target === "video-ref-image") {
            setTela((prev) => {
              if (prev.refImageFiles.length >= 8) {
                toast.warning("Ref2VA 最多支持 8 张参考图");
                return { ...prev, videoMode: "ref2va" };
              }
              return {
                ...prev,
                videoMode: "ref2va",
                refImageFiles: [...prev.refImageFiles, file].slice(0, 8),
              };
            });
            toast.success("已加入 Ref2VA 参考图片槽位");
          } else if (target === "video-ref-video") {
            setTela((prev) => {
              if (prev.refVideoFiles.length >= 4) {
                toast.warning("Ref2VA 最多支持 4 段参考视频");
                return { ...prev, videoMode: "ref2va" };
              }
              return {
                ...prev,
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
            enhanceAction={
              <EnhancePromptAction
                mode={
                  telaImage.modelFamily === "ideogram-4.6" &&
                  telaImage.refFiles.length > 0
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
      </CardContent>
    </Card>
  );
}
