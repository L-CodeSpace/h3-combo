import { Clapperboard, Loader2, Mic, Send, Volume2, Zap } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { TabsContent } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { VIDEO_MODEL_CATALOG } from "../constants";
import type {
  AccelerationConfig,
  LoraAdapterSpec,
  VideoModelId,
} from "../types";
import { FileDropZone } from "./FileDropZone";
import { LoraPluginPicker } from "./LoraPluginPicker";
import { ModelSelectorPanel } from "./ModelSelectorPanel";
import { ParameterSlider, SeedField } from "./ParameterSlider";
import {
  PromptMentionTextarea,
  type CachedMentionSource,
  type Fl2vaMentionHandlers,
  type UploadedMentionSource,
} from "./PromptMentionTextarea";
import { ResolutionControl } from "./ResolutionControl";
import { StoryboardBuilder } from "./StoryboardBuilder";
import {
  AdvancedParamsCollapsible,
  BatchCountPicker,
  ModelReadinessBanner,
} from "./WorkbenchPrimitives";
import {
  getFallbackVideoDurationSpec,
  isVideoGenModel,
  isWan22Model,
  planLongVideoSegments,
  type WorkbenchTabCommonProps,
} from "./workbenchHelpers";

interface VideoWorkbenchTabProps extends WorkbenchTabCommonProps {
  videoModel: VideoModelId;
  onSelectVideoModel: (nextModel: VideoModelId) => void;
  vPrompt: string;
  setVPrompt: React.Dispatch<React.SetStateAction<string>>;
  vNegPrompt: string;
  setVNegPrompt: (val: string) => void;
  vWidth: number;
  vHeight: number;
  setVWidth: (w: number) => void;
  setVHeight: (h: number) => void;
  vDuration: number;
  setVDuration: (val: number) => void;
  vSteps: number | null;
  setVSteps: (val: number | null) => void;
  vCreativity: number;
  setVCreativity: (val: number) => void;
  vSeed: string;
  setVSeed: (val: string) => void;
  vAudio: boolean;
  setVAudio: (val: boolean) => void;
  vWanLightning: boolean;
  setVWanLightning: (val: boolean) => void;
  vGenInputMode: "text" | "frames";
  setVGenInputMode: (mode: "text" | "frames") => void;
  vFirstFrame: File[];
  setVFirstFrame: (files: File[]) => void;
  vLastFrame: File[];
  setVLastFrame: (files: File[]) => void;
  vRefImages: File[];
  setVRefImages: (files: File[]) => void;
  vRefVideos: File[];
  setVRefVideos: (files: File[]) => void;
  vRefAudios: File[];
  setVRefAudios: (files: File[]) => void;
  lipSyncMode: boolean;
  onToggleLipSyncMode: () => void;
  vPromptMode: "single" | "storyboard";
  setVPromptMode: React.Dispatch<React.SetStateAction<"single" | "storyboard">>;
  onStoryboardPrompt: (synthesized: string) => void;
  vLoras: LoraAdapterSpec[];
  setVLoras: (loras: LoraAdapterSpec[]) => void;
  videoSubmitLabel: string;
  isVideoEditKind: boolean;
  isViggle: boolean;
  isViggleAnimate: boolean;
  selectedVideoSpec: (typeof VIDEO_MODEL_CATALOG)[number];
  accelConfig: AccelerationConfig | null;
  isTogglingLightVae: boolean;
  onToggleLightVae?: (enabled: boolean) => Promise<void>;
  onLightVaeSwitch: (checked: boolean) => Promise<void>;
  videoUploadedMentions: UploadedMentionSource[];
  fl2vaUploadedMentions: UploadedMentionSource[];
  cachedAllMentions: CachedMentionSource[];
  fl2vaMentionHandlers: Fl2vaMentionHandlers;
}

export function VideoWorkbenchTab({
  videoModel,
  onSelectVideoModel,
  vPrompt,
  setVPrompt,
  vNegPrompt,
  setVNegPrompt,
  vWidth,
  vHeight,
  setVWidth,
  setVHeight,
  vDuration,
  setVDuration,
  vSteps,
  setVSteps,
  vCreativity,
  setVCreativity,
  vSeed,
  setVSeed,
  vAudio,
  setVAudio,
  vWanLightning,
  setVWanLightning,
  vGenInputMode,
  setVGenInputMode,
  vFirstFrame,
  setVFirstFrame,
  vLastFrame,
  setVLastFrame,
  vRefImages,
  setVRefImages,
  vRefVideos,
  setVRefVideos,
  vRefAudios,
  setVRefAudios,
  lipSyncMode,
  onToggleLipSyncMode,
  vPromptMode,
  setVPromptMode,
  onStoryboardPrompt,
  vLoras,
  setVLoras,
  batchCount,
  setBatchCount,
  advancedOpen,
  setAdvancedOpen,
  isSubmitting,
  videoSubmitLabel,
  isVideoEditKind,
  isViggle,
  isViggleAnimate,
  selectedVideoSpec,
  featureMap,
  readinessMap,
  busyFeatureId,
  anyPrefetchActive,
  prefetchBusyId,
  accelConfig,
  isTogglingLightVae,
  onToggleLightVae,
  onLightVaeSwitch,
  onSmartLoad,
  onPrefetchFeature,
  onOpenModelsModal,
  onSubmit,
  renderEnhanceButton,
  appendTag,
  videoUploadedMentions,
  fl2vaUploadedMentions,
  cachedAllMentions,
  cachedImageMentions,
  fl2vaMentionHandlers,
  addFileToReferenceAndGetTag,
}: VideoWorkbenchTabProps) {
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
  const clampedDur = Math.min(maxSec, Math.max(minSec, vDuration));
  const segs =
    supportsLongVideo && clampedDur > nativeMaxSec
      ? planLongVideoSegments(clampedDur, nativeMaxSec, minSec)
      : null;
  const segHint = segs
    ? `自动分 ${segs.length} 段（${segs.map((s) => `${s}s`).join("+")}）· 边出片边预览`
    : `${fps} 帧/秒 · ≤${nativeMaxSec}s 原生不分段`;

  return (
    <TabsContent value="video" className="space-y-4">
      <ModelSelectorPanel
        models={VIDEO_MODEL_CATALOG}
        selectedId={videoModel}
        onSelect={onSelectVideoModel}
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
          onClick={onToggleLipSyncMode}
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
            <span className="rounded bg-white/20 px-1 text-[10px]">已开启</span>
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
        onSubmit={onSubmit}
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
              onPromptSynthesized={onStoryboardPrompt}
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
              <Switch size="sm" checked={vAudio} onCheckedChange={setVAudio} />
            </label>
          )}

          {onToggleLightVae && (
            <label
              title="开启后启用 VAE 切片省显存（若模型支持轻量解码则同步开启）"
              className="flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-border/80 bg-background px-3 py-2 text-xs"
            >
              <span className="inline-flex items-center gap-2">
                <Zap className="size-3.5 text-amber-500" />
                <span>VAE 切片省显存</span>
              </span>
              <Switch
                size="sm"
                disabled={isTogglingLightVae}
                checked={Boolean(accelConfig?.use_light_vae)}
                onCheckedChange={(checked) => void onLightVaeSwitch(checked)}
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
            <ParameterSlider
              label="随机创意度"
              value={vCreativity}
              min={0}
              max={1}
              step={0.05}
              hint="0 严格复现；调高在构图前段注入微扰动以衍生更多未描述动态与细节（不失效缓存，Flash 也生效）"
              onChange={setVCreativity}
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
  );
}
