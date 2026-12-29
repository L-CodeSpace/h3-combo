import { Loader2, Send } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { TabsContent } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import { IMAGE_MODEL_CATALOG } from "../constants";
import type {
  BBoxRegionSpec,
  FeatureId,
  ImageModelId,
  LoraAdapterSpec,
  QwenLayerMode,
} from "../types";
import { FileDropZone } from "./FileDropZone";
import { ImageSpecialPanels } from "./ImageSpecialPanels";
import { LoraPluginPicker } from "./LoraPluginPicker";
import { ModelSelectorPanel } from "./ModelSelectorPanel";
import { ParameterSlider, SeedField } from "./ParameterSlider";
import {
  PromptMentionTextarea,
  type UploadedMentionSource,
} from "./PromptMentionTextarea";
import { ResolutionControl } from "./ResolutionControl";
import {
  AdvancedParamsCollapsible,
  BatchCountPicker,
  ModelReadinessBanner,
} from "./WorkbenchPrimitives";
import type { WorkbenchTabCommonProps } from "./workbenchHelpers";

interface ImageWorkbenchTabProps extends WorkbenchTabCommonProps {
  imageModel: ImageModelId;
  effectiveImageFeatureId: FeatureId;
  onSelectImageModel: (nextModel: ImageModelId) => void;
  iPrompt: string;
  setIPrompt: React.Dispatch<React.SetStateAction<string>>;
  iNegPrompt: string;
  setINegPrompt: (val: string) => void;
  iStylePreset: string;
  setIStylePreset: (val: string) => void;
  iWidth: number;
  iHeight: number;
  setIWidth: (w: number) => void;
  setIHeight: (h: number) => void;
  iSteps: number;
  setISteps: (val: number) => void;
  iCfg: number;
  setICfg: (val: number) => void;
  iCreativity: number;
  setICreativity: (val: number) => void;
  iSeed: string;
  setISeed: (val: string) => void;
  iRefImages: File[];
  setIRefImages: (files: File[]) => void;
  iMaskEnabled: boolean;
  setIMaskEnabled: (val: boolean) => void;
  hasMask: boolean;
  onMaskChange: (maskFile: File | null) => void;
  iLoras: LoraAdapterSpec[];
  setILoras: (loras: LoraAdapterSpec[]) => void;
  iTransparentBg: boolean;
  setITransparentBg: (val: boolean) => void;
  iQwenLayerMode: QwenLayerMode;
  onSelectQwenLayerMode: (mode: QwenLayerMode) => void;
  iPosterText: string;
  setIPosterText: (val: string) => void;
  iBBoxEnabled: boolean;
  setIBBoxEnabled: (val: boolean) => void;
  iBoundingBoxes: BBoxRegionSpec[];
  setIBoundingBoxes: (boxes: BBoxRegionSpec[]) => void;
  isQwenImageModel: boolean;
  isFlux3ImageModel: boolean;
  supportsMaskPaint: boolean;
  imageMaxRefs: number;
  imageSubmitLabel: string;
  imageUploadedMentions: UploadedMentionSource[];
}

export function ImageWorkbenchTab({
  imageModel,
  effectiveImageFeatureId,
  onSelectImageModel,
  iPrompt,
  setIPrompt,
  iNegPrompt,
  setINegPrompt,
  iStylePreset,
  setIStylePreset,
  iWidth,
  iHeight,
  setIWidth,
  setIHeight,
  iSteps,
  setISteps,
  iCfg,
  setICfg,
  iCreativity,
  setICreativity,
  iSeed,
  setISeed,
  iRefImages,
  setIRefImages,
  iMaskEnabled,
  setIMaskEnabled,
  hasMask,
  onMaskChange,
  iLoras,
  setILoras,
  iTransparentBg,
  setITransparentBg,
  iQwenLayerMode,
  onSelectQwenLayerMode,
  iPosterText,
  setIPosterText,
  iBBoxEnabled,
  setIBBoxEnabled,
  iBoundingBoxes,
  setIBoundingBoxes,
  isQwenImageModel,
  isFlux3ImageModel,
  supportsMaskPaint,
  imageMaxRefs,
  batchCount,
  setBatchCount,
  advancedOpen,
  setAdvancedOpen,
  isSubmitting,
  imageSubmitLabel,
  featureMap,
  readinessMap,
  busyFeatureId,
  anyPrefetchActive,
  prefetchBusyId,
  onSmartLoad,
  onPrefetchFeature,
  onOpenModelsModal,
  onSubmit,
  renderEnhanceButton,
  appendTag,
  imageUploadedMentions,
  cachedImageMentions,
  addFileToReferenceAndGetTag,
}: ImageWorkbenchTabProps) {
  return (
    <TabsContent value="image" className="space-y-4">
      <ModelSelectorPanel
        models={IMAGE_MODEL_CATALOG}
        selectedId={imageModel}
        onSelect={onSelectImageModel}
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
        onSubmit={onSubmit}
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
              !(isQwenImageModel && iQwenLayerMode === "extract_subject") &&
              !(isFlux3ImageModel && iBBoxEnabled && iBoundingBoxes.length > 0)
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
            onSelectQwenLayerMode={onSelectQwenLayerMode}
            posterText={iPosterText}
            onPosterTextChange={setIPosterText}
            bboxEnabled={iBBoxEnabled}
            onBBoxEnabledChange={setIBBoxEnabled}
            boundingBoxes={iBoundingBoxes}
            onBoundingBoxesChange={setIBoundingBoxes}
            maskEnabled={iMaskEnabled}
            onMaskEnabledChange={setIMaskEnabled}
            onMaskChange={onMaskChange}
            hasMask={hasMask}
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
            <ParameterSlider
              label="随机创意度"
              value={iCreativity}
              min={0}
              max={1}
              step={0.05}
              hint="0 严格复现；调高在构图前段注入微扰动以衍生更多未描述细节（不失效缓存，Turbo/Flash 也生效）"
              onChange={setICreativity}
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
  );
}
