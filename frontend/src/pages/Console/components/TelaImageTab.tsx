import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { TabsContent } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { inferImageQualityPreset } from "../constants";
import { releaseTela, submitTelaImages } from "../services/h3Api";
import { readNoise } from "../services/jobStorage";
import type { ImageRecipe } from "../types";
import { type NoiseDraft, noiseParams, noiseProblem, TelaNoise } from "./TelaNoise";
import { ResolutionControl } from "./ResolutionControl";
import type { TelaControls } from "./TelaTab";
import { BatchCountPicker } from "./WorkbenchPrimitives";

export interface TelaImageDraft extends NoiseDraft {
  prompt: string;
  width: number;
  height: number;
  count: number;
  mode: "fast" | "balanced" | "quality" | "custom";
  custom?: ImageRecipe;
}

interface Props extends TelaControls {
  draft: TelaImageDraft;
  onChange: (next: TelaImageDraft) => void;
}

const modes = [["quality", "高质量"], ["balanced", "均衡"], ["fast", "极速"], ["custom", "自定义"]] as const;

export function TelaImageTab({ draft, onChange, catalog, error, system, onSubmit, refresh }: Props) {
  const [busy, setBusy] = useState(false);
  const { width, height, count, mode } = draft;
  const queue = system?.queue;
  const pixels = width * height;
  const canSpark = catalog && pixels >= catalog.image_spark_min_pixels;
  const fast = catalog && pixels >= catalog.image_fast_large_pixels ? catalog.image_fast_large : catalog?.image_fast;
  let recipe = fast;
  if (mode === "quality") recipe = catalog?.image_quality;
  if (mode === "balanced") recipe = catalog?.image_balanced;
  if (mode === "custom") recipe = draft.custom ?? fast;
  const prompt = draft.prompt.trim();
  let problem = "";
  if (system?.hardware.effective_engine !== "cuda") problem = "请连接 Linux CUDA 实例";
  else if (!recipe || !catalog) problem = error || "正在获取生图组合…";
  else if (pixels > 3552 * 4736) problem = "图片超出 16.82 MP，请缩小尺寸";
  else if (recipe.attention === "spark" && !canSpark) problem = "当前尺寸不满足 Spark 最低块数，请选择 Dense 或增大尺寸";
  else if (prompt.length > 4000 || prompt.includes("\0")) problem = "提示词最多 4000 字，不支持空字符";
  else problem = noiseProblem(draft, system.hardware, count);

  async function submit() {
    if (busy || !recipe || !prompt || problem) return;
    setBusy(true);
    try {
      const noise = noiseParams(draft, count);
      const jobs = await submitTelaImages({ prompt, ...noise, count, width, height, recipe });
      jobs.forEach(job => onSubmit(job, prompt, {
        tab: "image_tela", image_recipe: recipe, model_variant: "image_t2i",
        width, height, steps: 6, guidance_scale: 1,
        ...readNoise(job.params_summary),
        quality_preset: inferImageQualityPreset(width, height),
      }));
      toast.success(`已提交 ${jobs.length} 张图片，可继续输入新提示词`);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "请先核对任务列表，再尝试提交");
    } finally {
      setBusy(false);
    }
  }

  async function unload() {
    setBusy(true);
    try {
      await releaseTela();
      toast.success("Tela 引擎已释放");
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "释放失败");
    } finally {
      setBusy(false);
      refresh();
    }
  }

  function options<K extends keyof Omit<ImageRecipe, "model">>(
    key: K, title: string, values: ImageRecipe[K][],
  ) {
    if (!recipe || !catalog) return null;
    return (
      <div className="flex flex-wrap items-center gap-2">
        <span className="w-16 text-xs text-muted-foreground">{title}</span>
        {values.map((value) => (
          <Button key={value} size="xs" variant={recipe[key] === value ? "default" : "outline"}
            aria-pressed={recipe[key] === value} disabled={value === "spark" && !canSpark}
            onClick={() => onChange({ ...draft, custom: { ...recipe, [key]: value } })}>
            {catalog.labels[value]}
          </Button>
        ))}
      </div>
    );
  }

  return (
    <TabsContent value="image_tela">
      <fieldset disabled={busy} className="grid min-w-0 items-start gap-5 lg:grid-cols-[minmax(0,1.22fr)_minmax(310px,0.78fr)]">
        <div className="min-w-0 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">H3-Image · INT8</h3>
            <span className="text-xs text-muted-foreground">PDD 6 步 · CFG 1 · {recipe && catalog?.labels[recipe.decoder]} · PNG</span>
          </div>
          <div className="space-y-3 rounded-xl border bg-muted/20 p-3">
            <div className="flex flex-wrap items-center gap-2">
              {modes.map(([id, label]) => (
                <Button key={id} size="sm" aria-pressed={mode === id}
                  variant={mode === id ? "default" : "outline"}
                  onClick={() => onChange({ ...draft, mode: id, custom: id === "custom" ? draft.custom ?? recipe : draft.custom })}>
                  {label}
                </Button>
              ))}
            </div>
            {mode === "custom" ? (
              <>
                {options("encoder", "文本编码", ["text-w4a8", "text-int8"])}
                {options("attention", "注意力", ["dense", "spark"])}
                {options("spectral", "空间调度", ["off", "on"])}
                {options("decoder", "图像解码", ["ostris", "h3-image-fp16"])}
                {options("canvas", "生成尺寸", ["native", "min-4mp"])}
                {options("cleanup", "图像降噪", ["raw", "flat"])}
                {!canSpark && <p className="text-xs text-muted-foreground">当前图片不足 17 个稀疏块，建议使用 Dense。</p>}
              </>
            ) : recipe && catalog && (
              <p className="text-xs text-muted-foreground">
                {[recipe.encoder, recipe.attention, recipe.spectral].map(k => catalog.labels[k]).join(" · ")}
                {mode === "fast" ? " · 按尺寸选用加速组合" : " · " + catalog.labels[recipe.canvas]}
                {recipe.cleanup === "flat" && " · 平坦区降噪"}
              </p>
            )}
          </div>
          <Textarea aria-label="Tela 生图提示词" className="min-h-40 text-sm leading-6"
            placeholder="描述主体、构图、光线和风格…" value={draft.prompt}
            onChange={e => onChange({ ...draft, prompt: e.target.value })} />
          <p className="text-xs text-muted-foreground">参考图编辑、局部重绘和 LoRA 请使用「更多图片」。</p>
        </div>
        <div className="min-w-0 space-y-3 rounded-xl border bg-muted/20 p-3">
          <ResolutionControl mode="image" width={width} height={height}
            onChange={(w,h) => onChange({ ...draft, width: w, height: h })} />
          <BatchCountPicker unit="张" value={count} onChange={n => onChange({ ...draft, count: n })} />
          <TelaNoise value={draft} count={count} onChange={patch => onChange({ ...draft, ...patch })} />
          {problem && <p role="alert" className="text-xs text-destructive">{problem}</p>}
          <Button className="w-full" disabled={busy || !!problem || !prompt} onClick={() => void submit()}>
            生成 {count} 张图片
          </Button>
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            {queue?.tela_resident && <Button size="xs" variant="outline" disabled={queue.tela_idle_remaining_s == null}
              onClick={() => void unload()}>释放驻留引擎</Button>}
            {queue?.tela_idle_s ? `相同组合复用引擎，空闲 ${queue.tela_idle_s} 秒后释放。` : "队列空闲时释放引擎。"}
          </div>
        </div>
      </fieldset>
    </TabsContent>
  );
}
