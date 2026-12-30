import { Sparkles, Volume2 } from "lucide-react";
import { useState, type ReactNode } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { TabsContent } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { inferVideoQualityPreset } from "../constants";
import { releaseTela, submitTelaVideo } from "../services/h3Api";
import { readNoise } from "../services/jobStorage";
import type {
  JobProgressSnapshot,
  RecipeCatalog,
  StoredJobParams,
  SystemStatusResponse,
  VideoRecipe,
} from "../types";
import { ParameterSlider } from "./ParameterSlider";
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

export interface TelaDraft extends NoiseDraft {
  prompt: string;
  width: number;
  height: number;
  durationSec: number;
  generateAudio: boolean;
  steps: number | null;
  count: number;
  recipe?: VideoRecipe;
  customRecipe?: VideoRecipe;
  batch: boolean;
}

export interface TelaControls {
  catalog?: RecipeCatalog;
  error: string;
  system: SystemStatusResponse | null;
  refresh: () => void;
  onSubmit: (
    job: JobProgressSnapshot,
    prompt: string,
    params: StoredJobParams
  ) => void;
}

interface Props extends TelaControls {
  draft: TelaDraft;
  onChange: (next: TelaDraft) => void;
  enhanceAction?: ReactNode;
}

export function TelaTab({
  draft,
  onChange,
  system,
  refresh,
  onSubmit,
  catalog,
  error,
  enhanceAction,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const queue = system?.queue;

  const recipe = draft.recipe ?? catalog?.default_tela;
  const presets =
    catalog?.quality_tela && catalog.balanced_tela && catalog.fast_tela
      ? [
          {
            name: "高质量",
            sub: "π-H3 1.5 · 4步 VAE",
            value: catalog.quality_tela,
          },
          {
            name: "均衡",
            sub: "π-H3 1.5 · 4步 DWD",
            value: catalog.balanced_tela,
          },
          {
            name: "极速",
            sub: "π-H3 1.5 · 2步",
            value: catalog.fast_tela,
          },
          ...(catalog.anyflow_tela
            ? [
                {
                  name: "电影对照",
                  sub: "AnyFlow 2.0 · 4步",
                  value: catalog.anyflow_tela,
                },
              ]
            : []),
        ]
      : [];

  const custom =
    recipe && !presets.some(({ value }) => matches(value, recipe))
      ? recipe
      : draft.customRecipe;

  const { prompt, width, height, durationSec, generateAudio, steps, count, batch } =
    draft;
  const prompts = (batch ? prompt.split("\n") : [prompt])
    .map((s) => s.trim())
    .filter(Boolean);

  const defaultSteps =
    recipe?.sampler === "piflow2"
      ? 2
      : recipe?.sampler === "piflow8"
        ? 8
        : recipe?.sampler === "anyflow6"
          ? 6
          : 4;
  const totalJobs = batch ? prompts.length * count : count;

  let problem = "";
  if (!catalog || !recipe) {
    problem = error || "正在获取 Tela 配方目录…";
  } else if (!catalog.choices.some((r) => matches(r, recipe))) {
    problem = "当前技术组合不可用，请恢复默认组合";
  } else if (
    recipe.upscaler === "relayvsr-x2" &&
    (width % 64 !== 0 || height % 64 !== 0 || width < 512 || height < 512)
  ) {
    problem = "RelayVSR ×2 需要宽高均为 64 的倍数且不小于 512 px";
  } else if (
    prompts.length > 10 ||
    prompts.some((s) => s.length > 4000 || s.includes("\0"))
  ) {
    problem = "每批最多 10 行提示词，每条最多 4000 字，不支持空字符";
  } else {
    problem = noiseProblem(draft, system?.hardware, count, true);
  }

  async function submit() {
    if (!recipe || busy || problem || !prompts.length) return;
    setBusy(true);
    let submitted = 0;
    try {
      for (const text of prompts) {
        const noise = noiseParams(draft, count);
        const jobs = await submitTelaVideo({
          prompt: text,
          recipe,
          width,
          height,
          duration_sec: durationSec,
          generate_audio: generateAudio,
          steps,
          count,
          ...noise,
        });
        for (const job of jobs) {
          submitted++;
          onSubmit(job, text, {
            tab: "tela",
            tela_recipe: recipe,
            width,
            height,
            duration_sec: durationSec,
            steps: job.total_steps,
            generate_audio: generateAudio,
            ...readNoise(job.params_summary),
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

  async function unload() {
    setBusy(true);
    try {
      const result = await releaseTela();
      toast.success(result.message);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "释放失败");
    } finally {
      refresh();
      setBusy(false);
    }
  }

  return (
    <TabsContent value="tela">
      <fieldset
        disabled={busy}
        className="grid min-w-0 items-start gap-5 lg:grid-cols-[minmax(0,1.22fr)_minmax(320px,0.78fr)]"
      >
        {/* 左侧：配方档位、提示词与高级自定义组合 */}
        <div className="min-w-0 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-sm font-semibold">
              <span>MiniMax-H3 视频 · Tela</span>
              <span className="rounded-md bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
                {recipe && catalog
                  ? `${catalog.labels[recipe.sampler]} · ${catalog.labels[recipe.decoder]}`
                  : "π-H3 1.5"}
              </span>
              <span className="text-xs font-normal text-muted-foreground">
                {durationSec} 秒 · 24 fps · {generateAudio ? "立体声" : "静音"}
              </span>
            </div>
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
          </div>

          {catalog && recipe && (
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
                      onClick={() =>
                        onChange({
                          ...draft,
                          recipe: value,
                          steps: null,
                          customRecipe: custom,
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
                {custom && (
                  <Button
                    type="button"
                    size="sm"
                    variant={matches(custom, recipe) ? "default" : "outline"}
                    aria-pressed={matches(custom, recipe)}
                    onClick={() => onChange({ ...draft, recipe: custom })}
                    className="h-8 text-xs"
                  >
                    我的组合
                  </Button>
                )}
              </div>
              <p className="text-[11px] text-muted-foreground">
                {recipe.decoder === "dwd"
                  ? "DWD 免视频 VAE 直出速度极快，偶尔可能出现额外人声或背景配乐；追求最佳音画质量推荐「高质量 · VAE FP16」。"
                  : "同配方变更分辨率或时长无需重新装载权重，直接热复用驻留引擎。"}
              </p>
            </div>
          )}

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-muted-foreground">
                画面、镜头与声音描述
              </span>
              {enhanceAction}
            </div>
            <Textarea
              aria-label="Tela 视频提示词"
              className="min-h-40 bg-background text-sm leading-6"
              value={prompt}
              placeholder={
                batch
                  ? "每行描述一个视频场景（最多 10 行），按顺序排队生成…"
                  : "描述画面主体、动作节奏、运镜方式、光影氛围与立体声音效…"
              }
              onChange={(e) => onChange({ ...draft, prompt: e.target.value })}
            />
          </div>

          {catalog && recipe && (
            <details className="rounded-xl border bg-muted/20 p-3 text-xs">
              <summary className="cursor-pointer font-medium">
                自定义技术组合 · {catalog.labels[recipe.model]} ·{" "}
                {catalog.labels[recipe.encoder]} ·{" "}
                {catalog.labels[recipe.attention]} ·{" "}
                {catalog.labels[recipe.decoder]} ·{" "}
                {catalog.labels[recipe.upscaler]}
              </summary>
              <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                <StageSelectors
                  catalog={catalog}
                  recipe={recipe}
                  onChange={(r) =>
                    onChange({ ...draft, recipe: r, steps: null })
                  }
                />
              </div>
              {recipe.upscaler === "relayvsr-x2" && (
                <p className="mt-2 text-muted-foreground">
                  先按半分辨率生成，再经 RelayVSR ×2 放大到目标尺寸（需宽高为 64
                  的倍数且 ≥ 512 px）。首次使用额外下载约 4.93 GiB。
                </p>
              )}
              <Button
                type="button"
                className="mt-2.5"
                variant="outline"
                size="xs"
                onClick={() =>
                  onChange({
                    ...draft,
                    recipe: catalog.default_tela,
                    steps: null,
                    customRecipe: custom,
                  })
                }
              >
                恢复默认组合（π-H3 1.5 · 4步 VAE）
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
            onChange={(w, h) => onChange({ ...draft, width: w, height: h })}
          />

          <ParameterSlider
            label="视频时长"
            value={durationSec}
            min={3}
            max={15}
            step={1}
            snapStep
            unit="秒"
            hint="24 帧/秒 · 单段原生直出"
            onChange={(nextDur) =>
              onChange({ ...draft, durationSec: Math.round(nextDur) })
            }
          />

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
              min={1}
              max={32}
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
              onChange={(patch) => onChange({ ...draft, ...patch })}
            />
          </AdvancedParamsCollapsible>

          {problem && (
            <p role="alert" className="text-xs text-destructive">
              {problem}
            </p>
          )}

          <Button
            type="button"
            className="w-full gap-1.5"
            disabled={busy || !!problem || !prompts.length}
            onClick={() => void submit()}
          >
            <Sparkles className="size-4" />
            <span>
              {totalJobs > 1 ? `开始生成 ${totalJobs} 条视频` : "开始生成视频"}
            </span>
          </Button>

          {queue && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
              {queue.tela_resident && (
                <Button
                  type="button"
                  disabled={queue.tela_idle_remaining_s == null}
                  variant="outline"
                  size="xs"
                  onClick={() => void unload()}
                >
                  释放驻留引擎
                </Button>
              )}
              <span>
                {queue.tela_idle_s > 0
                  ? `同组合热复用引擎，空闲 ${queue.tela_idle_s}s 后自动释放显存。`
                  : "队列空闲时自动释放显存。"}
              </span>
            </div>
          )}
        </div>
      </fieldset>
    </TabsContent>
  );
}
