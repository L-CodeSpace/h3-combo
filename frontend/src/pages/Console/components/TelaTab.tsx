import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { TabsContent } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { getRecipeCatalog, releaseTela, submitTelaVideo } from "../services/h3Api";
import type {
  JobProgressSnapshot, RecipeCatalog, StoredJobParams, SystemStatusResponse, VideoRecipe,
} from "../types";
import { matches, StageSelectors } from "./StageSelectors";

export interface TelaDraft {
  prompt: string;
  seed: string;
  resolution: "480p" | "720p";
  recipe?: VideoRecipe;
  customRecipe?: VideoRecipe;
  batch: boolean;
}

interface Props {
  draft: TelaDraft;
  onChange: (next: TelaDraft) => void;
  system: SystemStatusResponse | null;
  refresh: () => void;
  onSubmit: (job: JobProgressSnapshot, prompt: string, params: StoredJobParams) => void;
}

export function TelaTab({ draft, onChange, system, refresh, onSubmit }: Props) {
  const [catalog, setCatalog] = useState<RecipeCatalog>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const cuda = system?.hardware.effective_engine === "cuda";
  const queue = system?.queue;
  useEffect(() => {
    if (!cuda) return;
    setError("");
    let live = true;
    getRecipeCatalog().then((data) => {
      if (live) setCatalog({ ...data, choices: data.choices.filter((r) => r.model !== "hyperflow") });
    }).catch((e: unknown) => {
      if (live) setError(e instanceof Error ? e.message : "读取组合失败");
    });
    return () => { live = false; };
  }, [cuda]);

  const recipe = draft.recipe ?? catalog?.default_tela;
  const presets = catalog?.fast_tela && catalog.quality_tela ? [
    { name: "极速", value: catalog.fast_tela },
    { name: "高质量", value: catalog.quality_tela },
  ] : [];
  const custom = recipe && !presets.some(({ value }) => matches(value, recipe))
    ? recipe : draft.customRecipe;
  const { prompt, resolution, batch } = draft;
  const seed = Number(draft.seed);
  const prompts = (batch ? prompt.split("\n") : [prompt]).map((s) => s.trim()).filter(Boolean);
  let problem = "";
  if (!cuda) problem = "请连接 Linux CUDA 实例";
  else if (!catalog || !recipe) problem = error || "正在获取技术组合…";
  else if (!catalog.choices.some((r) => matches(r, recipe))) problem = "组合不可用，请恢复默认";
  else if (prompts.length > 10 || prompts.some((s) => s.length > 4000 || s.includes("\0")))
    problem = "每批最多 10 条，每条最多 4000 字，不支持空字符";
  else if (!draft.seed.trim() || !Number.isSafeInteger(seed) || seed < 0)
    problem = "请填写有效的非负整数种子";

  async function submit() {
    if (!recipe || busy || problem || !prompts.length) return;
    setBusy(true);
    let submitted = 0;
    try {
      for (const text of prompts) {
        const job = await submitTelaVideo({ prompt: text, seed, recipe, resolution });
        submitted++;
        onSubmit(job, text, {
          tab: "tela", tela_recipe: recipe, seed, quality_preset: resolution,
          width: resolution === "720p" ? 1280 : 832, height: resolution === "720p" ? 768 : 480,
          duration_sec: 5, steps: job.total_steps, generate_audio: true,
        });
      }
      toast.success("已提交 " + submitted + " 条视频，可继续输入新提示词");
    } catch (e) {
      if (submitted) onChange({ ...draft, prompt: prompts.slice(submitted).join("\n") });
      toast.error("已提交 " + submitted + " 条，后续提交停止", {
        description: e instanceof Error ? e.message : "请核对任务列表",
      });
    } finally {
      setBusy(false);
    }
  }

  async function unload() {
    setBusy(true);
    try {
      const result = await releaseTela();
      toast.success(result.released ? "已释放 Tela 引擎" : "引擎已释放");
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "释放失败");
    } finally {
      refresh();
      setBusy(false);
    }
  }

  return (
    <TabsContent value="tela">
      <fieldset className="min-w-0 space-y-4" disabled={busy}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 text-sm font-medium">
            <span>文生视频</span>
            <span className="rounded-md bg-primary/10 px-2 py-1 text-xs text-primary">
              {recipe && catalog ? [recipe.attention, recipe.spectral, recipe.sampler].map(k => catalog.labels[k]).join(" · ") : "Tela"}
            </span>
            <span className="text-xs text-muted-foreground">5 秒 · 24 fps · 立体声</span>
          </div>
          <label className="flex items-center gap-2 text-xs">
            <input type="checkbox" checked={batch} onChange={e => onChange({ ...draft, batch: e.target.checked })} />
            每行生成一条视频
          </label>
        </div>
        {catalog && recipe && (
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="视频生成档位">
            {presets.map(({ name, value }) => (
              <Button key={name} size="sm" variant={matches(value, recipe) ? "default" : "outline"}
                aria-pressed={matches(value, recipe)}
                onClick={() => onChange({ ...draft, recipe: value, customRecipe: custom })}>
                {name} · {catalog.labels[value.sampler]}
              </Button>
            ))}
            {custom && (
              <Button size="sm" variant={matches(custom, recipe) ? "default" : "outline"}
                aria-pressed={matches(custom, recipe)}
                onClick={() => onChange({ ...draft, recipe: custom })}>我的组合</Button>
            )}
            <span className="text-xs text-muted-foreground">
              {recipe.sampler === "piflow2" ? "可能出现额外人声或配乐" : "切换组合后首条需重新装载"}
            </span>
          </div>
        )}
        <Textarea
          aria-label="Tela 视频提示词"
          className="min-h-32 text-sm leading-6"
          value={prompt}
          placeholder={batch ? "每行一个场景，最多 10 条，按顺序生成" : "描述画面、动作、镜头与声音…"}
          onChange={e => onChange({ ...draft, prompt: e.target.value })}
        />
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <div className="flex gap-1">
              {(["480p", "720p"] as const).map(r => (
                <Button key={r} size="sm" variant={resolution === r ? "default" : "outline"}
                  aria-pressed={resolution === r} onClick={() => onChange({ ...draft, resolution: r })}>{r}</Button>
              ))}
            </div>
            <label className="flex items-center gap-2">
              种子
              <Input type="number" min={0} value={draft.seed} className="h-8 w-28 text-xs"
                onChange={e => onChange({ ...draft, seed: e.target.value })} />
            </label>
          </div>
          <Button disabled={busy || !!problem || !prompts.length} onClick={() => void submit()}>
            {batch ? "提交 " + prompts.length + " 条视频" : "生成视频"}
          </Button>
        </div>
        {problem && <p className="text-xs text-destructive" role="alert">{problem}</p>}
        {catalog && recipe && (
          <details className="rounded-lg border bg-muted/20 p-3 text-xs">
            <summary className="cursor-pointer">自定义技术组合 · {catalog.labels[recipe.model]} · {catalog.labels[recipe.encoder]} · {catalog.labels[recipe.decoder]}</summary>
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
              <StageSelectors catalog={catalog} recipe={recipe} onChange={r => onChange({ ...draft, recipe: r })} />
            </div>
            <Button className="mt-2" variant="outline" size="xs" onClick={() => onChange({ ...draft, recipe: catalog.default_tela, customRecipe: custom })}>恢复默认组合</Button>
          </details>
        )}
        {queue && (
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            {queue.tela_resident && <Button disabled={queue.tela_idle_remaining_s == null} variant="outline" size="xs" onClick={() => void unload()}>释放驻留引擎</Button>}
            {queue.tela_idle_s > 0 ? "相同组合和分辨率复用引擎，空闲 " + queue.tela_idle_s + " 秒后释放。" : "队列空闲时释放引擎。"}
            每条提示词独立编码。
          </div>
        )}
      </fieldset>
    </TabsContent>
  );
}
