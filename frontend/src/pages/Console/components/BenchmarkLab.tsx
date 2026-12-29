import { ArrowUpToLine, Copy, Download, FlaskConical, Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { buildArtifactDownloadUrl } from "../constants";
import { getRecipeCatalog, submitComparison } from "../services/h3Api";
import type {
  ComparisonPayload,
  JobCacheEntry,
  JobProgressSnapshot,
  RecipeCatalog,
  RecipeField,
  StoredJobEntry,
  VideoRecipe,
} from "../types";

const stages: [RecipeField, string][] = [
  ["model", "引擎与主干"],
  ["encoder", "文本编码"],
  ["sampler", "采样与步数"],
  ["attention", "注意力"],
  ["spectral", "分辨率策略"],
  ["decoder", "视频解码"],
  ["refiner", "文本精炼器驻留"],
];
const selectClass =
  "h-8 w-full min-w-0 rounded-md border border-input bg-background px-1.5 text-xs text-foreground focus-visible:ring-2 focus-visible:ring-ring";
const panel = "rounded-2xl border bg-card p-4 shadow-xs sm:p-5";
const base: VideoRecipe = {
  model: "tela-int8",
  encoder: "text-w4a8",
  sampler: "anyflow4",
  attention: "spark",
  spectral: "off",
  decoder: "vae-int8",
  refiner: "auto",
};
const presets: Record<string, VideoRecipe[]> = {
  双引擎对比: [
    {
      model: "hyperflow",
      encoder: "8b_clipproj",
      sampler: "flash6",
      attention: "auto",
      spectral: "off",
      decoder: "light_12l",
      refiner: "auto",
    },
    base,
  ],
  编码器对比: [{ ...base, encoder: "text-int8" }, base],
  "Spark × Spectral": [
    { ...base, attention: "dense" },
    base,
    { ...base, attention: "dense", spectral: "on" },
    { ...base, spectral: "on" },
  ],
};

function matches(a: VideoRecipe, b: VideoRecipe) {
  return stages.every(([key]) => a[key] === b[key]);
}

// 只允许选择与前面阶段相容的选项。向后逐项保留仍然可用的用户选择。
function StageSelectors({
  recipe,
  catalog,
  onChange,
  baseline,
}: {
  recipe: VideoRecipe;
  catalog: RecipeCatalog;
  onChange: (r: VideoRecipe) => void;
  baseline?: VideoRecipe;
}) {
  let choices = catalog.choices;
  return stages.map(([key, title], index) => {
    const candidates = choices;
    const values = [...new Set(candidates.map((item) => item[key]))];
    choices = candidates.filter((item) => item[key] === recipe[key]);
    function change(value: string) {
      let next = candidates.filter((item) => item[key] === value);
      for (const [later] of stages.slice(index + 1)) {
        const kept = next.filter((item) => item[later] === recipe[later]);
        if (kept.length) next = kept;
      }
      if (next[0]) onChange(next[0]);
    }
    const changed = baseline && recipe[key] !== baseline[key];
    return (
      <label key={key} className="flex min-w-0 flex-col gap-1 text-[11px] text-muted-foreground">
        <span className={changed ? "font-medium text-primary" : ""}>{title}</span>
        <select
          className={cn(selectClass, changed && "border-primary/40 bg-primary/5")}
          value={recipe[key]}
          disabled={values.length === 1}
          onChange={(e) => change(e.target.value)}
        >
          {values.map((value) => (
            <option key={value} value={value}>
              {catalog.labels[value]}
            </option>
          ))}
        </select>
      </label>
    );
  });
}

interface LabProps {
  active: boolean;
  cuda: boolean;
  jobs: StoredJobEntry[];
  cache: Record<string, JobCacheEntry>;
  onCancel: (id: string) => Promise<void>;
  onSubmit: (snap: JobProgressSnapshot, title: string) => void;
}

export function BenchmarkLab({ active, cuda, jobs, cache, onCancel, onSubmit }: LabProps) {
  const [catalog, setCatalog] = useState<RecipeCatalog>();
  const [error, setError] = useState("");
  const [groups, setGroups] = useState<VideoRecipe[]>(() => presets["双引擎对比"] ?? [base]);
  const [resolution, setResolution] = useState<ComparisonPayload["resolution"]>("720p");
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState("");
  useEffect(() => {
    if (!active || catalog) return;
    let live = true;
    setError("");
    getRecipeCatalog()
      .then((result) => {
        if (live) setCatalog(result);
      })
      .catch((err: unknown) => {
        if (live) setError(err instanceof Error ? err.message : "读取测试选项失败");
      });
    return () => {
      live = false;
    };
  }, [active, catalog]);

  if (!active) return null;
  if (!catalog) return <p className={panel}>{error || "正在读取可用技术组合…"}</p>;

  const history = jobs.flatMap((job) => {
    const entry = cache[job.job_id];
    if (entry?.kind !== "snapshot" || entry.snapshot.params_summary?.benchmark_profile !== "custom")
      return [];
    return [entry.snapshot];
  });
  const current = history.find((job) => job.job_id === selected) ?? history[0];
  const prompts = prompt
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  const runs = Math.max(1, prompts.length);
  const duplicate = groups.findIndex((group, i) =>
    groups.slice(0, i).some((prev) => matches(prev, group))
  );
  const full = groups.length >= catalog.max_groups;
  const activeJob = history.some((job) => job.status === "running" || job.status === "queued");
  let problem = "";
  if (duplicate >= 0) problem = "第 " + (duplicate + 1) + " 组与前面重复，请调整或移除。";
  else if (runs > 5 || prompts.some((s) => s.length > 4000))
    problem = "最多 5 个场景，每条提示词上限 4000 字。";
  else if (new Set(prompts).size !== prompts.length) problem = "每行请使用不同的提示词。";
  else if (groups.some((r) => !catalog.choices.some((c) => matches(c, r))))
    problem = "组合已不可用，请重新选择。";
  else if (!cuda) problem = "请连接 CUDA 实例后提交。";
  else if (activeJob) problem = "已有对比任务执行中。";

  async function submit() {
    if (busy || problem) return;
    setBusy(true);
    try {
      const snap = await submitComparison({
        combinations: groups,
        resolution,
        runs,
        prompts: prompts.length ? prompts : undefined,
      });
      onSubmit(
        snap,
        "组合测试 · " + resolution + " · " + groups.length + " 组 × " + runs + " 个场景"
      );
      setSelected(snap.job_id);
      toast.success("已提交组合测试");
    } catch (err) {
      toast.error("未能提交组合测试", {
        description: err instanceof Error ? err.message : "请求失败",
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-5">
      <section className={panel}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold">
              <FlaskConical className="size-4 text-primary" />
              视频组合测试
            </h2>
            <p className="mt-1 text-xs text-muted-foreground">
              按组装载与卸载 · 同轮固定种子 1729 · 124 帧 · 24 fps · 立体声
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(presets).map(([name, rows]) => (
              <Button
                key={name}
                size="sm"
                variant={groups === rows ? "default" : "outline"}
                onClick={() => setGroups(rows)}
              >
                {name}
              </Button>
            ))}
          </div>
        </div>
        <div className="mt-5 space-y-3">
          {groups.map((recipe, i) => (
            <div key={i} className="rounded-xl border bg-muted/25 p-3">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-xs font-medium">
                  <span className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-primary">
                    V{String(i + 1).padStart(2, "0")}
                  </span>
                  {i === 0 ? "基线" : "对比组"}
                  <span className="text-[11px] font-normal text-muted-foreground">
                    {recipe.model === "hyperflow" ? "Diffusers · Python" : "Tela · C++ / CUDA"}
                  </span>
                </span>
                <div className="flex gap-1">
                  {i !== 0 && (
                    <Button
                      size="icon-xs"
                      variant="ghost"
                      aria-label="设为基线"
                      title="设为基线"
                      onClick={() => setGroups([recipe, ...groups.filter((_, j) => j !== i)])}
                    >
                      <ArrowUpToLine />
                    </Button>
                  )}
                  <Button
                    size="icon-xs"
                    variant="ghost"
                    disabled={full}
                    aria-label="复制组合"
                    title="复制组合"
                    onClick={() => setGroups([...groups, recipe])}
                  >
                    <Copy />
                  </Button>
                  <Button
                    size="icon-xs"
                    variant="ghost"
                    disabled={groups.length === 1}
                    aria-label="移除组合"
                    title="移除组合"
                    onClick={() => setGroups(groups.filter((_, j) => j !== i))}
                  >
                    <Trash2 />
                  </Button>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
                <StageSelectors
                  recipe={recipe}
                  baseline={groups[0]}
                  catalog={catalog}
                  onChange={(next) => setGroups(groups.map((old, j) => (i === j ? next : old)))}
                />
              </div>
            </div>
          ))}
        </div>
        <div className="my-3 flex flex-wrap items-center gap-3">
          <Button
            size="sm"
            variant="outline"
            disabled={full}
            onClick={() => {
              const next = catalog.choices.find((r) => !groups.some((g) => matches(g, r)));
              if (next) setGroups([...groups, next]);
            }}
          >
            <Plus /> 添加组合
          </Button>
          <span className="text-xs text-muted-foreground">
            蓝色标出与基线不同的阶段。切换前序选项会联动后续可用项。
          </span>
        </div>
        <Textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          aria-label="测试提示词"
          className="min-h-16 text-sm"
          placeholder="留空随机抽取一个场景，或每行输入一条提示词，最多 5 条。每组使用相同场景，不复用文本缓存。"
        />
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <select
            aria-label="输出分辨率"
            value={resolution}
            className={cn(selectClass, "w-auto")}
            onChange={(e) => setResolution(e.target.value === "720p" ? "720p" : "480p")}
          >
            <option value="480p">480p · 832×480</option>
            <option value="720p">720p · 1280×768</option>
          </select>
          <span className="text-xs text-muted-foreground">
            {groups.length} 组 × {runs} 个场景
          </span>
          <Button
            className="ml-auto"
            disabled={busy || Boolean(problem)}
            onClick={() => void submit()}
          >
            {busy ? "提交中…" : "一键测试 · " + groups.length * runs + " 条"}
          </Button>
        </div>
        {problem && (
          <p className="mt-2 text-right text-xs text-amber-700 dark:text-amber-400" role="status">
            {problem}
          </p>
        )}
        <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
          测试独占一张
          GPU，请先卸载工作台模型。首次使用会下载相应权重。每组启用独立进程，组内复用模型。四组叠加对比包含基线、两个单项和组合，自动计算组合相对最快单项的收益。
        </p>
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer font-medium">技术来源与适用范围</summary>
          <p className="my-2 text-muted-foreground">
            以下为各技术的公开数据，硬件和任务不同。组合能否提速以实测为准。π-Flow 2 步仅搭配 Tela
            INT8 和 DWD。文本精炼器放在主机可腾出显存，速度取决于分块及权重传输。
          </p>
          <div className="flex flex-wrap gap-3">
            {Object.entries(catalog.sources).map(([label, url]) => (
              <a
                key={label}
                className="text-primary hover:underline"
                href={url}
                target="_blank"
                rel="noreferrer"
              >
                {label} ↗
              </a>
            ))}
          </div>
        </details>
      </section>
      {current && (
        <ComparisonResults
          job={current}
          history={history}
          onSelect={setSelected}
          onCancel={onCancel}
          onReuse={(recipes, size) => {
            setGroups(recipes);
            setResolution(size);
            window.scrollTo({ top: 0, behavior: "smooth" });
            toast.success("已载入历史组合与分辨率，保留当前提示词");
          }}
        />
      )}
    </div>
  );
}

function seconds(n: number | null | undefined) {
  return n == null ? "—" : n.toFixed(2);
}

function changeText(value: number) {
  if (value === 0) return "持平";
  return (value > 0 ? "节省 " : "增加 ") + Math.abs(value).toFixed(1) + "%";
}

function ComparisonResults({
  job,
  history,
  onSelect,
  onCancel,
  onReuse,
}: {
  job: JobProgressSnapshot;
  history: JobProgressSnapshot[];
  onSelect: (id: string) => void;
  onCancel: LabProps["onCancel"];
  onReuse: (recipes: VideoRecipe[], size: ComparisonPayload["resolution"]) => void;
}) {
  const rows = job.metrics?.summary ?? [];
  const recipes = job.metrics?.combinations;
  const resolution = job.metrics?.resolution;
  const pending = job.status === "running" || job.status === "queued";
  const baseline = rows[0]?.passed ? rows[0].first_s : null;
  const statuses = {
    running: "执行中",
    queued: "排队中",
    failed: "部分或全部失败",
    cancelled: "已取消",
    completed: "已完成",
  };
  return (
    <section className={cn(panel, "space-y-3")}>
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="font-semibold">测试结果</h2>
        <select
          className={cn(selectClass, "w-auto max-w-full")}
          aria-label="对比历史"
          value={job.job_id}
          onChange={(e) => onSelect(e.target.value)}
        >
          {history.map((x) => (
            <option key={x.job_id} value={x.job_id}>
              {new Date(x.created_at).toLocaleString()} · {x.job_id.slice(0, 8)} ·{" "}
              {statuses[x.status]}
            </option>
          ))}
        </select>
        {recipes && resolution && (
          <Button variant="outline" size="sm" onClick={() => onReuse(recipes, resolution)}>
            复用组合 · {resolution}
          </Button>
        )}
        {pending && (
          <Button variant="outline" size="sm" onClick={() => void onCancel(job.job_id)}>
            取消本次测试
          </Button>
        )}
        {job.artifacts
          .filter((a) => /\.(zip|csv|json)$/.test(a.filename))
          .map((a) => (
            <a
              key={a.filename}
              href={buildArtifactDownloadUrl(a.download_url)}
              download={a.filename}
              className="inline-flex items-center gap-1 text-xs text-primary hover:underline"
            >
              <Download className="size-3" />
              {a.filename}
            </a>
          ))}
      </div>
      {pending && (
        <p className="text-sm">
          {job.message} · 已校验 {job.step}/{job.total_steps}
        </p>
      )}
      {job.error && <p className="break-words text-sm text-destructive">{job.error}</p>}
      {job.metrics?.stacking?.map((s) => (
        <p className="rounded-lg bg-primary/5 px-3 py-2 text-sm" key={s.case}>
          <strong>{s.case}</strong> 叠加后相对 {s.base} {changeText(s.vs_base_pct)}，相对{" "}
          {s.singles.join(" / ")} 中更快的一组<strong>{changeText(s.vs_best_single_pct)}</strong>。
        </p>
      ))}
      {rows.length > 0 && (
        <>
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-right text-xs tabular-nums">
              <thead>
                <tr className="text-muted-foreground">
                  {[
                    "组别",
                    "装载",
                    "编码 / 准备",
                    "去噪",
                    "解码",
                    "混流",
                    "首条",
                    "较基线",
                    "后续中位",
                    "卸载收尾",
                    "整组",
                    "显存 GiB",
                  ].map((title) => (
                    <th key={title} className="px-2 py-2 font-medium first:text-left">
                      {title}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.case} className="border-t">
                    <td className="px-2 py-2 text-left font-semibold">
                      {r.case}
                      {!r.passed && " 未完成"}
                    </td>
                    {[
                      r.load_s,
                      r.first_encode_s,
                      r.first_dit_s,
                      r.first_decode_s,
                      r.first_mux_s,
                      r.first_s,
                    ].map((v, i) => (
                      <td key={i} className="px-2">
                        {seconds(v)}
                      </td>
                    ))}
                    <td className="px-2 font-medium">
                      {r.passed && r.first_s && baseline && r !== rows[0]
                        ? changeText(100 * (1 - r.first_s / baseline))
                        : "—"}
                    </td>
                    {[r.warm_median_s, r.release_s, r.total_s, r.device_peak_gib].map((v, i) => (
                      <td key={i} className="px-2">
                        {seconds(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs leading-relaxed text-muted-foreground">
            秒 ·
            编码至混流按首条记录，首条耗时不含装载。整组含下载、装载及退出。叠加收益按各组所有场景生成总耗时计算。显存为整卡采样峰值。请对照成片检查动作和音画。
          </p>
          {rows.map((r) => (
            <div key={r.case} className="flex flex-wrap items-center gap-2 text-xs">
              <strong>{r.case}</strong>
              <span>{r.name}</span>
              {job.artifacts
                .filter(
                  (a) => a.filename.startsWith(r.case + "-") && a.content_type.startsWith("video/")
                )
                .map((a) => (
                  <a
                    key={a.filename}
                    href={a.download_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-primary hover:underline"
                  >
                    成片 {a.filename.split("-")[1]} ↗
                  </a>
                ))}
            </div>
          ))}
        </>
      )}
    </section>
  );
}
