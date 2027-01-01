import { cn } from "@/lib/utils";
import type { RecipeCatalog, RecipeField, VideoRecipe } from "../types";

const stages: [RecipeField, string][] = [
  ["model", "引擎与主干"],
  ["sampler", "采样与步数"],
  ["attention", "注意力"],
  ["spectral", "分辨率策略"],
  ["decoder", "视频解码"],
  ["refiner", "文本精炼器驻留"],
];
const selectClass =
  "h-8 w-full min-w-0 rounded-md border border-input bg-background px-1.5 text-xs text-foreground focus-visible:ring-2 focus-visible:ring-ring";
export function matches(a: VideoRecipe, b: VideoRecipe) {
  return stages.every(([key]) => a[key] === b[key]);
}

// 只允许选择与前面阶段相容的选项。向后逐项保留仍然可用的用户选择。
export function StageSelectors({
  recipe,
  catalog,
  onChange,
  baseline,
  choicesOverride,
}: {
  recipe: VideoRecipe;
  catalog: RecipeCatalog;
  onChange: (r: VideoRecipe) => void;
  baseline?: VideoRecipe;
  choicesOverride?: VideoRecipe[];
}) {
  let choices = choicesOverride ?? catalog.choices ?? [];
  const labels = catalog.labels ?? {};
  return stages.map(([key, title], index) => {
    const candidates = choices;
    const values = [
      ...new Set(
        candidates
          .map((item) => item[key])
          .filter((v): v is NonNullable<typeof v> => v !== undefined)
      ),
    ];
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
          value={recipe[key] ?? ""}
          disabled={values.length === 1}
          onChange={(e) => change(e.target.value)}
        >
          {values.map((value) => (
            <option key={value} value={value}>
              {labels[value] ?? value}
            </option>
          ))}
        </select>
      </label>
    );
  });
}
