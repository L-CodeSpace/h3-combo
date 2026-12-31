import { Dices, LockKeyhole, LockKeyholeOpen } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { StoredJobParams, SystemStatusResponse } from "../types";
import { ParameterSlider } from "./ParameterSlider";

export interface NoiseDraft {
  seed: string;
  locked: boolean;
  strength: number;
  variation: string;
  variationLocked: boolean;
}

function randomSeed(exclude: number, count: number) {
  const value = new Uint32Array(1);
  do {
    crypto.getRandomValues(value);
  } while (Math.abs(value[0]! - exclude) < count);
  return value[0]!;
}

export function noiseDraft(p?: StoredJobParams, reroll = false): NoiseDraft {
  // 新建草稿默认开启随机创意度（100% 独立随机变化种子，兼容全模型与 Tela v0.6.3）；
  // 回填历史作品（传入 p）时保留原任务记录的 variation_strength（缺失则视为 0）。
  const strength = p === undefined ? 100 : (p.variation_strength ?? 0);
  const seed = p?.seed ?? 42;
  return {
    seed: String(reroll && !strength ? randomSeed(seed, 1) : seed),
    locked: true,
    strength,
    variation: String(
      reroll && strength ? randomSeed(seed, 1) : p?.variation_seed ?? ""
    ),
    variationLocked:
      p !== undefined &&
      strength > 0 &&
      (reroll || p.variation_seed != null),
  };
}

export function noiseProblem(
  d: NoiseDraft,
  hardware: SystemStatusResponse["hardware"] | undefined,
  count = 1,
  slerpSupported = true
) {
  if (d.strength > 0 && d.strength < 100) {
    if (!slerpSupported) {
      return "当前模型暂不支持中间 SLERP 混合比例，请选择 0% 或 100%";
    }
    if (
      hardware?.effective_engine === "cuda" &&
      (hardware.sm_major !== 8 || hardware.sm_minor !== 9)
    ) {
      return "中间随机程度需要 SM 8.9 显卡（如 L4），当前支持 0% 或 100%";
    }
  }
  const base = Number(d.seed);
  const other = Number(d.variation);
  if (d.locked && (!d.seed.trim() || base < 0 || !Number.isSafeInteger(base)))
    return "请填写有效的非负整数主种子";
  if (d.strength > 0 && d.variationLocked) {
    if (!d.variation.trim() || other < 0 || !Number.isSafeInteger(other))
      return "请填写有效的非负整数变化种子";
    if (d.locked && other <= base && base < other + count)
      return "变化种子范围不能包含主种子";
    if (other > Number.MAX_SAFE_INTEGER - (count - 1))
      return "变化种子超出批量范围";
  } else if (
    !d.strength &&
    d.locked &&
    base > Number.MAX_SAFE_INTEGER - (count - 1)
  ) {
    return "主种子超出批量范围";
  }
  return "";
}

export function noiseParams(d: NoiseDraft, count = 1) {
  const seed = d.locked ? Number(d.seed) : randomSeed(Number(d.variation), count);
  if (!d.strength) return { seed, variation_strength: 0 };
  return {
    seed,
    variation_strength: d.strength,
    variation_seed: d.variationLocked
      ? Number(d.variation)
      : randomSeed(seed, count),
  };
}

export function TelaNoise({
  value,
  onChange,
  count = 1,
  slerpSupported = true,
}: {
  value: NoiseDraft;
  onChange: (patch: Partial<NoiseDraft>) => void;
  count?: number;
  slerpSupported?: boolean;
}) {
  function field(secondary: boolean) {
    const label = secondary ? "变化种子" : "主种子";
    const locked = secondary ? value.variationLocked : value.locked;
    const current = secondary ? value.variation : value.seed;
    const roll = () =>
      String(
        randomSeed(Number(secondary ? value.seed : value.variation), count)
      );
    const set = (text: string, lock: boolean) =>
      onChange(
        secondary
          ? { variation: text, variationLocked: lock }
          : { seed: text, locked: lock }
      );
    return (
      <div className="flex items-center gap-1.5">
        <label className="flex min-w-0 flex-1 items-center gap-2 text-xs">
          <span className="w-14 shrink-0 text-muted-foreground">{label}</span>
          <Input
            type="number"
            min={0}
            step={1}
            max={Number.MAX_SAFE_INTEGER}
            className="h-8 min-w-0 bg-background font-mono text-xs"
            placeholder="每次随机"
            value={locked ? current : ""}
            onChange={(e) => set(e.target.value, true)}
          />
        </label>
        <Button
          type="button"
          size="icon-sm"
          variant="ghost"
          aria-label={"随机生成并锁定" + label}
          title={"随机生成并锁定" + label}
          onClick={() => set(roll(), true)}
        >
          <Dices />
        </Button>
        <Button
          type="button"
          size="icon-sm"
          variant={locked ? "secondary" : "ghost"}
          aria-pressed={locked}
          aria-label={"锁定" + label}
          title={locked ? "已锁定，点击改为每次随机" : "每次随机，点击锁定"}
          onClick={() => set(current || roll(), !locked)}
        >
          {locked ? <LockKeyhole /> : <LockKeyholeOpen />}
        </Button>
      </div>
    );
  }

  let hint = "已锁定主种子严格复现，调高滑块可开启随机创意。";
  if (!slerpSupported) {
    hint =
      value.strength === 100
        ? "默认 100% 每次随机出图；切回 0% 主种子可严格复现。"
        : "Ideogram 4.6 支持 0% 主种子或 100% 变化种子切换。";
  } else if (value.strength === 100) {
    hint = "默认开启随机创意（每次自动抽新变化种子）；拉回 0% 可锁定主种子严格复现。";
  } else if (value.strength) {
    hint = "锁定主种子，调低比例可减小噪声变化。";
  }

  return (
    <div className="space-y-2">
      {slerpSupported ? (
        <ParameterSlider
          label="随机创意度 (SLERP)"
          value={value.strength}
          min={0}
          max={100}
          unit="%"
          step={1}
          snapStep
          onChange={(n) => onChange({ strength: Math.round(n) })}
          hint="主种子 → 混合噪声 → 变化种子"
        />
      ) : (
        <div className="flex items-center justify-between gap-2 rounded-lg border border-border/70 bg-background px-2.5 py-1.5 text-xs">
          <span className="text-muted-foreground">种子模式</span>
          <div className="flex items-center gap-1">
            <Button
              type="button"
              size="xs"
              variant={value.strength === 0 ? "default" : "outline"}
              onClick={() => onChange({ strength: 0 })}
            >
              0% 主种子
            </Button>
            <Button
              type="button"
              size="xs"
              variant={value.strength === 100 ? "default" : "outline"}
              onClick={() => onChange({ strength: 100 })}
            >
              100% 变化种子
            </Button>
          </div>
        </div>
      )}
      {field(false)}
      {value.strength > 0 && field(true)}
      <p className="text-[11px] leading-5 text-muted-foreground">
        {hint}
        {count > 1 &&
          (value.strength ? " 批量时递增变化种子。" : " 批量时递增主种子。")}
      </p>
    </div>
  );
}
