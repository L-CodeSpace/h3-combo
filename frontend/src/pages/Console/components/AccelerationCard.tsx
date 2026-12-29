import { Info, Loader2, ShieldAlert, Zap } from "lucide-react";
import { useEffect, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  ATTENTION_OPTIONS,
  CACHE_OPTIONS,
  COMPILE_OPTIONS,
  DIT_QUANT_OPTIONS,
  H3_TEXT_ENCODER_MODE_OPTIONS,
  H3_VIDEO_VAE_MODE_OPTIONS,
  OFFLOAD_OPTIONS,
  TEXT_ENCODER_QUANT_OPTIONS,
  findLabel,
} from "../constants";
import type {
  AccelerationConfig,
  AccelerationStatusResponse,
  AttentionBackend,
  CacheStrategy,
  CompileMode,
  H3TextEncoderMode,
  H3VideoVaeMode,
  OffloadEngine,
  QuantMode,
} from "../types";
import { ParameterSlider } from "./ParameterSlider";

interface AccelerationCardProps {
  status: AccelerationStatusResponse | null;
  onSave: (config: AccelerationConfig) => Promise<boolean>;
}

const DEFAULT_CONFIG: AccelerationConfig = {
  attention_backend: "auto",
  text_encoder_quant: "fp8_weight_only",
  h3_text_encoder_mode: "auto",
  dit_quant: "int8_weight_only",
  offload_engine: "auto",
  cache_strategy: "none",
  cache_threshold: 0.08,
  compile_mode: "regional_default",
  enable_tf32: true,
  enable_tiled_vae: true,
  use_light_vae: false,
  h3_video_vae_mode: "auto",
  enable_prompt_cache: true,
  enable_late_cfg_skip: true,
};

export function AccelerationCard({ status, onSave }: AccelerationCardProps) {
  const [draft, setDraft] = useState<AccelerationConfig>(
    status?.config ?? DEFAULT_CONFIG
  );
  const [isSaving, setIsSaving] = useState(false);

  useEffect(() => {
    if (status?.config) {
      setDraft(status.config);
    }
  }, [status?.config]);

  const handleSubmit = async (evt: React.FormEvent) => {
    evt.preventDefault();
    setIsSaving(true);
    try {
      await onSave(draft);
    } finally {
      setIsSaving(false);
    }
  };

  const guardrails = Array.from(
    new Set([
      ...(status?.resolved_flash_vram.guardrail_notes ?? []),
      ...(status?.resolved_pro_offload.guardrail_notes ?? []),
    ])
  );

  return (
    <Card className="shadow-xs">
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-sm font-semibold sm:text-base">
          <Zap className="size-4 text-amber-500" />
          <span>CUDA 加速设置</span>
        </CardTitle>
      </CardHeader>

      <CardContent>
        <form onSubmit={handleSubmit} className="space-y-3.5">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">
                Attention 后端
              </Label>
              <Select
                value={draft.attention_backend}
                onValueChange={(val) => {
                  if (!val) return;
                  setDraft((prev) => ({
                    ...prev,
                    attention_backend: val as AttentionBackend,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() =>
                      findLabel(ATTENTION_OPTIONS, draft.attention_backend)
                    }
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {ATTENTION_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">换页引擎</Label>
              <Select
                value={draft.offload_engine}
                onValueChange={(val) => {
                  if (!val) return;
                  setDraft((prev) => ({
                    ...prev,
                    offload_engine: val as OffloadEngine,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() => findLabel(OFFLOAD_OPTIONS, draft.offload_engine)}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {OFFLOAD_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">
                33B DiT 量化
              </Label>
              <Select
                value={draft.dit_quant}
                onValueChange={(val) => {
                  if (!val) return;
                  setDraft((prev) => ({
                    ...prev,
                    dit_quant: val as QuantMode,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() => findLabel(DIT_QUANT_OPTIONS, draft.dit_quant)}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {DIT_QUANT_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5 sm:col-span-2">
              <Label className="text-xs text-muted-foreground">
                H3 家族文本编码器（ClipProj 轻量化）
              </Label>
              <Select
                value={draft.h3_text_encoder_mode ?? "auto"}
                onValueChange={(val) => {
                  if (!val) return;
                  setDraft((prev) => ({
                    ...prev,
                    h3_text_encoder_mode: val as H3TextEncoderMode,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() =>
                      findLabel(
                        H3_TEXT_ENCODER_MODE_OPTIONS,
                        draft.h3_text_encoder_mode ?? "auto"
                      )
                    }
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {H3_TEXT_ENCODER_MODE_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5 sm:col-span-2">
              <Label className="text-xs text-muted-foreground">
                H3 视频 VAE 解码器（多档位提速）
              </Label>
              <Select
                value={draft.h3_video_vae_mode ?? "auto"}
                onValueChange={(val) => {
                  if (!val) return;
                  const nextMode = val as H3VideoVaeMode;
                  setDraft((prev) => ({
                    ...prev,
                    h3_video_vae_mode: nextMode,
                    use_light_vae:
                      nextMode === "stock_36l"
                        ? false
                        : nextMode === "auto"
                          ? prev.use_light_vae
                          : true,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() =>
                      findLabel(
                        H3_VIDEO_VAE_MODE_OPTIONS,
                        draft.h3_video_vae_mode ?? "auto"
                      )
                    }
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {H3_VIDEO_VAE_MODE_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">
                共享文本编码器量化
              </Label>
              <Select
                value={draft.text_encoder_quant}
                onValueChange={(val) => {
                  if (!val) return;
                  setDraft((prev) => ({
                    ...prev,
                    text_encoder_quant: val as QuantMode,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() =>
                      findLabel(
                        TEXT_ENCODER_QUANT_OPTIONS,
                        draft.text_encoder_quant
                      )
                    }
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {TEXT_ENCODER_QUANT_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">
                跳步缓存（多步非蒸馏）
              </Label>
              <Select
                value={draft.cache_strategy}
                onValueChange={(val) => {
                  if (!val) return;
                  setDraft((prev) => ({
                    ...prev,
                    cache_strategy: val as CacheStrategy,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() => findLabel(CACHE_OPTIONS, draft.cache_strategy)}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {CACHE_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">
                torch.compile
              </Label>
              <Select
                value={draft.compile_mode}
                onValueChange={(val) => {
                  if (!val) return;
                  setDraft((prev) => ({
                    ...prev,
                    compile_mode: val as CompileMode,
                  }));
                }}
              >
                <SelectTrigger size="sm" className="w-full bg-background">
                  <SelectValue>
                    {() => findLabel(COMPILE_OPTIONS, draft.compile_mode)}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent alignItemWithTrigger={false}>
                  {COMPILE_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          {draft.cache_strategy !== "none" && (
            <ParameterSlider
              label="跳步缓存阈值"
              value={draft.cache_threshold}
              min={0.01}
              max={0.35}
              step={0.01}
              onChange={(val) =>
                setDraft((prev) => ({
                  ...prev,
                  cache_threshold: Number(val.toFixed(2)),
                }))
              }
            />
          )}

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-lg border border-border/70 bg-[var(--surface-subtle)] px-3 py-2.5">
            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <Switch
                size="sm"
                checked={draft.enable_tiled_vae}
                onCheckedChange={(checked) =>
                  setDraft((prev) => ({
                    ...prev,
                    enable_tiled_vae: checked,
                  }))
                }
              />
              <span>Tiled VAE 防 OOM</span>
            </label>

            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <Switch
                size="sm"
                checked={draft.enable_tf32}
                onCheckedChange={(checked) =>
                  setDraft((prev) => ({ ...prev, enable_tf32: checked }))
                }
              />
              <span>TF32 矩阵加速</span>
            </label>

            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <Switch
                size="sm"
                checked={draft.use_light_vae}
                onCheckedChange={(checked) =>
                  setDraft((prev) => ({
                    ...prev,
                    use_light_vae: checked,
                    h3_video_vae_mode: checked
                      ? prev.h3_video_vae_mode === "stock_36l"
                        ? "auto"
                        : (prev.h3_video_vae_mode ?? "auto")
                      : "stock_36l",
                  }))
                }
              />
              <span>极速 H3 视频 VAE 解码（8L / 12L / 24L + SM89 FP8）</span>
            </label>

            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <Switch
                size="sm"
                checked={draft.enable_prompt_cache}
                onCheckedChange={(checked) =>
                  setDraft((prev) => ({ ...prev, enable_prompt_cache: checked }))
                }
              />
              <span>提示词 Embedding 缓存</span>
            </label>

            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <Switch
                size="sm"
                checked={draft.enable_late_cfg_skip}
                onCheckedChange={(checked) =>
                  setDraft((prev) => ({
                    ...prev,
                    enable_late_cfg_skip: checked,
                  }))
                }
              />
              <span>末段 CFG 跳过</span>
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <Button type="submit" size="sm" disabled={isSaving}>
              {isSaving && <Loader2 className="size-3.5 animate-spin" />}
              应用加速设置
            </Button>

            {status && (
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge
                  variant="secondary"
                  className="font-mono text-[10px] font-normal"
                >
                  Flash: {status.resolved_flash_vram.attention_backend}
                </Badge>
                {status.resolved_flash_vram.h3_text_encoder_mode && (
                  <Badge
                    variant="secondary"
                    className="font-mono text-[10px] font-normal"
                  >
                    H3 TE: {status.resolved_flash_vram.h3_text_encoder_mode}
                  </Badge>
                )}
                {status.resolved_flash_vram.h3_video_vae_mode && (
                  <Badge
                    variant="secondary"
                    className="font-mono text-[10px] font-normal"
                  >
                    H3 VAE: {status.resolved_flash_vram.h3_video_vae_mode}
                  </Badge>
                )}
                <Badge
                  variant="secondary"
                  className="font-mono text-[10px] font-normal"
                >
                  换页: {status.resolved_pro_offload.offload_engine}
                </Badge>
              </div>
            )}
          </div>

          {guardrails.length > 0 && (
            <Alert className="border-amber-500/30 bg-amber-500/8 py-2.5 text-xs">
              <ShieldAlert className="size-3.5 text-amber-500" />
              <AlertDescription className="space-y-1 text-[11px] leading-relaxed text-muted-foreground">
                {guardrails.map((note) => (
                  <p key={note}>{note}</p>
                ))}
              </AlertDescription>
            </Alert>
          )}

          {status && status.resolved_flash_vram.available_attention_backends.length > 0 && (
            <div className="flex items-start gap-1.5 text-[11px] text-muted-foreground">
              <Info className="mt-0.5 size-3 shrink-0" />
              <span>
                已探测可用 Attention：
                <span className="font-mono">
                  {status.resolved_flash_vram.available_attention_backends.join(
                    ", "
                  )}
                </span>
              </span>
            </div>
          )}
        </form>
      </CardContent>
    </Card>
  );
}
