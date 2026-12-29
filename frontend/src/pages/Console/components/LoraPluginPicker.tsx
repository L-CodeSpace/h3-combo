import {
  ChevronDown,
  ChevronUp,
  Loader2,
  Plus,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { getLoraPresets, uploadLoraFile } from "../services/h3Api";
import type { LoraAdapterSpec, LoraPresetInfo } from "../types";

let cachedPresetsPromise: Promise<LoraPresetInfo[]> | null = null;

function loadPresetsOnce(): Promise<LoraPresetInfo[]> {
  if (!cachedPresetsPromise) {
    cachedPresetsPromise = getLoraPresets()
      .then((items) => (Array.isArray(items) ? items : []))
      .catch(() => []);
  }
  return cachedPresetsPromise;
}

const CATEGORY_TAG: Record<LoraPresetInfo["category"], string> = {
  camera: "运镜",
  turbo: "加速",
  style: "风格",
};

interface LoraPluginPickerProps {
  modality: "video" | "image";
  allowTurbo?: boolean;
  value: LoraAdapterSpec[];
  onChange: (next: LoraAdapterSpec[]) => void;
}

export function LoraPluginPicker({
  modality,
  allowTurbo = false,
  value,
  onChange,
}: LoraPluginPickerProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const [presets, setPresets] = useState<LoraPresetInfo[]>([]);
  const [customRepo, setCustomRepo] = useState("");
  const [isUploading, setIsUploading] = useState(false);

  useEffect(() => {
    let active = true;
    void loadPresetsOnce().then((items) => {
      if (active) setPresets(items);
    });
    return () => {
      active = false;
    };
  }, []);

  const visiblePresets = presets.filter(
    (p) => (p.modality === modality || p.modality === "both") &&
      (allowTurbo || p.category !== "turbo")
  );

  const isPresetActive = (preset: LoraPresetInfo) =>
    value.some(
      (item) =>
        item.repo_or_path === preset.repo_or_path &&
        (item.weight_name ?? null) === preset.weight_name
    );

  const togglePreset = (preset: LoraPresetInfo) => {
    if (isPresetActive(preset)) {
      onChange(
        value.filter(
          (item) =>
            !(
              item.repo_or_path === preset.repo_or_path &&
              (item.weight_name ?? null) === preset.weight_name
            )
        )
      );
      return;
    }
    if (preset.category === "turbo" && presets.some(
      (item) => item.category === "turbo" && isPresetActive(item)
    )) {
      toast.warning("请先移除已选的 Turbo 加速插件");
      return;
    }
    if (value.length >= 3) {
      toast.warning("单次最多同时叠加 3 个风格/运镜插件");
      return;
    }
    onChange([
      ...value,
      {
        repo_or_path: preset.repo_or_path,
        weight_name: preset.weight_name,
        scale: preset.default_scale,
      },
    ]);
  };

  const handleAddCustomRepo = () => {
    const trimmed = customRepo.trim();
    if (!trimmed) return;
    if (value.length >= 3) {
      toast.warning("单次最多同时叠加 3 个插件");
      return;
    }
    onChange([
      ...value,
      { repo_or_path: trimmed, weight_name: null, scale: 0.8 },
    ]);
    setCustomRepo("");
  };

  const handleUploadFile = async (evt: React.ChangeEvent<HTMLInputElement>) => {
    const file = evt.target.files?.[0];
    evt.target.value = "";
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".safetensors")) {
      toast.warning("请选择 .safetensors 格式的插件权重文件");
      return;
    }
    if (value.length >= 3) {
      toast.warning("单次最多同时叠加 3 个插件");
      return;
    }
    setIsUploading(true);
    try {
      const rec = await uploadLoraFile(file);
      onChange([
        ...value,
        {
          repo_or_path: `asset:${rec.asset_id}`,
          weight_name: rec.filename,
          scale: 0.8,
        },
      ]);
      toast.success(`已添加本地插件 ${rec.filename}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "上传失败";
      toast.error("插件上传失败", { description: msg });
    } finally {
      setIsUploading(false);
    }
  };

  const updateScale = (idx: number, scale: number) => {
    onChange(value.map((item, i) => (i === idx ? { ...item, scale } : item)));
  };

  const removeAt = (idx: number) => {
    onChange(value.filter((_, i) => i !== idx));
  };

  const resolveDisplayLabel = (spec: LoraAdapterSpec): string => {
    const matched = presets.find(
      (p) =>
        p.repo_or_path === spec.repo_or_path &&
        p.weight_name === (spec.weight_name ?? null)
    );
    if (matched) return matched.name;
    if (spec.weight_name) return spec.weight_name.replace(/\.safetensors$/i, "");
    return spec.repo_or_path.split("/").pop() ?? spec.repo_or_path;
  };

  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className="rounded-lg border border-border/80 bg-background px-3 py-2"
    >
      <CollapsibleTrigger
        render={
          <button
            type="button"
            className="flex w-full items-center justify-between gap-2 text-xs"
          />
        }
      >
        <span className="inline-flex items-center gap-1.5 font-medium">
          <Sparkles className="size-3.5 text-primary" />
          <span>{modality === "video" ? "风格与运镜插件" : "画风插件"}</span>
          {value.length > 0 && (
            <Badge variant="default" className="h-4.5 px-1.5 text-[10px]">
              已选 {value.length}
            </Badge>
          )}
        </span>
        {open ? (
          <ChevronUp className="size-3.5 text-muted-foreground" />
        ) : (
          <ChevronDown className="size-3.5 text-muted-foreground" />
        )}
      </CollapsibleTrigger>

      <CollapsibleContent className="mt-2.5 space-y-2.5 border-t border-border/60 pt-2.5">
        {visiblePresets.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {visiblePresets.map((preset) => {
              const active = isPresetActive(preset);
              return (
                <button
                  key={preset.id}
                  type="button"
                  title={preset.description}
                  onClick={() => togglePreset(preset)}
                  className={cn(
                    "inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] transition-colors",
                    active
                      ? "border-primary bg-primary/10 font-semibold text-primary"
                      : "border-border bg-[var(--surface-subtle)] text-muted-foreground hover:text-foreground"
                  )}
                >
                  <span className="text-[10px] opacity-75">
                    {CATEGORY_TAG[preset.category]}
                  </span>
                  <span>{preset.name}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* 已挂载插件强度调节 */}
        {value.length > 0 && (
          <div className="space-y-1.5">
            {value.map((item, idx) => (
              <div
                key={`${item.repo_or_path}-${item.weight_name ?? idx}`}
                className="flex items-center justify-between gap-2 rounded-md border border-border/70 bg-[var(--surface-subtle)] px-2 py-1.5 text-[11px]"
              >
                <span className="min-w-0 flex-1 truncate font-medium">
                  {resolveDisplayLabel(item)}
                </span>
                <input
                  type="range"
                  min={0.1}
                  max={1.5}
                  step={0.05}
                  value={item.scale}
                  onChange={(e) => updateScale(idx, Number(e.target.value))}
                  aria-label="插件强度"
                  className="h-1.5 w-16 accent-primary"
                />
                <span className="w-7 text-right font-mono text-[10px] text-muted-foreground tabular-nums">
                  {item.scale.toFixed(2)}
                </span>
                <button
                  type="button"
                  onClick={() => removeAt(idx)}
                  aria-label="移除插件"
                  className="text-muted-foreground hover:text-destructive"
                >
                  <X className="size-3" />
                </button>
              </div>
            ))}
          </div>
        )}

        {/* 自定义仓库 ID 或本地上传 .safetensors */}
        <div className="flex items-center gap-1.5">
          <Input
            value={customRepo}
            onChange={(e) => setCustomRepo(e.target.value)}
            placeholder="自定义 HF 插件仓库（如 user/my-lora）"
            className="h-7 bg-background text-[11px]"
          />
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={!customRepo.trim() || value.length >= 3}
            onClick={handleAddCustomRepo}
            className="h-7 shrink-0 px-2"
          >
            <Plus className="size-3" />
          </Button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".safetensors"
            onChange={handleUploadFile}
            className="hidden"
          />
          <Button
            type="button"
            size="xs"
            variant="outline"
            disabled={isUploading || value.length >= 3}
            onClick={() => fileInputRef.current?.click()}
            title="上传本地 .safetensors 插件文件"
            className="h-7 shrink-0 gap-1 px-2 text-[11px]"
          >
            {isUploading ? (
              <Loader2 className="size-3 animate-spin" />
            ) : (
              <Upload className="size-3" />
            )}
            上传
          </Button>
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
