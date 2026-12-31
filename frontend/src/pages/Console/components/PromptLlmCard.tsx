import {
  CheckCircle2,
  Eye,
  EyeOff,
  Globe,
  KeyRound,
  Loader2,
  PlugZap,
  RefreshCw,
  Save,
  Trash2,
} from "lucide-react";
import { useEffect, useId, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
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
  listPromptLlmModels,
  testPromptLlmConfig,
} from "@/api/generated/operations";
import type {
  PromptLlmConfigPublic,
  PromptLlmConfigUpdatePayload,
} from "../types";

interface PromptLlmCardProps {
  config: PromptLlmConfigPublic | null;
  onSave: (payload: PromptLlmConfigUpdatePayload) => Promise<boolean>;
}

export function PromptLlmCard({ config, onSave }: PromptLlmCardProps) {
  const urlId = useId();
  const keyId = useId();
  const modelId = useId();

  const [enabled, setEnabled] = useState(true);
  const [followInputLanguage, setFollowInputLanguage] = useState(false);
  const [baseUrl, setBaseUrl] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [clearKey, setClearKey] = useState(false);
  const [showKey, setShowKey] = useState(false);
  const [model, setModel] = useState("");
  const [remoteModels, setRemoteModels] = useState<string[]>([]);
  const [isLoadingModels, setIsLoadingModels] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [testBadge, setTestBadge] = useState<string | null>(null);

  useEffect(() => {
    if (!config) return;
    setEnabled(config.base_url ? config.enabled : true);
    setFollowInputLanguage(config.follow_input_language);
    setBaseUrl(config.base_url);
    setModel(config.model);
    setApiKey("");
    setClearKey(false);
  }, [config]);

  const handleFetchModels = async () => {
    if (!baseUrl.trim() && !config?.base_url) {
      toast.warning("请先填写 API URL");
      return;
    }
    setIsLoadingModels(true);
    try {
      const resp = await listPromptLlmModels({
        body: {
          base_url: baseUrl.trim() || null,
          api_key: apiKey.trim() || null,
        },
      }).json();
      setRemoteModels(resp.models);
      if (resp.models.length === 0) {
        toast.info("未返回模型列表，可手动输入模型名称");
      } else {
        if (!model.trim() && resp.models[0]) {
          setModel(resp.models[0]);
        }
        toast.success(`获取到 ${resp.models.length} 个模型`);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "拉取模型列表失败";
      toast.error("拉取模型列表失败", { description: msg });
    } finally {
      setIsLoadingModels(false);
    }
  };

  const handleTest = async () => {
    if (!baseUrl.trim() && !config?.base_url) {
      toast.warning("请先填写 API URL");
      return;
    }
    setIsTesting(true);
    setTestBadge(null);
    try {
      const resp = await testPromptLlmConfig({
        body: {
          base_url: baseUrl.trim() || null,
          api_key: apiKey.trim() || null,
          model: model.trim() || null,
        },
      }).json();
      setTestBadge(`${resp.model} · ${resp.latency_ms}ms`);
      if (!model.trim() && resp.model) {
        setModel(resp.model);
      }
      toast.success("连接正常", { description: resp.message });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "连接测试失败";
      toast.error("连接测试失败", { description: msg });
    } finally {
      setIsTesting(false);
    }
  };

  const handleSubmit = async (evt: React.FormEvent) => {
    evt.preventDefault();
    setIsSaving(true);
    try {
      const ok = await onSave({
        enabled,
        base_url: baseUrl.trim(),
        api_key: apiKey.trim() ? apiKey.trim() : null,
        clear_api_key: clearKey,
        model: model.trim(),
        follow_input_language: followInputLanguage,
      });
      if (ok) {
        setApiKey("");
        setClearKey(false);
      }
    } finally {
      setIsSaving(false);
    }
  };

  const statusBadge = config?.configured ? (
    <Badge
      variant="outline"
      className="border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
    >
      <CheckCircle2 className="size-3" />
      已启用{config.model ? ` · ${config.model}` : ""}
    </Badge>
  ) : config?.base_url ? (
    <Badge variant="secondary" className="text-[11px]">
      已停用
    </Badge>
  ) : (
    <Badge variant="outline" className="text-[11px] text-muted-foreground">
      未配置
    </Badge>
  );

  return (
    <Card className="shadow-xs">
      <CardHeader className="pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle className="flex items-center gap-2 text-sm font-semibold sm:text-base">
            <Globe className="size-4 text-primary" />
            <span>外接润色模型（全局共用）</span>
            {statusBadge}
          </CardTitle>

          <label className="flex cursor-pointer items-center gap-2 text-xs">
            <Switch size="sm" checked={enabled} onCheckedChange={setEnabled} />
            <span>启用</span>
          </label>
        </div>
      </CardHeader>

      <CardContent>
        <form onSubmit={handleSubmit} className="space-y-3.5">
          <div className="space-y-1.5">
            <Label htmlFor={urlId} className="text-xs text-muted-foreground">
              API URL（OpenAI 兼容接口）
            </Label>
            <Input
              id={urlId}
              type="url"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder="https://api.openai.com/v1"
              className="h-8.5 bg-background font-mono text-xs"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <Label
                htmlFor={keyId}
                className="flex items-center gap-1 text-xs text-muted-foreground"
              >
                <KeyRound className="size-3" />
                <span>API Key</span>
              </Label>
              {config?.has_api_key && !clearKey && (
                <Button
                  type="button"
                  size="xs"
                  variant="ghost"
                  onClick={() => {
                    setClearKey(true);
                    setApiKey("");
                  }}
                  className="h-5.5 gap-1 px-1.5 text-[11px] text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="size-3" />
                  清除已存 Key
                </Button>
              )}
              {clearKey && (
                <span className="text-[11px] text-destructive">
                  保存后将清空 Key
                </span>
              )}
            </div>

            <div className="relative">
              <Input
                id={keyId}
                type={showKey ? "text" : "password"}
                autoComplete="off"
                value={apiKey}
                onChange={(e) => {
                  setApiKey(e.target.value);
                  if (e.target.value) setClearKey(false);
                }}
                placeholder={
                  config?.has_api_key && !clearKey
                    ? `已保存 ${config.api_key_masked}（留空保持不变）`
                    : "sk-..."
                }
                className="h-8.5 bg-background pr-9 font-mono text-xs"
              />
              <button
                type="button"
                onClick={() => setShowKey((prev) => !prev)}
                aria-label={showKey ? "隐藏 API Key" : "显示 API Key"}
                className="absolute top-1/2 right-2.5 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              >
                {showKey ? (
                  <EyeOff className="size-3.5" />
                ) : (
                  <Eye className="size-3.5" />
                )}
              </button>
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <Label
                htmlFor={modelId}
                className="text-xs text-muted-foreground"
              >
                模型名称（留空自动探测）
              </Label>
              <Button
                type="button"
                size="xs"
                variant="outline"
                disabled={isLoadingModels}
                onClick={() => void handleFetchModels()}
                className="h-6 gap-1 px-2 text-[11px]"
              >
                <RefreshCw
                  className={
                    isLoadingModels ? "size-3 animate-spin" : "size-3"
                  }
                />
                获取列表
              </Button>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <Input
                id={modelId}
                type="text"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="gpt-4o-mini / gemini-2.5-flash / deepseek-chat"
                className="h-8.5 min-w-[200px] flex-1 bg-background font-mono text-xs"
              />

              {remoteModels.length > 0 && (
                <Select
                  value={remoteModels.includes(model) ? model : ""}
                  onValueChange={(val) => {
                    if (val) setModel(val);
                  }}
                >
                  <SelectTrigger
                    size="sm"
                    aria-label="从拉取结果选择模型"
                    className="w-full bg-background sm:w-56"
                  >
                    <SelectValue placeholder="从列表选择模型">
                      {(v) => (v ? String(v) : "从列表选择模型")}
                    </SelectValue>
                  </SelectTrigger>
                  <SelectContent alignItemWithTrigger={false}>
                    {remoteModels.map((m) => (
                      <SelectItem key={m} value={m}>
                        {m}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            </div>
          </div>

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/70 bg-muted/30 px-3 py-2">
              <div className="space-y-0.5">
                <span className="text-xs font-medium text-foreground">
                  跟随输入语言
                </span>
                <p className="text-[11px] text-muted-foreground">
                  关闭时由润色模型按目标模型原生习惯决定输出语言，对白与画面文字保留原语言
                </p>
              </div>
              <Switch
                size="sm"
                aria-label="跟随输入语言"
                checked={followInputLanguage}
                onCheckedChange={setFollowInputLanguage}
              />
            </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-3">
            <div className="flex items-center gap-2">
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={isTesting}
                onClick={() => void handleTest()}
                className="gap-1.5"
              >
                {isTesting ? (
                  <Loader2 className="size-3.5 animate-spin" />
                ) : (
                  <PlugZap className="size-3.5" />
                )}
                测试连接
              </Button>

              {testBadge && (
                <Badge
                  variant="outline"
                  className="border-emerald-500/40 bg-emerald-500/10 font-mono text-[11px] text-emerald-700 dark:text-emerald-300"
                >
                  {testBadge}
                </Badge>
              )}
            </div>

            <Button type="submit" size="sm" disabled={isSaving} className="gap-1.5">
              {isSaving ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Save className="size-3.5" />
              )}
              保存配置
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}
