import { Check, Copy, Fingerprint, RotateCcw } from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { isValidUserId } from "../services/clientIdentity";

interface UserIdentityDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  currentUserId: string | null;
  browserFingerprint: string | null;
  isCustomUserId: boolean;
  isSyncing: boolean;
  onSwitchUserId: (nextId: string) => Promise<boolean>;
  onResetUserId: () => Promise<void>;
}

export function UserIdentityDialog({
  open,
  onOpenChange,
  currentUserId,
  browserFingerprint,
  isCustomUserId,
  isSyncing,
  onSwitchUserId,
  onResetUserId,
}: UserIdentityDialogProps) {
  const [inputValue, setInputValue] = useState("");
  const [copied, setCopied] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setInputValue("");
      setErrorMsg(null);
      setCopied(false);
    }
  }, [open]);

  const handleCopyCurrent = async () => {
    if (!currentUserId) return;
    try {
      await navigator.clipboard.writeText(currentUserId);
      setCopied(true);
      toast.success("已复制完整指纹 ID");
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      toast.error("复制失败，请手动选中复制");
    }
  };

  const handleSubmit = async (evt: React.FormEvent) => {
    evt.preventDefault();
    const trimmed = inputValue.trim();
    if (!trimmed) {
      setErrorMsg("请输入要恢复的指纹 ID（如 fp_xxxxxxxx）");
      return;
    }
    if (!isValidUserId(trimmed)) {
      setErrorMsg("格式无效：仅支持 6–64 位字母、数字、下划线或短横线");
      return;
    }
    setErrorMsg(null);
    const ok = await onSwitchUserId(trimmed);
    if (ok) {
      onOpenChange(false);
    }
  };

  const handleReset = async () => {
    await onResetUserId();
    onOpenChange(false);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <Fingerprint className="size-4 text-primary" />
            <span>我的浏览器指纹 ID</span>
          </DialogTitle>
          <DialogDescription className="text-xs leading-relaxed">
            同浏览器跳转到新的公网域名后会自动识别同一指纹并拉回你的历史产物。若更换浏览器、使用无痕模式或需要找回旧版指纹产物，可复制并在下方粘贴旧
            ID 一键恢复。
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          {/* 当前生效身份 ID */}
          <div className="space-y-1.5 rounded-lg border border-border/80 bg-[var(--surface-subtle)] p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-muted-foreground">
                当前生效 ID
              </span>
              <Badge
                variant={isCustomUserId ? "outline" : "secondary"}
                className="h-5 text-[10px]"
              >
                {isCustomUserId ? "手动恢复 ID" : "本机自动指纹"}
              </Badge>
            </div>
            <div className="flex items-center justify-between gap-2">
              <code className="min-w-0 flex-1 truncate rounded bg-background px-2 py-1 font-mono text-xs text-foreground">
                {currentUserId ?? "计算中..."}
              </code>
              <Button
                type="button"
                size="xs"
                variant="outline"
                disabled={!currentUserId}
                onClick={() => void handleCopyCurrent()}
                className="h-7 shrink-0 gap-1 px-2 text-xs"
              >
                {copied ? (
                  <>
                    <Check className="size-3 text-emerald-500" />
                    已复制
                  </>
                ) : (
                  <>
                    <Copy className="size-3" />
                    复制
                  </>
                )}
              </Button>
            </div>
          </div>

          {/* 粘贴旧 ID 恢复作品列表 */}
          <form onSubmit={handleSubmit} className="space-y-2">
            <label
              htmlFor="custom-user-id-input"
              className="text-xs font-medium text-foreground"
            >
              粘贴已有指纹 ID 恢复作品列表
            </label>
            <div className="flex items-center gap-2">
              <Input
                id="custom-user-id-input"
                value={inputValue}
                onChange={(e) => {
                  setInputValue(e.target.value);
                  if (errorMsg) setErrorMsg(null);
                }}
                placeholder="例如：fp_ca9b418a2f103c4d"
                className="h-8.5 font-mono text-xs"
              />
              <Button
                type="submit"
                size="sm"
                disabled={isSyncing || !inputValue.trim()}
                className="h-8.5 shrink-0 px-3 text-xs"
              >
                切换并拉取
              </Button>
            </div>
            {errorMsg && (
              <p className="text-[11px] text-destructive">{errorMsg}</p>
            )}
          </form>
        </div>

        <DialogFooter className="flex-wrap gap-2 sm:justify-between">
          {isCustomUserId ? (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={isSyncing}
              onClick={() => void handleReset()}
              className="gap-1.5 text-xs"
            >
              <RotateCcw className="size-3.5" />
              恢复本机指纹
              {browserFingerprint ? ` (${browserFingerprint.slice(0, 10)})` : ""}
            </Button>
          ) : (
            <span className="text-[11px] text-muted-foreground">
              建议复制保存，换设备也能秒找回产物
            </span>
          )}
          <Button
            type="button"
            size="sm"
            variant="ghost"
            onClick={() => onOpenChange(false)}
          >
            关闭
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
