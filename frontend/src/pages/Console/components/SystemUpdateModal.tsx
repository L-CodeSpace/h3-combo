import { HTTPError } from "ky";
import {
  AlertTriangle,
  ArrowUpCircle,
  CheckCircle2,
  Eye,
  EyeOff,
  History,
  KeyRound,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import {
  checkServiceUpdate,
  forceRestartService,
  getServiceVersion,
  getUpdateStatus,
  restartService,
  rollbackService,
  updateService,
} from "@/api/generated/operations";
import type { Deployment, UpdateCheck, Version } from "@/api/generated/schemas";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import {
  clearAdminSecret,
  getAdminSecret,
  setAdminSecret,
} from "../services/clientIdentity";

interface SystemUpdateModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onAdminSecretChanged?: () => void;
}

const BUSY_PHASES = new Set([
  "starting",
  "waiting",
  "preparing",
  "switching",
  "recovering",
]);

const PHASE_LABELS: Record<string, { label: string; tone: string }> = {
  starting: {
    label: "正在启动服务",
    tone: "border-sky-500/40 bg-sky-500/12 text-sky-700 dark:text-sky-300",
  },
  ready: {
    label: "运行正常",
    tone: "border-emerald-500/40 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300",
  },
  waiting: {
    label: "等待当前 GPU 任务结束",
    tone: "border-amber-500/40 bg-amber-500/12 text-amber-700 dark:text-amber-300",
  },
  preparing: {
    label: "正在下载并校验新版代码与前端产物",
    tone: "border-sky-500/40 bg-sky-500/12 text-sky-700 dark:text-sky-300",
  },
  switching: {
    label: "正在无缝切换服务进程",
    tone: "border-primary/45 bg-primary/12 text-primary",
  },
  recovering: {
    label: "正在恢复服务",
    tone: "border-amber-500/40 bg-amber-500/12 text-amber-700 dark:text-amber-300",
  },
  succeeded: {
    label: "更新 / 重启已完成",
    tone: "border-emerald-500/40 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300",
  },
  failed: {
    label: "操作失败",
    tone: "border-rose-500/40 bg-rose-500/12 text-rose-700 dark:text-rose-300",
  },
  rolled_back: {
    label: "已自动回滚到上一版本",
    tone: "border-amber-500/40 bg-amber-500/12 text-amber-700 dark:text-amber-300",
  },
  unavailable: {
    label: "服务暂不可用",
    tone: "border-rose-500/40 bg-rose-500/12 text-rose-700 dark:text-rose-300",
  },
};

function shortCommit(commit: string | null | undefined): string {
  if (!commit) return "—";
  return commit.slice(0, 12);
}

async function parseError(
  err: unknown
): Promise<{ status: number | null; message: string }> {
  if (err instanceof HTTPError) {
    const status = err.response.status;
    try {
      const data = (await err.response.clone().json()) as {
        detail?: unknown;
      };
      if (typeof data?.detail === "string" && data.detail.trim()) {
        return { status, message: data.detail.trim() };
      }
    } catch {
      // fall through
    }
    return { status, message: `HTTP ${status}` };
  }
  if (err instanceof Error) {
    return { status: null, message: err.message };
  }
  return { status: null, message: "请求失败" };
}

export function SystemUpdateModal({
  open,
  onOpenChange,
  onAdminSecretChanged,
}: SystemUpdateModalProps) {
  const [secretInput, setSecretInput] = useState("");
  const [savedSecret, setSavedSecret] = useState<string | null>(null);
  const [showSecret, setShowSecret] = useState(false);
  const [editingSecret, setEditingSecret] = useState(false);

  const [versionInfo, setVersionInfo] = useState<Version | null>(null);
  const [deployment, setDeployment] = useState<Deployment | null>(null);
  const [updateCheck, setUpdateCheck] = useState<UpdateCheck | null>(null);

  const [isLoading, setIsLoading] = useState(false);
  const [isActing, setIsActing] = useState(false);
  const [confirmForce, setConfirmForce] = useState(false);
  const [needReloadBanner, setNeedReloadBanner] = useState(false);

  const [authError, setAuthError] = useState<string | null>(null);
  const [supervisorUnavailable, setSupervisorUnavailable] = useState<
    string | null
  >(null);
  const [networkError, setNetworkError] = useState<string | null>(null);

  const trackedOpIdRef = useRef<string | null>(null);

  const fetchVersionPublic = useCallback(async () => {
    try {
      const v = await getServiceVersion().json();
      setVersionInfo(v);
    } catch {
      // ignore if service is briefly restarting
    }
  }, []);

  const refreshAdminState = useCallback(
    async (options?: { checkRemote?: boolean; silent?: boolean }) => {
      const checkRemote = options?.checkRemote ?? true;
      const silent = options?.silent ?? false;
      const secret = getAdminSecret();
      setSavedSecret(secret);

      if (!silent) {
        setIsLoading(true);
        setNetworkError(null);
      }

      await fetchVersionPublic();

      if (!secret) {
        setAuthError(null);
        setSupervisorUnavailable(null);
        setDeployment(null);
        setUpdateCheck(null);
        setIsLoading(false);
        return;
      }

      try {
        const statusRes = await getUpdateStatus().json();
        setDeployment(statusRes);
        setAuthError(null);
        setSupervisorUnavailable(null);
        setNetworkError(null);

        if (
          trackedOpIdRef.current &&
          statusRes.operation_id === trackedOpIdRef.current &&
          !BUSY_PHASES.has(statusRes.phase)
        ) {
          trackedOpIdRef.current = null;
          if (statusRes.phase === "succeeded") {
            setNeedReloadBanner(true);
            toast.success("服务已更新并完成切换，点击刷新页面即可加载新版界面");
          } else if (statusRes.phase === "rolled_back") {
            toast.warning(
              statusRes.error || "新版本启动异常，已自动回滚到上一版本"
            );
          } else if (statusRes.phase === "failed") {
            toast.error(statusRes.error || "更新或重启失败");
          }
        }

        if (checkRemote && !BUSY_PHASES.has(statusRes.phase)) {
          try {
            const chk = await checkServiceUpdate().json();
            setUpdateCheck(chk);
          } catch (chkErr) {
            const parsed = await parseError(chkErr);
            setNetworkError(`检查 GitHub 最新提交失败：${parsed.message}`);
          }
        }
      } catch (err) {
        const parsed = await parseError(err);
        if (parsed.status === 403) {
          setAuthError(
            parsed.message || "管理员密钥无效，请核对 Colab 中的 H3_ADMIN_SECRET。"
          );
          setSupervisorUnavailable(null);
          setDeployment(null);
          setUpdateCheck(null);
        } else if (parsed.status === 409) {
          setSupervisorUnavailable(
            parsed.message ||
              "当前服务未通过 Colab 监管进程启动，仅 Colab 托管实例支持在线热更新。"
          );
          setAuthError(null);
          setDeployment(null);
          setUpdateCheck(null);
        } else if (trackedOpIdRef.current) {
          // 切换新 worker 瞬间可能短暂 502/503，静默等待下次轮询恢复
          setNetworkError("正在等待新服务进程切换就绪…");
        } else {
          setNetworkError(parsed.message);
        }
      } finally {
        if (!silent) {
          setIsLoading(false);
        }
      }
    },
    [fetchVersionPublic]
  );

  // 打开弹窗时初始化并查询状态
  useEffect(() => {
    if (!open) {
      setConfirmForce(false);
      return;
    }
    const existing = getAdminSecret();
    setSavedSecret(existing);
    setSecretInput(existing ?? "");
    setEditingSecret(!existing);
    void refreshAdminState({ checkRemote: true });
  }, [open, refreshAdminState]);

  // 更新/重启进行中时自动轮询状态
  const isBusy = Boolean(
    trackedOpIdRef.current || (deployment && BUSY_PHASES.has(deployment.phase))
  );

  useEffect(() => {
    if (!open || !isBusy) return;
    const timer = window.setInterval(() => {
      void refreshAdminState({ checkRemote: false, silent: true });
    }, 1500);
    return () => window.clearInterval(timer);
  }, [open, isBusy, refreshAdminState]);

  const handleSaveSecret = async () => {
    const saved = setAdminSecret(secretInput);
    setSavedSecret(saved);
    setEditingSecret(!saved);
    setAuthError(null);
    onAdminSecretChanged?.();
    if (saved) {
      toast.success("已保存管理员密钥");
      await refreshAdminState({ checkRemote: true });
    } else {
      toast.info("已清除管理员密钥");
      setDeployment(null);
      setUpdateCheck(null);
    }
  };

  const handleClearSecret = () => {
    clearAdminSecret();
    setSavedSecret(null);
    setSecretInput("");
    setEditingSecret(true);
    setAuthError(null);
    setDeployment(null);
    setUpdateCheck(null);
    setNeedReloadBanner(false);
    trackedOpIdRef.current = null;
    onAdminSecretChanged?.();
    toast.info("已清除本地管理员密钥");
  };

  const runAction = async (
    kind: "update" | "restart" | "rollback" | "stop"
  ) => {
    if (isActing || isBusy) return;
    setIsActing(true);
    setConfirmForce(false);
    setNetworkError(null);
    setNeedReloadBanner(false);

    try {
      let next: Deployment;
      if (kind === "update") {
        next = await updateService({
          body: updateCheck?.latest
            ? { expected_commit: updateCheck.latest }
            : undefined,
        }).json();
        toast.info("已提交热更新任务，正在后台拉取最新代码并等待无缝切换…");
      } else if (kind === "restart") {
        next = await restartService().json();
        toast.info("已提交优雅重启，等待当前任务完成后重启服务…");
      } else if (kind === "rollback") {
        next = await rollbackService().json();
        toast.info("已提交版本回滚，正在切回上一个可用版本…");
      } else {
        next = await forceRestartService().json();
        toast.warning("已触发紧急强制重启，正在回收推理进程并重启…");
      }
      setDeployment(next);
      if (next.operation_id) {
        trackedOpIdRef.current = next.operation_id;
      }
    } catch (err) {
      const parsed = await parseError(err);
      if (parsed.status === 403) {
        setAuthError(parsed.message || "管理员密钥无效");
      } else {
        setNetworkError(parsed.message);
      }
      toast.error(`操作未接受：${parsed.message}`);
    } finally {
      setIsActing(false);
    }
  };

  const phaseMeta = deployment
    ? (PHASE_LABELS[deployment.phase] ?? {
        label: deployment.phase,
        tone: "border-border bg-muted text-foreground",
      })
    : null;

  const canOperate = Boolean(
    savedSecret && !authError && !supervisorUnavailable
  );

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <ArrowUpCircle className="size-4.5 text-primary" />
            <span>系统更新与服务管理</span>
          </DialogTitle>
          <DialogDescription>
            从 GitHub <code className="text-xs">main</code> 拉取最新版本与前端产物并零停机热切换，同时解锁管理员全员视图与实时日志。
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          {/* 1. 管理员密钥区 */}
          <div className="rounded-xl border border-border/80 bg-muted/35 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold">
                {savedSecret && !authError ? (
                  <ShieldCheck className="size-4 text-emerald-600 dark:text-emerald-400" />
                ) : (
                  <KeyRound className="size-4 text-muted-foreground" />
                )}
                <span>管理员密钥（X-H3-Admin-Secret）</span>
              </div>
              {savedSecret && !editingSecret && (
                <div className="flex items-center gap-1.5">
                  <Badge
                    variant="outline"
                    className="border-emerald-500/40 bg-emerald-500/10 text-[11px] text-emerald-700 dark:text-emerald-300"
                  >
                    已保存
                  </Badge>
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    onClick={() => setEditingSecret(true)}
                  >
                    修改
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    className="text-muted-foreground hover:text-destructive"
                    onClick={handleClearSecret}
                  >
                    清除
                  </Button>
                </div>
              )}
            </div>

            {editingSecret && (
              <div className="mt-2.5 space-y-2">
                <div className="flex items-center gap-2">
                  <div className="relative flex-1">
                    <Input
                      type={showSecret ? "text" : "password"}
                      value={secretInput}
                      onChange={(e) => setSecretInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          void handleSaveSecret();
                        }
                      }}
                      placeholder="粘贴 Colab 中配置的 ADMIN_SECRET"
                      className="h-8.5 pr-9 text-xs"
                      autoComplete="off"
                    />
                    <button
                      type="button"
                      aria-label={showSecret ? "隐藏密钥" : "显示密钥"}
                      onClick={() => setShowSecret((prev) => !prev)}
                      className="absolute top-1/2 right-2.5 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                    >
                      {showSecret ? (
                        <EyeOff className="size-3.5" />
                      ) : (
                        <Eye className="size-3.5" />
                      )}
                    </button>
                  </div>
                  <Button
                    type="button"
                    size="sm"
                    onClick={() => void handleSaveSecret()}
                    disabled={isLoading}
                    className="h-8.5 shrink-0"
                  >
                    保存并检查
                  </Button>
                </div>
                <p className="text-[11px] text-muted-foreground">
                  仅保存在当前浏览器本地 <code>localStorage</code>，保存后将同步解锁「实时日志」「润色模型配置」与「全员产物视角」。
                </p>
              </div>
            )}
          </div>

          {authError && (
            <Alert variant="destructive">
              <AlertTriangle className="size-4" />
              <AlertTitle>管理员鉴权未通过</AlertTitle>
              <AlertDescription>{authError}</AlertDescription>
            </Alert>
          )}

          {supervisorUnavailable && (
            <Alert>
              <AlertTriangle className="size-4" />
              <AlertTitle>当前环境不支持在线热更新</AlertTitle>
              <AlertDescription>{supervisorUnavailable}</AlertDescription>
            </Alert>
          )}

          {networkError && (
            <Alert variant={isBusy ? "default" : "destructive"}>
              {isBusy ? (
                <Loader2 className="size-4 animate-spin" />
              ) : (
                <AlertTriangle className="size-4" />
              )}
              <AlertTitle>{isBusy ? "正在切换服务" : "检查/操作提示"}</AlertTitle>
              <AlertDescription>{networkError}</AlertDescription>
            </Alert>
          )}

          {needReloadBanner && (
            <Alert className="border-emerald-500/45 bg-emerald-500/10">
              <CheckCircle2 className="size-4 text-emerald-600 dark:text-emerald-400" />
              <AlertTitle className="text-emerald-800 dark:text-emerald-200">
                新版本已完成切换
              </AlertTitle>
              <AlertDescription className="mt-1 flex items-center justify-between gap-2">
                <span>请刷新页面加载最新单文件前端界面。</span>
                <Button
                  type="button"
                  size="xs"
                  onClick={() => window.location.reload()}
                  className="shrink-0"
                >
                  立即刷新页面
                </Button>
              </AlertDescription>
            </Alert>
          )}

          {/* 2. 当前版本与远程对比 */}
          <div className="rounded-xl border border-border/80 bg-card p-3.5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold">版本与运行状态</span>
              <div className="flex items-center gap-1.5">
                {phaseMeta && (
                  <Badge
                    variant="outline"
                    className={cn("h-5.5 gap-1 text-[11px]", phaseMeta.tone)}
                  >
                    {isBusy && <Loader2 className="size-3 animate-spin" />}
                    <span>{phaseMeta.label}</span>
                  </Badge>
                )}
                {canOperate && (
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={isLoading || isBusy}
                    onClick={() => void refreshAdminState({ checkRemote: true })}
                    className="h-6.5 gap-1 px-2 text-[11px]"
                  >
                    <RefreshCw
                      className={cn("size-3", isLoading && "animate-spin")}
                    />
                    <span>检查更新</span>
                  </Button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="rounded-lg bg-muted/50 px-3 py-2">
                <div className="text-[11px] text-muted-foreground">
                  当前运行提交
                </div>
                <div className="mt-0.5 font-mono font-medium">
                  {shortCommit(deployment?.commit ?? versionInfo?.commit)}
                </div>
              </div>
              <div className="rounded-lg bg-muted/50 px-3 py-2">
                <div className="text-[11px] text-muted-foreground">
                  GitHub main 最新
                </div>
                <div className="mt-0.5 flex items-center gap-1.5 font-mono font-medium">
                  <span>{shortCommit(updateCheck?.latest)}</span>
                  {updateCheck &&
                    (updateCheck.available ? (
                      <Badge className="h-4.5 px-1.5 text-[10px]">有新版</Badge>
                    ) : (
                      <Badge
                        variant="outline"
                        className="h-4.5 border-emerald-500/40 bg-emerald-500/10 px-1.5 text-[10px] text-emerald-700 dark:text-emerald-300"
                      >
                        最新
                      </Badge>
                    ))}
                </div>
              </div>
            </div>

            {deployment?.error && (
              <p className="rounded-md bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-700 dark:text-rose-300">
                最近错误：{deployment.error}
              </p>
            )}
          </div>

          {/* 3. 一键运维动作 */}
          {canOperate && (
            <div className="space-y-2.5">
              <Button
                type="button"
                className="w-full gap-2"
                disabled={isActing || isBusy}
                onClick={() => void runAction("update")}
              >
                {isActing || isBusy ? (
                  <Loader2 className="size-4 animate-spin" />
                ) : (
                  <ArrowUpCircle className="size-4" />
                )}
                <span>
                  {isBusy
                    ? "正在执行更新 / 切换…"
                    : updateCheck?.available
                      ? `拉取最新 (${shortCommit(updateCheck.latest)}) 并零停机热更新`
                      : "重新拉取 main 并热更新"}
                </span>
              </Button>

              <div className="grid grid-cols-3 gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={isActing || isBusy}
                  onClick={() => void runAction("restart")}
                  className="gap-1.5 text-xs"
                >
                  <RotateCcw className="size-3.5" />
                  <span>优雅重启</span>
                </Button>

                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={
                    isActing || isBusy || !deployment?.previous_commit
                  }
                  onClick={() => void runAction("rollback")}
                  className="gap-1.5 text-xs"
                >
                  <History className="size-3.5" />
                  <span>回滚上版</span>
                </Button>

                {confirmForce ? (
                  <Button
                    type="button"
                    size="sm"
                    variant="destructive"
                    disabled={isActing}
                    onClick={() => void runAction("stop")}
                    className="gap-1.5 text-xs"
                  >
                    <Zap className="size-3.5" />
                    <span>确认强停</span>
                  </Button>
                ) : (
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={isActing}
                    onClick={() => setConfirmForce(true)}
                    className="gap-1.5 text-xs text-destructive hover:text-destructive"
                  >
                    <Zap className="size-3.5" />
                    <span>强制重启</span>
                  </Button>
                )}
              </div>
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
