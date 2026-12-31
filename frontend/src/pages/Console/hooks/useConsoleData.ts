import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import {
  getModelResidency,
  getPromptLlmConfig,
  getSystemStatus,
  subscribeActivityEvents,
  updatePromptLlmConfig,
} from "../services/h3Api";
import type {
  ModelResidencyResponse,
  PromptLlmConfigPublic,
  PromptLlmConfigUpdatePayload,
  ServerActivitySnapshot,
  SystemStatusResponse,
} from "../types";

export function useConsoleData() {
  const [systemStatus, setSystemStatus] =
    useState<SystemStatusResponse | null>(null);
  const [modelResidency, setModelResidency] =
    useState<ModelResidencyResponse | null>(null);
  const [promptLlmConfig, setPromptLlmConfig] =
    useState<PromptLlmConfigPublic | null>(null);
  const [activity, setActivity] = useState<ServerActivitySnapshot | null>(null);
  const [isInitialLoading, setIsInitialLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [lastError, setLastError] = useState<string | null>(null);

  const prevPhaseRef = useRef<string | null>(null);

  const refreshAll = useCallback(async (silent = false) => {
    setIsRefreshing(true);
    try {
      const [sys, llmCfg, residency] = await Promise.all([
        getSystemStatus(),
        getPromptLlmConfig(),
        getModelResidency().catch(() => null),
      ]);
      setSystemStatus(sys);
      setPromptLlmConfig(llmCfg);
      if (residency) {
        setModelResidency(residency);
      }
      if (sys.activity) {
        setActivity(sys.activity);
      }
      setLastError(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "刷新状态失败";
      setLastError(msg);
      if (!silent) {
        toast.error("刷新系统状态失败", { description: msg });
      }
    } finally {
      setIsInitialLoading(false);
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll(true);
  }, [refreshAll]);

  // Tela 引擎空闲回收倒计时结束后自动核对一次状态
  useEffect(() => {
    const remaining = systemStatus?.queue.tela_idle_remaining_s;
    if (remaining == null) return;
    const timer = window.setTimeout(
      () => void refreshAll(true),
      Math.min(remaining * 1000 + 1000, 2_147_483_647)
    );
    return () => window.clearTimeout(timer);
  }, [systemStatus, refreshAll]);

  // 订阅服务器全局活动流：阶段切换（如空闲→推理、推理→空闲）立即刷新显存与模型分布
  useEffect(() => {
    const unsubscribe = subscribeActivityEvents((snap) => {
      setActivity(snap);
      const prevPhase = prevPhaseRef.current;
      prevPhaseRef.current = snap.overall_phase;
      if (prevPhase !== null && prevPhase !== snap.overall_phase) {
        void refreshAll(true);
      }
    });
    return unsubscribe;
  }, [refreshAll]);

  // 任务执行期间每 5 秒刷新一次实时显存与模型分布（无需手动点刷新）
  useEffect(() => {
    if (!activity || activity.overall_phase === "idle") return;
    const interval = window.setInterval(() => {
      void refreshAll(true);
    }, 5000);
    return () => window.clearInterval(interval);
  }, [activity?.overall_phase, refreshAll]);

  const handleUpdatePromptLlm = useCallback(
    async (payload: PromptLlmConfigUpdatePayload) => {
      try {
        const updated = await updatePromptLlmConfig(payload);
        setPromptLlmConfig(updated);
        toast.success("外接润色配置已保存（全局生效）");
        return true;
      } catch (err) {
        const msg = err instanceof Error ? err.message : "保存失败";
        toast.error("保存外接润色配置失败", { description: msg });
        return false;
      }
    },
    []
  );

  return {
    systemStatus,
    modelResidency,
    promptLlmConfig,
    activity,
    isInitialLoading,
    isRefreshing,
    lastError,
    refreshAll,
    handleUpdatePromptLlm,
  };
}
