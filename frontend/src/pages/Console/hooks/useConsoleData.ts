import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import {
  ApiError,
  demoteAllIdleVramToRam,
  dryRunModelLoad,
  executeSmartModelLoad,
  getAccelerationConfig,
  getModelsBudget,
  getModelsReadiness,
  getPromptLlmConfig,
  getSystemStatus,
  loadFeature,
  planSmartModelLoad,
  prefetchFeatureWeights,
  setComponentTier,
  subscribeActivityEvents,
  unloadAllIdleFeatures,
  unloadFeature,
  updateAccelerationConfig,
  updatePromptLlmConfig,
  updateQualityContext,
} from "../services/h3Api";
import type {
  AccelerationConfig,
  AccelerationStatusResponse,
  BudgetSnapshot,
  ComponentId,
  DryRunResult,
  FeatureId,
  FeaturesReadinessSnapshot,
  PromptLlmConfigPublic,
  PromptLlmConfigUpdatePayload,
  QualityPreset,
  ServerActivitySnapshot,
  SmartLoadContext,
  SmartLoadPlan,
  StorageTier,
  SystemStatusResponse,
} from "../types";

export function useConsoleData() {
  const [systemStatus, setSystemStatus] =
    useState<SystemStatusResponse | null>(null);
  const [budgetSnapshot, setBudgetSnapshot] = useState<BudgetSnapshot | null>(
    null
  );
  const [readinessSnapshot, setReadinessSnapshot] =
    useState<FeaturesReadinessSnapshot | null>(null);
  const [accelStatus, setAccelStatus] =
    useState<AccelerationStatusResponse | null>(null);
  const [promptLlmConfig, setPromptLlmConfig] =
    useState<PromptLlmConfigPublic | null>(null);
  const [activity, setActivity] = useState<ServerActivitySnapshot | null>(null);
  const [isInitialLoading, setIsInitialLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [busyFeatureId, setBusyFeatureId] = useState<FeatureId | null>(null);
  const [prefetchBusyId, setPrefetchBusyId] = useState<FeatureId | null>(null);
  const [busyComponentId, setBusyComponentId] = useState<ComponentId | null>(
    null
  );
  const [dryRunResult, setDryRunResult] = useState<DryRunResult | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);
  const [smartPlan, setSmartPlan] = useState<SmartLoadPlan | null>(null);
  const [isSmartExecuting, setIsSmartExecuting] = useState(false);
  const [isMaintenanceBusy, setIsMaintenanceBusy] = useState(false);
  const [hasPendingSmartSubmit, setHasPendingSmartSubmit] = useState(false);

  const pendingSubmitRef = useRef<{
    featureId: FeatureId;
    run: () => Promise<void>;
    waitingForLoad: boolean;
  } | null>(null);
  const prevLoaderActiveRef = useRef(false);
  const prevPrefetchActiveRef = useRef(false);
  const prevPhaseRef = useRef<string | null>(null);

  const refreshAll = useCallback(async (silent = false) => {
    setIsRefreshing(true);
    try {
      const [sys, budget, accel, readiness, llmCfg] = await Promise.all([
        getSystemStatus(),
        getModelsBudget(),
        getAccelerationConfig(),
        getModelsReadiness(),
        getPromptLlmConfig(),
      ]);
      setSystemStatus(sys);
      setBudgetSnapshot(budget);
      setAccelStatus(accel);
      setReadinessSnapshot(readiness);
      setPromptLlmConfig(llmCfg);
      if (sys.activity) {
        setActivity(sys.activity);
      }
      setLastError(null);

      // 若有从工作台触发的待自动提交任务，检测到目标模型就绪后立即自动提交
      const pending = pendingSubmitRef.current;
      if (pending && pending.waitingForLoad) {
        const feat = budget.features.find(
          (f) => f.feature_id === pending.featureId
        );
        if (
          feat &&
          (feat.state === "LOADED_VRAM" || feat.state === "LOADED_RAM")
        ) {
          pendingSubmitRef.current = null;
          setHasPendingSmartSubmit(false);
          toast.success(`${feat.display_name} 已就绪，正在自动提交任务...`);
          void pending.run();
        } else if (
          feat &&
          feat.state === "UNLOADED" &&
          sys.activity?.overall_phase === "error"
        ) {
          pendingSubmitRef.current = null;
          setHasPendingSmartSubmit(false);
        }
      }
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

  // 空闲回收不会触发推理阶段变化，届时重新核对驻留状态。
  useEffect(() => {
    const remaining = systemStatus?.queue.tela_idle_remaining_s;
    if (remaining == null) return;
    const timer = window.setTimeout(() => void refreshAll(true), Math.min(remaining * 1000 + 1000, 2_147_483_647));
    return () => window.clearTimeout(timer);
  }, [systemStatus, refreshAll]);

  // 订阅服务器全局活动流（下载 / 异步载入 / 推理步数），加载完成自动刷新模型池预算
  useEffect(() => {
    const unsubscribe = subscribeActivityEvents((snap) => {
      setActivity(snap);
      const loaderActive = snap.loader !== null;
      const prefetchActive = Boolean(snap.prefetch);
      const prevLoaderActive = prevLoaderActiveRef.current;
      const prevPrefetchActive = prevPrefetchActiveRef.current;
      const prevPhase = prevPhaseRef.current;
      prevLoaderActiveRef.current = loaderActive;
      prevPrefetchActiveRef.current = prefetchActive;
      prevPhaseRef.current = snap.overall_phase;

      if (
        (prevLoaderActive && !loaderActive) ||
        (prevPrefetchActive && !prefetchActive) ||
        (prevPhase !== null &&
          prevPhase !== snap.overall_phase &&
          snap.overall_phase === "idle")
      ) {
        void refreshAll(true);
      }
    });
    return unsubscribe;
  }, [refreshAll]);

  const handleQualityChange = useCallback(
    async (qualityPreset: QualityPreset, videoDurationSec: number) => {
      try {
        const nextBudget = await updateQualityContext(
          qualityPreset,
          videoDurationSec
        );
        setBudgetSnapshot(nextBudget);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "更新画质预算失败";
        toast.error("更新预算档位失败", { description: msg });
      }
    },
    []
  );

  const handleDryRun = useCallback(
    async (featureId: FeatureId, targetTier: StorageTier) => {
      setBusyFeatureId(featureId);
      try {
        const res = await dryRunModelLoad(featureId, targetTier);
        setDryRunResult(res);
        if (res.allowed) {
          toast.info("预算试算通过", { description: res.reason });
        } else {
          toast.warning("预算试算超限", { description: res.reason });
        }
        return res;
      } catch (err) {
        const msg = err instanceof Error ? err.message : "试算失败";
        toast.error("试算失败", { description: msg });
        return null;
      } finally {
        setBusyFeatureId(null);
      }
    },
    []
  );

  const handleLoadFeature = useCallback(
    async (featureId: FeatureId, targetTier: StorageTier) => {
      setBusyFeatureId(featureId);
      try {
        const { status, data: info } = await loadFeature(featureId, targetTier);
        setDryRunResult(null);
        if (status === 202 || info.state === "LOADING") {
          toast.info(`正在后台载入 ${info.display_name}`, {
            description: `目标层级：${targetTier}，顶部状态栏实时播报进度`,
          });
        } else {
          toast.success(`已载入 ${info.display_name}`, {
            description: `当前状态：${info.state}（层级：${info.primary_tier}）`,
          });
        }
        await refreshAll(true);
        return true;
      } catch (err) {
        if (err instanceof ApiError && err.suggestions.length > 0) {
          toast.error(`加载失败 (${featureId})`, {
            description: `${err.message} — ${err.suggestions[0]}`,
          });
        } else {
          const msg = err instanceof Error ? err.message : "加载失败";
          toast.error(`加载失败 (${featureId})`, { description: msg });
        }
        return false;
      } finally {
        setBusyFeatureId(null);
      }
    },
    [refreshAll]
  );

  const handleUnloadFeature = useCallback(
    async (featureId: FeatureId, releasePinned = false) => {
      setBusyFeatureId(featureId);
      try {
        const { status, data } = await unloadFeature(featureId, releasePinned);
        setDryRunResult(null);
        if (status === 202) {
          toast.info("已进入排空状态 (DRAINING)", {
            description: data.message,
          });
        } else {
          toast.success("模型已安全卸载", { description: data.message });
        }
        await refreshAll(true);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "卸载失败";
        toast.error(`卸载失败 (${featureId})`, { description: msg });
      } finally {
        setBusyFeatureId(null);
      }
    },
    [refreshAll]
  );

  const handleSetComponentTier = useCallback(
    async (componentId: ComponentId, targetTier: StorageTier) => {
      setBusyComponentId(componentId);
      try {
        const res = await setComponentTier(componentId, targetTier);
        toast.success(`组件 ${res.component_id} 已切换至 ${res.tier}`);
        await refreshAll(true);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "切换层级失败";
        toast.error("切换组件层级失败", { description: msg });
      } finally {
        setBusyComponentId(null);
      }
    },
    [refreshAll]
  );

  const runSmartExecute = useCallback(
    async (
      featureId: FeatureId,
      onReadySubmit?: () => Promise<void>,
      context?: SmartLoadContext
    ) => {
      setIsSmartExecuting(true);
      try {
        const { status, data } = await executeSmartModelLoad(featureId, context);
        setSmartPlan(null);
        setDryRunResult(null);

        if (status === 200 || !data.async_loading) {
          toast.success(`已就绪：${data.feature.display_name}`);
          await refreshAll(true);
          if (onReadySubmit) {
            pendingSubmitRef.current = null;
            setHasPendingSmartSubmit(false);
            await onReadySubmit();
          }
          return true;
        }

        if (onReadySubmit) {
          pendingSubmitRef.current = {
            featureId,
            run: onReadySubmit,
            waitingForLoad: true,
          };
          setHasPendingSmartSubmit(true);
          toast.info(`正在智能腾挪并载入 ${data.feature.display_name}`, {
            description: "就绪后将自动把你的任务提交入队",
          });
        } else {
          toast.info(`已启动智能载入：${data.feature.display_name}`, {
            description: data.plan.summary,
          });
        }
        await refreshAll(true);
        return true;
      } catch (err) {
        pendingSubmitRef.current = null;
        setHasPendingSmartSubmit(false);
        const msg = err instanceof Error ? err.message : "智能载入失败";
        toast.error("智能载入失败", { description: msg });
        return false;
      } finally {
        setIsSmartExecuting(false);
      }
    },
    [refreshAll]
  );

  const requestSmartLoad = useCallback(
    async (
      featureId: FeatureId,
      onReadySubmit?: () => Promise<void>,
      context?: SmartLoadContext
    ) => {
      setBusyFeatureId(featureId);
      try {
        const plan = await planSmartModelLoad(featureId, context);
        if (plan.already_ready) {
          if (onReadySubmit) {
            await onReadySubmit();
          } else {
            toast.info(`${plan.target_feature_name} 已在显存就绪`);
          }
          return true;
        }

        // 两个小功能可直接共存且无需弹窗确认时，静默直接载入
        if (plan.can_coexist && !plan.requires_confirmation && plan.executable) {
          return await runSmartExecute(featureId, onReadySubmit, context);
        }

        // 需要降级到内存、卸载到硬盘或改用异步换页时，弹出确认模态框
        if (onReadySubmit) {
          pendingSubmitRef.current = {
            featureId,
            run: onReadySubmit,
            waitingForLoad: false,
          };
          setHasPendingSmartSubmit(true);
        } else {
          pendingSubmitRef.current = null;
          setHasPendingSmartSubmit(false);
        }
        setSmartPlan(plan);
        return false;
      } catch (err) {
        const msg = err instanceof Error ? err.message : "智能规划失败";
        toast.error("智能载入规划失败", { description: msg });
        return false;
      } finally {
        setBusyFeatureId(null);
      }
    },
    [runSmartExecute]
  );

  const confirmSmartLoad = useCallback(async () => {
    if (!smartPlan) return;
    const pendingRun = pendingSubmitRef.current?.run;
    await runSmartExecute(smartPlan.target_feature, pendingRun, {
      quality_preset: smartPlan.after_budget.quality_preset,
      video_duration_sec: smartPlan.after_budget.video_duration_sec,
    });
  }, [smartPlan, runSmartExecute]);

  const cancelSmartLoad = useCallback(() => {
    setSmartPlan(null);
    pendingSubmitRef.current = null;
    setHasPendingSmartSubmit(false);
  }, []);

  const handleDemoteAllVram = useCallback(async () => {
    setIsMaintenanceBusy(true);
    try {
      const res = await demoteAllIdleVramToRam();
      toast.success("显存已释放到内存热待命", { description: res.message });
      await refreshAll(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "操作失败";
      toast.error("释放显存失败", { description: msg });
    } finally {
      setIsMaintenanceBusy(false);
    }
  }, [refreshAll]);

  const handleUnloadAllIdle = useCallback(
    async (releasePinned = false) => {
      setIsMaintenanceBusy(true);
      try {
        const res = await unloadAllIdleFeatures(releasePinned);
        toast.success("空闲模型已卸载到硬盘", { description: res.message });
        await refreshAll(true);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "操作失败";
        toast.error("卸载空闲模型失败", { description: msg });
      } finally {
        setIsMaintenanceBusy(false);
      }
    },
    [refreshAll]
  );

  const handlePrefetchFeature = useCallback(
    async (featureId: FeatureId) => {
      setPrefetchBusyId(featureId);
      try {
        const { status, data } = await prefetchFeatureWeights(featureId);
        if (status === 202) {
          toast.info("已启动后台预下载（不影响当前生成）", {
            description: data.message,
          });
        } else {
          toast.success("权重已在本地缓存", { description: data.message });
        }
        await refreshAll(true);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "启动预下载失败";
        toast.error("无法启动后台预下载", { description: msg });
      } finally {
        setPrefetchBusyId(null);
      }
    },
    [refreshAll]
  );

  const handleUpdateAccel = useCallback(async (config: AccelerationConfig) => {
    try {
      const updated = await updateAccelerationConfig(config);
      setAccelStatus(updated);
      toast.success("CUDA 加速配置已热更新");
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "更新加速配置失败";
      toast.error("更新加速配置失败", { description: msg });
      return false;
    }
  }, []);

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
    budgetSnapshot,
    readinessSnapshot,
    accelStatus,
    promptLlmConfig,
    activity,
    isInitialLoading,
    isRefreshing,
    busyFeatureId,
    prefetchBusyId,
    busyComponentId,
    dryRunResult,
    clearDryRunResult: () => setDryRunResult(null),
    smartPlan,
    isSmartExecuting,
    isMaintenanceBusy,
    hasPendingSmartSubmit,
    requestSmartLoad,
    confirmSmartLoad,
    cancelSmartLoad,
    handlePrefetchFeature,
    handleDemoteAllVram,
    handleUnloadAllIdle,
    lastError,
    refreshAll,
    handleQualityChange,
    handleDryRun,
    handleLoadFeature,
    handleUnloadFeature,
    handleSetComponentTier,
    handleUpdateAccel,
    handleUpdatePromptLlm,
  };
}
