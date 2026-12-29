import { AlertTriangle } from "lucide-react";
import { useRef, useState } from "react";
import { toast } from "sonner";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import type { ThemeMode } from "@/hooks/useTheme";
import {
  ConsoleHeader,
  type ConsoleViewMode,
} from "./components/ConsoleHeader";
import { BenchmarkLab } from "./components/BenchmarkLab";
import { JobsPanel } from "./components/JobsPanel";
import { LogsPage } from "./components/LogsPage";
import {
  ModelResourceModal,
  type ModelResourceModalTab,
} from "./components/ModelResourceModal";
import { ServerActivityBar } from "./components/ServerActivityBar";
import { SmartLoadDialog } from "./components/SmartLoadDialog";
import {
  WorkbenchCard,
  type WorkbenchHandle,
} from "./components/WorkbenchCard";
import { useConsoleData } from "./hooks/useConsoleData";
import { useJobMonitor } from "./hooks/useJobMonitor";
import { submitVideoUpscale } from "./services/h3Api";
import type { CachedArtifactSummary } from "./types";

interface ConsolePageProps {
  theme: ThemeMode;
  onThemeChange: (mode: ThemeMode) => void;
}

export function ConsolePage({ theme, onThemeChange }: ConsolePageProps) {
  const workbenchRef = useRef<WorkbenchHandle>(null);
  const [activeView, setActiveView] = useState<ConsoleViewMode>("studio");
  const [modelsModalOpen, setModelsModalOpen] = useState(false);
  const [modelsModalTab, setModelsModalTab] =
    useState<ModelResourceModalTab>("ready");

  const openModelsModal = (tab: ModelResourceModalTab = "ready") => {
    setModelsModalTab(tab);
    setModelsModalOpen(true);
  };

  const consoleData = useConsoleData();
  const jobMonitor = useJobMonitor(() => {
    void consoleData.refreshAll(true);
  });

  const anyPrefetchActive = Boolean(
    consoleData.activity?.prefetch ||
      consoleData.readinessSnapshot?.prefetch.active
  );

  const handleUpscaleVideo = async (
    jobId: string,
    artifact: CachedArtifactSummary,
    targetVariant: "video_pruned_fl2va" | "video_pro_fl2va"
  ) => {
    const doUpscale = async () => {
      try {
        const snap = await submitVideoUpscale({
          source_job_id: jobId,
          filename: artifact.filename,
          target_variant: targetVariant,
          target_width: 1920,
          target_height: 1088,
          denoise_strength: 0.35,
          duration_sec: 5,
          generate_audio: true,
          quality_preset: "1080p",
        });
        jobMonitor.registerSubmittedJob(
          snap,
          `高清精修 (${targetVariant === "video_pro_fl2va" ? "33B 旗舰" : "20B 主力"}) · 源自 #${jobId.slice(0, 8)}`,
          {
            tab: "video",
            model_variant: targetVariant,
            width: 1920,
            height: 1088,
            duration_sec: 5,
            generate_audio: true,
            quality_preset: "1080p",
          }
        );
        void consoleData.refreshAll(true);
        toast.success("已提交 1080p 高清精修任务", {
          description: `作品编号 #${snap.job_id.slice(0, 8)}`,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : "提交高清精修失败";
        toast.error("高清精修提交失败", { description: msg });
      }
    };

    await consoleData.requestSmartLoad(targetVariant, doUpscale, {
      quality_preset: "1080p",
      video_duration_sec: 5,
    });
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <ConsoleHeader
        systemStatus={consoleData.systemStatus}
        budgetSnapshot={consoleData.budgetSnapshot}
        readinessSnapshot={consoleData.readinessSnapshot}
        activity={consoleData.activity}
        activeView={activeView}
        onViewChange={setActiveView}
        isRefreshing={consoleData.isRefreshing}
        onRefresh={() => {
          void consoleData.refreshAll(false);
          void jobMonitor.syncServerJobs();
        }}
        onOpenModelsModal={() => openModelsModal("ready")}
        theme={theme}
        onThemeChange={onThemeChange}
      />

      <main className="mx-auto max-w-[1160px] space-y-5 overflow-x-clip px-4 pt-5 pb-12 sm:px-6">
        {consoleData.lastError && !consoleData.budgetSnapshot && (
          <Alert variant="destructive">
            <AlertTriangle className="size-4" />
            <AlertTitle>无法连接到 H3-Combo 后端服务</AlertTitle>
            <AlertDescription>{consoleData.lastError}</AlertDescription>
          </Alert>
        )}

        {/* 顶部实时服务器活动条（推理步数 + 后台加载 + 0 显存预下载） */}
        <ServerActivityBar activity={consoleData.activity} />

        <BenchmarkLab
          active={activeView === "lab"}
          cuda={consoleData.systemStatus?.hardware.effective_engine === "cuda"}
          jobs={jobMonitor.storedJobs}
          cache={jobMonitor.jobCache}
          onCancel={jobMonitor.cancelOneJob}
          onSubmit={(snap, title) => {
            jobMonitor.registerSubmittedJob(snap, title);
            void consoleData.refreshAll(true);
          }}
        />

        {/* 独立彩色实时日志页面 */}
        {activeView === "logs" && <LogsPage active={activeView === "logs"} />}

        {/* 聚焦主工作台与产物库（切到日志页时保持挂载不丢草稿） */}
        <div className={activeView === "studio" ? "space-y-5" : "hidden"}>
        {/* 聚焦主工作台：创作生成 & 编辑 */}
        <WorkbenchCard
          system={consoleData.systemStatus}
          refresh={() => void consoleData.refreshAll(true)}
          features={consoleData.budgetSnapshot?.features ?? []}
          readinessItems={consoleData.readinessSnapshot?.features ?? []}
          anyPrefetchActive={anyPrefetchActive}
          storedJobs={jobMonitor.storedJobs}
          busyFeatureId={consoleData.busyFeatureId}
          prefetchBusyId={consoleData.prefetchBusyId}
          promptLlmConfig={consoleData.promptLlmConfig}
          workbenchRef={workbenchRef}
          onSmartLoad={consoleData.requestSmartLoad}
          onPrefetchFeature={consoleData.handlePrefetchFeature}
          onOpenModelsModal={() => openModelsModal("ready")}
          onOpenPromptLlmSettings={() => openModelsModal("llm")}
          onJobSubmitted={(snap, prompt, params) => {
            jobMonitor.registerSubmittedJob(snap, prompt, params);
            void consoleData.refreshAll(true);
          }}
        />

        {/* 任务进度与产物库 */}
        <JobsPanel
          storedJobs={jobMonitor.storedJobs}
          jobCache={jobMonitor.jobCache}
          fetchedWindowSize={jobMonitor.fetchedWindowSize}
          lookupJobId={jobMonitor.lookupJobId}
          isLookingUp={jobMonitor.isLookingUp}
          viewerRole={jobMonitor.viewerRole}
          viewerUserId={jobMonitor.viewerUserId}
          browserFingerprint={jobMonitor.browserFingerprint}
          isCustomUserId={jobMonitor.isCustomUserId}
          serverTotal={jobMonitor.serverTotal}
          serverOwners={jobMonitor.serverOwners}
          adminOwnerFilter={jobMonitor.adminOwnerFilter}
          isSyncingServerJobs={jobMonitor.isSyncingServerJobs}
          onAdminOwnerFilterChange={jobMonitor.setAdminOwnerFilter}
          onSyncServerJobs={() => jobMonitor.syncServerJobs()}
          onSwitchUserId={jobMonitor.switchUserId}
          onResetUserId={jobMonitor.resetUserId}
          onLookup={jobMonitor.lookupJob}
          onClearLookup={jobMonitor.clearLookup}
          onRefreshJob={jobMonitor.refreshOneJob}
          onCancelJob={jobMonitor.cancelOneJob}
          onRemoveJob={jobMonitor.removeJob}
          onLoadMore={jobMonitor.loadMoreHistory}
          onClearHistory={jobMonitor.clearHistory}
          onReuseJob={(entry) => workbenchRef.current?.applyReuseJob(entry)}
          onRerollJob={(entry) =>
            workbenchRef.current?.applyReuseJob(entry, true)
          }
          onAddArtifactRef={async (jobId, artifact, target) => {
            await workbenchRef.current?.addArtifactToReference(
              jobId,
              artifact,
              target
            );
          }}
          onUpscaleVideo={
            consoleData.systemStatus?.hardware.effective_engine === "mock"
              ? handleUpscaleVideo
              : undefined
          }
        />
        </div>
      </main>

      {/* 模型可用状态清单 & 高级显存/加速管理模态框 */}
      <ModelResourceModal
        open={modelsModalOpen}
        onOpenChange={setModelsModalOpen}
        defaultTab={modelsModalTab}
        readiness={consoleData.readinessSnapshot}
        budgetSnapshot={consoleData.budgetSnapshot}
        liveMemory={consoleData.systemStatus?.memory ?? null}
        accelStatus={consoleData.accelStatus}
        promptLlmConfig={consoleData.promptLlmConfig}
        activity={consoleData.activity}
        isInitialLoading={consoleData.isInitialLoading}
        busyFeatureId={consoleData.busyFeatureId}
        prefetchBusyId={consoleData.prefetchBusyId}
        busyComponentId={consoleData.busyComponentId}
        isMaintenanceBusy={consoleData.isMaintenanceBusy}
        dryRunResult={consoleData.dryRunResult}
        onClearDryRun={consoleData.clearDryRunResult}
        onQualityChange={(preset, dur) =>
          void consoleData.handleQualityChange(preset, dur)
        }
        onSetComponentTier={consoleData.handleSetComponentTier}
        onSelectFeatureToUse={(fid) =>
          workbenchRef.current?.selectFeature(fid)
        }
        onSmartLoad={(fid) => consoleData.requestSmartLoad(fid)}
        onPrefetchFeature={consoleData.handlePrefetchFeature}
        onLoadFeature={consoleData.handleLoadFeature}
        onUnloadFeature={consoleData.handleUnloadFeature}
        onDryRun={consoleData.handleDryRun}
        onDemoteAllVram={consoleData.handleDemoteAllVram}
        onUnloadAllIdle={consoleData.handleUnloadAllIdle}
        onSaveAccel={consoleData.handleUpdateAccel}
        onSavePromptLlm={consoleData.handleUpdatePromptLlm}
      />

      <SmartLoadDialog
        plan={consoleData.smartPlan}
        hasPendingSubmit={consoleData.hasPendingSmartSubmit}
        isExecuting={consoleData.isSmartExecuting}
        onConfirm={() => void consoleData.confirmSmartLoad()}
        onCancel={consoleData.cancelSmartLoad}
      />
    </div>
  );
}
