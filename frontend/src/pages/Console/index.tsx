import { AlertTriangle } from "lucide-react";
import { useRef, useState } from "react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { ThemeMode } from "@/hooks/useTheme";
import {
  ConsoleHeader,
  type ConsoleViewMode,
} from "./components/ConsoleHeader";
import { JobsPanel } from "./components/JobsPanel";
import { LogsPage } from "./components/LogsPage";
import { ModelResidencyBar } from "./components/ModelResidencyBar";
import { PromptLlmCard } from "./components/PromptLlmCard";
import { ServerActivityBar } from "./components/ServerActivityBar";
import { SystemUpdateModal } from "./components/SystemUpdateModal";
import { TelaWeightsModal } from "./components/TelaWeightsModal";
import {
  WorkbenchCard,
  type WorkbenchHandle,
} from "./components/WorkbenchCard";
import { useConsoleData } from "./hooks/useConsoleData";
import { useJobMonitor } from "./hooks/useJobMonitor";
import { getAdminSecret } from "./services/clientIdentity";

interface ConsolePageProps {
  theme: ThemeMode;
  onThemeChange: (mode: ThemeMode) => void;
}

export function ConsolePage({ theme, onThemeChange }: ConsolePageProps) {
  const workbenchRef = useRef<WorkbenchHandle>(null);
  const [activeView, setActiveView] = useState<ConsoleViewMode>("studio");
  const [weightsDialogOpen, setWeightsDialogOpen] = useState(false);
  const [llmDialogOpen, setLlmDialogOpen] = useState(false);
  const [updateDialogOpen, setUpdateDialogOpen] = useState(false);
  const [hasAdminSecret, setHasAdminSecret] = useState(() =>
    Boolean(getAdminSecret())
  );

  const consoleData = useConsoleData();
  const jobMonitor = useJobMonitor(() => {
    void consoleData.refreshAll(true);
  });

  return (
    <div className="min-h-screen bg-background text-foreground">
      <ConsoleHeader
        systemStatus={consoleData.systemStatus}
        promptLlmConfig={consoleData.promptLlmConfig}
        activeView={activeView}
        onViewChange={setActiveView}
        isRefreshing={consoleData.isRefreshing}
        onRefresh={() => {
          void consoleData.refreshAll(false);
          void jobMonitor.syncServerJobs();
        }}
        onOpenWeightsDialog={() => setWeightsDialogOpen(true)}
        onOpenLlmDialog={() => setLlmDialogOpen(true)}
        onOpenUpdateDialog={() => setUpdateDialogOpen(true)}
        hasAdminSecret={hasAdminSecret}
        onUseResidentModel={(model) => {
          setActiveView("studio");
          workbenchRef.current?.applyResidentModel(
            model,
            Boolean(consoleData.systemStatus?.queue.tela_parked)
          );
        }}
        theme={theme}
        onThemeChange={onThemeChange}
      />

      <main className="mx-auto max-w-[1160px] space-y-5 overflow-x-clip px-4 pt-5 pb-12 sm:px-6">
        {consoleData.lastError && !consoleData.systemStatus && (
          <Alert variant="destructive">
            <AlertTriangle className="size-4" />
            <AlertTitle>无法连接到 H3-Combo 后端服务</AlertTitle>
            <AlertDescription>{consoleData.lastError}</AlertDescription>
          </Alert>
        )}

        <ServerActivityBar activity={consoleData.activity} />

        {activeView === "logs" && <LogsPage active={activeView === "logs"} />}

        <div className={activeView === "studio" ? "space-y-5" : "hidden"}>
          <ModelResidencyBar
            residency={consoleData.modelResidency}
            memory={consoleData.systemStatus?.memory}
            hardware={consoleData.systemStatus?.hardware}
            isGpuBusy={Boolean(
              consoleData.systemStatus?.queue.running_feature ||
                (consoleData.systemStatus?.queue.total_queued ?? 0) > 0
            )}
            isRefreshing={consoleData.isRefreshing}
            onRefresh={() => void consoleData.refreshAll(true)}
            onPrewarmModel={(modelId, shortLabel) =>
              void consoleData.handlePrewarmModel(modelId, shortLabel)
            }
            onCancelPrewarm={() => void consoleData.handleCancelPrewarm()}
            onEvictParkedModel={(modelId, shortLabel) =>
              void consoleData.handleEvictParkedModel(modelId, shortLabel)
            }
            onSelectModel={(item) => {
              setActiveView("studio");
              const toastText = item.is_resident_vram
                ? `已切换至显存模型：${item.short_label}（0s 免重载）`
                : item.is_parked_ram
                  ? `已切换至内存热停泊模型：${item.short_label}（${item.switch_label}）`
                  : `已切换至 ${item.short_label}（${item.state_label} · 切换${item.switch_label}）`;
              workbenchRef.current?.applyResidentModel(
                {
                  tab: item.tab,
                  model_id: item.model_id,
                  short_label: item.short_label,
                  detail_label: item.detail_label,
                  video_mode: item.video_mode,
                  recipe: item.recipe,
                },
                item.is_parked_ram,
                toastText
              );
            }}
          />

          <WorkbenchCard
            system={consoleData.systemStatus}
            refresh={() => void consoleData.refreshAll(true)}
            storedJobs={jobMonitor.storedJobs}
            promptLlmConfig={consoleData.promptLlmConfig}
            workbenchRef={workbenchRef}
            onOpenPromptLlmSettings={() => setLlmDialogOpen(true)}
            onJobSubmitted={(snap, prompt, params) => {
              jobMonitor.registerSubmittedJob(snap, prompt, params);
              void consoleData.refreshAll(true);
            }}
          />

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
            onServerFiltersChange={jobMonitor.applyServerFilters}
            onSyncServerJobs={() => jobMonitor.syncServerJobs()}
            onSwitchUserId={jobMonitor.switchUserId}
            onResetUserId={jobMonitor.resetUserId}
            onLookup={jobMonitor.lookupJob}
            onClearLookup={jobMonitor.clearLookup}
            onRefreshJob={jobMonitor.refreshOneJob}
            onCancelJob={jobMonitor.cancelOneJob}
            onRemoveJob={jobMonitor.removeJob}
            onBatchDeleteJobs={jobMonitor.batchDeleteJobs}
            onLoadMore={jobMonitor.loadMoreHistory}
            onClearHistory={jobMonitor.clearHistory}
            onReuseJob={(entry) => workbenchRef.current?.applyReuseJob(entry)}
            onRerollJob={(entry) =>
              workbenchRef.current?.applyReuseJob(entry, true)
            }
            onHdRefineJob={(entry, tier) =>
              workbenchRef.current?.applyHdRefineJob(entry, tier)
            }
            onAddArtifactRef={async (jobId, artifact, target) => {
              await workbenchRef.current?.addArtifactToReference(
                jobId,
                artifact,
                target
              );
            }}
            onBatchJobsSubmitted={(snapshots, prompt) => {
              for (const snap of snapshots) {
                jobMonitor.registerSubmittedJob(
                  snap,
                  snap.prompt_preview || prompt
                );
              }
              void consoleData.refreshAll(true);
            }}
          />
        </div>
      </main>

      <TelaWeightsModal
        open={weightsDialogOpen}
        onOpenChange={setWeightsDialogOpen}
      />

      <SystemUpdateModal
        open={updateDialogOpen}
        onOpenChange={setUpdateDialogOpen}
        onAdminSecretChanged={() => {
          setHasAdminSecret(Boolean(getAdminSecret()));
          void consoleData.refreshAll(true);
        }}
      />

      <Dialog open={llmDialogOpen} onOpenChange={setLlmDialogOpen}>
        <DialogContent className="sm:max-w-xl overflow-hidden p-0">
          <DialogHeader className="sr-only">
            <DialogTitle>外接提示词润色模型配置</DialogTitle>
          </DialogHeader>
          <PromptLlmCard
            config={consoleData.promptLlmConfig}
            onSave={consoleData.handleUpdatePromptLlm}
          />
        </DialogContent>
      </Dialog>
    </div>
  );
}
