import { useEffect } from "react";
import { fitWs } from "./api/ws";
import { CommandPalette } from "./components/CommandPalette";
import { CreateProjectModal } from "./components/CreateProjectModal";
import { DispatchJobModal } from "./components/DispatchJobModal";
import { GuideSpotlight } from "./components/GuideSpotlight";
import { isJobActive } from "./components/JobProgressCard";
import { LogDrawer } from "./components/LogDrawer";
import { NavRail } from "./components/NavRail";
import { StatusBar } from "./components/StatusBar";
import { TopRibbon } from "./components/TopRibbon";
import { DatasetSearch } from "./pages/DatasetSearch";
import { Workspace10Guide } from "./pages/Workspace10Guide";
import { Workspace1Overview } from "./pages/Workspace1Overview";
import { Workspace2DataLab } from "./pages/Workspace2DataLab";
import { Workspace3TokenizerStudio } from "./pages/Workspace3TokenizerStudio";
import { Workspace4ConfigWorkbench } from "./pages/Workspace4ConfigWorkbench";
import { Workspace5Prober } from "./pages/Workspace5Prober";
import { Workspace6MissionControl } from "./pages/Workspace6MissionControl";
import { Workspace7Evaluation } from "./pages/Workspace7Evaluation";
import { Workspace8Surgery } from "./pages/Workspace8Surgery";
import { Workspace9ExportPlayground } from "./pages/Workspace9ExportPlayground";
import { useConfigStore } from "./stores/useConfigStore";
import { useProjectStore } from "./stores/useProjectStore";
import { useQueueStore } from "./stores/useQueueStore";
import { useTelemetryStore } from "./stores/useTelemetryStore";
import { useUiStore } from "./stores/useUiStore";
import { ConversationStudio } from "./workspaces/ConversationStudio";
import { HybridTraining } from "./workspaces/HybridTraining";
import { ModelTuning } from "./workspaces/ModelTuning";

export function App() {
  const { workspace, toast, clearToast } = useUiStore();
  const { activeProject, refreshProjects, refreshPlugins, refreshHardware, setLiveHardware } =
    useProjectStore();
  const { loadConfig } = useConfigStore();
  const { jobs, refreshRuns, refreshJobs, ingestWsEnvelope } = useTelemetryStore();
  const { refreshQueue, refreshProviders, refreshOrphans, ingestQueueEvent } = useQueueStore();

  const hasActiveJob = jobs.some((j) => isJobActive(j));

  useEffect(() => {
    refreshProjects();
    refreshPlugins();
    refreshHardware();
    refreshProviders();
    refreshOrphans();

    fitWs.connect();
    const unsub = fitWs.subscribe((env) => {
      if (env.channel === "hw" && env.payload) {
        setLiveHardware(env.payload);
      } else if (env.channel === "queue") {
        ingestQueueEvent(env);
      } else {
        ingestWsEnvelope(env);
      }
    });
    return () => {
      unsub();
      fitWs.disconnect();
    };
  }, []);

  useEffect(() => {
    if (activeProject) {
      loadConfig();
      refreshRuns();
      refreshJobs();
      refreshQueue();
    }
  }, [activeProject]);

  useEffect(() => {
    if (!activeProject) return;
    const id = window.setInterval(
      () => {
        refreshJobs();
      },
      hasActiveJob ? 2500 : 10000,
    );
    return () => window.clearInterval(id);
  }, [activeProject, hasActiveJob]);

  const renderWorkspace = () => {
    switch (workspace) {
      case "hybrid":
        return <HybridTraining />;
      case "datasets":
        return <DatasetSearch />;
      case "conversations":
        return <ConversationStudio key={activeProject} project={activeProject} />;
      case "tuning":
        return <ModelTuning key={activeProject} project={activeProject} />;
      case "overview":
        return <Workspace1Overview />;
      case "data":
        return <Workspace2DataLab />;
      case "tokenizer":
        return <Workspace3TokenizerStudio />;
      case "config":
        return <Workspace4ConfigWorkbench />;
      case "probe":
        return <Workspace5Prober key={activeProject} />;
      case "mission":
        return <Workspace6MissionControl />;
      case "eval":
        return <Workspace7Evaluation />;
      case "surgery":
        return <Workspace8Surgery />;
      case "export":
        return <Workspace9ExportPlayground />;
      case "guide":
        return <Workspace10Guide />;
    }
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-fit-canvas text-fit-text overflow-hidden">
      <TopRibbon />

      <div className="flex-1 flex min-h-0 overflow-hidden">
        <NavRail />
        <main key={workspace} className="flex-1 min-w-0 overflow-y-auto fit-scroll px-3 py-3 sm:px-5 sm:py-4">
          {renderWorkspace()}
        </main>
      </div>

      <StatusBar />
      <LogDrawer />
      <CommandPalette />
      <CreateProjectModal />
      <DispatchJobModal />
      <GuideSpotlight />

      {toast && (
        <div
          onClick={clearToast}
          role="status"
          className={`fixed bottom-9 right-4 z-[90] max-w-md rounded border px-3 py-2 text-xs font-mono shadow-xl cursor-pointer ${
            toast.kind === "error"
              ? "border-rose-500/50 bg-rose-950/95 text-rose-200"
              : toast.kind === "success"
              ? "border-emerald-500/50 bg-emerald-950/95 text-emerald-200"
              : "border-cyan-500/50 bg-[#0F1522] text-cyan-200"
          }`}
        >
          {toast.message}
        </div>
      )}
    </div>
  );
}

export default App;
