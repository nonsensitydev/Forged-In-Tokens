import { useCallback, useEffect, useState } from "react";
import {
  Bot,
  Database,
  GitBranch,
  ListChecks,
  MessageSquare,
  Sliders,
} from "lucide-react";
import { Button, PageHeader, Panel } from "../components/ui";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useUiStore } from "../stores/useUiStore";
import { ConversationDataset } from "./ConversationDataset";
import { Teacher } from "./Teacher";
import PostTrain from "./PostTrain";
import { studioApi, type ConversationFile, type Library } from "./conversationApi";

const TABS = [
  { id: "data", label: "Datasets", icon: Database, guideId: undefined },
  { id: "teacher", label: "Teacher", icon: Bot, guideId: undefined },
  { id: "template", label: "Template & Mask", icon: Sliders, guideId: undefined },
  { id: "train", label: "SFT & DPO", icon: GitBranch, guideId: "sft-tune-tab" },
  { id: "jobs", label: "Jobs", icon: ListChecks, guideId: undefined },
  { id: "chat", label: "Chat & Compare", icon: MessageSquare, guideId: undefined },
] as const;

type Tab = (typeof TABS)[number]["id"];
type EngineTab = "template" | "train" | "jobs" | "chat";

function isValidTab(val: string | undefined): val is Tab {
  return Boolean(val && TABS.some((t) => t.id === val));
}

export function ConversationStudio({ project }: { project: string | null }) {
  const [library, setLibrary] = useState<Library>({ datasets: [], examples: {} });
  const [dataset, choose] = useState<ConversationFile>();
  const [tab, select] = useState<Tab>("data");
  const [visited, setVisited] = useState(false);
  const [error, report] = useState("");
  const [loaded, setLoaded] = useState(false);

  const { setWorkspace, showToast, sftTab, setSftTab } = useUiStore();
  const { refreshArtifacts } = useProjectStore();

  useEffect(() => {
    if (!project) return;
    let active = true;
    studioApi<Library>("library")
      .then((l) => {
        if (active) {
          setLibrary(l);
          choose(l.datasets[0]);
          setLoaded(true);
        }
      })
      .catch((e) => {
        if (active) {
          report(e.message);
          setLoaded(true);
        }
      });
    return () => {
      active = false;
    };
  }, [project]);

  const open = useCallback((key: Tab) => {
    if (key === "template" || key === "train" || key === "jobs" || key === "chat") {
      setVisited(true);
    }
    select(key);
  }, []);

  useEffect(() => {
    if (isValidTab(sftTab)) {
      open(sftTab);
      setSftTab(undefined);
    }
  }, [sftTab, open, setSftTab]);

  const saved = (file: ConversationFile) => {
    const newFile = { ...file, name: "Reviewed conversations" };
    setLibrary((prev) => ({
      ...prev,
      datasets: [newFile, ...prev.datasets.filter((d) => d.path !== file.path)],
    }));
    choose(newFile);
    refreshArtifacts();
    open("data");
    showToast("success", "Dataset saved to the project. Review a sample before training.");
  };

  const inTraining = tab === "template" || tab === "train" || tab === "jobs" || tab === "chat";

  return (
    <div className="space-y-3">
      <PageHeader
        step="tool"
        icon={<GitBranch className="h-4 w-4" />}
        title="SFT Training"
        help="Prepare conversation or tool-calling datasets, inspect chat template masks, fine-tune with Full / LoRA / QLoRA or DPO, and compare chat replies. To import Hugging Face models, retrofit Looped/MTP architectures, prune, or run QAT, open Model Tuning."
        actions={
          <Button
            size="sm"
            variant="primary"
            disabled={!project}
            onClick={() =>
              useQueueStore.getState().openDispatchModal({
                taskKind: "sft",
                task: { dataset_path: dataset?.path || "sft.jsonl" },
                sourceLabel: "SFT Training",
              })
            }
          >
            Send to Queue
          </Button>
        }
        prevStep={{ label: "Export", workspace: "export" }}
        nextStep={{ label: "Model Tuning", workspace: "tuning" }}
      />

      {!project ? (
        <Panel className="max-w-xl" bodyClassName="space-y-3">
          <h2 className="text-sm font-semibold text-white">Open or Create a FIT Project</h2>
          <p className="text-xs text-slate-300 leading-relaxed">
            Select a project to prepare conversation datasets, run Full / LoRA / QLoRA SFT and DPO,
            and compare chat replies.
          </p>
          <Button variant="primary" onClick={() => setWorkspace("overview")}>
            Go to Overview
          </Button>
        </Panel>
      ) : (
        <>
          <nav
            aria-label="SFT and adaptation tools"
            className="flex flex-wrap items-center gap-0.5 border-b border-fit-border overflow-x-auto"
          >
            {TABS.map(({ id, label, icon: Icon, guideId }) => {
              const active = id === tab;
              return (
                <button
                  key={id}
                  type="button"
                  data-guide-id={guideId}
                  aria-current={active ? "page" : undefined}
                  onClick={() => open(id)}
                  className={`h-8 px-3 text-xs font-mono inline-flex items-center gap-1.5 whitespace-nowrap border-b-2 transition-colors ${
                    active
                      ? "border-cyan-400 text-cyan-300 bg-fit-surface"
                      : "border-transparent text-slate-400 hover:text-slate-100 hover:bg-fit-surface/50"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  {label}
                </button>
              );
            })}
          </nav>

          {error && (
            <div
              role="alert"
              className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
            >
              {error}
            </div>
          )}

          {!loaded ? (
            <p role="status" className="text-xs font-mono text-slate-400">
              Reading dataset library…
            </p>
          ) : (
            <>
              <div hidden={tab !== "data"}>
                <ConversationDataset
                  current={dataset}
                  choose={choose}
                  library={library}
                  saved={saved}
                  train={() => open("train")}
                  teacher={() => open("teacher")}
                />
              </div>

              <div hidden={tab !== "teacher"}>
                <Teacher saved={saved} source={library.examples.text} />
              </div>

              {visited && (
                <div hidden={!inTraining}>
                  <PostTrain
                    projectDir={project}
                    datasetPath={dataset?.path || ""}
                    validationPath={dataset?.validation_path || ""}
                    activeTab={(inTraining ? tab : "template") as EngineTab}
                    setActiveTab={(next) => open(next)}
                    datasetKind={dataset?.stats.kind}
                  />
                </div>
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}
