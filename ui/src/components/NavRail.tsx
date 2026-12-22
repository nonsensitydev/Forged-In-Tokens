import { useEffect } from "react";
import {
  Activity,
  BookOpen,
  Check,
  ChevronLeft,
  ChevronRight,
  Cloud,
  Cpu,
  Database,
  FileCode2,
  Gauge,
  GitBranch,
  Layers,
  LayoutDashboard,
  MessagesSquare,
  Rocket,
  Search,
  Sliders,
} from "lucide-react";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { isQueueJobActive, useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import type { WorkspaceId } from "../types/fit";
import { jobTargetWorkspace } from "../utils/format";
import { isJobActive } from "./JobProgressCard";

type NavGroup = "PREPARE" | "PRETRAIN" | "POST-TRAIN" | "EVALUATE & EXPORT" | "SYSTEM & DOCS";

interface NavItem {
  id: WorkspaceId;
  label: string;
  group: NavGroup;
  icon: any;
  tooltip: string;
}

export const WORKSPACES: NavItem[] = [
  // PREPARE
  { id: "overview", label: "Overview", group: "PREPARE", icon: LayoutDashboard, tooltip: "Active project pipeline steps, model charts, ETA & storage map" },
  { id: "datasets", label: "Dataset Search", group: "PREPARE", icon: Search, tooltip: "Find Thai & English corpora on Hugging Face" },
  { id: "data", label: "Data & Parquet Lab", group: "PREPARE", icon: Database, tooltip: "Link Parquet folders, multi-import nested corpora & clean" },
  { id: "tokenizer", label: "Tokenizer & Packer", group: "PREPARE", icon: Layers, tooltip: "Train tokenizer, check tax & pack sequences" },
  // PRETRAIN
  { id: "config", label: "Model & Config", group: "PRETRAIN", icon: Sliders, tooltip: "New model architecture, Looped/MTP & fit.yaml" },
  { id: "probe", label: "Pre-Flight Prober", group: "PRETRAIN", icon: Gauge, tooltip: "Benchmark speed, VRAM & time estimate" },
  { id: "mission", label: "Mission Control", group: "PRETRAIN", icon: Activity, tooltip: "Jobs queue, live telemetry & provider dispatch" },
  // POST-TRAIN
  { id: "conversations", label: "SFT Training", group: "POST-TRAIN", icon: MessagesSquare, tooltip: "Conversation datasets, templates, SFT/QLoRA, DPO & chat" },
  { id: "tuning", label: "Model Tuning", group: "POST-TRAIN", icon: Cpu, tooltip: "Import HF models, retrofit Looped/MTP, prune & QAT" },
  // EVALUATE & EXPORT
  { id: "eval", label: "Eval & Benchmarks", group: "EVALUATE & EXPORT", icon: FileCode2, tooltip: "Validation BPB, probes & JSONL benchmarks" },
  { id: "surgery", label: "Checkpoints & Surgery", group: "EVALUATE & EXPORT", icon: GitBranch, tooltip: "DUS scaling, vocab resize & CPT import" },
  { id: "export", label: "Export & Playground", group: "EVALUATE & EXPORT", icon: Rocket, tooltip: "HF safetensors, GGUF & test prompts" },
  // SYSTEM & DOCS
  { id: "hybrid", label: "Cloud Fleet & Keys", group: "SYSTEM & DOCS", icon: Cloud, tooltip: "Connected nodes, spend, Vast/SSH/API keys & hybrid jobs" },
  { id: "guide", label: "Program Guide", group: "SYSTEM & DOCS", icon: BookOpen, tooltip: "Visual ELI5 walkthrough & button spotlights" },
];

const GROUPS: NavGroup[] = [
  "PREPARE",
  "PRETRAIN",
  "POST-TRAIN",
  "EVALUATE & EXPORT",
  "SYSTEM & DOCS",
];

export function NavRail() {
  const { workspace, guideTarget, setWorkspace, navCollapsed, toggleNav } = useUiStore();
  const { activeProject, artifacts } = useProjectStore();
  const { dirty } = useConfigStore();
  const { runs, jobs } = useTelemetryStore();
  const queueJobs = useQueueStore((s) => s.jobs);
  const orphans = useQueueStore((s) => s.orphans);

  useEffect(() => {
    if (guideTarget) {
      document.querySelector(".fit-nav [data-guide-target]")?.scrollIntoView({ block: "nearest" });
    }
  }, [guideTarget]);

  const activeWorkspaces = new Set([
    ...jobs.filter((j) => isJobActive(j)).map((j) => jobTargetWorkspace(j.kind)),
    ...(queueJobs.some((j) => isQueueJobActive(j)) ? ["mission" as WorkspaceId] : []),
  ]);
  const hasClean = artifacts.some((a) => a.kind === "clean");
  const hasTokenizer = artifacts.some((a) => a.kind === "tokenizer");
  const hasPack = artifacts.some((a) => a.kind === "pack");

  const getStatusIndicator = (id: WorkspaceId) => {
    if (id === "hybrid" && orphans.length > 0) {
      return (
        <span
          className="h-2 w-2 rounded-full bg-rose-400 animate-pulse shrink-0"
          title={`${orphans.length} orphaned cloud instance(s)`}
          aria-label="Orphaned cloud instances"
        />
      );
    }
    if (activeWorkspaces.has(id)) {
      return (
        <span
          className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse shrink-0"
          title="Job running"
          aria-label="Job running"
        />
      );
    }
    if (dirty && (id === "data" || id === "tokenizer" || id === "config")) {
      return (
        <span
          className="h-1.5 w-1.5 rounded-full bg-amber-400 shrink-0"
          title="Unsaved changes in fit.yaml"
          aria-label="Unsaved changes"
        />
      );
    }
    const done =
      (id === "overview" && Boolean(activeProject)) ||
      (id === "data" && (hasClean || hasPack)) ||
      (id === "tokenizer" && hasTokenizer && hasPack) ||
      (id === "mission" && runs.length > 0);
    if (done) {
      return <Check className="h-3 w-3 text-emerald-400/80 shrink-0" aria-label="Completed" />;
    }
    if (activeProject && id === "data" && !hasClean && !hasPack && !hasTokenizer) {
      return (
        <span
          className="h-1.5 w-1.5 rounded-full bg-amber-400/80 shrink-0"
          title="Setup required — add a Parquet dataset"
          aria-label="Setup required"
        />
      );
    }
    return null;
  };

  return (
    <aside
      className={`fit-nav shrink-0 border-r border-fit-border bg-fit-surface flex flex-col justify-between transition-all duration-150 ${
        navCollapsed ? "w-11" : "w-[216px]"
      }`}
    >
      <nav className="py-2 px-1.5 space-y-3 overflow-y-auto fit-scroll" aria-label="Main navigation">
        {GROUPS.map((group) => {
          const items = WORKSPACES.filter((w) => w.group === group);
          return (
            <div key={group}>
              {!navCollapsed && (
                <div className="px-2 pb-1 text-[10px] font-mono font-semibold uppercase tracking-wider text-slate-500">
                  {group}
                </div>
              )}
              <div className="space-y-0.5">
                {items.map((item) => {
                  const Icon = item.icon;
                  const active = workspace === item.id;
                  const pointed = workspace === "guide" && guideTarget === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      aria-label={item.label}
                      data-guide-target={pointed || undefined}
                      aria-current={active ? "page" : undefined}
                      onClick={() => setWorkspace(item.id)}
                      title={`${item.label} — ${item.tooltip}`}
                      className={`w-full h-8 flex items-center gap-2 rounded-[3px] px-2 text-xs transition-colors ${
                        pointed
                          ? "bg-amber-400/15 text-amber-200 border border-amber-400/50"
                          : active
                          ? "bg-cyan-500/12 text-cyan-300 border border-transparent"
                          : "text-slate-300 hover:bg-fit-elevated hover:text-white border border-transparent"
                      }`}
                    >
                      <Icon
                        className={`h-3.5 w-3.5 shrink-0 ${
                          pointed ? "text-amber-300" : active ? "text-cyan-400" : "text-slate-400"
                        }`}
                      />
                      {!navCollapsed && (
                        <span className="truncate flex-1 text-left font-medium">{item.label}</span>
                      )}
                      {!navCollapsed && getStatusIndicator(item.id)}
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })}
      </nav>

      <button
        type="button"
        onClick={toggleNav}
        className="h-7 border-t border-fit-border flex items-center justify-center text-slate-500 hover:text-slate-200 hover:bg-fit-elevated"
        title={navCollapsed ? "Expand sidebar" : "Collapse sidebar"}
      >
        {navCollapsed ? <ChevronRight className="h-3.5 w-3.5" /> : <ChevronLeft className="h-3.5 w-3.5" />}
      </button>
    </aside>
  );
}
