import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  FolderOpen,
  HardDrive,
  LayoutDashboard,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import { ChartCard } from "../components/ChartCard";
import { PathBrowserModal } from "../components/PathBrowserModal";
import { InlineActivityBar } from "../components/UiHelpers";
import {
  Badge,
  Button,
  PageHeader,
  Panel,
  PanelSection,
  SectionHeader,
} from "../components/ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import type { ProjectOverviewData, StorageOverview } from "../types/fit";
import { formatBytes, formatDuration } from "../utils/format";
import { deriveUnifiedStatus } from "../utils/liveStatus";

export function Workspace1Overview() {
  const {
    activeProject,
    projectsRoot,
    artifacts,
    hardware,
    environment,
    selectProject,
    refreshArtifacts,
  } = useProjectStore();
  const { loadConfig } = useConfigStore();
  const { jobs: legacyJobs, runs, refreshRuns } = useTelemetryStore();
  const { jobs: queueJobs, openDispatchModal } = useQueueStore();
  const { setWorkspace, setCreateProjectModalOpen, showToast } = useUiStore();

  const [overview, setOverview] = useState<ProjectOverviewData | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [browserMode, setBrowserMode] = useState<
    | "open"
    | {
        bucket: "artifacts_dir" | "checkpoints_dir" | "exports_dir" | "scratch_dir";
        label: string;
        initialPath: string;
      }
    | null
  >(null);
  const [verifyRes, setVerifyRes] = useState<any | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [storageOverview, setStorageOverview] = useState<StorageOverview | null>(null);
  const [cleaningUp, setCleaningUp] = useState(false);

  const loadOverview = async () => {
    if (!activeProject) {
      setOverview(null);
      setStorageOverview(null);
      return;
    }
    setLoadingOverview(true);
    try {
      const [ov, st] = await Promise.all([
        api.getProjectOverview(),
        api.getStorageOverview().catch(() => null),
      ]);
      setOverview(ov);
      if (st) setStorageOverview(st);
    } catch {
      // ignore during project switch
    } finally {
      setLoadingOverview(false);
    }
  };

  useEffect(() => {
    loadOverview();
  }, [activeProject, artifacts.length, queueJobs.length, legacyJobs.length]);

  const handleVerify = async () => {
    setVerifying(true);
    try {
      const res = await api.verifyArtifacts();
      setVerifyRes(res);
      await refreshArtifacts();
      showToast(
        res.all_verified ? "success" : "error",
        res.all_verified
          ? `Verified all ${res.count} artifacts (SHA-256 intact).`
          : "Artifact verification detected mismatches!",
      );
    } catch (err: any) {
      showToast("error", err?.message || "Verification failed");
    } finally {
      setVerifying(false);
    }
  };

  const tr = overview?.training_run_progress;
  const unified = deriveUnifiedStatus({
    legacyJobs,
    queueJobs,
    latestRun: runs[0] || overview?.training_progress?.active_run || null,
    overviewRunState: tr?.state || null,
    overviewIsLive: tr?.is_live || false,
  });

  const pipelineStages = overview?.pipeline_progress?.stages || overview?.stages || [];
  const completedSteps =
    overview?.pipeline_progress?.completed_steps ??
    pipelineStages.filter((s) => s.status === "completed").length;
  const totalSteps = overview?.pipeline_progress?.total_steps ?? pipelineStages.length;

  const kernelCandidates = (overview?.environment || environment)?.kernel_candidates || {};
  const liveHw = overview?.hardware || hardware;
  const presetDrift = overview?.preset_drift;

  const paramBreakdownOption = useMemo<EChartsOption>(() => {
    const bd = overview?.calculator?.parameters?.breakdown || {};
    const rows = Object.entries(bd)
      .map(([group, parts]) => {
        const sum = Object.values(parts || {}).reduce((acc, v) => acc + Number(v || 0), 0);
        return { name: group.replace(/_/g, " "), value: sum };
      })
      .filter((r) => r.value > 0);
    return {
      tooltip: { trigger: "item", formatter: "{b}: {c} ({d}%)" },
      legend: { bottom: 2, textStyle: { color: "#94a3b8", fontSize: 10 } },
      series: [
        {
          type: "pie",
          radius: ["42%", "68%"],
          center: ["50%", "42%"],
          itemStyle: { borderRadius: 3, borderColor: "#0b0e14", borderWidth: 2 },
          label: { color: "#cbd5e1", fontSize: 10 },
          data: rows,
        },
      ],
    };
  }, [overview?.calculator]);

  const vramOption = useMemo<EChartsOption>(() => {
    const vram = overview?.calculator?.vram;
    if (!vram) return {};
    const comps = vram.components || [];
    const maxVal = Math.max(
      Number(vram.gpu_vram_gb || 0) * 1.08,
      Number(vram.safety_limit_gb || 0) * 1.12,
      Number(vram.total_gb || 0) * 1.15,
      ...comps.map((c) => Number(c.gb || 0) * 1.2),
      1,
    );
    return {
      tooltip: { trigger: "axis", valueFormatter: (v: any) => `${Number(v).toFixed(2)} GB` },
      grid: { left: 60, right: 24, top: 36, bottom: 42, containLabel: true },
      xAxis: {
        type: "category",
        data: comps.map((c) => c.name),
        axisLabel: { color: "#94a3b8", fontSize: 10, interval: 0, rotate: 12 },
      },
      yAxis: {
        type: "value",
        name: "GB",
        nameGap: 12,
        max: Number(maxVal.toFixed(1)),
        nameTextStyle: { color: "#94a3b8", fontSize: 10 },
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          type: "bar",
          data: comps.map((c) => Number(c.gb.toFixed(2))),
          itemStyle: {
            color: vram.fits_safety ? "#22d3ee" : "#f43f5e",
            borderRadius: [3, 3, 0, 0],
          },
          markLine: {
            silent: true,
            symbol: "none",
            data: [
              {
                yAxis: Number(vram.safety_limit_gb.toFixed(2)),
                lineStyle: { color: "#f59e0b", type: "dashed" },
                label: {
                  formatter: `Safety ${vram.safety_limit_gb.toFixed(1)} GB`,
                  color: "#fbbf24",
                  fontSize: 10,
                  position: "insideEndTop",
                },
              },
              {
                yAxis: Number(vram.gpu_vram_gb.toFixed(2)),
                lineStyle: { color: "#f43f5e", type: "solid", width: 1.5 },
                label: {
                  formatter: `GPU ${vram.gpu_vram_gb.toFixed(1)} GB`,
                  color: "#fda4af",
                  fontSize: 10,
                  position: "insideStartTop",
                },
              },
            ],
          },
        },
      ],
    };
  }, [overview?.calculator]);

  const trainingCurveOption = useMemo<EChartsOption | null>(() => {
    const loss = tr?.loss_series || overview?.training_progress?.loss_series || [];
    const bpb = tr?.bpb_series || overview?.training_progress?.bpb_series || [];
    if (!loss.length && !bpb.length) return null;
    const hasBpb = bpb.length > 0;
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 2, textStyle: { color: "#94a3b8", fontSize: 10 } },
      grid: { left: 54, right: hasBpb ? 54 : 24, top: 32, bottom: 44, containLabel: true },
      xAxis: {
        type: "category",
        name: "Step",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: "#94a3b8", fontSize: 10 },
        data: (loss.length ? loss : bpb).map((p) => p.step),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
      },
      yAxis: hasBpb
        ? [
            {
              type: "value",
              name: "Loss",
              nameGap: 10,
              nameTextStyle: { color: "#22d3ee", fontSize: 10 },
              axisLabel: { color: "#94a3b8", fontSize: 10 },
              splitLine: { lineStyle: { color: "#1e293b" } },
            },
            {
              type: "value",
              name: "BPB",
              nameGap: 10,
              nameTextStyle: { color: "#10b981", fontSize: 10 },
              axisLabel: { color: "#94a3b8", fontSize: 10 },
              splitLine: { show: false },
            },
          ]
        : {
            type: "value",
            name: "Loss",
            nameGap: 10,
            nameTextStyle: { color: "#22d3ee", fontSize: 10 },
            axisLabel: { color: "#94a3b8", fontSize: 10 },
            splitLine: { lineStyle: { color: "#1e293b" } },
          },
      series: [
        ...(loss.length
          ? [
              {
                name: "Train Loss",
                type: "line" as const,
                smooth: true,
                showSymbol: false,
                lineStyle: { color: "#22d3ee", width: 2 },
                data: loss.map((p) => Number(p.value.toFixed(4))),
              },
            ]
          : []),
        ...(hasBpb
          ? [
              {
                name: "Val BPB",
                type: "line" as const,
                yAxisIndex: 1,
                smooth: true,
                showSymbol: false,
                lineStyle: { color: "#10b981", width: 2 },
                data: bpb.map((p) => Number(p.value.toFixed(4))),
              },
            ]
          : []),
      ],
    };
  }, [tr, overview?.training_progress]);

  const remainingStages = useMemo(
    () => pipelineStages.filter((s) => s.status !== "completed" && (s.eta_seconds || 0) > 0),
    [pipelineStages],
  );
  const hiddenDoneStages = pipelineStages.length - remainingStages.length;

  const stageEtaOption = useMemo<EChartsOption | null>(() => {
    if (!remainingStages.length) return null;
    const formatCompactDuration = (sec: number) => {
      if (!Number.isFinite(sec) || sec <= 0) return "0s";
      if (sec >= 3600) {
        const h = Math.floor(sec / 3600);
        const m = Math.round((sec % 3600) / 60);
        return m > 0 ? `${h}h ${m}m` : `${h}h`;
      }
      if (sec >= 60) return `${Math.round(sec / 60)}m`;
      return `${Math.round(sec)}s`;
    };
    return {
      tooltip: {
        trigger: "axis",
        formatter: (params: any) => {
          const item = Array.isArray(params) ? params[0] : params;
          return `${item.name}: ${formatDuration(Number(item.value || 0))}`;
        },
      },
      grid: { left: 8, right: 24, top: 16, bottom: 38, containLabel: true },
      xAxis: {
        type: "value",
        name: "Remaining",
        nameLocation: "middle",
        nameGap: 24,
        splitNumber: 4,
        nameTextStyle: { color: "#94a3b8", fontSize: 10 },
        axisLabel: {
          color: "#94a3b8",
          fontSize: 10,
          hideOverlap: true,
          formatter: (val: number) => formatCompactDuration(Number(val || 0)),
        },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: remainingStages.map((s) => s.label),
        axisLabel: { color: "#cbd5e1", fontSize: 10 },
      },
      series: [
        {
          type: "bar",
          data: remainingStages.map((s) => ({
            value: Math.round(s.eta_seconds || 0),
            itemStyle: {
              color: s.status === "in_progress" ? "#22d3ee" : "#475569",
              borderRadius: [0, 3, 3, 0],
            },
          })),
        },
      ],
    };
  }, [remainingStages]);

  const totalParams = overview?.calculator?.parameters?.total;
  const runTokens = tr?.tokens_seen ?? overview?.training_progress?.tokens_seen ?? 0;
  const runTarget = tr?.target_tokens ?? overview?.training_progress?.target_tokens ?? 0;
  const runPct = tr?.progress_pct ?? overview?.training_progress?.progress_pct ?? 0;

  return (
    <div className="space-y-3">
      {/* Deduplicated header: project name & preset live once in TopRibbon */}
      <PageHeader
        step={{ current: 1, total: 9 }}
        title="Project Overview"
        icon={<LayoutDashboard className="h-4 w-4" />}
        help="Shows pipeline step completion separately from active/last training run progress, model architecture & VRAM budgets, hardware readiness, and where all project and dataset files live."
        actions={
          <>
            <Button
              size="sm"
              variant="ghost"
              icon={<RefreshCw className={`h-3.5 w-3.5 ${loadingOverview ? "animate-spin" : ""}`} />}
              onClick={loadOverview}
            >
              Refresh
            </Button>
            {activeProject ? (
              <Button
                size="sm"
                variant="primary"
                icon={<Sparkles className="h-3.5 w-3.5" />}
                onClick={() =>
                  openDispatchModal({ taskKind: "pretrain", sourceLabel: "Project Overview" })
                }
              >
                Dispatch Job
              </Button>
            ) : (
              <Button
                size="sm"
                variant="primary"
                icon={<Plus className="h-3.5 w-3.5" />}
                onClick={() => setCreateProjectModalOpen(true)}
              >
                New Project
              </Button>
            )}
          </>
        }
        nextStep={activeProject ? { label: "Data Lab", workspace: "data" } : undefined}
      />

      {!activeProject ? (
        <Panel bodyClassName="py-10 text-center space-y-3">
          <p className="text-sm text-slate-300">
            Open or create a FIT project to inspect its pipeline steps, model charts, and storage map.
          </p>
          <div className="flex justify-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              icon={<FolderOpen className="h-3.5 w-3.5" />}
              onClick={() => setBrowserMode("open")}
            >
              Open Folder…
            </Button>
            <Button
              size="sm"
              variant="primary"
              icon={<Plus className="h-3.5 w-3.5" />}
              onClick={() => setCreateProjectModalOpen(true)}
            >
              Create Project
            </Button>
          </div>
        </Panel>
      ) : (
        <>
          {/* Split Progress Hero: (A) Pipeline Steps vs (B) Active / Latest Training Run */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            {/* (A) Pipeline Progress in Steps */}
            <Panel padded={false}>
              <div className="p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                      Pipeline Progress (Steps)
                    </div>
                    <div className="flex items-baseline gap-2.5 font-mono tabular-nums mt-0.5">
                      <span className="text-xl font-bold text-cyan-300">
                        {completedSteps} / {totalSteps} steps complete
                      </span>
                      {presetDrift?.modified && (
                        <Badge
                          tone="warning"
                          className="cursor-help"
                        >
                          <span
                            title={`Overridden from ${presetDrift.preset}: ${presetDrift.diffs
                              .map((d) => `${d.field} ${String(d.preset_value)}→${String(d.actual_value)}`)
                              .join(", ")}`}
                          >
                            {presetDrift.display_label}
                          </span>
                        </Badge>
                      )}
                    </div>
                  </div>
                  <span className="text-[11px] font-mono text-slate-400 tabular-nums">
                    {overview?.architecture
                      ? `L${overview.architecture.n_layers} · d${overview.architecture.d_model} · ${
                          totalParams ? `${(totalParams / 1e6).toFixed(1)}M` : "—"
                        }`
                      : ""}
                  </span>
                </div>

                {/* 9-step visual bar */}
                <div className="grid grid-cols-3 sm:grid-cols-9 gap-1" role="list" aria-label="Pipeline steps">
                  {pipelineStages.map((s) => {
                    const shortNames: Record<string, string> = {
                      config: "Cfg",
                      sources: "Data",
                      tokenizer: "Tok",
                      pack: "Pack",
                      architecture: "Arch",
                      probe: "Probe",
                      train: "Train",
                      eval: "Eval",
                      export: "Exp",
                    };
                    const shortLabel = shortNames[s.id] || s.label.split(/\s+/)[0].slice(0, 5);
                    return (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => setWorkspace(s.workspace)}
                        title={`${s.step_number ?? ""}. ${s.label}: ${s.status.toUpperCase()} (${s.detail})`}
                        className={`min-h-[30px] px-1 rounded-sm border text-[10px] font-mono leading-tight flex flex-col items-center justify-center transition-colors ${
                          s.status === "completed"
                            ? "border-emerald-500/50 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30"
                            : s.status === "in_progress"
                            ? "border-cyan-400/70 bg-cyan-500/20 text-cyan-200 animate-pulse"
                            : s.status === "ready"
                            ? "border-amber-400/60 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                            : "border-fit-border bg-slate-900/70 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                        }`}
                      >
                        <span className="font-semibold tabular-nums">{s.step_number ?? ""}</span>
                        <span className="truncate max-w-full">{shortLabel}</span>
                      </button>
                    );
                  })}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
                  <span>
                    Est. remaining across pending steps:{" "}
                    <strong className="text-slate-200">
                      {overview?.total_remaining_eta_seconds
                        ? formatDuration(overview.total_remaining_eta_seconds)
                        : "All done"}
                    </strong>
                  </span>
                  <span className="text-slate-500">Click any step bar to jump</span>
                </div>
              </div>
            </Panel>

            {/* (B) Active / Latest Training Run Progress (honest LIVE vs Idle/Failed/Paused/Completed) */}
            <Panel padded={false}>
              <div className="p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                      {unified.isLive ? "Active Training Run" : "Latest Training Run"}
                    </div>
                    <div className="flex flex-wrap items-center gap-2 mt-0.5 font-mono tabular-nums">
                      <Badge tone={unified.tone}>{unified.label}</Badge>
                      <span className="text-base font-bold text-slate-100">
                        {runTokens.toLocaleString()} / {runTarget.toLocaleString()} tokens
                      </span>
                      <span className="text-xs text-cyan-300">({runPct.toFixed(2)}%)</span>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    {unified.state === "failed" && (
                      <Button
                        size="xs"
                        variant="primary"
                        onClick={() =>
                          useQueueStore.getState().openDispatchModal({
                            taskKind: "pretrain",
                            sourceLabel: "Retry Failed Run",
                          })
                        }
                      >
                        Retry Run
                      </Button>
                    )}
                    {(tr?.runs_count || 0) > 0 && (
                      <>
                        <Button size="xs" variant="ghost" onClick={() => setWorkspace("eval")}>
                          Eval →
                        </Button>
                        <Button size="xs" variant="ghost" onClick={() => setWorkspace("export")}>
                          Chat →
                        </Button>
                      </>
                    )}
                    <Button size="xs" variant="ghost" onClick={() => setWorkspace("mission")}>
                      Jobs Manager →
                    </Button>
                  </div>
                </div>

                <div className="h-2 rounded bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      unified.state === "failed"
                        ? "bg-rose-500"
                        : unified.state === "paused"
                        ? "bg-amber-400"
                        : unified.isLive
                        ? "bg-cyan-400"
                        : "bg-emerald-500/80"
                    }`}
                    style={{ width: `${Math.min(100, Math.max(0, runPct))}%` }}
                  />
                </div>

                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-mono text-slate-400 tabular-nums">
                  {unified.isLive ? (
                    <>
                      <span className="text-emerald-300">
                        Live: {tr?.live_tok_per_s ? `${Math.round(tr.live_tok_per_s).toLocaleString()} tok/s` : "measuring…"}
                      </span>
                      <span className="text-cyan-300 inline-flex items-center gap-1">
                        <Clock className="h-3 w-3" />
                        ETA: {tr?.live_eta_seconds ? formatDuration(tr.live_eta_seconds) : "calculating…"}
                      </span>
                    </>
                  ) : (
                    <>
                      {tr?.last_run_tok_per_s ? (
                        <span>
                          Last run: <strong className="text-slate-200">{Math.round(tr.last_run_tok_per_s).toLocaleString()} tok/s</strong>
                        </span>
                      ) : tr?.probe_tok_per_s ? (
                        <span>
                          Probe: <strong className="text-slate-200">{Math.round(tr.probe_tok_per_s).toLocaleString()} tok/s</strong>
                        </span>
                      ) : (
                        <span>No active training speed yet</span>
                      )}
                      {tr?.estimated_eta_seconds != null && runTarget > runTokens && (
                        <span>
                          Est. run time: <strong className="text-slate-300">{formatDuration(tr.estimated_eta_seconds)}</strong>
                        </span>
                      )}
                    </>
                  )}
                  {overview?.queue_summary && (
                    <span className="ml-auto text-slate-500">
                      Queue: {overview.queue_summary.queued}q · {overview.queue_summary.active}a · {overview.queue_summary.completed}d
                    </span>
                  )}
                </div>
              </div>
            </Panel>
          </div>

          {/* 4 Polished Model & Progress Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <ChartCard
              title="Model Parameter Breakdown"
              subtitle={totalParams ? `${(totalParams / 1e6).toFixed(2)}M total parameters` : undefined}
              option={paramBreakdownOption}
              height={240}
              emptyMessage="Load project config to visualize model parameters."
            />
            <ChartCard
              title="VRAM Budget vs GPU Limit"
              subtitle={
                overview?.calculator?.vram
                  ? `${overview.calculator.vram.total_gb.toFixed(2)} GB est. / ${overview.calculator.vram.gpu_vram_gb.toFixed(1)} GB GPU`
                  : undefined
              }
              option={vramOption}
              height={240}
              emptyMessage="Load project config to visualize VRAM budget."
            />
            <ChartCard
              title={
                (tr?.bpb_series?.length || overview?.training_progress?.bpb_series?.length)
                  ? "Training Progress (Loss & Val BPB)"
                  : "Training Loss"
              }
              subtitle={
                runTokens > 0
                  ? `${runTokens.toLocaleString()} tokens seen (${tr?.runs_count || 0} run${(tr?.runs_count || 0) === 1 ? "" : "s"})`
                  : undefined
              }
              option={trainingCurveOption}
              height={240}
              emptyMessage="No training telemetry recorded for this project yet."
            />
            <ChartCard
              title="Per-Step Remaining ETA"
              subtitle={
                hiddenDoneStages > 0
                  ? `${remainingStages.length} pending (${hiddenDoneStages} done hidden)`
                  : undefined
              }
              option={stageEtaOption}
              height={240}
              emptyMessage="All pipeline steps are complete."
            />
          </div>

          {/* 9-Stage Pipeline Progress & ETA Table */}
          {pipelineStages.length > 0 && (
            <Panel
              padded={false}
              header={
                <SectionHeader
                  title={`Pipeline Steps (${completedSteps} / ${totalSteps} complete)`}
                  help="Each stage shows its true completion status and estimated remaining time."
                />
              }
            >
              <div className="overflow-x-auto">
                <table className="ide-table">
                  <thead>
                    <tr>
                      <th className="pl-3.5">Step</th>
                      <th>Status</th>
                      <th className="w-36">Completion</th>
                      <th>ETA</th>
                      <th>Detail</th>
                      <th className="text-right pr-3.5">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pipelineStages.map((st, idx) => (
                      <tr key={st.id}>
                        <td className="pl-3.5 font-medium text-slate-100 whitespace-nowrap">
                          <span className="text-slate-500 mr-1.5">{st.step_number ?? idx + 1}.</span>
                          {st.label}
                        </td>
                        <td>
                          <Badge
                            tone={
                              st.status === "completed"
                                ? "success"
                                : st.status === "in_progress"
                                ? "info"
                                : st.status === "ready"
                                ? "warning"
                                : "neutral"
                            }
                          >
                            {st.status.replace("_", " ").toUpperCase()}
                          </Badge>
                        </td>
                        <td>
                          <div className="flex items-center gap-2">
                            <div className="flex-1 h-1.5 rounded bg-slate-800 overflow-hidden">
                              <div
                                className={`h-full ${
                                  st.status === "completed"
                                    ? "bg-emerald-400"
                                    : st.status === "in_progress"
                                    ? "bg-cyan-400"
                                    : "bg-slate-600"
                                }`}
                                style={{ width: `${st.progress_pct}%` }}
                              />
                            </div>
                            <span className="text-[11px] tabular-nums text-slate-300 w-9 text-right">
                              {st.progress_pct.toFixed(0)}%
                            </span>
                          </div>
                        </td>
                        <td className="whitespace-nowrap tabular-nums text-slate-200">
                          {st.status === "completed" ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 inline" />
                          ) : (
                            <>
                              {formatDuration(st.eta_seconds)}{" "}
                              <span className="text-[10px] text-slate-500">({st.eta_source})</span>
                            </>
                          )}
                        </td>
                        <td className="text-slate-400 truncate max-w-[260px]">{st.detail}</td>
                        <td className="text-right pr-3.5 whitespace-nowrap space-x-1">
                          <Button size="xs" variant="ghost" onClick={() => setWorkspace(st.workspace)}>
                            Open
                          </Button>
                          {["clean", "tokenizer", "pack", "pretrain", "eval_sft", "export"].includes(st.id) && (
                            <Button
                              size="xs"
                              variant="secondary"
                              icon={<Play className="h-3 w-3" />}
                              onClick={() =>
                                openDispatchModal({
                                  taskKind:
                                    st.id === "clean"
                                      ? "prep"
                                      : st.id === "tokenizer"
                                      ? "tokenize"
                                      : st.id === "eval_sft"
                                      ? "eval"
                                      : (st.id as any),
                                  sourceLabel: st.label,
                                })
                              }
                            >
                              Queue
                            </Button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}

          {/* Restored Full Project Storage, Drives & Linked Dataset Files Map */}
          {storageOverview && (
            <Panel
              padded={false}
              header={
                <SectionHeader
                  title="Project & Dataset Files Storage Map"
                  icon={<HardDrive className="h-3.5 w-3.5" />}
                  help="Shows exact drive & folder paths for all project buckets and linked external Parquet datasets. Move heavy buckets to another drive anytime."
                  right={
                    storageOverview.reclaimable_clean_bytes > 0 ? (
                      <Button
                        size="xs"
                        variant="secondary"
                        loading={cleaningUp}
                        onClick={async () => {
                          setCleaningUp(true);
                          try {
                            const res = await api.cleanupStorage("clean_train_jsonl");
                            setStorageOverview(res.overview);
                            showToast(
                              "success",
                              `Reclaimed ${formatBytes(res.freed_bytes)} (packed shards kept intact).`,
                            );
                          } catch (err: any) {
                            showToast("error", err?.message || "Cleanup failed");
                          } finally {
                            setCleaningUp(false);
                          }
                        }}
                      >
                        Reclaim {formatBytes(storageOverview.reclaimable_clean_bytes)}
                      </Button>
                    ) : undefined
                  }
                />
              }
            >
              <div className="px-3.5 py-2 border-b border-fit-border bg-fit-canvas/40 flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono tabular-nums">
                {storageOverview.drives.map((d) => (
                  <span key={d.drive} className="text-slate-400">
                    <strong className="text-cyan-300">{d.drive}</strong>{" "}
                    {formatBytes(d.free_bytes)} free / {formatBytes(d.total_bytes)}
                  </span>
                ))}
              </div>
              <div className="overflow-x-auto">
                <table className="ide-table">
                  <thead>
                    <tr>
                      <th className="pl-3.5">Bucket</th>
                      <th>Drive &amp; Path</th>
                      <th>Used / Free</th>
                      <th className="text-right pr-3.5">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(
                      [
                        ["project", null],
                        ["artifacts", "artifacts_dir"],
                        ["scratch", "scratch_dir"],
                        ["checkpoints", "checkpoints_dir"],
                        ["exports", "exports_dir"],
                        ["imported_data", null],
                      ] as const
                    ).map(([key, bucketField]) => {
                      const b = storageOverview.buckets[key];
                      if (!b) return null;
                      return (
                        <tr key={key}>
                          <td className="pl-3.5 text-slate-100 whitespace-nowrap">
                            {b.label}
                            {b.is_custom && (
                              <Badge tone="info" className="ml-2">RELOCATED</Badge>
                            )}
                          </td>
                          <td className="text-slate-400 truncate max-w-[380px]" title={b.path}>
                            <span className="text-cyan-300 mr-1.5">{b.drive}</span>
                            {b.path}
                          </td>
                          <td className="whitespace-nowrap tabular-nums">
                            <span className="text-slate-200">{formatBytes(b.used_bytes)}</span>
                            {b.free_bytes !== null && (
                              <span className="text-slate-500"> / {formatBytes(b.free_bytes)} free</span>
                            )}
                          </td>
                          <td className="text-right pr-3.5 whitespace-nowrap">
                            {bucketField && (
                              <div className="inline-flex items-center gap-1">
                                <Button
                                  size="xs"
                                  variant="secondary"
                                  onClick={() =>
                                    setBrowserMode({
                                      bucket: bucketField,
                                      label: b.label,
                                      initialPath: b.path,
                                    })
                                  }
                                >
                                  Change…
                                </Button>
                                {b.is_custom && (
                                  <Button
                                    size="xs"
                                    variant="ghost"
                                    title="Reset to default subfolder inside project"
                                    icon={<RotateCcw className="h-3 w-3" />}
                                    onClick={async () => {
                                      const res = await api.updateStoragePaths({ [bucketField]: null });
                                      setStorageOverview(res.overview);
                                      await loadConfig();
                                    }}
                                  />
                                )}
                              </div>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Linked Dataset Sources File Locations */}
              <div className="border-t border-fit-border">
                <div className="px-3.5 py-2 bg-fit-canvas/30 flex items-center justify-between text-[11px] font-mono">
                  <span className="text-slate-300 font-semibold inline-flex items-center gap-1.5">
                    <Database className="h-3.5 w-3.5 text-cyan-400" />
                    Linked Dataset Files ({storageOverview.dataset_sources?.length || 0})
                  </span>
                  <Button size="xs" variant="ghost" onClick={() => setWorkspace("data")}>
                    Manage Sources →
                  </Button>
                </div>
                {!storageOverview.dataset_sources?.length ? (
                  <div className="px-3.5 py-3 text-[11px] font-mono text-slate-500">
                    No dataset sources linked yet. Link folders in Data Lab (zero-copy default).
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="ide-table">
                      <thead>
                        <tr>
                          <th className="pl-3.5">Source</th>
                          <th>Drive &amp; Location</th>
                          <th>Files</th>
                          <th>Size</th>
                          <th className="pr-3.5">Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {storageOverview.dataset_sources.map((ds) => (
                          <tr key={ds.name}>
                            <td className="pl-3.5 font-medium text-slate-100">{ds.name}</td>
                            <td className="text-slate-400 truncate max-w-[380px]" title={ds.parquet_glob}>
                              <span className="text-cyan-300 mr-1.5">{ds.drive}</span>
                              {ds.resolved_path}
                            </td>
                            <td className="tabular-nums">{ds.file_count}</td>
                            <td className="tabular-nums text-emerald-300">{formatBytes(ds.total_bytes)}</td>
                            <td className="pr-3.5">
                              <Badge tone={ds.exists ? "success" : "danger"}>
                                {ds.exists ? "FOUND" : "MISSING"}
                              </Badge>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </Panel>
          )}

          {/* Hardware & Kernels + Artifacts & Lineage */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            <Panel
              padded={false}
              header={
                <SectionHeader
                  title="Hardware & Kernel Capability Matrix"
                  icon={<Cpu className="h-3.5 w-3.5" />}
                  help="Shows whether optional fused GPU kernels (Liger, TorchAO FP8) are active or falling back safely to PyTorch."
                />
              }
            >
              <div className="grid grid-cols-2 divide-x divide-fit-border border-b border-fit-border bg-fit-canvas/40 text-xs font-mono">
                <div className="px-3.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">Device</div>
                  <div className="text-cyan-300 font-medium truncate">
                    {liveHw?.name || liveHw?.device || "cpu"} ({liveHw?.compute_capability || "CPU"})
                  </div>
                </div>
                <div className="px-3.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">PyTorch / CUDA</div>
                  <div className="text-slate-200 truncate">
                    {(overview?.environment || environment)?.packages?.torch || "missing"} · CUDA {liveHw?.cuda_driver_api || "n/a"}
                  </div>
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 divide-y sm:divide-y-0 sm:divide-x divide-fit-border text-xs font-mono">
                <div className="divide-y divide-fit-border/60">
                  {[
                    { name: "Eager FP32 / BF16", ok: Boolean(kernelCandidates.eager) },
                    { name: "Chunked PyTorch CE", ok: Boolean(kernelCandidates.chunked_torch) },
                    { name: "Liger Kernel (CuTe)", ok: Boolean(kernelCandidates.liger) },
                  ].map((k) => (
                    <div key={k.name} className="px-3.5 py-2 flex items-center justify-between gap-2">
                      <span className="text-slate-300 truncate">{k.name}</span>
                      <Badge tone={k.ok ? "success" : "warning"}>{k.ok ? "ACTIVE" : "FALLBACK"}</Badge>
                    </div>
                  ))}
                </div>
                <div className="divide-y divide-fit-border/60">
                  {[
                    { name: "TorchAO Float8", ok: Boolean(kernelCandidates.torchao_float8) },
                    { name: "TorchAO MXFP8", ok: Boolean(kernelCandidates.torchao_mxfp8) },
                    { name: "bitsandbytes 8-bit", ok: false },
                  ].map((k) => (
                    <div key={k.name} className="px-3.5 py-2 flex items-center justify-between gap-2">
                      <span className="text-slate-300 truncate">{k.name}</span>
                      <Badge tone={k.ok ? "success" : "warning"}>{k.ok ? "ACTIVE" : "FALLBACK"}</Badge>
                    </div>
                  ))}
                </div>
              </div>
            </Panel>

            <Panel
              padded={false}
              header={
                <SectionHeader
                  title={`Artifacts & Lineage (${artifacts.length})`}
                  icon={<ShieldCheck className="h-3.5 w-3.5" />}
                  help="Records SHA-256 digests of cleaned data, tokenizers, and packed shards."
                  right={
                    <Button
                      size="xs"
                      variant="secondary"
                      loading={verifying}
                      icon={<ShieldCheck className="h-3 w-3 text-emerald-400" />}
                      onClick={handleVerify}
                    >
                      Verify SHA-256
                    </Button>
                  }
                />
              }
            >
              {verifying && (
                <PanelSection>
                  <InlineActivityBar active={verifying} label={`Verifying ${artifacts.length} artifact digest(s)…`} />
                </PanelSection>
              )}
              {artifacts.length === 0 ? (
                <div className="px-3.5 py-5 text-xs font-mono text-slate-500 text-center">
                  No artifacts published yet.
                </div>
              ) : (
                <div className="overflow-x-auto max-h-48 overflow-y-auto fit-scroll">
                  <table className="ide-table">
                    <thead>
                      <tr>
                        <th className="pl-3.5">Kind</th>
                        <th>Name</th>
                        <th>SHA-256</th>
                        <th className="pr-3.5">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {artifacts.map((art) => {
                        const v = verifyRes?.results?.find((r: any) => r.id === art.id);
                        return (
                          <tr key={art.id}>
                            <td className="pl-3.5 text-cyan-300">{art.kind}</td>
                            <td className="text-slate-200">{art.name}</td>
                            <td className="text-slate-500">{String(art.sha256).slice(0, 12)}…</td>
                            <td className="pr-3.5">
                              {v ? (
                                <Badge tone={v.verified ? "success" : "danger"}>{v.verified ? "OK" : "ERR"}</Badge>
                              ) : (
                                <Badge tone="neutral">REC</Badge>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </Panel>
          </div>
        </>
      )}

      <PathBrowserModal
        open={browserMode !== null}
        title={browserMode === "open" ? "Open Existing FIT Project" : browserMode ? `Relocate ${browserMode.label}` : ""}
        subtitle={browserMode === "open" ? "Select any folder containing fit.yaml." : "Pick any local or external drive folder."}
        mode="directory"
        initialPath={browserMode === "open" ? projectsRoot : browserMode?.initialPath || projectsRoot}
        selectLabel={browserMode === "open" ? "Open Project" : "Use Folder"}
        onClose={() => setBrowserMode(null)}
        onSelect={async (picked) => {
          const mode = browserMode;
          setBrowserMode(null);
          if (!mode) return;
          if (mode === "open") {
            try {
              await selectProject(picked);
              await loadConfig();
              await refreshRuns();
              showToast("success", `Opened project at ${picked}.`);
            } catch (err: any) {
              showToast("error", err?.message || "Missing fit.yaml in selected folder.");
            }
            return;
          }
          try {
            const res = await api.updateStoragePaths({ [mode.bucket]: picked });
            setStorageOverview(res.overview);
            await loadConfig();
            showToast("success", `Moved ${mode.label} to ${picked}.`);
          } catch (err: any) {
            showToast("error", err?.message || "Failed to update storage folder");
          }
        }}
      />
    </div>
  );
}
