import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  AlertTriangle,
  Download,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Square,
  Terminal,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import { useQueueStore } from "../stores/useQueueStore";
import { useUiStore } from "../stores/useUiStore";
import type { QueueJobEvent, QueueState } from "../types/fit";
import { formatBytes, formatDuration } from "../utils/format";
import { ChartCard } from "./ChartCard";
import { Badge, Button, Panel, PanelSection, SectionHeader, type BadgeTone } from "./ui";

const LIFECYCLE: QueueState[] = [
  "QUEUED",
  "PROVISIONING",
  "SYNCING_IN",
  "RUNNING",
  "SYNCING_OUT",
  "TEARDOWN",
  "COMPLETED",
];

function stateTone(state: QueueState): BadgeTone {
  switch (state) {
    case "COMPLETED":
      return "success";
    case "RUNNING":
    case "PROVISIONING":
    case "SYNCING_IN":
    case "SYNCING_OUT":
      return "info";
    case "PREEMPTED":
    case "TEARDOWN":
      return "warning";
    case "FAILED":
    case "CANCELLED":
      return "danger";
    default:
      return "neutral";
  }
}

export function MissionJobsManager() {
  const {
    jobs,
    providers,
    storageTargets,
    orphans,
    selectedJobId,
    showAllProjects,
    setShowAllProjects,
    setSelectedJobId,
    openDispatchModal,
    refreshQueue,
    refreshOrphans,
    sweepOrphans,
    reassignJob,
    cancelJob,
    resumeJob,
  } = useQueueStore();
  const showToast = useUiStore((s) => s.showToast);

  const [events, setEvents] = useState<QueueJobEvent[]>([]);
  const [logs, setLogs] = useState<Array<{ ts?: number; level?: string; message?: string }>>([]);
  const [resumeProvider, setResumeProvider] = useState<Record<string, string>>({});
  const [sweeping, setSweeping] = useState(false);

  const selectedJob = jobs.find((j) => j.id === selectedJobId) || jobs[0] || null;

  useEffect(() => {
    refreshQueue();
    refreshOrphans();
  }, [showAllProjects]);

  useEffect(() => {
    if (!selectedJob?.id) {
      setEvents([]);
      setLogs([]);
      return;
    }
    let alive = true;
    const loadDetail = async () => {
      try {
        const [det, logRes] = await Promise.all([
          api.getQueueJob(selectedJob.id),
          api.getQueueJobLogs(selectedJob.id, 0).catch(() => ({ logs: [] })),
        ]);
        if (!alive) return;
        setEvents(det.events || []);
        setLogs(logRes.logs || []);
      } catch {
        // ignore transient errors
      }
    };
    loadDetail();
    const isActive = !["COMPLETED", "FAILED", "CANCELLED", "PREEMPTED"].includes(selectedJob.state);
    if (!isActive) return;
    const id = window.setInterval(loadDetail, 2500);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [selectedJob?.id, selectedJob?.state, selectedJob?.updated_at]);

  const counts = useMemo(() => {
    let queued = 0;
    let running = 0;
    let completed = 0;
    let interrupted = 0;
    let usdBurn = 0;
    let cuBurn = 0;
    for (const j of jobs) {
      if (j.state === "QUEUED") queued += 1;
      else if (j.state === "COMPLETED") completed += 1;
      else if (j.state === "PREEMPTED" || j.state === "FAILED" || j.state === "CANCELLED") interrupted += 1;
      else {
        running += 1;
        const rate = Number(j.handle?.hourly_rate || 0);
        if (rate > 0) {
          if (j.handle?.unit === "CU") cuBurn += rate;
          else usdBurn += rate;
        }
      }
    }
    return { queued, running, completed, interrupted, usdBurn, cuBurn };
  }, [jobs]);

  const telemetrySeries = useMemo(() => {
    const pts = events.filter((e) => e.type === "telemetry").map((e) => e.payload);
    return pts;
  }, [events]);

  const latestSync = useMemo(() => {
    const syncs = events.filter((e) => e.type === "sync_progress");
    return syncs.length ? syncs[syncs.length - 1].payload : null;
  }, [events]);

  const telemetryChartOption = useMemo<EChartsOption>(() => {
    if (!telemetrySeries.length) return {};
    const xs = telemetrySeries.map((p, idx) => (p.step != null ? `s${p.step}` : `#${idx + 1}`));
    const losses = telemetrySeries.map((p) => (p.loss != null ? Number(Number(p.loss).toFixed(4)) : null));
    const tps = telemetrySeries.map((p) => (p.tok_per_sec != null ? Math.round(Number(p.tok_per_sec)) : null));
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { color: "#94a3b8", fontSize: 10 } },
      grid: { left: 48, right: 48, top: 28, bottom: 26 },
      xAxis: { type: "category", data: xs, axisLabel: { color: "#94a3b8", fontSize: 10 } },
      yAxis: [
        { type: "value", name: "Loss", nameTextStyle: { color: "#22d3ee", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1e293b" } } },
        { type: "value", name: "tok/s", nameTextStyle: { color: "#10b981", fontSize: 10 }, axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { show: false } },
      ],
      series: [
        { name: "Loss", type: "line", smooth: true, showSymbol: false, lineStyle: { color: "#22d3ee", width: 2 }, data: losses },
        { name: "tok/s", type: "line", yAxisIndex: 1, smooth: true, showSymbol: false, lineStyle: { color: "#10b981", width: 1.5 }, data: tps },
      ],
    };
  }, [telemetrySeries]);

  const handleSweep = async () => {
    setSweeping(true);
    try {
      const res = await sweepOrphans();
      showToast(
        res.errors?.length ? "error" : "success",
        `Orphan sweep destroyed ${res.destroyed?.length || 0} instance(s).`,
      );
    } catch (err: any) {
      showToast("error", err?.message || "Orphan sweep failed");
    } finally {
      setSweeping(false);
    }
  };

  return (
    <div className="space-y-3">
      {/* Top Command Deck / Dispatch Bar */}
      <Panel padded={false}>
        <div className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono tabular-nums">
            <Badge tone="neutral">{counts.queued} QUEUED</Badge>
            <Badge tone={counts.running > 0 ? "info" : "neutral"}>{counts.running} ACTIVE</Badge>
            <Badge tone="success">{counts.completed} DONE</Badge>
            {counts.interrupted > 0 && <Badge tone="warning">{counts.interrupted} INTERRUPTED</Badge>}
            {(counts.usdBurn > 0 || counts.cuBurn > 0) && (
              <Badge tone="warning">
                Burn: {counts.usdBurn > 0 ? `$${counts.usdBurn.toFixed(2)}/h` : ""}
                {counts.usdBurn > 0 && counts.cuBurn > 0 ? " · " : ""}
                {counts.cuBurn > 0 ? `${counts.cuBurn.toFixed(1)} CU/h` : ""}
              </Badge>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <label className="flex items-center gap-1.5 text-[11px] font-mono text-slate-400 mr-1 cursor-pointer">
              <input
                type="checkbox"
                checked={showAllProjects}
                onChange={(e) => setShowAllProjects(e.target.checked)}
                className="accent-cyan-400"
              />
              All projects
            </label>
            <Button size="xs" variant="secondary" icon={<RefreshCw className="h-3 w-3" />} onClick={() => { refreshQueue(); refreshOrphans(); }}>
              Refresh
            </Button>
            {counts.interrupted > 0 && (
              <Button
                size="xs"
                variant="ghost"
                icon={<Trash2 className="h-3 w-3 text-slate-400" />}
                onClick={async () => {
                  try {
                    const res = await api.pruneQueueJobs(["CANCELLED", "FAILED"], showAllProjects);
                    await refreshQueue();
                    showToast("info", `Cleared ${res.removed || 0} cancelled/failed job(s).`);
                  } catch (err: any) {
                    showToast("error", err?.message || "Failed to clear old jobs");
                  }
                }}
              >
                Clear Failed/Cancelled
              </Button>
            )}
            {orphans.length > 0 && (
              <Button size="xs" variant="danger" loading={sweeping} icon={<ShieldAlert className="h-3 w-3" />} onClick={handleSweep}>
                Orphans ({orphans.length})
              </Button>
            )}
            <Button
              size="xs"
              variant="primary"
              data-guide-id="mission-start-btn"
              icon={<Sparkles className="h-3 w-3" />}
              onClick={() => openDispatchModal({ taskKind: "pretrain", sourceLabel: "Mission Control" })}
            >
              Dispatch Job
            </Button>
          </div>
        </div>
      </Panel>

      {/* Queue & Active Jobs Table */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title={`Job Queue (${jobs.length})`}
            help="Queue jobs from any workspace or Dispatch Job. For QUEUED jobs, reassign the compute target or storage directly inline."
          />
        }
      >
        {jobs.length === 0 ? (
          <div className="px-4 py-8 text-center space-y-2">
            <p className="text-xs font-mono text-slate-400">
              No queued jobs yet. Queue Prep, Tokenize, Pretrain, SFT, Eval, or Export jobs from any workspace or click Dispatch Job.
            </p>
            <Button size="sm" variant="primary" icon={<Play className="h-3.5 w-3.5" />} onClick={() => openDispatchModal({ taskKind: "pretrain" })}>
              Dispatch First Job
            </Button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="ide-table">
              <thead>
                <tr>
                  <th className="pl-3.5">Job ID</th>
                  <th>Type</th>
                  <th>State</th>
                  <th>Compute Target</th>
                  <th>Storage</th>
                  <th>Step / Progress</th>
                  <th>Rate</th>
                  <th className="text-right pr-3.5">Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((j) => {
                  const selected = selectedJob?.id === j.id;
                  const active = !["COMPLETED", "FAILED", "CANCELLED", "PREEMPTED"].includes(j.state);
                  const canResume =
                    (j.state === "PREEMPTED" || j.state === "FAILED" || j.state === "CANCELLED") &&
                    Boolean(j.checkpoint_uri) &&
                    j.kind === "pretrain";
                  const pct = j.telemetry?.progress_pct;
                  const rate = Number(j.handle?.hourly_rate || 0);
                  const unit = j.handle?.unit || "USD";
                  const isColabLauncher = j.provider_id === "google_colab" && j.handle?.mode === "launcher";
                  return (
                    <tr
                      key={j.id}
                      onClick={() => setSelectedJobId(j.id)}
                      className={`cursor-pointer ${selected ? "bg-cyan-500/[0.08]" : ""}`}
                    >
                      <td className="pl-3.5 font-mono text-cyan-300 whitespace-nowrap">
                        {j.id.slice(0, 12)}
                        {j.depends_on && (
                          <div className="text-[10px] text-slate-500">after {j.depends_on.slice(0, 8)}</div>
                        )}
                      </td>
                      <td className="text-slate-100 whitespace-nowrap">{j.kind}</td>
                      <td>
                        <Badge tone={stateTone(j.state)}>{j.state}</Badge>
                      </td>
                      <td onClick={(e) => e.stopPropagation()}>
                        {j.state === "QUEUED" ? (
                          <select
                            aria-label={`Assign compute for ${j.id}`}
                            value={j.provider_id}
                            onChange={async (e) => {
                              try {
                                await reassignJob(j.id, { provider_id: e.target.value });
                                showToast("info", `Reassigned ${j.id.slice(0, 10)} to ${e.target.value}.`);
                              } catch (err: any) {
                                showToast("error", err?.message || "Reassignment failed");
                              }
                            }}
                            className="ide-input h-6 text-[11px] py-0"
                          >
                            <option value="auto">auto</option>
                            {providers.filter((p) => p.id !== "auto").map((p) => (
                              <option key={p.id} value={p.id} disabled={!p.configured}>
                                {p.id}{p.configured ? "" : " (unconfigured)"}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <span className="text-slate-300">{j.provider_id}</span>
                        )}
                      </td>
                      <td onClick={(e) => e.stopPropagation()}>
                        {j.state === "QUEUED" ? (
                          <select
                            aria-label={`Assign storage for ${j.id}`}
                            value={j.storage_id}
                            onChange={async (e) => {
                              try {
                                await reassignJob(j.id, { storage_id: e.target.value });
                                showToast("info", `Changed storage for ${j.id.slice(0, 10)} to ${e.target.value}.`);
                              } catch (err: any) {
                                showToast("error", err?.message || "Storage update failed");
                              }
                            }}
                            className="ide-input h-6 text-[11px] py-0"
                          >
                            {storageTargets.map((s) => (
                              <option key={s.id} value={s.id}>{s.id}</option>
                            ))}
                          </select>
                        ) : (
                          <span className="text-slate-400">{j.storage_id}</span>
                        )}
                      </td>
                      <td className="whitespace-nowrap tabular-nums">
                        {j.telemetry?.step != null ? `s${j.telemetry.step}` : "—"}
                        {pct != null && <span className="text-cyan-300 ml-1.5">{pct.toFixed(0)}%</span>}
                        {active && j.telemetry?.eta_sec != null && (
                          <span className="text-slate-500 ml-1.5">ETA {formatDuration(j.telemetry.eta_sec)}</span>
                        )}
                      </td>
                      <td className="whitespace-nowrap tabular-nums text-emerald-300">
                        {rate > 0 ? (unit === "CU" ? `${rate.toFixed(1)} CU/h` : `$${rate.toFixed(2)}/h`) : "Free"}
                      </td>
                      <td className="text-right pr-3.5 whitespace-nowrap space-x-1" onClick={(e) => e.stopPropagation()}>
                        {isColabLauncher && (
                          <a
                            href={`/api/queue/jobs/${encodeURIComponent(j.id)}/colab-notebook`}
                            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-cyan-500/40 text-[10px] font-mono text-cyan-300 hover:bg-cyan-500/15"
                          >
                            <Download className="h-3 w-3" />
                            .ipynb
                          </a>
                        )}
                        {active && (
                          <>
                            <Button
                              size="xs"
                              variant="secondary"
                              title="Saves latest checkpoint cleanly before stopping so you can resume later"
                              icon={<Square className="h-3 w-3" />}
                              onClick={async () => {
                                await cancelJob(j.id, false);
                                showToast(
                                  "info",
                                  `Saving progress & pausing ${j.id.slice(0, 10)}…`,
                                );
                              }}
                            >
                              {j.kind === "pretrain" || j.kind === "sft" ? "Save & Pause" : "Cancel"}
                            </Button>
                            <Button
                              size="xs"
                              variant="danger"
                              title="Force terminate worker immediately and tear down cloud instance"
                              icon={<Trash2 className="h-3 w-3" />}
                              onClick={async () => {
                                await cancelJob(j.id, true);
                                showToast("info", `Force teardown requested for ${j.id.slice(0, 10)}.`);
                              }}
                            >
                              Force
                            </Button>
                          </>
                        )}
                        {(j.state === "FAILED" || j.state === "CANCELLED") && (
                          <Button
                            size="xs"
                            variant="secondary"
                            icon={<RotateCcw className="h-3 w-3" />}
                            onClick={() =>
                              openDispatchModal({
                                taskKind: (String(j.kind) === "train" ? "pretrain" : j.kind) as any,
                                providerId: j.provider_id,
                                storageId: j.storage_id,
                                task: j.spec?.task || { kind: String(j.kind) === "train" ? "pretrain" : j.kind },
                                sourceLabel: `Retry ${j.id.slice(0, 10)}`,
                              })
                            }
                          >
                            Retry
                          </Button>
                        )}
                        {canResume && (
                          <div className="inline-flex items-center gap-1">
                            <select
                              value={resumeProvider[j.id] || j.provider_id}
                              onChange={(e) => setResumeProvider((prev) => ({ ...prev, [j.id]: e.target.value }))}
                              className="ide-input h-6 text-[10px] py-0"
                            >
                              {providers.filter((p) => p.id !== "auto" && p.configured).map((p) => (
                                <option key={p.id} value={p.id}>{p.id}</option>
                              ))}
                            </select>
                            <Button
                              size="xs"
                              variant="primary"
                              icon={<RotateCcw className="h-3 w-3" />}
                              onClick={async () => {
                                try {
                                  const next = await resumeJob(j.id, resumeProvider[j.id] || j.provider_id);
                                  showToast("success", `Resumed as ${next.id.slice(0, 10)} on ${next.provider_id}.`);
                                } catch (err: any) {
                                  showToast("error", err?.message || "Resume failed");
                                }
                              }}
                            >
                              Resume
                            </Button>
                          </div>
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

      {/* Live Job Inspector Pane */}
      {selectedJob && (
        <Panel
          padded={false}
          header={
            <SectionHeader
              title={`Job Inspector · ${selectedJob.id.slice(0, 16)}`}
              badge={selectedJob.state}
              badgeTone={stateTone(selectedJob.state)}
              meta={`${selectedJob.kind} · ${selectedJob.provider_id} · storage:${selectedJob.storage_id}`}
              right={
                <div className="flex items-center gap-1.5">
                  {(selectedJob.state === "FAILED" || selectedJob.state === "CANCELLED") && (
                    <Button
                      size="xs"
                      variant="primary"
                      icon={<RotateCcw className="h-3 w-3" />}
                      onClick={() =>
                        openDispatchModal({
                          taskKind: (String(selectedJob.kind) === "train" ? "pretrain" : selectedJob.kind) as any,
                          providerId: selectedJob.provider_id,
                          storageId: selectedJob.storage_id,
                          task: selectedJob.spec?.task || { kind: String(selectedJob.kind) === "train" ? "pretrain" : selectedJob.kind },
                          sourceLabel: `Retry ${selectedJob.id.slice(0, 10)}`,
                        })
                      }
                    >
                      Retry Job
                    </Button>
                  )}
                  {selectedJob.provider_id === "google_colab" && (
                    <a
                      href={`/api/queue/jobs/${encodeURIComponent(selectedJob.id)}/colab-notebook`}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded border border-cyan-500/40 text-[11px] font-mono text-cyan-300 hover:bg-cyan-500/15"
                    >
                      <Download className="h-3 w-3" />
                      Download Colab Notebook
                    </a>
                  )}
                </div>
              }
            />
          }
        >
          {/* 7-Stage Lifecycle Strip */}
          <div className="px-3.5 py-2 border-b border-fit-border bg-fit-canvas/40 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
            {LIFECYCLE.map((st, idx) => {
              const curIdx = LIFECYCLE.indexOf(selectedJob.state);
              const reached = selectedJob.state === st || (curIdx >= 0 && idx < curIdx);
              return (
                <div key={st} className="flex items-center gap-1.5">
                  <span
                    className={`px-2 py-0.5 rounded border ${
                      selectedJob.state === st
                        ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                        : reached
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                        : "border-fit-border text-slate-500"
                    }`}
                  >
                    {st}
                  </span>
                  {idx < LIFECYCLE.length - 1 && <span className="text-slate-600">→</span>}
                </div>
              );
            })}
            {(selectedJob.state === "FAILED" || selectedJob.state === "CANCELLED" || selectedJob.state === "PREEMPTED") && (
              <Badge tone={stateTone(selectedJob.state)}>{selectedJob.state}</Badge>
            )}
          </div>

          <PanelSection className="space-y-3">
            {selectedJob.error && (
              <div className="rounded border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-[11px] font-mono text-rose-200 flex items-center gap-2">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                {selectedJob.error}
              </div>
            )}

            {/* Latest Artifact Sync Progress */}
            {latestSync && (
              <div className="rounded border border-fit-border bg-fit-canvas/50 px-3 py-2 text-[11px] font-mono space-y-1">
                <div className="flex flex-wrap justify-between gap-2 text-slate-300">
                  <span>Sync ({latestSync.phase})</span>
                  <span>
                    {formatBytes(latestSync.bytes_done)} / {formatBytes(latestSync.bytes_total)} ·{" "}
                    {latestSync.files_transferred} transferred, {latestSync.files_skipped} skipped (SHA-256)
                  </span>
                </div>
                <div className="h-1.5 rounded bg-slate-800 overflow-hidden">
                  <div className="h-full bg-cyan-400" style={{ width: `${latestSync.pct || 0}%` }} />
                </div>
              </div>
            )}

            {/* Telemetry Chart + Logs Split */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
              <ChartCard
                title="Live Job Telemetry"
                subtitle="Loss & throughput emitted by fit-runner"
                option={telemetryChartOption}
                height={210}
                emptyMessage="Waiting for telemetry samples…"
              />
              <Panel
                padded={false}
                header={
                  <SectionHeader
                    title={`Log Stream (${logs.length})`}
                    icon={<Terminal className="h-3.5 w-3.5" />}
                  />
                }
              >
                <div className="h-[210px] overflow-y-auto fit-scroll p-2.5 bg-fit-canvas font-mono text-[11px] space-y-1">
                  {logs.length === 0 ? (
                    <div className="text-slate-500">No log lines emitted yet.</div>
                  ) : (
                    logs.map((ln, idx) => (
                      <div key={idx} className="text-slate-300 break-words">
                        <span className="text-slate-500 mr-1.5">[{ln.level || "INFO"}]</span>
                        {ln.message || JSON.stringify(ln)}
                      </div>
                    ))
                  )}
                </div>
              </Panel>
            </div>
          </PanelSection>
        </Panel>
      )}
    </div>
  );
}
