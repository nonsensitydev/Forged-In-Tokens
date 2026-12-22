import { useEffect, useState } from "react";
import { Check, ExternalLink, Loader2, Pause, Square, Terminal, AlertCircle } from "lucide-react";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import type { JobStatus } from "../types/fit";
import {
  formatCount,
  formatDuration,
  formatRate,
  jobKindLabel
} from "../utils/format";
import { useElapsedTicker } from "./UiHelpers";

const PREPARE_STAGES = [
  { step: 1, label: "1. Scan & Hash" },
  { step: 2, label: "2. Clean & Holdout" },
  { step: 3, label: "3. Train Tokenizer" },
  { step: 4, label: "4. Pack Shards" }
];

export function isJobActive(job?: JobStatus | null): boolean {
  if (!job) return false;
  return Boolean(job.alive) || ["starting", "running", "thermal_paused"].includes(job.status);
}

export function liveJobEtaSeconds(job: JobStatus, nowMs: number): number | null {
  const prog = job.progress;
  if (!prog) return null;
  if (prog.eta_s === null || prog.eta_s === undefined || !Number.isFinite(prog.eta_s)) {
    return null;
  }
  if (!isJobActive(job)) return prog.eta_s;
  const ageSec = prog.updated_at ? Math.max(0, nowMs / 1000 - prog.updated_at) : 0;
  return Math.max(0, prog.eta_s - Math.min(ageSec, 15));
}

export function JobProgressCard({
  job,
  title,
  compact = false,
  onJumpWorkspace
}: {
  job: JobStatus | null | undefined;
  title?: string;
  compact?: boolean;
  onJumpWorkspace?: () => void;
}) {
  const { cancelJob } = useTelemetryStore();
  const { setLogDrawerOpen, showToast } = useUiStore();
  const [cancelling, setCancelling] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const active = isJobActive(job);
  const elapsedLive = useElapsedTicker(active, job?.started_at);

  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [active]);

  if (!job) return null;

  const prog = job.progress;
  const status = String(job.status || "running");
  const isTrain = job.kind === "train";

  const overallPct =
    prog?.overall_pct !== null && prog?.overall_pct !== undefined && Number.isFinite(prog.overall_pct)
      ? Math.min(100, Math.max(0, prog.overall_pct))
      : status === "completed"
      ? 100
      : null;

  const phasePct =
    prog?.phase_pct !== null && prog?.phase_pct !== undefined && Number.isFinite(prog.phase_pct)
      ? Math.min(100, Math.max(0, prog.phase_pct))
      : null;

  const etaVal = liveJobEtaSeconds(job, nowMs);
  const elapsedDisplay = active
    ? elapsedLive
    : prog?.elapsed_s ??
      (job.finished_at && job.started_at ? Math.max(0, job.finished_at - job.started_at) : 0);

  const countText =
    prog?.current !== null && prog?.current !== undefined
      ? prog.total !== null && prog.total !== undefined
        ? `${formatCount(prog.current, prog.unit)} / ${formatCount(prog.total, prog.unit)}${
            prog.unit !== "bytes" ? ` ${prog.unit}` : ""
          }${phasePct !== null ? ` (${phasePct.toFixed(1)}%)` : ""}`
        : `${formatCount(prog.current, prog.unit)}${prog.unit !== "bytes" ? ` ${prog.unit}` : ""}`
      : overallPct !== null
      ? `${overallPct.toFixed(1)}%`
      : "Working…";

  const etaLabel =
    prog?.eta_scope === "phase" && active ? "Stage ETA" : "ETA";

  let etaText = "—";
  if (status === "completed") {
    etaText = "Done";
  } else if (status === "cancelled") {
    etaText = "Stopped";
  } else if (status === "failed" || status === "crashed") {
    etaText = "Failed";
  } else if (status === "paused") {
    etaText = "Paused";
  } else if (etaVal !== null) {
    etaText = `${etaLabel} ~${formatDuration(etaVal)}`;
  } else if (prog?.indeterminate) {
    etaText = "Single-pass step (no exact ETA)";
  } else if (active) {
    etaText = "Estimating ETA…";
  }

  const badgeCls =
    status === "completed"
      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
      : status === "failed" || status === "crashed"
      ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
      : status === "cancelled"
      ? "border-slate-500/40 bg-slate-700/30 text-slate-300"
      : status === "paused" || status === "thermal_paused"
      ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
      : "border-cyan-500/40 bg-cyan-500/15 text-cyan-300";

  const handleStop = async () => {
    setCancelling(true);
    try {
      await cancelJob(job.job_id, false);
      showToast(
        "info",
        isTrain
          ? `Sent pause signal to training job ${job.job_id}.`
          : `Stopped job ${job.job_id}.`
      );
    } catch (err: any) {
      showToast("error", err?.message || "Failed to stop job");
    } finally {
      setCancelling(false);
    }
  };

  const prepareTotal = Math.min(4, Math.max(1, Number(prog?.step_total || 4)));
  const prepareCur = Math.max(1, Number(prog?.step_index || 1));

  return (
    <div
      className={`rounded border p-3 space-y-2 text-xs ${
        status === "failed" || status === "crashed"
          ? "border-rose-500/35 bg-rose-950/15"
          : active
          ? "border-fit-border bg-[#101827]"
          : "border-fit-border bg-fit-canvas/70"
      }`}
    >
      {/* Top Bar: Kind, Status, ID, Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          {active ? (
            <Loader2 className="h-3.5 w-3.5 text-cyan-400 animate-spin shrink-0" />
          ) : status === "completed" ? (
            <Check className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
          ) : status === "failed" || status === "crashed" ? (
            <AlertCircle className="h-3.5 w-3.5 text-rose-400 shrink-0" />
          ) : null}
          <span className="font-semibold text-white">
            {title || jobKindLabel(job.kind)}
          </span>
          <span className={`px-1.5 py-0.5 rounded border text-[10px] font-mono uppercase ${badgeCls}`}>
            {status}
          </span>
          <span className="text-[11px] font-mono text-slate-500 truncate">{job.job_id}</span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {onJumpWorkspace && (
            <button
              type="button"
              onClick={onJumpWorkspace}
              className="h-6 px-2 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-[11px] font-mono text-slate-300 flex items-center gap-1"
            >
              <ExternalLink className="h-3 w-3 text-cyan-400" /> Open
            </button>
          )}
          <button
            type="button"
            onClick={() => setLogDrawerOpen(true)}
            className="h-6 px-2 rounded border border-fit-border bg-fit-surface hover:border-slate-500 text-[11px] font-mono text-slate-300 flex items-center gap-1"
          >
            <Terminal className="h-3 w-3 text-cyan-400" /> Logs
          </button>
          {active && (
            <button
              type="button"
              disabled={cancelling}
              onClick={handleStop}
              className="h-6 px-2.5 rounded border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 text-[11px] font-mono text-rose-200 flex items-center gap-1 disabled:opacity-40"
            >
              {isTrain ? <Pause className="h-3 w-3" /> : <Square className="h-3 w-3" />}
              {cancelling ? "Stopping…" : isTrain ? "Pause" : "Stop"}
            </button>
          )}
        </div>
      </div>

      {/* Multi-Stage Prepare Pipeline Stepper */}
      {!compact && job.kind === "prepare" && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 text-[11px] font-mono">
          {PREPARE_STAGES.slice(0, prepareTotal).map((st) => {
            const done = status === "completed" || st.step < prepareCur;
            const current = active && st.step === prepareCur;
            return (
              <div
                key={st.step}
                className={`px-2 py-1 rounded border flex items-center gap-1.5 truncate ${
                  done
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                    : current
                    ? "border-cyan-400/60 bg-cyan-500/15 text-cyan-200"
                    : "border-fit-border bg-fit-surface/60 text-slate-500"
                }`}
              >
                {done ? (
                  <Check className="h-3 w-3 shrink-0" />
                ) : current ? (
                  <Loader2 className="h-3 w-3 animate-spin shrink-0" />
                ) : (
                  <span className="h-2 w-2 rounded-full bg-slate-600 shrink-0" />
                )}
                <span className="truncate">{st.label}</span>
              </div>
            );
          })}
        </div>
      )}

      {/* What it is currently doing */}
      <div className="rounded border border-fit-border bg-fit-surface/70 px-2.5 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
        <div className="min-w-0 flex items-center gap-2">
          <span className="text-cyan-300 font-semibold shrink-0">
            {prog?.phase_label || (active ? "Running" : status.toUpperCase())}
          </span>
          <span className="text-slate-200 truncate">
            {prog?.message || (active ? "Processing…" : `Job ${status}`)}
          </span>
        </div>
        {overallPct !== null && (
          <span className="text-cyan-300 font-semibold tabular-nums shrink-0">
            {overallPct.toFixed(1)}%
          </span>
        )}
      </div>

      {/* Primary Overall Bar + Optional Stage Bar */}
      <div className="space-y-1">
        <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
          {prog?.indeterminate && (overallPct === null || overallPct === 0) && active ? (
            <div className="h-full bg-cyan-400/85 rounded-full fit-indeterminate" />
          ) : (
            <div
              className={`h-full transition-all duration-300 ${
                status === "failed" || status === "crashed"
                  ? "bg-rose-500"
                  : status === "completed"
                  ? "bg-emerald-400"
                  : "bg-cyan-400"
              }`}
              style={{ width: `${overallPct ?? 0}%` }}
            />
          )}
        </div>

        {!compact && active && prog?.eta_scope === "phase" && (phasePct !== null || prog?.indeterminate) && (
          <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400">
            <span className="shrink-0">Current Stage:</span>
            <div className="flex-1 h-1 rounded-full bg-slate-800 overflow-hidden">
              {prog.indeterminate ? (
                <div className="h-full bg-emerald-400/80 rounded-full fit-indeterminate" />
              ) : (
                <div
                  className="h-full bg-emerald-400 transition-all duration-300"
                  style={{ width: `${phasePct ?? 0}%` }}
                />
              )}
            </div>
            {phasePct !== null && <span className="tabular-nums shrink-0">{phasePct.toFixed(1)}%</span>}
          </div>
        )}
      </div>

      {/* 4-cell Readout Row */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono tabular-nums">
        <div className="rounded border border-fit-border bg-fit-surface/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-500">Progress</div>
          <div className="text-slate-100 truncate">{countText}</div>
        </div>
        <div className="rounded border border-fit-border bg-fit-surface/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-500">Speed</div>
          <div className="text-cyan-300 truncate">{formatRate(prog?.rate, prog?.unit)}</div>
        </div>
        <div className="rounded border border-fit-border bg-fit-surface/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-500">Elapsed</div>
          <div className="text-slate-200 truncate">{formatDuration(elapsedDisplay)}</div>
        </div>
        <div className="rounded border border-fit-border bg-fit-surface/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-500">{etaLabel}</div>
          <div className="text-emerald-300 truncate">{etaText}</div>
        </div>
      </div>

      {/* Error Message */}
      {(status === "failed" || status === "crashed") && job.error?.message && (
        <div className="rounded border border-rose-500/40 bg-rose-950/50 p-2 text-[11px] font-mono text-rose-200 break-words">
          <b>{job.error.type || "Error"}:</b> {job.error.message}
        </div>
      )}
    </div>
  );
}
