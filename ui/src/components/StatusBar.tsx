import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  Check,
  ChevronUp,
  Cpu,
  Flame,
  Loader2,
  Pause,
  Square,
  Terminal,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { HybridActivityRow, useHybridActivity } from "./HybridActivity";
import { isJobActive, liveJobEtaSeconds } from "./JobProgressCard";
import { Button } from "./ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import { formatDuration, formatRate, jobKindLabel, jobTargetWorkspace } from "../utils/format";
import { deriveUnifiedStatus } from "../utils/liveStatus";

export function StatusBar() {
  const { jobs, runs, cancelJob, jobFeed } = useTelemetryStore();
  const { jobs: queueJobs, orphans, setMissionTab } = useQueueStore();
  const { activeProject, hardware } = useProjectStore();
  const { config } = useConfigStore();
  const activity = useHybridActivity();
  const { setWorkspace, toggleLogDrawer, setLogDrawerOpen, showToast } = useUiStore();

  const [open, setOpen] = useState(false);
  const [dismissedIds, setDismissedIds] = useState<string[]>([]);
  const [mountTs] = useState(() => Date.now() / 1000);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const popRef = useRef<HTMLDivElement | null>(null);

  const activeJobs = jobs.filter((j) => isJobActive(j));
  const recentTerminal = jobs.find(
    (j) =>
      !isJobActive(j) &&
      !dismissedIds.includes(j.job_id) &&
      Number(j.finished_at || j.updated_at || 0) >= mountTs - 2,
  );
  const visibleJobs = activeJobs.length ? activeJobs : recentTerminal ? [recentTerminal] : [];
  const hybridJobs = activity?.jobs || [];
  const activeHybrid = hybridJobs.filter((j) => j.state === "running");

  useEffect(() => {
    if (!activeJobs.length) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [activeJobs.length]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (popRef.current && !popRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const usedGb = hardware?.used_bytes ? hardware.used_bytes / 1024 ** 3 : 0;
  const totalGb = hardware?.total_bytes ? hardware.total_bytes / 1024 ** 3 : 0;
  const vramPct = totalGb > 0 ? Math.min(100, (usedGb / totalGb) * 100) : 0;
  const deviceLabel = config?.experiment?.device ?? hardware?.device ?? "cpu";

  const unified = deriveUnifiedStatus({
    legacyJobs: jobs,
    queueJobs,
    hybridActiveCount: activeHybrid.length,
    latestRun: runs[0] || null,
  });
  const totalRunning = unified.activeCount;
  const primaryJob = activeJobs[0] || recentTerminal;
  const primaryEta = primaryJob && isJobActive(primaryJob) ? liveJobEtaSeconds(primaryJob, nowMs) : null;
  const hasIssue = Boolean(activity?.error || (activeProject && jobFeed === "error"));
  const hasWarning = hybridJobs.some((j) => j.state === "paused" || j.state === "interrupted" || j.state === "stale");

  return (
    <footer
      ref={popRef}
      aria-label="IDE Status Bar"
      className="relative h-[26px] shrink-0 border-t border-fit-border bg-fit-surface px-3 flex items-center justify-between gap-3 text-[11px] font-mono select-none text-slate-400"
    >
      {/* Left: Activity toggle */}
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className={`flex items-center gap-1.5 px-1.5 h-[22px] rounded hover:bg-fit-elevated transition-colors min-w-0 ${
            totalRunning > 0
              ? "text-cyan-300"
              : hasIssue || hasWarning
              ? "text-amber-300"
              : "text-slate-400 hover:text-slate-200"
          }`}
          title="Click to view active & recent FIT jobs"
        >
          {totalRunning > 0 ? (
            <Loader2 className="h-3 w-3 animate-spin text-cyan-400 shrink-0" />
          ) : hasIssue || hasWarning ? (
            <AlertCircle className="h-3 w-3 text-amber-400 shrink-0" />
          ) : (
            <Activity className="h-3 w-3 text-slate-500 shrink-0" />
          )}

          {totalRunning > 0 && primaryJob && isJobActive(primaryJob) ? (
            <span className="truncate">
              {jobKindLabel(primaryJob.kind)}
              {primaryJob.progress?.overall_pct != null
                ? ` ${primaryJob.progress.overall_pct.toFixed(0)}%`
                : ""}
              {primaryEta !== null ? ` · ETA ${formatDuration(primaryEta)}` : ""}
              {totalRunning > 1 ? ` (+${totalRunning - 1})` : ""}
            </span>
          ) : totalRunning > 0 ? (
            <span className="truncate">{totalRunning} background job(s) running</span>
          ) : hasIssue ? (
            <span className="truncate">Activity feed reconnecting…</span>
          ) : hasWarning ? (
            <span className="truncate">{hybridJobs.length} background notice(s)</span>
          ) : recentTerminal ? (
            <span className="truncate">
              {jobKindLabel(recentTerminal.kind)} · {recentTerminal.status}
            </span>
          ) : unified.state === "failed" ? (
            <span className="truncate text-rose-300">Failed</span>
          ) : unified.state === "paused" ? (
            <span className="truncate text-amber-300">Paused</span>
          ) : unified.state === "completed" ? (
            <span className="truncate text-emerald-300">Completed</span>
          ) : (
            <span>Idle</span>
          )}
          <ChevronUp className={`h-3 w-3 shrink-0 transition-transform ${open ? "rotate-180" : ""}`} />
        </button>
        {orphans.length > 0 && (
          <button
            type="button"
            onClick={() => {
              setMissionTab("providers");
              setWorkspace("mission");
            }}
            className="inline-flex items-center gap-1 px-1.5 h-[20px] rounded bg-rose-500/20 text-rose-200 hover:bg-rose-500/30"
          >
            <AlertCircle className="h-3 w-3 text-rose-400" />
            <span>{orphans.length} orphan cloud instance{orphans.length === 1 ? "" : "s"}</span>
          </button>
        )}
      </div>

      {/* Right: GPU / VRAM / Temp / Device / Logs */}
      <div className="flex items-center gap-3 shrink-0 tabular-nums">
        <div className="hidden md:flex items-center gap-2">
          <Cpu className="h-3 w-3 text-cyan-400/80" />
          <span className="text-slate-300 truncate max-w-[170px]">
            {hardware?.name ? hardware.name.replace("NVIDIA GeForce ", "") : "CPU"}
          </span>
          {totalGb > 0 && (
            <span className="flex items-center gap-1.5 border-l border-fit-border pl-2">
              <span className="w-12 h-1.5 rounded-sm bg-slate-800 overflow-hidden inline-block">
                <span
                  className={`block h-full ${
                    vramPct > 88 ? "bg-rose-500" : vramPct > 70 ? "bg-amber-400" : "bg-cyan-400"
                  }`}
                  style={{ width: `${vramPct}%` }}
                />
              </span>
              <span className="text-slate-300">
                {usedGb.toFixed(1)}/{totalGb.toFixed(1)}G
              </span>
            </span>
          )}
          {hardware?.temperature_c !== undefined && (
            <span className="flex items-center gap-1 border-l border-fit-border pl-2 text-slate-300">
              <Flame className="h-3 w-3 text-amber-400" />
              {hardware.temperature_c}°C
            </span>
          )}
        </div>

        <span className="border-l border-fit-border pl-2 text-slate-400 hidden sm:inline">
          {deviceLabel}
        </span>

        <button
          type="button"
          onClick={toggleLogDrawer}
          className="flex items-center gap-1 border-l border-fit-border pl-2 hover:text-cyan-300 transition-colors"
          title="Toggle Log Drawer (L)"
        >
          <Terminal className="h-3 w-3" />
          <span>Logs</span>
        </button>
      </div>

      {/* Expandable Jobs Drawer Popover */}
      {open && (
        <div
          role="dialog"
          aria-label="Current FIT jobs"
          className="fixed bottom-[30px] left-3 z-[80] w-[min(640px,calc(100vw-24px))] max-h-[50vh] overflow-y-auto fit-scroll rounded border border-slate-600/80 bg-[#0F1522] p-3 space-y-2 shadow-2xl"
        >
          <div className="flex items-center justify-between pb-1.5 border-b border-fit-border gap-2">
            <span className="text-xs font-semibold text-white">Background Jobs &amp; Activity</span>
            <div className="flex items-center gap-1.5">
              {(jobs.some((j) => j.status === "failed" || j.status === "cancelled") ||
                queueJobs.some((j) => j.state === "FAILED" || j.state === "CANCELLED")) && (
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={async () => {
                    try {
                      const [r1, r2] = await Promise.all([
                        api.pruneJobs(["failed", "cancelled"]).catch(() => ({ removed: 0 })),
                        api.pruneQueueJobs(["CANCELLED", "FAILED"]).catch(() => ({ removed: 0 })),
                      ]);
                      await useTelemetryStore.getState().refreshJobs().catch(() => {});
                      await useQueueStore.getState().refreshQueue().catch(() => {});
                      showToast("info", `Cleared ${(r1?.removed || 0) + (r2?.removed || 0)} failed/cancelled job(s).`);
                    } catch (err: any) {
                      showToast("error", err?.message || "Failed to clear old jobs");
                    }
                  }}
                >
                  Clear Failed/Cancelled
                </Button>
              )}
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="text-slate-400 hover:text-white"
                aria-label="Close jobs popover"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {!visibleJobs.length && !hybridJobs.length && (
            <div className="text-xs text-slate-400 py-2">No active or recent FIT jobs.</div>
          )}

          {hybridJobs.map((job) => (
            <HybridActivityRow key={job.kind} job={job} />
          ))}

          {visibleJobs.map((job) => {
            const active = isJobActive(job);
            const prog = job.progress;
            const pct =
              prog?.overall_pct != null && Number.isFinite(prog.overall_pct)
                ? Math.min(100, Math.max(0, prog.overall_pct))
                : job.status === "completed"
                ? 100
                : null;
            const elapsedSec = active
              ? Math.max(0, nowMs / 1000 - Number(job.started_at || nowMs / 1000))
              : prog?.elapsed_s ??
                (job.finished_at && job.started_at ? Math.max(0, job.finished_at - job.started_at) : 0);
            const etaSec = liveJobEtaSeconds(job, nowMs);

            return (
              <div
                key={job.job_id}
                className="rounded border border-fit-border bg-fit-canvas px-2.5 py-2 space-y-1.5 text-[11px]"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    {active ? (
                      <Loader2 className="h-3.5 w-3.5 text-cyan-400 animate-spin shrink-0" />
                    ) : job.status === "completed" ? (
                      <Check className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                    ) : (
                      <AlertCircle className="h-3.5 w-3.5 text-rose-400 shrink-0" />
                    )}
                    <span className="font-semibold text-white shrink-0">{jobKindLabel(job.kind)}</span>
                    <span className="text-slate-400 truncate">
                      {prog?.message || `Status: ${job.status}`}
                    </span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <Button
                      size="xs"
                      variant="ghost"
                      onClick={() => {
                        setWorkspace(jobTargetWorkspace(job.kind));
                        setOpen(false);
                      }}
                    >
                      Open
                    </Button>
                    <Button
                      size="xs"
                      variant="ghost"
                      onClick={() => {
                        setLogDrawerOpen(true);
                        setOpen(false);
                      }}
                    >
                      Logs
                    </Button>
                    {active ? (
                      <Button
                        size="xs"
                        variant="danger"
                        icon={
                          job.kind === "train" ? (
                            <Pause className="h-3 w-3" />
                          ) : (
                            <Square className="h-3 w-3" />
                          )
                        }
                        onClick={async () => {
                          try {
                            await cancelJob(job.job_id, false);
                            showToast("info", `Requested stop for ${job.job_id}.`);
                          } catch (err: any) {
                            showToast("error", err?.message || "Cancel failed");
                          }
                        }}
                      >
                        {job.kind === "train" ? "Pause" : "Stop"}
                      </Button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setDismissedIds((ids) => [...ids, job.job_id])}
                        className="text-slate-500 hover:text-white p-0.5"
                        title="Dismiss"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                </div>
                <div className="flex items-center gap-2 text-[10px] text-slate-400 tabular-nums">
                  <div className="flex-1 h-1 rounded bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full ${
                        job.status === "failed"
                          ? "bg-rose-500"
                          : job.status === "completed"
                          ? "bg-emerald-400"
                          : "bg-cyan-400"
                      }`}
                      style={{ width: `${pct ?? 0}%` }}
                    />
                  </div>
                  {pct !== null && <span className="text-cyan-300">{pct.toFixed(0)}%</span>}
                  {prog?.rate ? <span>{formatRate(prog.rate, prog.unit)}</span> : null}
                  <span>{formatDuration(elapsedSec)}</span>
                  <span className="text-emerald-300">
                    {active ? (etaSec !== null ? `ETA ${formatDuration(etaSec)}` : "Working…") : job.status}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </footer>
  );
}
