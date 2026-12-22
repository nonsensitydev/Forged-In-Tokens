import type { JobStatus, QueueJob, RunSummary } from "../types/fit";
import type { BadgeTone } from "../components/ui";
import { isJobActive } from "../components/JobProgressCard";
import { isQueueJobActive } from "../stores/useQueueStore";

export type UnifiedRunState = "running" | "paused" | "failed" | "completed" | "idle";

export interface UnifiedStatus {
  state: UnifiedRunState;
  isLive: boolean;
  activeCount: number;
  label: string;
  tone: BadgeTone;
}

/**
 * Single source of truth shared by Overview hero and bottom-left StatusBar.
 * Never reports LIVE/RUNNING unless an active worker or queue job is genuinely running.
 */
export function deriveUnifiedStatus(params: {
  legacyJobs: JobStatus[];
  queueJobs: QueueJob[];
  hybridActiveCount?: number;
  latestRun?: RunSummary | Record<string, any> | null;
  overviewRunState?: UnifiedRunState | null;
  overviewIsLive?: boolean | null;
}): UnifiedStatus {
  const activeLegacy = params.legacyJobs.filter((j) => isJobActive(j));
  const activeQueue = params.queueJobs.filter((j) => isQueueJobActive(j) && j.state !== "QUEUED");
  const activeHybrid = params.hybridActiveCount || 0;
  const activeCount = activeLegacy.length + activeQueue.length + activeHybrid;
  const isLive = activeCount > 0 || Boolean(params.overviewIsLive);

  if (isLive) {
    return {
      state: "running",
      isLive: true,
      activeCount: Math.max(1, activeCount),
      label: "RUNNING",
      tone: "success",
    };
  }

  const rawState = (
    params.overviewRunState ||
    String(params.latestRun?.status || "").toLowerCase() ||
    ""
  ).toLowerCase();

  if (rawState === "failed" || rawState === "error") {
    return { state: "failed", isLive: false, activeCount: 0, label: "FAILED", tone: "danger" };
  }
  if (
    rawState === "paused" ||
    rawState === "thermal_paused" ||
    rawState === "cancelled" ||
    rawState === "preempted"
  ) {
    return { state: "paused", isLive: false, activeCount: 0, label: "PAUSED", tone: "warning" };
  }
  if (rawState === "completed" || rawState === "done") {
    return { state: "completed", isLive: false, activeCount: 0, label: "COMPLETED", tone: "success" };
  }
  return { state: "idle", isLive: false, activeCount: 0, label: "IDLE", tone: "neutral" };
}
