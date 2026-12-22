import { create } from "zustand";
import { api, getTargetNodeId } from "../api/client";
import { useProjectStore } from "./useProjectStore";
import type { JobStatus, LogEntry, RunSummary, ScalarPoint, WsEnvelope } from "../types/fit";

interface TelemetryState {
  runs: RunSummary[];
  activeRunId: string | null;
  jobs: JobStatus[];
  jobFeed: "loading" | "ready" | "error";
  logs: LogEntry[];
  liveT0ByRun: Record<string, Record<string, ScalarPoint[]>>;
  latestT1ByRun: Record<string, any>;
  latestT2ByRun: Record<string, any>;
  refreshRuns: () => Promise<void>;
  refreshJobs: () => Promise<void>;
  cancelJob: (jobId: string, force?: boolean) => Promise<void>;
  setActiveRunId: (id: string | null) => void;
  ingestWsEnvelope: (env: WsEnvelope) => void;
  appendLog: (entry: LogEntry) => void;
  clearLogs: () => void;
}

export const useTelemetryStore = create<TelemetryState>((set, get) => ({
  runs: [],
  activeRunId: null,
  jobs: [],
  jobFeed: "loading",
  logs: [],
  liveT0ByRun: {},
  latestT1ByRun: {},
  latestT2ByRun: {},

  setActiveRunId: (id) => set({ activeRunId: id }),

  refreshRuns: async () => {
    try {
      const res = await api.listRuns();
      const runs: RunSummary[] = res.runs || [];
      const cur = get().activeRunId;
      const nextActive =
        cur && runs.some((r) => r.id === cur) ? cur : runs[0]?.id ?? null;
      set({ runs, activeRunId: nextActive });
    } catch {
      set({ runs: [], activeRunId: null });
    }
  },

  refreshJobs: async () => {
    const node = getTargetNodeId();
    const project = useProjectStore.getState().activeProject;
    const current = () => node === getTargetNodeId() && project === useProjectStore.getState().activeProject;
    try {
      const res = await api.listJobs();
      if (!current()) return;
      set({
        jobFeed: "ready",
        jobs: res.jobs || [],
        logs: (res.logs || []).slice(-1000)
      });
    } catch {
      if (current()) set({ jobs: [], jobFeed: "error" });
    }
  },

  cancelJob: async (jobId, force = false) => {
    await api.cancelJob(jobId, force);
    await get().refreshJobs();
    await get().refreshRuns();
  },

  appendLog: (entry) =>
    set((state) => ({
      logs: [...state.logs.slice(-999), entry]
    })),

  clearLogs: () => set({ logs: [] }),

  ingestWsEnvelope: (env) => {
    if (env.channel === "logs" && env.payload) {
      get().appendLog(env.payload as LogEntry);
      return;
    }
    if (env.channel === "jobs" && env.payload) {
      const raw = env.payload as JobStatus;
      const alive =
        raw.alive ?? ["starting", "running", "thermal_paused"].includes(String(raw.status));
      const job: JobStatus = { ...raw, alive };
      set((state) => {
        const rest = state.jobs.filter((j) => j.job_id !== job.job_id);
        const merged = [job, ...rest].sort(
          (a, b) => Number(b.started_at || 0) - Number(a.started_at || 0)
        );
        return { jobs: merged };
      });
      return;
    }
    if (env.channel === "metrics.t0" && env.run_id && env.payload) {
      const { step, tokens_seen, wall_time_s, metrics } = env.payload;
      set((state) => {
        const runMap = { ...(state.liveT0ByRun[env.run_id!] || {}) };
        for (const [k, v] of Object.entries(metrics || {})) {
          const arr = runMap[k] ? [...runMap[k]] : [];
          arr.push({
            step: Number(step),
            tokens_seen: Number(tokens_seen),
            wall_time_s: Number(wall_time_s),
            value: Number(v)
          });
          if (arr.length > 1500) arr.shift();
          runMap[k] = arr;
        }
        return {
          liveT0ByRun: { ...state.liveT0ByRun, [env.run_id!]: runMap }
        };
      });
      return;
    }
    if (env.channel === "metrics.t1" && env.run_id) {
      set((state) => ({
        latestT1ByRun: { ...state.latestT1ByRun, [env.run_id!]: env.payload }
      }));
      return;
    }
    if (env.channel === "metrics.t2" && env.run_id) {
      set((state) => ({
        latestT2ByRun: { ...state.latestT2ByRun, [env.run_id!]: env.payload }
      }));
    }
  }
}));
