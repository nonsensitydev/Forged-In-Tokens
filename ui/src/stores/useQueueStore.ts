import { create } from "zustand";
import { api } from "../api/client";
import type {
  OrphanInstance,
  QueueJob,
  QueueLimits,
  QueueProviderInfo,
  QueueRemoteInstance,
  QueueStorageTarget,
  QueueSubmission,
  QueueTaskKind,
  WsEnvelope,
} from "../types/fit";

export interface DispatchDraft {
  taskKind?: QueueTaskKind;
  task?: Record<string, any>;
  providerId?: string;
  storageId?: string;
  dependsOn?: string | null;
  sourceLabel?: string;
}

export type MissionTab = "queue" | "telemetry" | "providers";

interface QueueState {
  jobs: QueueJob[];
  providers: QueueProviderInfo[];
  storageTargets: QueueStorageTarget[];
  remoteInstances: QueueRemoteInstance[];
  orphans: OrphanInstance[];
  selectedJobId: string | null;
  showAllProjects: boolean;
  missionTab: MissionTab;
  dispatchModalOpen: boolean;
  dispatchDraft: DispatchDraft | null;
  defaultProviderId: string;
  defaultStorageId: string;
  loading: boolean;
  setMissionTab: (tab: MissionTab) => void;
  setShowAllProjects: (all: boolean) => void;
  setSelectedJobId: (id: string | null) => void;
  setDefaultTargets: (providerId: string, storageId: string) => void;
  openDispatchModal: (draft?: DispatchDraft) => void;
  closeDispatchModal: () => void;
  refreshQueue: () => Promise<void>;
  refreshProviders: () => Promise<void>;
  refreshOrphans: () => Promise<void>;
  sweepOrphans: (providerId?: string) => Promise<any>;
  enqueueJob: (submission: QueueSubmission) => Promise<QueueJob>;
  reassignJob: (jobId: string, patch: { provider_id?: string; storage_id?: string; limits?: QueueLimits; target_options?: Record<string, any> }) => Promise<QueueJob>;
  cancelJob: (jobId: string, force?: boolean) => Promise<void>;
  resumeJob: (jobId: string, providerId?: string, limits?: QueueLimits) => Promise<QueueJob>;
  ingestQueueEvent: (env: WsEnvelope) => void;
}

export const TERMINAL_QUEUE_STATES = new Set([
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  "PREEMPTED",
]);

export function isQueueJobActive(job: QueueJob | null | undefined): boolean {
  if (!job) return false;
  return !TERMINAL_QUEUE_STATES.has(job.state);
}

export const useQueueStore = create<QueueState>((set, get) => ({
  jobs: [],
  providers: [],
  storageTargets: [],
  remoteInstances: [],
  orphans: [],
  selectedJobId: null,
  showAllProjects: false,
  missionTab: "queue",
  dispatchModalOpen: false,
  dispatchDraft: null,
  defaultProviderId: "local_gpu",
  defaultStorageId: "local",
  loading: false,

  setMissionTab: (missionTab) => set({ missionTab }),
  setShowAllProjects: (showAllProjects) => {
    set({ showAllProjects });
    get().refreshQueue();
  },
  setSelectedJobId: (selectedJobId) => set({ selectedJobId }),
  setDefaultTargets: (defaultProviderId, defaultStorageId) =>
    set({ defaultProviderId, defaultStorageId }),
  openDispatchModal: (draft) =>
    set({ dispatchModalOpen: true, dispatchDraft: draft || null }),
  closeDispatchModal: () => set({ dispatchModalOpen: false }),

  refreshQueue: async () => {
    try {
      const res = await api.listQueueJobs({ all_projects: get().showAllProjects });
      const jobs: QueueJob[] = res.jobs || [];
      const cur = get().selectedJobId;
      const nextSelected = cur && jobs.some((j) => j.id === cur) ? cur : jobs[0]?.id ?? null;
      set({ jobs, selectedJobId: nextSelected });
    } catch {
      // Keep prior state on transient network hiccup
    }
  },

  refreshProviders: async () => {
    try {
      const res = await api.listQueueProviders();
      set({
        providers: res.providers || [],
        storageTargets: res.storage_targets || [],
        remoteInstances: res.remote_instances || [],
      });
    } catch {
      // ignore
    }
  },

  refreshOrphans: async () => {
    try {
      const res = await api.listOrphans();
      set({ orphans: res.orphans || [] });
    } catch {
      // ignore
    }
  },

  sweepOrphans: async (providerId) => {
    const res = await api.sweepOrphans(providerId);
    set({ orphans: res.remaining || [] });
    await get().refreshProviders();
    return res;
  },

  enqueueJob: async (submission) => {
    set({ loading: true });
    try {
      const res = await api.enqueueQueueJob(submission);
      const job: QueueJob = res.job;
      await get().refreshQueue();
      set({ selectedJobId: job.id });
      return job;
    } finally {
      set({ loading: false });
    }
  },

  reassignJob: async (jobId, patch) => {
    const res = await api.reassignQueueJob(jobId, patch);
    await get().refreshQueue();
    return res.job as QueueJob;
  },

  cancelJob: async (jobId, force = false) => {
    await api.cancelQueueJob(jobId, force);
    await get().refreshQueue();
  },

  resumeJob: async (jobId, providerId, limits) => {
    const res = await api.resumeQueueJob(jobId, { provider_id: providerId, limits });
    await get().refreshQueue();
    set({ selectedJobId: res.job.id });
    return res.job as QueueJob;
  },

  ingestQueueEvent: (env) => {
    if (env.channel !== "queue") return;
    get().refreshQueue();
  },
}));
