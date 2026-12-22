import { create } from "zustand";
import {
  api,
  getTargetNodeId,
  LOCAL_NODE_ID,
  setTargetNodeId,
  type ClusterDispatchResponse,
  type ClusterOverview,
  type ClusterTaskInput,
  type ServerHealthSnapshot,
  type ServerNodeSummary
} from "../api/client";
import { fitWs } from "../api/ws";
import { useConfigStore } from "./useConfigStore";
import { useProjectStore } from "./useProjectStore";
import { useTelemetryStore } from "./useTelemetryStore";
import { useUiStore } from "./useUiStore";

export interface LocalNodeMeta {
  id: string;
  name: string;
  is_local: true;
  mode: string;
  projects_root: string;
}

interface ServerStoreState {
  initialized: boolean;
  localMeta: LocalNodeMeta;
  nodes: ServerNodeSummary[];
  activeNodeId: string;
  authRequired: boolean;
  authenticated: boolean;
  serverMode: "local" | "headless";
  switching: boolean;
  switchError: string | null;
  loadingNodes: boolean;
  testingNodeId: string | null;
  clusterOverview: ClusterOverview | null;
  loadingCluster: boolean;
  dispatching: boolean;
  lastDispatch: ClusterDispatchResponse | null;
  init: () => Promise<void>;
  refreshNodes: () => Promise<void>;
  signInWithToken: (token: string) => Promise<void>;
  signOutSession: () => Promise<void>;
  addNode: (body: {
    name: string;
    url: string;
    token?: string | null;
    persist_token?: boolean;
    transport?: string;
    tls_verify?: boolean;
    ca_bundle?: string | null;
    ssh_hint?: string | null;
    tags?: string[];
  }) => Promise<ServerNodeSummary>;
  updateNode: (
    nodeId: string,
    body: {
      name?: string;
      url?: string;
      token?: string | null;
      persist_token?: boolean;
      transport?: string;
      tls_verify?: boolean;
      ca_bundle?: string | null;
      ssh_hint?: string | null;
      tags?: string[];
    }
  ) => Promise<ServerNodeSummary>;
  deleteNode: (nodeId: string) => Promise<void>;
  testNode: (nodeId: string) => Promise<ServerHealthSnapshot>;
  switchNode: (nodeId: string, opts?: { silent?: boolean }) => Promise<boolean>;
  refreshCluster: () => Promise<ClusterOverview | null>;
  dispatchJobs: (tasks: ClusterTaskInput[]) => Promise<ClusterDispatchResponse>;
  cancelClusterJob: (
    nodeId: string,
    jobId: string,
    opts?: { force?: boolean; project_path?: string | null }
  ) => Promise<any>;
  clearSwitchError: () => void;
}

let activeSwitchSeq = 0;

function resetAllWorkspaceStores(loading = true): void {
  useProjectStore.setState({
    projects: [],
    activeProject: null,
    projectsRoot: "",
    artifacts: [],
    hardware: null,
    environment: null,
    loading,
    error: null
  });
  useConfigStore.setState({
    config: null,
    savedConfig: null,
    yamlText: "",
    savedYaml: "",
    calculator: null,
    savedCalculator: null,
    changedLines: [],
    validationErrors: [],
    saving: false,
    dirty: false
  });
  useTelemetryStore.setState({
    runs: [],
    activeRunId: null,
    jobs: [],
    jobFeed: "loading",
    logs: [],
    liveT0ByRun: {},
    latestT1ByRun: {},
    latestT2ByRun: {}
  });
}

async function reloadAllWorkspaceStores(): Promise<void> {
  const projStore = useProjectStore.getState();
  await Promise.all([
    projStore.refreshProjects(),
    projStore.refreshPlugins(),
    projStore.refreshHardware()
  ]);
  const updatedProject = useProjectStore.getState().activeProject;
  if (updatedProject) {
    await Promise.all([
      useConfigStore.getState().loadConfig(),
      useTelemetryStore.getState().refreshRuns(),
      useTelemetryStore.getState().refreshJobs()
    ]);
  }
}

export const useServerStore = create<ServerStoreState>((set, get) => ({
  initialized: false,
  localMeta: {
    id: LOCAL_NODE_ID,
    name: "Local",
    is_local: true,
    mode: "local",
    projects_root: ""
  },
  nodes: [],
  activeNodeId: getTargetNodeId(),
  authRequired: false,
  authenticated: true,
  serverMode: "local",
  switching: false,
  switchError: null,
  loadingNodes: false,
  testingNodeId: null,
  clusterOverview: null,
  loadingCluster: false,
  dispatching: false,
  lastDispatch: null,

  clearSwitchError: () => set({ switchError: null }),

  init: async () => {
    try {
      const auth = await api.getServerAuthStatus();
      set({
        authRequired: auth.auth_required,
        authenticated: auth.authenticated,
        serverMode: auth.mode
      });
      if (auth.auth_required && !auth.authenticated) {
        set({ initialized: true });
        return;
      }
      await get().refreshNodes();
      const desired = getTargetNodeId();
      const validIds = new Set([LOCAL_NODE_ID, ...get().nodes.map((n) => n.id)]);
      if (desired !== LOCAL_NODE_ID && !validIds.has(desired)) {
        setTargetNodeId(LOCAL_NODE_ID);
        set({ activeNodeId: LOCAL_NODE_ID });
        await api.setServerTarget(LOCAL_NODE_ID, true).catch(() => {});
      } else if (desired !== LOCAL_NODE_ID) {
        set({ activeNodeId: desired });
        await api.setServerTarget(desired, true).catch(() => {});
      }
      set({ initialized: true });
    } catch {
      set({ initialized: true });
    }
  },

  refreshNodes: async () => {
    set({ loadingNodes: true });
    try {
      const res = await api.listServerNodes();
      set({
        localMeta: res.local,
        nodes: res.nodes || [],
        loadingNodes: false
      });
    } catch {
      set({ loadingNodes: false });
    }
  },

  signInWithToken: async (token: string) => {
    await api.createServerAuthSession(token);
    set({ authenticated: true, switchError: null });
    await get().refreshNodes();
    fitWs.reconnect();
    await reloadAllWorkspaceStores();
    useUiStore.getState().showToast("success", "Authenticated with FIT server.");
  },

  signOutSession: async () => {
    await api.clearServerAuthSession();
    fitWs.disconnect();
    resetAllWorkspaceStores(false);
    set({ authenticated: false });
  },

  addNode: async (body) => {
    const res = await api.addServerNode(body);
    await get().refreshNodes();
    return res.node;
  },

  updateNode: async (nodeId, body) => {
    const res = await api.updateServerNode(nodeId, body);
    await get().refreshNodes();
    return res.node;
  },

  deleteNode: async (nodeId) => {
    const wasActive = get().activeNodeId === nodeId;
    await api.deleteServerNode(nodeId);
    await get().refreshNodes();
    if (wasActive) {
      await get().switchNode(LOCAL_NODE_ID, { silent: false });
    }
  },

  testNode: async (nodeId) => {
    set({ testingNodeId: nodeId });
    try {
      const health = await api.testServerNode(nodeId);
      set((s) => ({
        nodes: s.nodes.map((n) => (n.id === nodeId ? { ...n, last_health: health } : n)),
        testingNodeId: null
      }));
      return health;
    } catch (err) {
      set({ testingNodeId: null });
      throw err;
    }
  },

  switchNode: async (nodeId, opts) => {
    const targetId = (nodeId || "").trim() || LOCAL_NODE_ID;
    const seq = ++activeSwitchSeq;
    set({ switching: true, switchError: null });

    // Stop live telemetry from the previous server before clearing stores
    fitWs.disconnect();
    resetAllWorkspaceStores(true);

    try {
      await api.setServerTarget(targetId, true);
    } catch (err: any) {
      if (seq !== activeSwitchSeq) return false;
      useProjectStore.setState({ loading: false });
      set({
        switching: false,
        switchError: err?.message || "Failed to select target server."
      });
      fitWs.connect();
      return false;
    }

    setTargetNodeId(targetId);
    set({ activeNodeId: targetId });

    // Yield one tick so React effects observing activeProject see the null transition
    // even if two servers happen to share an identical project directory path.
    await new Promise<void>((resolve) => window.setTimeout(resolve, 0));
    if (seq !== activeSwitchSeq) return false;

    fitWs.connect();

    try {
      const info = await api.getServerInfo();
      if (seq !== activeSwitchSeq) return false;
      await reloadAllWorkspaceStores();
      if (seq !== activeSwitchSeq) return false;

      useProjectStore.setState({ loading: false });
      set({ switching: false, switchError: null });

      if (typeof window !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("fit:server-changed", {
            detail: { nodeId: targetId, serverName: info?.server_name || targetId }
          })
        );
      }

      if (!opts?.silent) {
        const label =
          targetId === LOCAL_NODE_ID
            ? get().localMeta.name || "Local"
            : get().nodes.find((n) => n.id === targetId)?.name || info?.server_name || targetId;
        useUiStore.getState().showToast("success", `Switched active server to ${label}.`);
      }
      return true;
    } catch (err: any) {
      if (seq !== activeSwitchSeq) return false;
      useProjectStore.setState({
        loading: false,
        error: err?.message || "Unable to load state from selected FIT server."
      });
      const msg = err?.message || "Unable to reach selected FIT server.";
      set({ switching: false, switchError: msg });
      if (!opts?.silent) {
        useUiStore.getState().showToast("error", msg);
      }
      return false;
    }
  },

  refreshCluster: async () => {
    set({ loadingCluster: true });
    try {
      const overview = await api.getClusterOverview();
      set((s) => ({
        clusterOverview: overview,
        loadingCluster: false,
        nodes: s.nodes.map((n) => {
          const fresh = overview.nodes.find((o) => o.node_id === n.id);
          return fresh ? { ...n, last_health: fresh } : n;
        })
      }));
      return overview;
    } catch {
      set({ loadingCluster: false });
      return null;
    }
  },

  dispatchJobs: async (tasks) => {
    set({ dispatching: true });
    try {
      const res = await api.dispatchClusterJobs(tasks);
      set({ lastDispatch: res, dispatching: false });
      await get().refreshCluster();
      // Refresh active node jobs if it was one of the targets
      if (tasks.some((t) => t.node_id === get().activeNodeId)) {
        await useTelemetryStore.getState().refreshJobs();
        await useTelemetryStore.getState().refreshRuns();
      }
      return res;
    } catch (err) {
      set({ dispatching: false });
      throw err;
    }
  },

  cancelClusterJob: async (nodeId, jobId, opts) => {
    const res = await api.cancelClusterJob(nodeId, jobId, opts);
    await get().refreshCluster();
    if (nodeId === get().activeNodeId) {
      await useTelemetryStore.getState().refreshJobs();
      await useTelemetryStore.getState().refreshRuns();
    }
    return res;
  }
}));
