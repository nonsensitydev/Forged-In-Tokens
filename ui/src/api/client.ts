export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

export const LOCAL_NODE_ID = "local";

const CLIENT_ID_STORAGE_KEY = "fit.client_id";
const TARGET_NODE_STORAGE_KEY = "fit.target_node_id";

const LOCAL_ONLY_API_PREFIXES = [
  "/api/server/nodes",
  "/api/server/cluster",
  "/api/server/target",
  "/api/server/auth",
  "/api/server/local"
];

type TargetListener = (nodeId: string) => void;
const targetListeners = new Set<TargetListener>();

let memoryClientId: string | null = null;
let memoryTargetNodeId: string = LOCAL_NODE_ID;

function readSessionValue(key: string): string | null {
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      return window.sessionStorage.getItem(key);
    }
  } catch {
    // Ignore storage restriction errors in sandboxed iframes
  }
  return null;
}

function writeSessionValue(key: string, value: string): void {
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      window.sessionStorage.setItem(key, value);
    }
  } catch {
    // Ignore storage restriction errors
  }
}

function generateClientId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `cli_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
  }
  return `cli_${Math.random().toString(36).slice(2, 12)}${Date.now().toString(36)}`;
}

/** Tab-scoped non-secret client identifier (stored only in sessionStorage, never localStorage). */
export function getClientId(): string {
  if (memoryClientId) return memoryClientId;
  const existing = readSessionValue(CLIENT_ID_STORAGE_KEY);
  if (existing && existing.trim()) {
    memoryClientId = existing.trim();
    return memoryClientId;
  }
  const fresh = generateClientId();
  memoryClientId = fresh;
  writeSessionValue(CLIENT_ID_STORAGE_KEY, fresh);
  return fresh;
}

/** Active FIT target node ID for this browser tab ("local" or opaque remote node ID; never a secret). */
export function getTargetNodeId(): string {
  const stored = readSessionValue(TARGET_NODE_STORAGE_KEY);
  if (stored && stored.trim()) {
    memoryTargetNodeId = stored.trim();
    return memoryTargetNodeId;
  }
  return memoryTargetNodeId || LOCAL_NODE_ID;
}

export function setTargetNodeId(nodeId: string): void {
  const clean = (nodeId || "").trim() || LOCAL_NODE_ID;
  const changed = clean !== getTargetNodeId();
  memoryTargetNodeId = clean;
  writeSessionValue(TARGET_NODE_STORAGE_KEY, clean);
  if (changed) {
    for (const fn of targetListeners) {
      try {
        fn(clean);
      } catch {
        // Isolate subscriber errors
      }
    }
  }
}

export function subscribeTargetNode(listener: TargetListener): () => void {
  targetListeners.add(listener);
  return () => {
    targetListeners.delete(listener);
  };
}

export function isLocalOnlyApiPath(pathname: string): boolean {
  for (const prefix of LOCAL_ONLY_API_PREFIXES) {
    if (pathname === prefix || pathname.startsWith(prefix + "/")) {
      return true;
    }
  }
  return false;
}

function extractSameOriginApiPath(input: RequestInfo | URL): string | null {
  let rawUrl = "";
  if (typeof input === "string") {
    rawUrl = input;
  } else if (input instanceof URL) {
    rawUrl = input.toString();
  } else if (typeof Request !== "undefined" && input instanceof Request) {
    rawUrl = input.url;
  }
  if (!rawUrl) return null;
  if (rawUrl.startsWith("/api/")) {
    return rawUrl.split("?")[0];
  }
  if (typeof window !== "undefined") {
    try {
      const parsed = new URL(rawUrl, window.location.origin);
      if (parsed.origin === window.location.origin && parsed.pathname.startsWith("/api/")) {
        return parsed.pathname;
      }
    } catch {
      return null;
    }
  }
  return null;
}

function applyRoutingHeaders(headers: Headers, apiPath: string): void {
  if (!headers.has("X-FIT-Client-Id")) {
    headers.set("X-FIT-Client-Id", getClientId());
  }
  if (!isLocalOnlyApiPath(apiPath) && !headers.has("X-FIT-Target-Node")) {
    const target = getTargetNodeId();
    if (target && target !== LOCAL_NODE_ID) {
      headers.set("X-FIT-Target-Node", target);
    }
  }
}

let fetchInterceptorInstalled = false;

/**
 * Transparently attach per-tab routing headers to all same-origin `/api/*` fetches,
 * including future routes (e.g. posttrain, conversation) that call `fetch("/api/...")` directly.
 */
function installTargetFetchInterceptor(): void {
  if (fetchInterceptorInstalled || typeof window === "undefined" || typeof window.fetch !== "function") {
    return;
  }
  fetchInterceptorInstalled = true;
  const nativeFetch = window.fetch.bind(window);
  window.fetch = (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const apiPath = extractSameOriginApiPath(input);
    if (!apiPath) {
      return nativeFetch(input, init);
    }
    const headers = new Headers(
      init?.headers ?? (typeof Request !== "undefined" && input instanceof Request ? input.headers : undefined)
    );
    applyRoutingHeaders(headers, apiPath);
    if (typeof Request !== "undefined" && input instanceof Request && !init) {
      return nativeFetch(new Request(input, { headers }));
    }
    return nativeFetch(input, { ...init, headers });
  };
}

installTargetFetchInterceptor();

export async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers || undefined);
  if (!headers.has("Content-Type") && !(init?.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const apiPath = extractSameOriginApiPath(path);
  if (apiPath) {
    applyRoutingHeaders(headers, apiPath);
  }
  const res = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers
  });
  const text = await res.text();
  let parsed: any = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = { detail: text };
    }
  }
  if (!res.ok) {
    const detail = parsed?.detail ?? parsed;
    const msg =
      typeof detail === "string"
        ? detail
        : detail?.message || parsed?.error || `HTTP ${res.status}`;
    throw new ApiError(res.status, msg, detail);
  }
  return parsed as T;
}

export interface ServerNodeSummary {
  id: string;
  name: string;
  url: string;
  transport: "ssh_tunnel" | "https" | "http_local" | "custom";
  is_local: boolean;
  has_token: boolean;
  token_fingerprint: string | null;
  persist_token: boolean;
  tls_verify: boolean;
  ca_bundle: string | null;
  ssh_hint: string | null;
  tags: string[];
  security_warning: string | null;
  created_at: number;
  updated_at: number;
  last_health: ServerHealthSnapshot | null;
}

export interface ServerHealthSnapshot {
  ok: boolean;
  status: "online" | "auth_error" | "offline" | "tls_error";
  node_id?: string | null;
  name?: string | null;
  is_local?: boolean;
  url?: string | null;
  transport?: string;
  latency_ms?: number | null;
  checked_at?: number;
  server_name?: string;
  mode?: "local" | "headless";
  version?: string;
  hostname?: string;
  os?: string;
  python?: string;
  uptime_s?: number;
  device?: string;
  hardware?: any;
  cpu_count?: number;
  memory?: { total_bytes: number; available_bytes: number; used_bytes: number } | null;
  disk?: { total_bytes: number; used_bytes: number; free_bytes: number } | null;
  projects_root?: string;
  active_project?: string | null;
  projects_count?: number;
  projects?: Array<{ name: string; path: string; active: boolean; runs_count: number }>;
  active_jobs_count?: number;
  active_jobs?: any[];
  recent_jobs?: any[];
  security?: Record<string, any>;
  capabilities?: Record<string, any>;
  security_warning?: string | null;
  error?: string | null;
  http_status?: number;
}

export interface ClusterOverview {
  cluster_mode: string;
  distributed_gradient_sync: boolean;
  note: string;
  checked_at: number;
  summary: {
    total_nodes: number;
    online_nodes: number;
    offline_nodes: number;
    gpus_online: number;
    total_vram_bytes: number;
    free_vram_bytes: number;
    active_jobs: number;
  };
  nodes: ServerHealthSnapshot[];
  jobs: Array<any & { node_id: string; node_name: string; is_local: boolean }>;
}

export interface ClusterTaskInput {
  node_id: string;
  action: "train" | "sft" | "dpo" | "prepare" | "probe" | "benchmark" | "export_hf" | "export_model_card" | "custom";
  project_path?: string | null;
  params?: Record<string, any>;
}

export interface ClusterDispatchResponse {
  dispatch_id: string;
  dispatched_at: number;
  cluster_mode: string;
  distributed_gradient_sync: boolean;
  total: number;
  succeeded: number;
  failed: number;
  results: Array<{
    node_id: string;
    node_name: string;
    action: string;
    project_path: string | null;
    ok: boolean;
    status_code: number;
    job_id: string | null;
    run_id: string | null;
    response: any;
    error: string | null;
  }>;
}

export const api = {
  // Server Connectivity, Node Pool & Job-Level Cluster
  getServerAuthStatus: () =>
    requestJson<{ auth_required: boolean; authenticated: boolean; mode: "local" | "headless" }>(
      "/api/server/auth/status"
    ),
  createServerAuthSession: (token: string) =>
    requestJson<{ authenticated: boolean; auth_required: boolean }>("/api/server/auth/session", {
      method: "POST",
      body: JSON.stringify({ token })
    }),
  clearServerAuthSession: () =>
    requestJson<{ authenticated: boolean }>("/api/server/auth/session", { method: "DELETE" }),
  getLocalServerInfo: () => requestJson<any>("/api/server/local/info"),
  getServerInfo: () => requestJson<any>("/api/server/info"),
  getServerHealth: () => requestJson<ServerHealthSnapshot>("/api/server/health"),
  listServerNodes: () =>
    requestJson<{
      local: { id: string; name: string; is_local: true; mode: string; projects_root: string };
      nodes: ServerNodeSummary[];
      active_target: {
        node_id: string;
        name: string;
        is_local: boolean;
        url: string | null;
        transport: string;
      };
    }>("/api/server/nodes"),
  addServerNode: (body: {
    name: string;
    url: string;
    token?: string | null;
    persist_token?: boolean;
    transport?: string;
    tls_verify?: boolean;
    ca_bundle?: string | null;
    ssh_hint?: string | null;
    tags?: string[];
  }) => requestJson<{ node: ServerNodeSummary }>("/api/server/nodes", { method: "POST", body: JSON.stringify(body) }),
  updateServerNode: (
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
  ) =>
    requestJson<{ node: ServerNodeSummary }>(`/api/server/nodes/${encodeURIComponent(nodeId)}`, {
      method: "PUT",
      body: JSON.stringify(body)
    }),
  deleteServerNode: (nodeId: string) =>
    requestJson<{ deleted: string }>(`/api/server/nodes/${encodeURIComponent(nodeId)}`, {
      method: "DELETE"
    }),
  testServerNode: (nodeId: string) =>
    requestJson<ServerHealthSnapshot>(`/api/server/nodes/${encodeURIComponent(nodeId)}/test`, {
      method: "POST"
    }),
  testServerDraft: (body: {
    url: string;
    token?: string | null;
    tls_verify?: boolean;
    ca_bundle?: string | null;
    transport?: string;
    name?: string;
  }) =>
    requestJson<ServerHealthSnapshot>("/api/server/nodes/test-draft", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  getServerTarget: () => requestJson<any>("/api/server/target"),
  setServerTarget: (nodeId: string, setCookie = true) =>
    requestJson<any>("/api/server/target", {
      method: "POST",
      body: JSON.stringify({ node_id: nodeId, set_cookie: setCookie })
    }),
  getClusterOverview: () => requestJson<ClusterOverview>("/api/server/cluster/overview"),
  dispatchClusterJobs: (tasks: ClusterTaskInput[]) =>
    requestJson<ClusterDispatchResponse>("/api/server/cluster/dispatch", {
      method: "POST",
      body: JSON.stringify({ tasks })
    }),
  cancelClusterJob: (
    nodeId: string,
    jobId: string,
    opts: { force?: boolean; project_path?: string | null } = {}
  ) =>
    requestJson<any>(
      `/api/server/cluster/nodes/${encodeURIComponent(nodeId)}/jobs/${encodeURIComponent(jobId)}/cancel`,
      {
        method: "POST",
        body: JSON.stringify({ force: Boolean(opts.force), project_path: opts.project_path ?? null })
      }
    ),

  // Projects & Hardware
  listProjects: () => requestJson<any>("/api/projects"),
  createProject: (body: {
    name: string;
    path?: string;
    parent_dir?: string;
    model_preset?: string;
    language_preset?: string;
    overrides?: any;
  }) => requestJson<any>("/api/projects", { method: "POST", body: JSON.stringify(body) }),
  selectProject: (path: string) =>
    requestJson<any>("/api/projects/select", { method: "POST", body: JSON.stringify({ path }) }),
  deleteProject: (path: string) =>
    requestJson<any>(`/api/projects?path=${encodeURIComponent(path)}`, { method: "DELETE" }),
  listArtifacts: () => requestJson<any>("/api/projects/artifacts"),
  verifyArtifacts: () => requestJson<any>("/api/projects/verify", { method: "POST" }),
  getHardware: (device?: string) =>
    requestJson<any>(`/api/hardware${device ? `?device=${encodeURIComponent(device)}` : ""}`),
  getHardwareLive: (device?: string) =>
    requestJson<any>(`/api/hardware/live${device ? `?device=${encodeURIComponent(device)}` : ""}`),
  getPlugins: () => requestJson<any>("/api/plugins"),

  // Filesystem & Drive Browser
  fsRoots: () => requestJson<any>("/api/fs/roots"),
  fsBrowse: (params: {
    path?: string;
    extensions?: string[];
    include_files?: boolean;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.path) qs.set("path", params.path);
    if (params.extensions?.length) qs.set("extensions", params.extensions.join(","));
    if (params.include_files !== undefined) {
      qs.set("include_files", params.include_files ? "true" : "false");
    }
    if (params.limit !== undefined) qs.set("limit", String(params.limit));
    return requestJson<any>(`/api/fs/browse?${qs.toString()}`);
  },

  // Config
  getConfig: () => requestJson<any>("/api/config"),
  saveConfig: (body: { yaml_text?: string; config?: any }) =>
    requestJson<any>("/api/config", { method: "PUT", body: JSON.stringify(body) }),
  composeConfig: (body: {
    model: string;
    language: string;
    overrides?: any;
    previous_yaml?: string;
    simple_llm?: boolean;
  }) => requestJson<any>("/api/config/compose", { method: "POST", body: JSON.stringify(body) }),
  validateConfig: (body: { yaml_text?: string; config?: any }) =>
    requestJson<any>("/api/config/validate", { method: "POST", body: JSON.stringify(body) }),
  calculateConfig: (body: { yaml_text?: string; config?: any }) =>
    requestJson<any>("/api/config/calculate", { method: "POST", body: JSON.stringify(body) }),

  // Data Lab
  inspectData: (parquet_glob?: string, text_column?: string, async_job = false) =>
    requestJson<any>("/api/data/inspect", {
      method: "POST",
      body: JSON.stringify({
        parquet_glob: parquet_glob || null,
        text_column: text_column || null,
        async_job
      })
    }),
  probeColumns: (parquet_glob: string) =>
    requestJson<any>("/api/data/probe-columns", {
      method: "POST",
      body: JSON.stringify({ parquet_glob })
    }),
  importLocalParquets: (body: {
    source_path: string;
    source_name?: string;
    text_column?: string;
    id_column?: string;
    mode: "direct" | "copy";
    replace_sources?: boolean;
    async_job?: boolean;
  }) =>
    requestJson<any>("/api/data/import-local", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  uploadParquets: (
    formData: FormData,
    onProgress?: (p: {
      loaded: number;
      total: number;
      pct: number;
      rateBps: number;
      etaS: number | null;
      phase: "uploading" | "validating";
    }) => void
  ): Promise<any> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/data/upload-parquets");
      xhr.withCredentials = false;
      xhr.setRequestHeader("X-FIT-Client-Id", getClientId());
      const targetNode = getTargetNodeId();
      if (targetNode && targetNode !== LOCAL_NODE_ID) {
        xhr.setRequestHeader("X-FIT-Target-Node", targetNode);
      }

      const startTs = performance.now();
      let lastTs = startTs;
      let lastLoaded = 0;
      let emaRate = 0;

      xhr.upload.onprogress = (evt) => {
        if (!onProgress || !evt.lengthComputable || evt.total <= 0) return;
        const now = performance.now();
        const dt = (now - lastTs) / 1000;
        const dl = evt.loaded - lastLoaded;
        if (dt >= 0.25 && dl > 0) {
          const inst = dl / dt;
          emaRate = emaRate > 0 ? 0.35 * inst + 0.65 * emaRate : inst;
          lastTs = now;
          lastLoaded = evt.loaded;
        }
        const elapsedS = Math.max(0.05, (now - startTs) / 1000);
        const rateBps = emaRate > 0 ? emaRate : evt.loaded / elapsedS;
        const pct = Math.min(100, Math.max(0, (evt.loaded / evt.total) * 100));
        const rem = Math.max(0, evt.total - evt.loaded);
        const etaS =
          rateBps > 0 && (elapsedS >= 0.35 || pct >= 2) ? rem / rateBps : null;
        onProgress({
          loaded: evt.loaded,
          total: evt.total,
          pct,
          rateBps,
          etaS,
          phase: "uploading"
        });
      };

      xhr.upload.onload = () => {
        onProgress?.({
          loaded: 1,
          total: 1,
          pct: 100,
          rateBps: emaRate,
          etaS: null,
          phase: "validating"
        });
      };

      xhr.onload = () => {
        const text = xhr.responseText || "";
        let parsed: any = null;
        if (text) {
          try {
            parsed = JSON.parse(text);
          } catch {
            parsed = { detail: text };
          }
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed);
        } else {
          const detail = parsed?.detail ?? parsed;
          const msg =
            typeof detail === "string"
              ? detail
              : detail?.message || parsed?.error || `HTTP ${xhr.status}`;
          reject(new ApiError(xhr.status, msg, detail));
        }
      };

      xhr.onerror = () => {
        reject(new ApiError(0, "Network error while uploading .parquet files"));
      };

      xhr.send(formData);
    }),
  previewClean: (body: { parquet_glob?: string; text_column?: string; limit?: number }) =>
    requestJson<any>("/api/data/preview-clean", { method: "POST", body: JSON.stringify(body) }),
  prepareData: (body: {
    parquet?: string;
    until?: string;
    workers?: number;
    prune_clean_after_pack?: boolean;
  }) => requestJson<any>("/api/data/prepare", { method: "POST", body: JSON.stringify(body) }),
  getCleanStats: () => requestJson<any>("/api/data/clean-stats"),

  // Storage Relocation & Per-Action Estimation
  getStorageOverview: () => requestJson<any>("/api/storage/overview"),
  updateStoragePaths: (body: {
    artifacts_dir?: string | null;
    checkpoints_dir?: string | null;
    exports_dir?: string | null;
    scratch_dir?: string | null;
  }) => requestJson<any>("/api/storage/paths", { method: "PUT", body: JSON.stringify(body) }),
  estimateStorage: (body: { action: string; params?: Record<string, any> }) =>
    requestJson<any>("/api/storage/estimate", { method: "POST", body: JSON.stringify(body) }),
  cleanupStorage: (target: "clean_train_jsonl" | "temp_scratch") =>
    requestJson<any>("/api/storage/cleanup", {
      method: "POST",
      body: JSON.stringify({ target })
    }),

  // Tokenizer & Packer
  getTokenizerAudit: () => requestJson<any>("/api/tokenizer/audit"),
  tokenizeText: (text: string) =>
    requestJson<any>("/api/tokenizer/tokenize", { method: "POST", body: JSON.stringify({ text }) }),
  getPackPreview: (max_sequences = 8) =>
    requestJson<any>(`/api/tokenizer/pack-preview?max_sequences=${max_sequences}`),

  // Pre-Flight Prober
  runProbe: (body: { async_job?: boolean; candidate_micro_batches?: number[]; grad_ckpt_modes?: string[] }) =>
    requestJson<any>("/api/probe/run", { method: "POST", body: JSON.stringify(body) }),
  getLatestProbe: () => requestJson<any>("/api/probe/latest"),
  applyProbe: (body: { micro_batch_size?: number; grad_checkpointing?: string } = {}) =>
    requestJson<any>("/api/probe/apply", { method: "POST", body: JSON.stringify(body) }),

  // Runs & Jobs
  listRuns: () => requestJson<any>("/api/runs"),
  startRun: (body: {
    run_name?: string;
    max_steps?: number | null;
    data_mode?: "auto" | "packed" | "streaming_parquet";
    overrides?: any;
  }) => requestJson<any>("/api/runs/start", { method: "POST", body: JSON.stringify(body) }),
  pauseRun: (runId: string) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/pause`, { method: "POST" }),
  resumeRun: (runId: string, body: { checkpoint_id?: string; max_steps?: number | null } = {}) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  branchCooldown: (
    runId: string,
    body: {
      checkpoint_id?: string;
      cooldown_tokens: number;
      decay_shape?: string;
      min_lr_ratio?: number;
      max_steps?: number | null;
    }
  ) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/branch-cooldown`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  controlRun: (runId: string, body: { action: string; verbosity?: number; steps?: number }) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/control`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  listJobs: () => requestJson<any>("/api/jobs"),
  cancelJob: (jobId: string, force = false) =>
    requestJson<any>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
      body: JSON.stringify({ force })
    }),

  // Telemetry & Forensics
  getScalarMetrics: (
    runId: string,
    keys: string[],
    opts: { maxPoints?: number; xAxis?: string } = {}
  ) =>
    requestJson<any>(
      `/api/runs/${encodeURIComponent(runId)}/metrics?keys=${encodeURIComponent(
        keys.join(",")
      )}&max_points=${opts.maxPoints ?? 1500}&x_axis=${encodeURIComponent(opts.xAxis ?? "step")}`
    ),
  getMetricKeys: (runId: string) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/metrics/keys`),
  getLayerMetrics: (runId: string, key: string) =>
    requestJson<any>(
      `/api/runs/${encodeURIComponent(runId)}/layers?key=${encodeURIComponent(key)}`
    ),
  getMatrixMetric: (runId: string, key: string, step?: number) =>
    requestJson<any>(
      `/api/runs/${encodeURIComponent(runId)}/matrices?key=${encodeURIComponent(key)}${
        step !== undefined ? `&step=${step}` : ""
      }`
    ),
  getEvalSamples: (runId: string) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/eval/samples`),
  getEvalBenchmarks: (runId: string) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/eval/benchmarks`),
  runBenchmark: (
    runId: string,
    body: {
      benchmark_name: string;
      benchmark_path?: string;
      items?: any[];
      checkpoint_id?: string;
      async_job?: boolean;
    }
  ) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/eval/benchmark`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  compareRuns: (runIds: string[], keys: string[] = ["train_loss", "val_bpb/overall"]) =>
    requestJson<any>(
      `/api/runs/compare?run_ids=${encodeURIComponent(runIds.join(","))}&keys=${encodeURIComponent(
        keys.join(",")
      )}`
    ),
  getIncidents: (runId: string) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/incidents`),
  replayIncident: (runId: string, incidentId: string) =>
    requestJson<any>(
      `/api/runs/${encodeURIComponent(runId)}/incidents/${encodeURIComponent(incidentId)}/replay`,
      { method: "POST" }
    ),
  listTraces: (runId: string) =>
    requestJson<any>(`/api/runs/${encodeURIComponent(runId)}/traces`),

  // Surgery & Export & Inference
  listCheckpoints: () => requestJson<any>("/api/checkpoints"),
  runDus: (body: {
    source_checkpoint_id?: string;
    source_checkpoint_path?: string;
    target_n_layers: number;
    residual_scale?: number;
    output_name?: string;
    output_dir?: string;
    async_job?: boolean;
  }) => requestJson<any>("/api/surgery/dus", { method: "POST", body: JSON.stringify(body) }),
  runVocabResize: (body: {
    source_checkpoint_id?: string;
    source_checkpoint_path?: string;
    new_vocab_size: number;
    output_name?: string;
    output_dir?: string;
    async_job?: boolean;
  }) =>
    requestJson<any>("/api/surgery/vocab-resize", { method: "POST", body: JSON.stringify(body) }),
  runCpt: (body: {
    source_path: string;
    output_name?: string;
    output_dir?: string;
    async_job?: boolean;
  }) => requestJson<any>("/api/surgery/cpt", { method: "POST", body: JSON.stringify(body) }),
  deleteCheckpoint: (checkpointId: string) =>
    requestJson<any>(`/api/checkpoints/${encodeURIComponent(checkpointId)}`, { method: "DELETE" }),
  exportHf: (body: {
    checkpoint_id?: string;
    architecture?: string;
    output_name?: string;
    output_dir?: string;
    async_job?: boolean;
  }) => requestJson<any>("/api/export/hf", { method: "POST", body: JSON.stringify(body) }),
  exportGguf: (body: {
    checkpoint_id?: string;
    quantizations?: string[];
    llama_cpp_dir?: string;
    output_dir?: string;
    async_job?: boolean;
  }) => requestJson<any>("/api/export/gguf", { method: "POST", body: JSON.stringify(body) }),
  exportModelCard: (body: { checkpoint_id?: string; output_dir?: string; async_job?: boolean }) =>
    requestJson<any>("/api/export/model-card", { method: "POST", body: JSON.stringify(body) }),
  generateInference: (
    body: {
      checkpoint_id?: string;
      checkpoint_path?: string;
      prompt: string;
      max_new_tokens?: number;
      temperature?: number;
      top_p?: number;
      top_k?: number;
      min_p?: number;
      repetition_penalty?: number;
      seed?: number;
      use_mtp?: boolean;
      mtp_steps?: number;
      thinking_level?: "off" | "low" | "medium" | "high";
    },
    signal?: AbortSignal
  ) =>
    requestJson<any>("/api/inference/generate", {
      method: "POST",
      body: JSON.stringify(body),
      signal
    }),

  // Unified Post-Train Checkpoints, Chat & Compare
  listPosttrainCheckpoints: () => requestJson<any>("/api/posttrain/checkpoints"),
  chatGenerate: (
    body: {
      checkpoint_id?: string;
      checkpoint_path?: string;
      messages: Array<Record<string, any>>;
      tools?: Array<Record<string, any>>;
      system_prompt?: string;
      template?: Record<string, any>;
      max_new_tokens?: number;
      temperature?: number;
      top_p?: number;
      top_k?: number;
      min_p?: number;
      repetition_penalty?: number;
      seed?: number;
      device?: string;
      dtype?: string;
      use_mtp?: boolean;
      mtp_steps?: number;
      thinking_level?: "off" | "low" | "medium" | "high";
    },
    signal?: AbortSignal
  ) =>
    requestJson<any>("/api/posttrain/chat/generate", {
      method: "POST",
      body: JSON.stringify(body),
      signal
    }),
  compareCheckpoints: (
    body: {
      checkpoints: string[];
      prompts: any[];
      system_prompt?: string;
      max_new_tokens?: number;
      temperature?: number;
      top_p?: number;
      top_k?: number;
      repetition_penalty?: number;
      seed?: number;
      use_mtp?: boolean;
      mtp_steps?: number;
      thinking_level?: "off" | "low" | "medium" | "high";
      persist?: boolean;
      async_job?: boolean;
    },
    signal?: AbortSignal
  ) =>
    requestJson<any>("/api/posttrain/eval/compare", {
      method: "POST",
      body: JSON.stringify(body),
      signal
    }),
  listComparisons: (limit = 20) =>
    requestJson<any>(`/api/posttrain/eval/comparisons?limit=${limit}`),

  // MCP (Model Context Protocol) Servers & Tool Execution
  listMcpServers: () => requestJson<any>("/api/mcp/servers"),
  upsertMcpServer: (body: {
    id?: string;
    name: string;
    transport: "http" | "stdio";
    url?: string;
    headers?: Record<string, string>;
    command?: string;
    args?: string[];
    env?: Record<string, string>;
    timeout_s?: number;
    enabled?: boolean;
  }) =>
    requestJson<any>("/api/mcp/servers", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  deleteMcpServer: (serverId: string) =>
    requestJson<any>(`/api/mcp/servers/${encodeURIComponent(serverId)}`, {
      method: "DELETE"
    }),
  discoverMcpServer: (serverId: string) =>
    requestJson<any>(`/api/mcp/servers/${encodeURIComponent(serverId)}/discover`, {
      method: "POST"
    }),
  callMcpTool: (body: {
    server_id: string;
    tool_name: string;
    arguments?: Record<string, any>;
  }) =>
    requestJson<any>("/api/mcp/call", {
      method: "POST",
      body: JSON.stringify(body)
    }),

  // Post-Train & Checkpoint Benchmark Results Discovery & Execution
  getEvalResults: () => requestJson<any>("/api/eval/results"),
  runCheckpointBenchmark: (body: {
    checkpoint_id?: string;
    checkpoint_path?: string;
    benchmark_name: string;
    benchmark_path?: string;
    items?: any[];
    run_id?: string;
    async_job?: boolean;
  }) =>
    requestJson<any>("/api/eval/checkpoint-benchmark", {
      method: "POST",
      body: JSON.stringify(body)
    }),

  // Active Project Overview
  getProjectOverview: () => requestJson<any>("/api/projects/overview"),

  // Bulk Nested Dataset Folder Import
  scanDatasetFolder: (root_path: string) =>
    requestJson<any>("/api/data/scan-dataset-folder", {
      method: "POST",
      body: JSON.stringify({ root_path })
    }),
  importDatasetFolder: (body: {
    datasets: Array<{ source_path: string; source_name: string; text_column: string; id_column?: string }>;
    mode: "direct" | "copy";
    replace_sources?: boolean;
  }) =>
    requestJson<any>("/api/data/import-dataset-folder", {
      method: "POST",
      body: JSON.stringify(body)
    }),

  // Durable Job Queue & Providers
  listQueueJobs: (params?: { all_projects?: boolean; state?: string; provider_id?: string }) => {
    const qs = new URLSearchParams();
    if (params?.all_projects) qs.set("all_projects", "true");
    if (params?.state) qs.set("state", params.state);
    if (params?.provider_id) qs.set("provider_id", params.provider_id);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<any>(`/api/queue/jobs${suffix}`);
  },
  enqueueQueueJob: (body: Record<string, any>) =>
    requestJson<any>("/api/queue/jobs", { method: "POST", body: JSON.stringify(body) }),
  preflightQueueJob: (body: Record<string, any>) =>
    requestJson<any>("/api/queue/preflight", { method: "POST", body: JSON.stringify(body) }),
  getQueueJob: (jobId: string) =>
    requestJson<any>(`/api/queue/jobs/${encodeURIComponent(jobId)}`),
  getQueueJobLogs: (jobId: string, cursor = 0) =>
    requestJson<any>(`/api/queue/jobs/${encodeURIComponent(jobId)}/logs?cursor=${cursor}`),
  reassignQueueJob: (jobId: string, body: Record<string, any>) =>
    requestJson<any>(`/api/queue/jobs/${encodeURIComponent(jobId)}`, {
      method: "PATCH",
      body: JSON.stringify(body)
    }),
  cancelQueueJob: (jobId: string, force = false) =>
    requestJson<any>(`/api/queue/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
      body: JSON.stringify({ force })
    }),
  resumeQueueJob: (jobId: string, body: { provider_id?: string; limits?: Record<string, any> } = {}) =>
    requestJson<any>(`/api/queue/jobs/${encodeURIComponent(jobId)}/resume`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  listQueueProviders: () => requestJson<any>("/api/queue/providers"),
  listProviderHardware: (providerId: string) =>
    requestJson<any>(`/api/queue/providers/${encodeURIComponent(providerId)}/hardware`),
  updateProviderLimit: (providerId: string, max_concurrent: number) =>
    requestJson<any>(`/api/queue/providers/${encodeURIComponent(providerId)}`, {
      method: "PATCH",
      body: JSON.stringify({ max_concurrent })
    }),
  updateProviderConfig: (providerId: string, body: { enabled?: boolean; config?: Record<string, any> }) =>
    requestJson<any>(`/api/queue/providers/${encodeURIComponent(providerId)}/config`, {
      method: "PUT",
      body: JSON.stringify(body)
    }),
  setProviderCredentials: (providerId: string, credentials: Record<string, string>) =>
    requestJson<any>(`/api/queue/providers/${encodeURIComponent(providerId)}/credentials`, {
      method: "POST",
      body: JSON.stringify({ credentials })
    }),
  deleteProviderCredentials: (providerId: string) =>
    requestJson<any>(`/api/queue/providers/${encodeURIComponent(providerId)}/credentials`, {
      method: "DELETE"
    }),
  testProvider: (providerId: string) =>
    requestJson<any>(`/api/queue/providers/${encodeURIComponent(providerId)}/test`, {
      method: "POST"
    }),

  // Vast.ai Fleet & Persistent Volumes
  listVastOffers: (params: Record<string, any> = {}) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    }
    return requestJson<any>(`/api/queue/providers/vast_ai/offers${qs.toString() ? `?${qs.toString()}` : ""}`);
  },
  listVastInstances: () => requestJson<any>("/api/queue/providers/vast_ai/instances"),
  createVastInstance: (body: Record<string, any>) =>
    requestJson<any>("/api/queue/providers/vast_ai/instances", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  controlVastInstance: (instanceId: number, action: "stop" | "start" | "destroy") =>
    requestJson<any>(`/api/queue/providers/vast_ai/instances/${instanceId}/${action}`, {
      method: "POST"
    }),
  listVastVolumes: () => requestJson<any>("/api/queue/providers/vast_ai/volumes"),
  createVastVolume: (body: { size_gb: number; name?: string; offer_id?: number }) =>
    requestJson<any>("/api/queue/providers/vast_ai/volumes", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  deleteVastVolume: (volumeId: number) =>
    requestJson<any>(`/api/queue/providers/vast_ai/volumes/${volumeId}`, {
      method: "DELETE"
    }),
  getVastSshKeys: () => requestJson<any>("/api/queue/providers/vast_ai/ssh-keys"),
  manageVastSshKey: (body: { action: "generate" | "sync" | "save"; private_key_path?: string; public_key?: string }) =>
    requestJson<any>("/api/queue/providers/vast_ai/ssh-keys", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  vastAutoConnect: (body: { api_key?: string; ssh_key_path?: string; sync_ssh?: boolean; import_instances?: boolean }) =>
    requestJson<any>("/api/queue/providers/vast_ai/auto-connect", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  pruneQueueJobs: (states: string[] = ["CANCELLED", "FAILED"], all_projects = false) =>
    requestJson<any>("/api/queue/jobs/prune", {
      method: "POST",
      body: JSON.stringify({ states, all_projects })
    }),
  deleteQueueJob: (jobId: string) =>
    requestJson<any>(`/api/queue/jobs/${encodeURIComponent(jobId)}`, {
      method: "DELETE"
    }),
  getFleetSummary: () => requestJson<any>("/api/queue/fleet-summary"),

  // Storage Targets & Orphans
  listQueueStorage: () => requestJson<any>("/api/queue/storage"),
  upsertQueueStorage: (body: {
    id: string;
    kind: "hf_hub" | "s3_compatible" | "gdrive";
    uri: string;
    config?: Record<string, any>;
    credentials?: Record<string, string>;
  }) =>
    requestJson<any>("/api/queue/storage", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  deleteQueueStorage: (storageId: string) =>
    requestJson<any>(`/api/queue/storage/${encodeURIComponent(storageId)}`, {
      method: "DELETE"
    }),
  testQueueStorage: (storageId: string) =>
    requestJson<any>(`/api/queue/storage/${encodeURIComponent(storageId)}/test`, {
      method: "POST"
    }),
  pruneJobs: (statuses: string[] = ["failed", "cancelled"]) =>
    requestJson<{ removed: number }>("/api/jobs/prune", {
      method: "POST",
      body: JSON.stringify({ statuses })
    }),
  getHybridStatus: () => requestJson<any>("/api/hybrid/status"),
  saveHybridPlan: (plan: { stack: "xla" | "jax"; provider: "gs" | "hf" | "sb"; location: string; hours: number }) =>
    requestJson<any>("/api/hybrid/plan", {
      method: "PUT",
      body: JSON.stringify(plan)
    }),
  listHybridJobs: () => requestJson<any>("/api/hybrid/jobs"),
  launchHybridJob: (body: {
    step: "tokenizer" | "prepare" | "train" | "cloud_upload";
    corpus_root?: string;
    out_dir?: string;
    tokenizer_path?: string;
    data_dir?: string;
    run_dir?: string;
    phase?: "smoke" | "bulk" | "cooldown";
    smoke?: boolean;
    device?: string;
    budget?: number;
    resume?: boolean;
  }) =>
    requestJson<any>("/api/hybrid/jobs/launch", {
      method: "POST",
      body: JSON.stringify(body)
    }),
  cancelHybridJob: (jobId: string, force = false) =>
    requestJson<any>(`/api/hybrid/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
      body: JSON.stringify({ force })
    }),
  listOrphans: () => requestJson<any>("/api/queue/orphans"),
  sweepOrphans: (provider_id?: string) =>
    requestJson<any>("/api/queue/orphans/sweep", {
      method: "POST",
      body: JSON.stringify({ provider_id: provider_id || null })
    })
};
