import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  Copy,
  Eye,
  EyeOff,
  KeyRound,
  Laptop,
  Loader2,
  Network,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Server,
  ShieldCheck,
  Square,
  Trash2,
  WifiOff,
  X
} from "lucide-react";
import {
  api,
  LOCAL_NODE_ID,
  type ClusterTaskInput,
  type ServerHealthSnapshot,
  type ServerNodeSummary
} from "../api/client";
import { fitWs, type WsStatusSnapshot } from "../api/ws";
import { useConfigStore } from "../stores/useConfigStore";
import { useServerStore } from "../stores/useServerStore";
import { useUiStore } from "../stores/useUiStore";
import { formatBytes } from "../utils/format";

type ModalTab = "servers" | "form" | "cluster";
type TransportOption = "ssh_tunnel" | "https" | "custom";
type ClusterAction = "train" | "sft" | "dpo" | "prepare" | "probe" | "export_hf" | "export_model_card";

interface NodeFormState {
  editingId: string | null;
  name: string;
  url: string;
  transport: TransportOption;
  token: string;
  clearExistingToken: boolean;
  persistToken: boolean;
  tlsVerify: boolean;
  caBundle: string;
  sshHint: string;
}

const EMPTY_FORM: NodeFormState = {
  editingId: null,
  name: "",
  url: "",
  transport: "ssh_tunnel",
  token: "",
  clearExistingToken: false,
  persistToken: false,
  tlsVerify: true,
  caBundle: "",
  sshHint: ""
};

function transportLabel(transport: string | undefined): string {
  switch (transport) {
    case "local":
      return "Local process";
    case "ssh_tunnel":
      return "SSH tunnel";
    case "https":
      return "HTTPS";
    case "http_local":
      return "Local HTTP";
    default:
      return "Custom URL";
  }
}

function summarizeHardware(health: ServerHealthSnapshot | null | undefined): string {
  if (!health || health.status !== "online") return "";
  const hw = health.hardware;
  if (hw?.available && hw?.name) {
    const cleanName = String(hw.name).replace("NVIDIA GeForce ", "");
    if (hw.total_bytes) {
      const usedGb = (Number(hw.used_bytes || 0) / 1024 ** 3).toFixed(1);
      const totalGb = (Number(hw.total_bytes) / 1024 ** 3).toFixed(1);
      return `${cleanName} (${usedGb}/${totalGb} GB)`;
    }
    return cleanName;
  }
  if (health.cpu_count) {
    return `CPU (${health.cpu_count} threads)`;
  }
  return hw?.device || "CPU";
}

function inspectDraftUrlWarning(rawUrl: string): { error: string | null; warning: string | null } {
  const trimmed = rawUrl.trim();
  if (!trimmed) return { error: null, warning: null };
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return { error: "URL must start with http:// or https://.", warning: null };
    }
    if (parsed.username || parsed.password) {
      return { error: "Remove credentials from the URL and enter the bearer token below.", warning: null };
    }
    if (parsed.search || parsed.hash) {
      return { error: "Remove query parameters and fragments from the URL.", warning: null };
    }
    const host = parsed.hostname.toLowerCase();
    const isLoopback = host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
    if (parsed.protocol === "http:" && !isLoopback) {
      return { error: "For remote nodes use HTTPS or a loopback SSH tunnel.", warning: null };
    }
    return { error: null, warning: null };
  } catch {
    return { error: "Enter a full URL such as http://127.0.0.1:8421 or https://gpu.example.com:8420.", warning: null };
  }
}

export function ServerSelector() {
  const {
    initialized,
    serverMode,
    localMeta,
    nodes,
    activeNodeId,
    authRequired,
    authenticated,
    switching,
    switchError,
    testingNodeId,
    clusterOverview,
    loadingCluster,
    dispatching,
    lastDispatch,
    init,
    refreshNodes,
    signInWithToken,
    addNode,
    updateNode,
    deleteNode,
    testNode,
    switchNode,
    refreshCluster,
    dispatchJobs,
    cancelClusterJob,
    clearSwitchError
  } = useServerStore();
  const dirtyConfig = useConfigStore((s) => s.dirty);
  const highlightServer = useUiStore(s=>s.workspace==="guide"&&s.guideTopic==="server");
  const showToast = useUiStore((s) => s.showToast);

  const [popoverOpen, setPopoverOpen] = useState(false);
  const [modalOpen, setModalOpen] = useState(false);
  const [modalTab, setModalTab] = useState<ModalTab>("servers");
  const [pendingSwitchId, setPendingSwitchId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const [wsStatus, setWsStatus] = useState<WsStatusSnapshot>(() => fitWs.getStatus());

  // Direct-server login state (when UI is served directly from an authenticated headless server)
  const [directToken, setDirectToken] = useState("");
  const [signingIn, setSigningIn] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  // Add/Edit form state
  const [form, setForm] = useState<NodeFormState>(EMPTY_FORM);
  const [showToken, setShowToken] = useState(false);
  const [showTlsAdvanced, setShowTlsAdvanced] = useState(false);
  const [savingForm, setSavingForm] = useState(false);
  const [testingDraft, setTestingDraft] = useState(false);
  const [draftHealth, setDraftHealth] = useState<ServerHealthSnapshot | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  // Cluster dispatcher state
  const [selectedClusterNodes, setSelectedClusterNodes] = useState<Record<string, boolean>>({});
  const [nodeProjectChoice, setNodeProjectChoice] = useState<Record<string, string>>({});
  const [chatTrain,setChatTrain] = useState("");
  const [chatValidation,setChatValidation] = useState("");
  const [clusterAction, setClusterAction] = useState<ClusterAction>("train");
  const [runPrefix, setRunPrefix] = useState("cluster_run");
  const [maxSteps, setMaxSteps] = useState("10");
  const [dataMode, setDataMode] = useState<"auto" | "packed" | "streaming_parquet">("auto");
  const [prepareUntil, setPrepareUntil] = useState<"clean" | "tokenizer" | "pack">("pack");
  const [cancellingKey, setCancellingKey] = useState<string | null>(null);

  const popoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!initialized) {
      init();
    }
    const unsubWs = fitWs.subscribeStatus((snap) => setWsStatus(snap));
    return () => {
      unsubWs();
    };
  }, [initialized, init]);

  useEffect(() => {
    if (!popoverOpen) return;
    const onMouseDown = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setPopoverOpen(false);
        setPendingSwitchId(null);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPopoverOpen(false);
        setPendingSwitchId(null);
      }
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [popoverOpen]);

  useEffect(() => {
    if (!modalOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModalOpen(false);
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [modalOpen]);

  useEffect(() => {
    if (modalOpen && (modalTab === "servers" || modalTab === "cluster")) {
      refreshCluster();
    }
  }, [modalOpen, modalTab, refreshCluster]);

  // Seed per-node project choices when cluster overview updates
  useEffect(() => {
    if (!clusterOverview) return;
    setNodeProjectChoice((prev) => {
      const next = { ...prev };
      for (const node of clusterOverview.nodes) {
        const nid = node.node_id || "";
        if (!nid) continue;
        const projects = node.projects || [];
        const existingValid = next[nid] && projects.some((p) => p.path === next[nid]);
        if (!existingValid) {
          next[nid] = node.active_project || projects[0]?.path || "";
        }
      }
      return next;
    });
  }, [clusterOverview]);

  const activeNode = useMemo(
    () => (activeNodeId === LOCAL_NODE_ID ? null : nodes.find((n) => n.id === activeNodeId) || null),
    [activeNodeId, nodes]
  );
  const isRemote = activeNodeId !== LOCAL_NODE_ID;
  const activeLabel = isRemote ? activeNode?.name || activeNodeId : localMeta.name || "Local";

  const statusDotClass = useMemo(() => {
    if (authRequired && !authenticated) return "bg-amber-400";
    if (switching) return "bg-amber-400";
    if (switchError || wsStatus.status === "error") return "bg-rose-400";
    if (isRemote) {
      return wsStatus.status === "connected" ? "bg-cyan-400" : "bg-amber-400";
    }
    return "bg-emerald-400";
  }, [authRequired, authenticated, switching, switchError, wsStatus.status, isRemote]);

  const requestSwitch = async (targetId: string) => {
    if (targetId === activeNodeId && !switchError) {
      setPopoverOpen(false);
      return;
    }
    if (dirtyConfig && pendingSwitchId !== targetId) {
      setPendingSwitchId(targetId);
      return;
    }
    setPendingSwitchId(null);
    setPopoverOpen(false);
    await switchNode(targetId);
  };

  const openModal = (tab: ModalTab = "servers") => {
    setPopoverOpen(false);
    setPendingSwitchId(null);
    setModalTab(tab);
    setModalOpen(true);
    refreshNodes();
  };

  const startCreateForm = () => {
    setProvision(false);setSshHost("");setSshPort(22);
    setForm(EMPTY_FORM);
    setShowToken(false);
    setShowTlsAdvanced(false);
    setDraftHealth(null);
    setFormError(null);
    setModalTab("form");
  };

  useEffect(()=>{
    function openServerSetup(event:Event){
      startCreateForm();openModal("form");
      if(event instanceof CustomEvent&&event.detail?.host){
        setSshHost("root@"+event.detail.host);setSshPort(event.detail.port);
        setForm({...EMPTY_FORM,name:"Vast "+event.detail.id});
      }
    }
    window.addEventListener("fit:add-server",openServerSetup);
    return ()=>window.removeEventListener("fit:add-server",openServerSetup);
  },[]);
  const startEditForm = (node: ServerNodeSummary) => {
    const hint=node.ssh_hint?.match(/^([\w.@-]+):(\d+)$/);
    setProvision(false);setSshHost(hint?.[1]||"");setSshPort(Number(hint?.[2]||22));
    setForm({
      editingId: node.id,
      name: node.name,
      url: node.url,
      transport: node.transport === "https" ? "https" : node.transport === "ssh_tunnel" ? "ssh_tunnel" : "custom",
      token: "",
      clearExistingToken: false,
      persistToken: node.persist_token,
      tlsVerify: node.tls_verify,
      caBundle: node.ca_bundle || "",
      sshHint: node.ssh_hint || ""
    });
    setShowToken(false);
    setShowTlsAdvanced(!node.tls_verify || Boolean(node.ca_bundle));
    setDraftHealth(node.last_health || null);
    setFormError(null);
    setModalTab("form");
  };

  const urlCheck = useMemo(() => inspectDraftUrlWarning(form.url), [form.url]);

  const handleTestDraft = async () => {
    setFormError(null);
    if (urlCheck.error) {
      setFormError(urlCheck.error);
      return;
    }
    setTestingDraft(true);
    setDraftHealth(null);
    try {
      let res: ServerHealthSnapshot;
      if (form.editingId && !form.token.trim() && !form.clearExistingToken && form.url.trim() === nodes.find((n) => n.id === form.editingId)?.url) {
        res = await testNode(form.editingId);
      } else {
        res = await api.testServerDraft({
          url: form.url.trim(),
          token: form.token.trim() || null,
          tls_verify: form.tlsVerify,
          ca_bundle: form.caBundle.trim() || null,
          transport: form.transport,
          name: form.name.trim() || undefined
        });
      }
      setDraftHealth(res);
    } catch (err: any) {
      setFormError(err?.message || "Connection test failed.");
    } finally {
      setTestingDraft(false);
    }
  };

  const [sshHost,setSshHost]=useState("");
  const [sshPort,setSshPort]=useState(22);
  const [provision,setProvision]=useState(false);
  const [sshBusy,setSshBusy]=useState(false);
  async function connectSSH(){
    setSshBusy(true);setFormError(null);
    try{
      const r=await fetch("/api/server/local/ssh",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({destination:sshHost.trim(),name:form.name.trim()||sshHost.trim(),port:sshPort,install:provision})});
      const data=await r.json();
      if(!r.ok) throw Error(typeof data.detail==="string"?data.detail:"Check SSH destination and port.");
      await refreshNodes(); setModalTab("servers");
    }catch(e){setFormError(String(e))}finally{setSshBusy(false)}
  }

  const handleSaveForm = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    if (!form.name.trim()) {
      setFormError("Enter a name for this server.");
      return;
    }
    if (urlCheck.error) {
      setFormError(urlCheck.error);
      return;
    }
    setSavingForm(true);
    try {
      if (form.editingId) {
        const patch: Record<string, any> = {
          name: form.name.trim(),
          url: form.url.trim(),
          transport: form.transport,
          persist_token: form.persistToken,
          tls_verify: form.tlsVerify,
          ca_bundle: form.caBundle.trim() || null,
          ssh_hint: form.sshHint.trim() || null
        };
        if (form.clearExistingToken) {
          patch.token = "";
        } else if (form.token.trim()) {
          patch.token = form.token.trim();
        }
        const saved = await updateNode(form.editingId, patch);
        showToast("success", `Updated server "${saved.name}".`);
      } else {
        const created = await addNode({
          name: form.name.trim(),
          url: form.url.trim(),
          token: form.token.trim() || null,
          persist_token: form.persistToken,
          transport: form.transport,
          tls_verify: form.tlsVerify,
          ca_bundle: form.caBundle.trim() || null,
          ssh_hint: form.sshHint.trim() || null
        });
        showToast("success", `Added server "${created.name}".`);
      }
      setForm(EMPTY_FORM);
      setDraftHealth(null);
      setModalTab("servers");
      await refreshCluster();
    } catch (err: any) {
      setFormError(err?.message || "Failed to save server.");
    } finally {
      setSavingForm(false);
    }
  };

  const handleDirectSignIn = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!directToken.trim()) return;
    setSigningIn(true);
    setAuthError(null);
    try {
      await signInWithToken(directToken.trim());
      setDirectToken("");
      setPopoverOpen(false);
    } catch (err: any) {
      setAuthError(err?.message || "Invalid bearer token.");
    } finally {
      setSigningIn(false);
    }
  };

  const onlineClusterNodes = useMemo(
    () => (clusterOverview?.nodes || []).filter((n) => n.status === "online" && n.node_id),
    [clusterOverview]
  );

  const selectedNodeIds = useMemo(
    () =>
      onlineClusterNodes
        .map((n) => n.node_id as string)
        .filter((id) => Boolean(selectedClusterNodes[id])),
    [onlineClusterNodes, selectedClusterNodes]
  );

  const handleDispatchCluster = async () => {
    if (!selectedNodeIds.length) {
      showToast("error", "Select at least one online node before dispatching.");
      return;
    }
    if ((clusterAction === "sft" || clusterAction === "dpo") && !chatTrain.trim()) {
      showToast("error","Choose a training file available on each selected node.");
      return;
    }
    const tasks: ClusterTaskInput[] = selectedNodeIds.map((nid, idx) => {
      const proj = nodeProjectChoice[nid] || null;
      let params: Record<string, any> = {};
      if (clusterAction === "sft" || clusterAction === "dpo") {
        params = {
          dataset_path: chatTrain.trim(),
          validation_path: chatValidation.trim() || null,
          max_steps: Number(maxSteps) || null,
          run_name: (runPrefix.trim() || clusterAction) + "_" + (idx+1)
        };
      } else if (clusterAction === "train") {
        const parsedSteps = maxSteps.trim() ? Number(maxSteps) : null;
        params = {
          run_name: `${runPrefix.trim() || "cluster_run"}_${idx + 1}`,
          max_steps: parsedSteps && Number.isFinite(parsedSteps) ? Math.max(1, Math.floor(parsedSteps)) : null,
          data_mode: dataMode
        };
      } else if (clusterAction === "prepare") {
        params = { until: prepareUntil, workers: 1 };
      } else if (clusterAction === "probe") {
        params = { async_job: true };
      } else {
        params = { async_job: true };
      }
      return {
        node_id: nid,
        action: clusterAction,
        project_path: proj,
        params
      };
    });

    try {
      const res = await dispatchJobs(tasks);
      if (res.failed === 0) {
        showToast("success", `Dispatched ${res.succeeded} job(s) across ${res.total} node(s).`);
      } else {
        showToast("info", `Dispatched ${res.succeeded}/${res.total} job(s); ${res.failed} failed.`);
      }
    } catch (err: any) {
      showToast("error", err?.message || "Cluster dispatch failed.");
    }
  };

  const handleCopy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      showToast("info", "Copied command to clipboard.");
    } catch {
      showToast("error", "Unable to copy to clipboard.");
    }
  };

  const modalPortal =
    modalOpen && typeof document !== "undefined"
      ? createPortal(
          <div
            className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
            onClick={() => setModalOpen(false)}
          >
            <div
              role="dialog"
              aria-modal="true"
              aria-label="Compute servers and job cluster"
              className="w-full max-w-4xl max-h-[86vh] flex flex-col rounded-lg border border-fit-border bg-fit-surface text-fit-text shadow-2xl overflow-hidden"
              onClick={(e) => e.stopPropagation()}
            >
              {/* Modal header */}
              <div className="flex items-center justify-between gap-3 px-5 py-3.5 border-b border-fit-border bg-fit-canvas/60">
                <div className="flex items-center gap-2.5 min-w-0">
                  <Network className="h-4 w-4 text-cyan-400 shrink-0" />
                  <h2 className="text-sm font-semibold text-white truncate">
                    Compute servers and job cluster
                  </h2>
                </div>
                <div className="flex items-center gap-3 shrink-0">
                  <div className="hidden sm:flex items-center gap-1.5 text-xs text-slate-400">
                    <span className={`h-2 w-2 rounded-full ${statusDotClass}`} />
                    <span>
                      Active: <strong className="text-slate-100 font-medium">{activeLabel}</strong>
                    </span>
                  </div>
                  {isRemote && (
                    <button
                      type="button"
                      onClick={() => requestSwitch(LOCAL_NODE_ID)}
                      className="h-7 px-2.5 rounded border border-fit-border bg-fit-canvas hover:border-cyan-400 text-xs text-slate-200 transition-colors"
                    >
                      Switch to Local
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setModalOpen(false)}
                    aria-label="Close server manager"
                    className="h-7 w-7 rounded flex items-center justify-center text-slate-400 hover:text-white hover:bg-fit-elevated transition-colors"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              </div>

              {/* Connected segmented navigation tabs */}
              <div className="px-5 pt-3 pb-0 border-b border-fit-border flex items-center justify-between gap-3">
                <div role="tablist" className="inline-flex items-center gap-1">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={modalTab === "servers"}
                    onClick={() => setModalTab("servers")}
                    className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
                      modalTab === "servers"
                        ? "border-cyan-400 text-white"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Servers ({nodes.length + 1})
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={modalTab === "form"}
                    onClick={() => {
                      if (modalTab !== "form") startCreateForm();
                    }}
                    className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
                      modalTab === "form"
                        ? "border-cyan-400 text-white"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {form.editingId ? "Edit server" : "Add server"}
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={modalTab === "cluster"}
                    onClick={() => setModalTab("cluster")}
                    className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
                      modalTab === "cluster"
                        ? "border-cyan-400 text-white"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Job cluster
                  </button>
                </div>

                {(modalTab === "servers" || modalTab === "cluster") && (
                  <button
                    type="button"
                    disabled={loadingCluster}
                    onClick={() => refreshCluster()}
                    className="mb-1.5 h-7 px-2.5 rounded border border-fit-border bg-fit-canvas hover:border-slate-500 text-xs text-slate-300 flex items-center gap-1.5 transition-colors disabled:opacity-50"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${loadingCluster ? "animate-spin" : ""}`} />
                    Refresh health
                  </button>
                )}
              </div>

              {/* Error banner if active remote connection failed */}
              {switchError && (
                <div className="mx-5 mt-3 px-3.5 py-2.5 rounded border border-rose-500/40 bg-rose-950/40 text-xs text-rose-200 flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2 min-w-0">
                    <WifiOff className="h-4 w-4 text-rose-400 shrink-0" />
                    <span className="truncate">{switchError}</span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => requestSwitch(LOCAL_NODE_ID)}
                      className="px-2.5 py-1 rounded bg-rose-500/25 hover:bg-rose-500/40 text-rose-100 transition-colors"
                    >
                      Switch back to Local
                    </button>
                    <button
                      type="button"
                      onClick={clearSwitchError}
                      className="text-rose-300 hover:text-white"
                      aria-label="Dismiss error"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              )}

              {/* Tab body */}
              <div className="flex-1 overflow-y-auto fit-scroll p-5">
                {modalTab === "servers" && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-xs text-slate-400 max-w-[65ch] leading-relaxed">
                        Switch between this local workstation and trusted headless FIT servers. Remote
                        requests proxy through your local FIT server with bearer authentication; tokens
                        are never stored in browser localStorage or URLs.
                      </p>
                      <button
                        type="button"
                        onClick={startCreateForm}
                        className="h-8 px-3 rounded bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-semibold flex items-center gap-1.5 transition-colors shrink-0"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        Add FIT server
                      </button>
                    </div>

                    <div className="divide-y divide-fit-border border-y border-fit-border">
                      {/* Local built-in server row */}
                      {(() => {
                        const localHealth = clusterOverview?.nodes.find((n) => n.node_id === LOCAL_NODE_ID);
                        const isSelected = activeNodeId === LOCAL_NODE_ID;
                        return (
                          <div className="py-3.5 flex flex-wrap items-center justify-between gap-3">
                            <div className="min-w-0 space-y-1">
                              <div className="flex items-center gap-2">
                                <span className="h-2 w-2 rounded-full bg-emerald-400 shrink-0" />
                                <Laptop className="h-3.5 w-3.5 text-slate-300 shrink-0" />
                                <span className="text-sm font-medium text-white">
                                  {localMeta.name || "Local"}
                                </span>
                                <span className="text-xs text-slate-400">This machine</span>
                              </div>
                              <div className="text-xs text-slate-400 tabular-nums flex flex-wrap items-center gap-x-3 gap-y-0.5 pl-4">
                                <span>{summarizeHardware(localHealth) || "Local control plane"}</span>
                                {localHealth?.disk && (
                                  <span>{formatBytes(localHealth.disk.free_bytes)} disk free</span>
                                )}
                                {localHealth?.projects_count !== undefined && (
                                  <span>{localHealth.projects_count} projects</span>
                                )}
                                {localHealth?.active_jobs_count !== undefined && (
                                  <span>{localHealth.active_jobs_count} active jobs</span>
                                )}
                              </div>
                            </div>

                            <div className="flex items-center gap-2 shrink-0">
                              {isSelected ? (
                                <span className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-emerald-300">
                                  <Check className="h-3.5 w-3.5" />
                                  Connected
                                </span>
                              ) : (
                                <button
                                  type="button"
                                  disabled={switching}
                                  onClick={() => requestSwitch(LOCAL_NODE_ID)}
                                  className="h-7 px-3 rounded border border-cyan-500/50 bg-cyan-500/15 hover:bg-cyan-500/25 text-xs font-medium text-cyan-200 transition-colors"
                                >
                                  Switch
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })()}

                      {/* Registered remote FIT servers */}
                      {nodes.length === 0 ? (
                        <div className="py-8 text-center space-y-2">
                          <p className="text-xs text-slate-400">
                            No remote FIT servers configured yet. Start a headless server on a GPU
                            machine with{" "}
                            <code className="font-mono text-cyan-300">
                              python -m fit.server.headless
                            </code>{" "}
                            and forward its port over SSH.
                          </p>
                        </div>
                      ) : (
                        nodes.map((node) => {
                          const health =
                            clusterOverview?.nodes.find((o) => o.node_id === node.id) || node.last_health;
                          const isSelected = activeNodeId === node.id;
                          const isTesting = testingNodeId === node.id;
                          const dotColor =
                            health?.status === "online"
                              ? "bg-emerald-400"
                              : health?.status === "auth_error"
                              ? "bg-amber-400"
                              : health?.status === "offline" || health?.status === "tls_error"
                              ? "bg-rose-400"
                              : "bg-slate-500";
                          return (
                            <div key={node.id} className="py-3.5 space-y-2">
                              <div className="flex flex-wrap items-start justify-between gap-3">
                                <div className="min-w-0 space-y-1">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className={`h-2 w-2 rounded-full shrink-0 ${dotColor}`} />
                                    <Server className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                                    <span className="text-sm font-medium text-white">{node.name}</span>
                                    <span className="font-mono text-xs text-slate-400 truncate max-w-[260px]">
                                      {node.url}
                                    </span>
                                    <span className="text-xs text-slate-500">
                                      {transportLabel(node.transport)}
                                    </span>
                                  </div>

                                  <div className="text-xs text-slate-400 tabular-nums flex flex-wrap items-center gap-x-3 gap-y-0.5 pl-4">
                                    <span>
                                      {node.has_token
                                        ? node.persist_token
                                          ? `Token saved (${node.token_fingerprint})`
                                          : `Session token (${node.token_fingerprint})`
                                        : "No bearer token"}
                                    </span>
                                    {health?.status === "online" && (
                                      <>
                                        <span className="text-slate-200">{summarizeHardware(health)}</span>
                                        {health.disk && <span>{formatBytes(health.disk.free_bytes)} free</span>}
                                        {health.projects_count !== undefined && (
                                          <span>{health.projects_count} projects</span>
                                        )}
                                        {health.active_jobs_count !== undefined && (
                                          <span>{health.active_jobs_count} active jobs</span>
                                        )}
                                        {health.latency_ms !== undefined && health.latency_ms !== null && (
                                          <span className="text-emerald-300">{health.latency_ms.toFixed(0)} ms</span>
                                        )}
                                      </>
                                    )}
                                    {health && health.status !== "online" && (
                                      <span className="text-rose-300">
                                        {health.status === "auth_error" ? "Authentication failed" : "Unreachable"}
                                        {health.error ? `: ${health.error}` : ""}
                                      </span>
                                    )}
                                  </div>

                                  {node.security_warning && (
                                    <div className="pl-4 flex items-center gap-1.5 text-xs text-amber-300">
                                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                                      <span>{node.security_warning}</span>
                                    </div>
                                  )}

                                  {node.ssh_hint && (
                                    <div className="pl-4 flex items-center gap-2 text-xs text-slate-400">
                                      <code className="font-mono text-slate-300 truncate max-w-[440px]">
                                        {node.ssh_hint}
                                      </code>
                                      <button
                                        type="button"
                                        onClick={() => handleCopy(node.ssh_hint || "")}
                                        className="text-slate-400 hover:text-cyan-300 transition-colors"
                                        title="Copy SSH tunnel command"
                                      >
                                        <Copy className="h-3.5 w-3.5" />
                                      </button>
                                    </div>
                                  )}
                                </div>

                                <div className="flex items-center gap-1.5 shrink-0">
                                  {isSelected ? (
                                    <span className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-cyan-300">
                                      <Check className="h-3.5 w-3.5" />
                                      Connected
                                    </span>
                                  ) : (
                                    <button
                                      type="button"
                                      disabled={switching}
                                      onClick={() => requestSwitch(node.id)}
                                      className="h-7 px-3 rounded border border-cyan-500/50 bg-cyan-500/15 hover:bg-cyan-500/25 text-xs font-medium text-cyan-200 transition-colors"
                                    >
                                      Switch
                                    </button>
                                  )}

                                  <button
                                    type="button"
                                    disabled={isTesting}
                                    onClick={async () => {
                                      try {
                                        const res = await testNode(node.id);
                                        if (res.ok) {
                                          showToast(
                                            "success",
                                            `${node.name} online (${res.latency_ms?.toFixed(0) ?? "?"} ms).`
                                          );
                                        } else {
                                          showToast("error", res.error || `${node.name} check failed.`);
                                        }
                                      } catch (err: any) {
                                        showToast("error", err?.message || "Connection test failed.");
                                      }
                                    }}
                                    className="h-7 px-2.5 rounded border border-fit-border bg-fit-canvas hover:border-slate-500 text-xs text-slate-300 flex items-center gap-1 transition-colors"
                                  >
                                    {isTesting ? (
                                      <Loader2 className="h-3 w-3 animate-spin" />
                                    ) : (
                                      <RefreshCw className="h-3 w-3" />
                                    )}
                                    Test
                                  </button>

                                  <button
                                    type="button"
                                    onClick={() => startEditForm(node)}
                                    title="Edit server"
                                    className="h-7 w-7 rounded border border-fit-border bg-fit-canvas hover:border-slate-500 text-slate-300 flex items-center justify-center transition-colors"
                                  >
                                    <Pencil className="h-3.5 w-3.5" />
                                  </button>

                                  {confirmDeleteId === node.id ? (
                                    <div className="flex items-center gap-1">
                                      <button
                                        type="button"
                                        onClick={async () => {
                                          await deleteNode(node.id);
                                          setConfirmDeleteId(null);
                                          showToast("info", `Removed server "${node.name}".`);
                                        }}
                                        className="h-7 px-2 rounded bg-rose-500/30 hover:bg-rose-500/50 text-xs text-rose-100 transition-colors"
                                      >
                                        Confirm
                                      </button>
                                      <button
                                        type="button"
                                        onClick={() => setConfirmDeleteId(null)}
                                        className="h-7 px-1.5 text-xs text-slate-400 hover:text-white"
                                      >
                                        Cancel
                                      </button>
                                    </div>
                                  ) : (
                                    <button
                                      type="button"
                                      onClick={() => setConfirmDeleteId(node.id)}
                                      title="Remove server"
                                      className="h-7 w-7 rounded border border-fit-border bg-fit-canvas hover:border-rose-500/50 text-slate-400 hover:text-rose-400 flex items-center justify-center transition-colors"
                                    >
                                      <Trash2 className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                </div>
                              </div>
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                )}

                {modalTab === "form" && (
                  <form onSubmit={handleSaveForm} className="space-y-4 max-w-2xl">
                    <div className="space-y-1">
                      <h3 className="text-sm font-semibold text-white">
                        {form.editingId ? "Edit remote FIT server" : "Connect a remote FIT server"}
                      </h3>
                      <p className="text-xs text-slate-400 leading-relaxed">
                        FIT exposes privileged filesystem and worker APIs. Connect only to servers you own,
                        preferably over an SSH local port forward or authenticated HTTPS.
                      </p>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                      <label className="block space-y-1 text-xs">
                        <span className="text-slate-300 font-medium">Server name</span>
                        <input
                          required
                          value={form.name}
                          onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
                          placeholder="RTX 5090 Lab"
                          className="w-full h-9 px-3 rounded border border-fit-border bg-fit-canvas text-slate-100 focus:border-cyan-400 focus:outline-none"
                        />
                      </label>

                      <div className="space-y-1 text-xs">
                        <span className="text-slate-300 font-medium block">Transport</span>
                        <div className="grid grid-cols-3 rounded border border-fit-border bg-fit-canvas p-0.5 h-9">
                          {(
                            [
                              ["ssh_tunnel", "SSH tunnel"],
                              ["https", "HTTPS"],
                              ["custom", "Custom"]
                            ] as Array<[TransportOption, string]>
                          ).map(([key, label]) => (
                            <button
                              key={key}
                              type="button"
                              onClick={() => setForm((f) => ({ ...f, transport: key }))}
                              className={`rounded text-xs font-medium transition-colors ${
                                form.transport === key
                                  ? "bg-fit-elevated text-cyan-300"
                                  : "text-slate-400 hover:text-slate-200"
                              }`}
                            >
                              {label}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    {serverMode==="local" && form.transport==="ssh_tunnel" && <section className="cs-card space-y-3 text-xs">
                      <h3 className="font-semibold">Automatic SSH setup · Linux</h3>
                      <p className="text-fit-muted">Use a trusted SSH alias or user@host with a verified host key and key-based login. FIT opens its own tunnel. You can skip the manual setup below.</p>
                      <div className="flex gap-2"><label className="flex-1">SSH destination<input className="cs-input" value={sshHost} onChange={e=>setSshHost(e.target.value)} placeholder="trainer@gpu.example.org"/></label>
                      <label>Port<input className="cs-input w-24" type="number" value={sshPort} onChange={e=>setSshPort(Number(e.target.value))}/></label></div>
                      <label className="flex gap-2"><input type="checkbox" checked={provision} onChange={e=>setProvision(e.target.checked)}/>Install FIT if missing under my remote home folder</label>
                      <p className="text-fit-muted">Requires Python 3.11+ and venv. Installation sends FIT code and downloads dependencies, including PyTorch if needed. No projects are copied. Use only on a machine you control.</p>
                      <button type="button" className="cs-btn cs-primary" disabled={!sshHost.trim()||sshBusy} onClick={connectSSH}>{sshBusy?"Setting up…":provision?"Install if needed and connect":"Open SSH connection"}</button>
                      <p className="text-fit-muted">Select the server after setup. After restarting FIT, reconnect with the same server name and destination.</p>
                      {formError&&<p role="alert" className="text-rose-300">{formError}</p>}
                    </section>}
                    <label className="block space-y-1 text-xs">
                      <span className="text-slate-300 font-medium">Server base URL</span>
                      <input
                        required
                        value={form.url}
                        onChange={(e) => setForm((f) => ({ ...f, url: e.target.value, token: "" }))}
                        placeholder={
                          form.transport === "https"
                            ? "https://gpu-box.internal:8420"
                            : "http://127.0.0.1:8421"
                        }
                        className="w-full h-9 px-3 rounded border border-fit-border bg-fit-canvas font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
                      />
                      {form.url&&urlCheck.error && <p className="text-rose-300 pt-0.5">{urlCheck.error}</p>}
                      {urlCheck.warning && (
                        <p className="text-amber-300 pt-0.5 flex items-center gap-1.5">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                          <span>{urlCheck.warning}</span>
                        </p>
                      )}
                    </label>

                    <div className="space-y-1.5 text-xs">
                      <label className="block text-slate-300 font-medium">
                        Bearer token{" "}
                        {form.editingId && (
                          <span className="font-normal text-slate-400">
                            (leave blank to keep existing token)
                          </span>
                        )}
                      </label>
                      <div className="relative">
                        <input
                          type={showToken ? "text" : "password"}
                          autoComplete="off"
                          spellCheck={false}
                          value={form.token}
                          onChange={(e) =>
                            setForm((f) => ({
                              ...f,
                              token: e.target.value,
                              clearExistingToken: false
                            }))
                          }
                          placeholder="Paste FIT headless server bearer token"
                          className="w-full h-9 pl-3 pr-9 rounded border border-fit-border bg-fit-canvas font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
                        />
                        <button
                          type="button"
                          onClick={() => setShowToken((v) => !v)}
                          aria-label={showToken ? "Hide token" : "Show token"}
                          className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200"
                        >
                          {showToken ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                        </button>
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-2 text-slate-400">
                        <label className="inline-flex items-center gap-2 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={form.persistToken}
                            onChange={(e) => setForm((f) => ({ ...f, persistToken: e.target.checked }))}
                            className="accent-cyan-400"
                          />
                          <span>Persist token on local FIT server disk (uncheck for RAM-only session)</span>
                        </label>
                        {form.editingId && (
                          <label className="inline-flex items-center gap-1.5 cursor-pointer text-amber-300">
                            <input
                              type="checkbox"
                              checked={form.clearExistingToken}
                              onChange={(e) =>
                                setForm((f) => ({
                                  ...f,
                                  clearExistingToken: e.target.checked,
                                  token: e.target.checked ? "" : f.token
                                }))
                              }
                              className="accent-amber-400"
                            />
                            <span>Clear saved token</span>
                          </label>
                        )}
                      </div>
                    </div>

                    
                    {form.transport === "ssh_tunnel" && (
                      <label className="block space-y-1 text-xs">
                        <span className="text-slate-300 font-medium">
                          SSH tunnel command note (optional reference only; never store SSH keys here)
                        </span>
                        <input
                          value={form.sshHint}
                          onChange={(e) => setForm((f) => ({ ...f, sshHint: e.target.value }))}
                          placeholder="ssh -N -L 8421:127.0.0.1:8420 user@gpu-server"
                          className="w-full h-9 px-3 rounded border border-fit-border bg-fit-canvas font-mono text-slate-200 focus:border-cyan-400 focus:outline-none"
                        />
                      </label>
                    )}

                    {/* Collapsible TLS options */}
                    <div className="pt-1">
                      <button
                        type="button"
                        onClick={() => setShowTlsAdvanced((v) => !v)}
                        className="text-xs text-slate-400 hover:text-cyan-300 inline-flex items-center gap-1 transition-colors"
                      >
                        <ShieldCheck className="h-3.5 w-3.5" />
                        <span>{showTlsAdvanced ? "Hide TLS options" : "TLS certificate options"}</span>
                      </button>
                      {showTlsAdvanced && (
                        <div className="mt-2.5 pl-3 border-l border-fit-border space-y-2.5 text-xs">
                          <label className="inline-flex items-center gap-2 cursor-pointer text-slate-300">
                            <input
                              type="checkbox"
                              checked={form.tlsVerify}
                              onChange={(e) => setForm((f) => ({ ...f, tlsVerify: e.target.checked }))}
                              className="accent-cyan-400"
                            />
                            <span>Verify TLS server certificate (recommended)</span>
                          </label>
                          <label className="block space-y-1">
                            <span className="text-slate-400">Custom CA bundle PEM path (optional)</span>
                            <input
                              value={form.caBundle}
                              onChange={(e) => setForm((f) => ({ ...f, caBundle: e.target.value }))}
                              placeholder="/path/to/private-ca.pem"
                              className="w-full h-8 px-2.5 rounded border border-fit-border bg-fit-canvas font-mono text-slate-200 focus:border-cyan-400 focus:outline-none"
                            />
                          </label>
                        </div>
                      )}
                    </div>

                    {formError && !(serverMode==="local" && form.transport==="ssh_tunnel") && (
                      <div className="px-3 py-2 rounded border border-rose-500/40 bg-rose-950/40 text-xs text-rose-200">
                        {formError}
                      </div>
                    )}

                    {draftHealth && (
                      <div
                        className={`px-3.5 py-2.5 rounded border text-xs space-y-1 ${
                          draftHealth.ok
                            ? "border-emerald-500/40 bg-emerald-950/30 text-emerald-200"
                            : "border-rose-500/40 bg-rose-950/30 text-rose-200"
                        }`}
                      >
                        <div className="font-medium flex items-center justify-between gap-2">
                          <span>
                            {draftHealth.ok
                              ? `Connected to ${draftHealth.server_name || "FIT server"}`
                              : draftHealth.status === "auth_error"
                              ? "Authentication rejected"
                              : "Connection test failed"}
                          </span>
                          {draftHealth.latency_ms !== undefined && draftHealth.latency_ms !== null && (
                            <span className="tabular-nums font-mono">{draftHealth.latency_ms.toFixed(0)} ms</span>
                          )}
                        </div>
                        {draftHealth.ok ? (
                          <div className="text-slate-300 tabular-nums flex flex-wrap gap-x-3 gap-y-0.5">
                            <span>{summarizeHardware(draftHealth)}</span>
                            {draftHealth.disk && <span>{formatBytes(draftHealth.disk.free_bytes)} free disk</span>}
                            <span>{draftHealth.projects_count ?? 0} projects</span>
                            <span>{draftHealth.active_jobs_count ?? 0} active jobs</span>
                          </div>
                        ) : (
                          <div className="text-rose-200/90">{draftHealth.error}</div>
                        )}
                      </div>
                    )}

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-fit-border">
                      <button
                        type="button"
                        disabled={testingDraft || !form.url.trim()}
                        onClick={handleTestDraft}
                        className="h-8 px-3 rounded border border-fit-border bg-fit-canvas hover:border-cyan-400 text-xs text-slate-200 inline-flex items-center gap-1.5 transition-colors disabled:opacity-40"
                      >
                        {testingDraft ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <RefreshCw className="h-3.5 w-3.5 text-cyan-400" />
                        )}
                        Test connection
                      </button>

                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => setModalTab("servers")}
                          className="h-8 px-3 rounded border border-fit-border bg-fit-canvas text-xs text-slate-300 hover:text-white transition-colors"
                        >
                          Cancel
                        </button>
                        <button
                          type="submit"
                          disabled={savingForm || !form.name.trim() || !form.url.trim() || Boolean(urlCheck.error)}
                          className="h-8 px-4 rounded bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-semibold transition-colors disabled:opacity-40"
                        >
                          {savingForm ? "Saving..." : form.editingId ? "Save changes" : "Save server"}
                        </button>
                      </div>
                    </div>
                  </form>
                )}

                {modalTab === "cluster" && (
                  <div className="space-y-5">
                    <div className="space-y-2">
                      <p className="text-xs text-slate-400 max-w-[70ch] leading-relaxed">
                        Job-level cluster across independent FIT nodes. Dispatch parallel training runs,
                        data preparation, probes, or exports to multiple machines. Each node trains on its
                        own local storage and checkpoints; multi-node gradient synchronization (DDP/FSDP)
                        is not performed.
                      </p>

                      {clusterOverview && (
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1 pb-2 border-b border-fit-border tabular-nums">
                          <div>
                            <div className="text-xs text-slate-400">Online nodes</div>
                            <div className="text-base font-semibold text-white">
                              {clusterOverview.summary.online_nodes} / {clusterOverview.summary.total_nodes}
                            </div>
                          </div>
                          <div>
                            <div className="text-xs text-slate-400">GPUs online</div>
                            <div className="text-base font-semibold text-white">
                              {clusterOverview.summary.gpus_online}
                            </div>
                          </div>
                          <div>
                            <div className="text-xs text-slate-400">Free VRAM</div>
                            <div className="text-base font-semibold text-white">
                              {clusterOverview.summary.total_vram_bytes > 0
                                ? formatBytes(clusterOverview.summary.free_vram_bytes)
                                : "CPU only"}
                            </div>
                          </div>
                          <div>
                            <div className="text-xs text-slate-400">Active jobs</div>
                            <div className="text-base font-semibold text-cyan-300">
                              {clusterOverview.summary.active_jobs}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Multi-node job dispatch section */}
                    <div className="space-y-3">
                      <h3 className="text-sm font-semibold text-white">Dispatch independent jobs</h3>

                      <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs">
                        <label className="space-y-1">
                          <span className="text-slate-400">Action</span>
                          <select
                            value={clusterAction}
                            onChange={(e) => setClusterAction(e.target.value as ClusterAction)}
                            className="w-full h-8 px-2 rounded border border-fit-border bg-fit-canvas text-slate-100"
                          >
                            <option value="train">Base training</option>
                            <option value="sft">Conversation SFT</option>
                            <option value="dpo">Preference DPO</option>
                            <option value="prepare">Data prepare</option>
                            <option value="probe">Pre-flight probe</option>
                            <option value="export_hf">Export HF</option>
                            <option value="export_model_card">Export model card</option>
                          </select>
                        </label>

                        {["train","sft","dpo"].includes(clusterAction) && (
                          <>
                            <label className="space-y-1">
                              <span className="text-slate-400">Run name prefix</span>
                              <input
                                value={runPrefix}
                                onChange={(e) => setRunPrefix(e.target.value)}
                                placeholder="cluster_run"
                                className="w-full h-8 px-2.5 rounded border border-fit-border bg-fit-canvas font-mono text-slate-100"
                              />
                            </label>
                            <label className="space-y-1">
                              <span className="text-slate-400">Max steps (optional)</span>
                              <input
                                type="number"
                                min={1}
                                value={maxSteps}
                                onChange={(e) => setMaxSteps(e.target.value)}
                                className="w-full h-8 px-2.5 rounded border border-fit-border bg-fit-canvas font-mono tabular-nums text-slate-100"
                              />
                            </label>
                            {clusterAction === "train" ? <label className="space-y-1">
                              <span className="text-slate-400">Data mode</span>
                              <select
                                value={dataMode}
                                onChange={(e) => setDataMode(e.target.value as any)}
                                className="w-full h-8 px-2 rounded border border-fit-border bg-fit-canvas text-slate-100"
                              >
                                <option value="auto">Auto</option>
                                <option value="packed">Packed</option>
                                <option value="streaming_parquet">Streaming Parquet</option>
                              </select>
                            </label> : <>
                              <label>Training JSONL<input className="cs-input" value={chatTrain} placeholder="chat/train.jsonl" onChange={e=>setChatTrain(e.target.value)}/></label>
                              <label>Validation JSONL<input className="cs-input" value={chatValidation} placeholder="Optional" onChange={e=>setChatValidation(e.target.value)}/></label>
                              <p className="col-span-full text-slate-300">Each node branches from its latest project checkpoint. Paths are relative to each project or absolute on each node. Use the same training and validation split on every node.</p>
                            </>}
                          </>
                        )}

                        {clusterAction === "prepare" && (
                          <label className="space-y-1">
                            <span className="text-slate-400">Prepare until stage</span>
                            <select
                              value={prepareUntil}
                              onChange={(e) => setPrepareUntil(e.target.value as any)}
                              className="w-full h-8 px-2 rounded border border-fit-border bg-fit-canvas text-slate-100"
                            >
                              <option value="pack">Pack</option>
                              <option value="tokenizer">Tokenizer</option>
                              <option value="clean">Clean</option>
                            </select>
                          </label>
                        )}
                      </div>

                      {/* Target nodes selection table */}
                      <div className="border-y border-fit-border divide-y divide-fit-border">
                        {(clusterOverview?.nodes || []).map((node) => {
                          const nid = node.node_id || "";
                          const isOnline = node.status === "online";
                          const projects = node.projects || [];
                          return (
                            <div
                              key={nid}
                              className="py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs"
                            >
                              <label className="flex items-center gap-2.5 min-w-0 cursor-pointer">
                                <input
                                  type="checkbox"
                                  disabled={!isOnline}
                                  checked={Boolean(selectedClusterNodes[nid])}
                                  onChange={(e) =>
                                    setSelectedClusterNodes((prev) => ({
                                      ...prev,
                                      [nid]: e.target.checked
                                    }))
                                  }
                                  className="accent-cyan-400"
                                />
                                <span
                                  className={`h-2 w-2 rounded-full shrink-0 ${
                                    isOnline ? "bg-emerald-400" : "bg-rose-400"
                                  }`}
                                />
                                <span className="font-medium text-slate-100">{node.name || nid}</span>
                                <span className="text-slate-400 tabular-nums">
                                  {isOnline ? summarizeHardware(node) : node.status}
                                </span>
                              </label>

                              <div className="flex items-center gap-2 shrink-0">
                                {isOnline ? (
                                  <select
                                    aria-label={`Project on ${node.name || nid}`}
                                    value={nodeProjectChoice[nid] || ""}
                                    onChange={(e) =>
                                      setNodeProjectChoice((prev) => ({
                                        ...prev,
                                        [nid]: e.target.value
                                      }))
                                    }
                                    className="h-7 max-w-[220px] rounded border border-fit-border bg-fit-canvas px-2 font-mono text-xs text-slate-200"
                                  >
                                    {projects.length === 0 ? (
                                      <option value="">No project on node</option>
                                    ) : (
                                      projects.map((p) => (
                                        <option key={p.path} value={p.path}>
                                          {p.name}
                                        </option>
                                      ))
                                    )}
                                  </select>
                                ) : (
                                  <span className="text-rose-300">{node.error || "Offline"}</span>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>

                      <div className="flex items-center justify-between gap-3">
                        <span className="text-xs text-slate-400 tabular-nums">
                          {selectedNodeIds.length} node(s) selected
                        </span>
                        <button
                          type="button"
                          disabled={dispatching || selectedNodeIds.length === 0}
                          onClick={handleDispatchCluster}
                          className="h-8 px-4 rounded bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-semibold inline-flex items-center gap-1.5 transition-colors disabled:opacity-40"
                        >
                          {dispatching ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Play className="h-3.5 w-3.5" />
                          )}
                          Dispatch to {selectedNodeIds.length} node(s)
                        </button>
                      </div>

                      {lastDispatch && (
                        <div className="border-t border-fit-border pt-3 space-y-1.5 text-xs">
                          <div className="text-slate-300 font-medium tabular-nums">
                            Last dispatch: {lastDispatch.succeeded}/{lastDispatch.total} succeeded
                          </div>
                          {lastDispatch.results.map((r, i) => (
                            <div
                              key={`${r.node_id}-${i}`}
                              className="flex flex-wrap items-center justify-between gap-2 font-mono text-xs py-1"
                            >
                              <span className={r.ok ? "text-emerald-300" : "text-rose-300"}>
                                {r.node_name}: {r.ok ? `${r.action} started` : r.error || "Failed"}
                              </span>
                              <span className="text-slate-400">
                                {r.job_id ? `job=${r.job_id}` : ""}
                                {r.run_id ? ` run=${r.run_id}` : ""}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Cluster jobs monitor */}
                    <div className="space-y-2 pt-2 border-t border-fit-border">
                      <h3 className="text-sm font-semibold text-white">Jobs across nodes</h3>
                      {!clusterOverview || clusterOverview.jobs.length === 0 ? (
                        <p className="text-xs text-slate-400 py-3">
                          No jobs recorded across online nodes yet.
                        </p>
                      ) : (
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-xs border-collapse">
                            <thead>
                              <tr className="border-b border-fit-border text-slate-400">
                                <th className="py-2 pr-3 font-medium">Node</th>
                                <th className="py-2 pr-3 font-medium">Job</th>
                                <th className="py-2 pr-3 font-medium">Status</th>
                                <th className="py-2 pr-3 font-medium">Progress</th>
                                <th className="py-2 text-right font-medium">Actions</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-fit-border tabular-nums">
                              {clusterOverview.jobs.slice(0, 20).map((job) => {
                                const isActive =
                                  Boolean(job.alive) ||
                                  ["starting", "running", "thermal_paused"].includes(String(job.status));
                                const pct = job.progress?.overall_pct;
                                const key = `${job.node_id}:${job.job_id}`;
                                return (
                                  <tr key={key}>
                                    <td className="py-2 pr-3 text-slate-200 font-medium">
                                      {job.node_name}
                                    </td>
                                    <td className="py-2 pr-3 font-mono text-slate-300">
                                      {job.kind}
                                      {job.run_id ? ` / ${job.run_id}` : ""}
                                    </td>
                                    <td className="py-2 pr-3">
                                      <span
                                        className={
                                          isActive
                                            ? "text-emerald-300"
                                            : job.status === "failed" || job.status === "crashed"
                                            ? "text-rose-300"
                                            : "text-slate-400"
                                        }
                                      >
                                        {job.status}
                                      </span>
                                    </td>
                                    <td className="py-2 pr-3 font-mono text-slate-300">
                                      {pct !== undefined && pct !== null ? `${Number(pct).toFixed(0)}%` : "0%"}
                                    </td>
                                    <td className="py-2 text-right">
                                      <div className="inline-flex items-center gap-2">
                                        {isActive && (
                                          <button
                                            type="button"
                                            disabled={cancellingKey === key}
                                            onClick={async () => {
                                              setCancellingKey(key);
                                              try {
                                                await cancelClusterJob(job.node_id, job.job_id, {
                                                  project_path: job.project_dir || null
                                                });
                                                showToast("info", `Cancel requested for ${job.job_id}.`);
                                              } catch (err: any) {
                                                showToast("error", err?.message || "Failed to cancel job.");
                                              } finally {
                                                setCancellingKey(null);
                                              }
                                            }}
                                            className="px-2 py-0.5 rounded border border-rose-500/40 bg-rose-500/10 hover:bg-rose-500/20 text-rose-200 inline-flex items-center gap-1 transition-colors"
                                          >
                                            <Square className="h-2.5 w-2.5" />
                                            Cancel
                                          </button>
                                        )}
                                        <button
                                          type="button"
                                          onClick={() => {
                                            setModalOpen(false);
                                            requestSwitch(job.node_id);
                                          }}
                                          className="text-cyan-300 hover:text-cyan-200 transition-colors"
                                        >
                                          Inspect
                                        </button>
                                      </div>
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>,
          document.body
        )
      : null;

  return (
    <div ref={popoverRef} className={"relative shrink-0 "+(highlightServer?"ring-2 ring-amber-300 rounded":"")}>
      <button
        type="button"
        aria-haspopup="menu"
        aria-expanded={popoverOpen}
        onClick={() => {
          setPopoverOpen((v) => !v);
          setPendingSwitchId(null);
          if (!popoverOpen) refreshNodes();
        }}
        title={
          isRemote
            ? `Connected to remote FIT server: ${activeLabel} (${activeNode?.url || ""})`
            : "Connected to Local FIT server. Click to switch or manage remote servers."
        }
        className={`h-7 px-2 rounded border text-xs font-mono flex items-center gap-1.5 transition-colors ${
          authRequired && !authenticated
            ? "border-amber-500/50 bg-amber-500/10 text-amber-200 hover:border-amber-400"
            : switchError
            ? "border-rose-500/50 bg-rose-500/10 text-rose-200 hover:border-rose-400"
            : isRemote
            ? "border-cyan-500/50 bg-cyan-500/10 text-cyan-200 hover:border-cyan-400"
            : "border-fit-border bg-fit-canvas text-slate-200 hover:border-slate-500"
        }`}
      >
        <span className={`h-2 w-2 rounded-full shrink-0 ${statusDotClass}`} />
        {isRemote ? (
          <Server className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
        ) : (
          <Laptop className="h-3.5 w-3.5 text-slate-400 shrink-0" />
        )}
        <span className="max-w-[120px] truncate">
          {switching
            ? "Switching..."
            : authRequired && !authenticated
            ? "Sign in"
            : activeLabel}
        </span>
        <ChevronDown className="h-3 w-3 text-slate-400 shrink-0" />
      </button>

      {popoverOpen && (
        <div
          role="menu"
          className="absolute right-0 top-full mt-1.5 z-50 w-72 max-w-[92vw] rounded-lg border border-fit-border bg-fit-surface shadow-2xl overflow-hidden text-xs"
        >
          {authRequired && !authenticated ? (
            <form onSubmit={handleDirectSignIn} className="p-3 space-y-2.5">
              <div className="flex items-center gap-1.5 font-medium text-amber-200">
                <KeyRound className="h-3.5 w-3.5" />
                <span>Server authentication required</span>
              </div>
              <input
                type="password"
                autoFocus
                value={directToken}
                onChange={(e) => setDirectToken(e.target.value)}
                placeholder="Enter FIT server bearer token"
                className="w-full h-8 px-2.5 rounded border border-fit-border bg-fit-canvas font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
              {authError && <div className="text-rose-300">{authError}</div>}
              <button
                type="submit"
                disabled={signingIn || !directToken.trim()}
                className="w-full h-8 rounded bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold transition-colors disabled:opacity-40"
              >
                {signingIn ? "Signing in..." : "Sign in"}
              </button>
            </form>
          ) : (
            <>
              <div className="px-3 py-2 border-b border-fit-border flex items-center justify-between">
                <span className="font-medium text-slate-200">Target FIT server</span>
                <span className="text-slate-400 font-mono">Per-tab</span>
              </div>

              {pendingSwitchId && (
                <div className="px-3 py-2 border-b border-amber-500/30 bg-amber-950/40 text-amber-200 space-y-1.5">
                  <p>Unsaved config edits will be cleared when switching servers.</p>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => requestSwitch(pendingSwitchId)}
                      className="px-2 py-0.5 rounded bg-amber-500/30 hover:bg-amber-500/50 text-amber-100 transition-colors"
                    >
                      Discard and switch
                    </button>
                    <button
                      type="button"
                      onClick={() => setPendingSwitchId(null)}
                      className="text-slate-300 hover:text-white"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}

              <div className="max-h-64 overflow-y-auto fit-scroll divide-y divide-fit-border/60">
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => requestSwitch(LOCAL_NODE_ID)}
                  className={`w-full px-3 py-2 text-left flex items-center justify-between gap-2 hover:bg-fit-elevated transition-colors ${
                    activeNodeId === LOCAL_NODE_ID ? "bg-fit-elevated/70" : ""
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="h-2 w-2 rounded-full bg-emerald-400 shrink-0" />
                    <div className="min-w-0">
                      <div className="text-slate-100 font-medium truncate">
                        {localMeta.name || "Local"}
                      </div>
                      <div className="text-slate-400 truncate">This workstation</div>
                    </div>
                  </div>
                  {activeNodeId === LOCAL_NODE_ID && (
                    <Check className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                  )}
                </button>

                {nodes.map((node) => {
                  const health = node.last_health;
                  const dot =
                    health?.status === "online"
                      ? "bg-emerald-400"
                      : health?.status === "auth_error"
                      ? "bg-amber-400"
                      : health?.status === "offline" || health?.status === "tls_error"
                      ? "bg-rose-400"
                      : "bg-slate-500";
                  const selected = activeNodeId === node.id;
                  return (
                    <button
                      key={node.id}
                      type="button"
                      role="menuitem"
                      onClick={() => requestSwitch(node.id)}
                      className={`w-full px-3 py-2 text-left flex items-center justify-between gap-2 hover:bg-fit-elevated transition-colors ${
                        selected ? "bg-fit-elevated/70" : ""
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <span className={`h-2 w-2 rounded-full shrink-0 ${dot}`} />
                        <div className="min-w-0">
                          <div className="text-slate-100 font-medium truncate">{node.name}</div>
                          <div className="text-slate-400 font-mono truncate">
                            {summarizeHardware(health) || node.url}
                          </div>
                        </div>
                      </div>
                      {selected && <Check className="h-3.5 w-3.5 text-cyan-400 shrink-0" />}
                    </button>
                  );
                })}
              </div>

              <div className="p-2 border-t border-fit-border bg-fit-canvas/50 flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => openModal("servers")}
                  className="flex-1 h-7 px-2.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-slate-200 font-medium flex items-center justify-center gap-1.5 transition-colors"
                >
                  <Network className="h-3.5 w-3.5 text-cyan-400" />
                  Manage servers &amp; cluster
                </button>
                <button
                  type="button"
                  onClick={() => {
                    startCreateForm();
                    setPopoverOpen(false);
                    setModalOpen(true);
                  }}
                  title="Add new FIT server"
                  className="h-7 w-7 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-cyan-300 flex items-center justify-center transition-colors shrink-0"
                >
                  <Plus className="h-3.5 w-3.5" />
                </button>
              </div>
            </>
          )}
        </div>
      )}

      {modalPortal}
    </div>
  );
}

export default ServerSelector;
