import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Cloud,
  Copy,
  Cpu,
  DollarSign,
  HardDrive,
  KeyRound,
  Pause,
  Play,
  RefreshCw,
  Save,
  Server,
  Trash2,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import { CloudProviderGuides, StorageCheck } from "../components/CloudAccounts";
import { ProvidersManager } from "../components/ProvidersManager";
import {
  Badge,
  Button,
  HelpTooltip,
  PageHeader,
  Panel,
  PanelSection,
  SectionHeader,
  SegmentedControl,
  Toolbar,
} from "../components/ui";
import { useQueueStore } from "../stores/useQueueStore";
import { useUiStore } from "../stores/useUiStore";

type TabId = "fleet" | "keys" | "pipeline";
type Plan = { stack: "xla" | "jax"; provider: "gs" | "hf" | "sb"; location: string; hours: number };
type Status = {
  root: string;
  default_corpus?: string;
  plan: Plan;
  ready: boolean;
  age: number | null;
  gate?: { passed: boolean };
  replay?: { matched: boolean };
  losses: number[];
  smoke?: {
    mean_tps: number;
    tokens: number;
    loss: number;
    grad_norm: number;
    step: number;
    tokens_s: number;
  };
  bulk?: { tokens: Record<string, number> };
  inventory?: { complete: boolean };
  audit?: { tokens_per_word: number; passed: boolean };
};

interface FleetSummary {
  providers: any[];
  storage_targets: any[];
  ssh_nodes: any[];
  orphans: any[];
  funds: {
    vast_available_usd: number | null;
    vast_credit_usd: number | null;
    vast_cash_usd: number | null;
    vast_total_spend_usd: number | null;
    vast_has_ssh_key: boolean;
    colab_cu_balance: number | null;
    active_usd_per_hour: number;
    active_cu_per_hour: number;
  };
  jobs: {
    total: number;
    active: number;
    queued: number;
    failed_or_cancelled: number;
  };
}

function Command({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex gap-2 items-center bg-fit-canvas rounded-sm px-2.5 py-2 border-l-2 border-cyan-500/50">
      <code className="break-all flex-1 select-all font-mono text-[11px] text-cyan-200">{text}</code>
      <Button
        variant="ghost"
        size="xs"
        title="Copy command"
        aria-label="Copy command"
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(text);
            setCopied(true);
            setTimeout(() => setCopied(false), 1800);
          } catch {
            useUiStore.getState().showToast("error", "Select the command and copy it manually.");
          }
        }}
        icon={copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
      >
        {copied ? "Copied" : "Copy"}
      </Button>
    </div>
  );
}

function Meter({ name, n, goal }: { name: string; n: number; goal: number }) {
  const pct = goal > 0 ? Math.min(100, (n / goal) * 100) : 0;
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="text-slate-300">{name}</span>
        <span className="font-mono text-[11px] tabular-nums text-slate-400">
          {n.toLocaleString()} / {goal.toLocaleString()} ({pct.toFixed(1)}%)
        </span>
      </div>
      <div className="h-1.5 w-full rounded-sm bg-fit-canvas overflow-hidden">
        <div
          className="h-full bg-cyan-500 transition-[width] duration-200"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function LossTrace({ values }: { values: number[] }) {
  if (values.length < 2) return null;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const points = values
    .map((v, i) =>
      [(i * 400) / (values.length - 1), 4 + (52 * (high - v)) / Math.max(high - low, 0.001)].join(
        ",",
      ),
    )
    .join(" ");
  return (
    <figure className="rounded-sm bg-fit-canvas px-2.5 py-2">
      <figcaption className="flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>Smoke loss (last {values.length} updates)</span>
        <span className="tabular-nums">
          {low.toFixed(2)} – {high.toFixed(2)}
        </span>
      </figcaption>
      <svg
        aria-label="Training loss"
        role="img"
        viewBox="0 0 400 60"
        preserveAspectRatio="none"
        className="h-14 w-full mt-1 text-cyan-400"
      >
        <polyline
          points={points}
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </figure>
  );
}

export function HybridTraining() {
  const showToast = useUiStore((s) => s.showToast);
  const setWorkspace = useUiStore((s) => s.setWorkspace);
  const { refreshProviders, refreshQueue, refreshOrphans, sweepOrphans, setMissionTab } = useQueueStore();

  const [tab, setTab] = useState<TabId>("fleet");
  const [fleet, setFleet] = useState<FleetSummary | null>(null);
  const [loadingFleet, setLoadingFleet] = useState(false);
  const [testingId, setTestingId] = useState<string | null>(null);
  const [autoKey, setAutoKey] = useState("");
  const [autoSshPath, setAutoSshPath] = useState("");
  const [autoConnecting, setAutoConnecting] = useState(false);
  const [sweeping, setSweeping] = useState(false);
  const [pruning, setPruning] = useState(false);

  // Hybrid Pipeline tab state
  const [status, setStatus] = useState<Status | null>(null);
  const [draft, setDraft] = useState<Plan | null>(null);
  const [hybridJobs, setHybridJobs] = useState<any[]>([]);
  const [corpusRoot, setCorpusRoot] = useState("");
  const [device, setDevice] = useState("cuda:0");
  const [prepareSmoke, setPrepareSmoke] = useState(true);
  const [trainPhase, setTrainPhase] = useState<"smoke" | "cooldown" | "bulk">("smoke");
  const [trainResume, setTrainResume] = useState(true);
  const [launchingStep, setLaunchingStep] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [message, setMessage] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [epoch, setEpoch] = useState(0);

  const loadFleet = async () => {
    setLoadingFleet(true);
    try {
      const [summary, ssh] = await Promise.all([
        api.getFleetSummary(),
        api.getVastSshKeys().catch(() => null),
      ]);
      setFleet(summary);
      if (ssh) {
        setAutoSshPath((cur) => cur || ssh.saved_private_key_path || ssh.local_keys?.[0]?.private_key_path || "~/.ssh/id_ed25519");
      } else {
        setAutoSshPath((cur) => cur || "~/.ssh/id_ed25519");
      }
    } catch (e: any) {
      setAutoSshPath((cur) => cur || "~/.ssh/id_ed25519");
      setError(e?.message || "Failed to load fleet summary.");
    } finally {
      setLoadingFleet(false);
    }
  };

  const loadHybrid = async () => {
    try {
      const [st, jb] = await Promise.all([
        api.getHybridStatus(),
        api.listHybridJobs().catch(() => ({ jobs: [] })),
      ]);
      setStatus(st);
      setDraft((p) => {
        if (p) return p;
        const plan = st.plan;
        if (plan && !plan.location) {
          const remote = (fleet?.storage_targets || []).find((t) => t.id !== "local" && t.uri);
          if (remote?.uri) {
            const stripped = String(remote.uri).replace(/^[a-z0-9]+:\/\//i, "");
            return { ...plan, location: stripped };
          }
        }
        return plan;
      });
      setCorpusRoot((cur) => cur || st.default_corpus || "");
      setHybridJobs(jb.jobs || []);
      setError("");
    } catch (e: any) {
      setError(e?.message || "Could not read hybrid pipeline status.");
    }
  };

  useEffect(() => {
    const reset = () => {
      setStatus(null);
      setDraft(null);
      setMessage(null);
      setEpoch((x) => x + 1);
    };
    window.addEventListener("fit:server-changed", reset);
    loadFleet();
    loadHybrid();
    const timer = setInterval(() => {
      if (tab === "fleet") loadFleet();
      if (tab === "pipeline") loadHybrid();
    }, 8000);
    return () => {
      clearInterval(timer);
      window.removeEventListener("fit:server-changed", reset);
    };
  }, [epoch, tab]);

  const handleAutoConnect = async () => {
    setAutoConnecting(true);
    try {
      const res = await api.vastAutoConnect({
        api_key: autoKey.trim() || undefined,
        ssh_key_path: autoSshPath.trim() || undefined,
        sync_ssh: true,
        import_instances: true,
      });
      setAutoKey("");
      await Promise.all([loadFleet(), refreshProviders(), refreshOrphans()]);
      const bal = res?.user?.balance;
      showToast(
        "success",
        `Vast.ai connected${bal != null ? ` · $${Number(bal).toFixed(2)} available` : ""}${res?.ssh_note ? ` · ${res.ssh_note}` : ""}`,
      );
    } catch (err: any) {
      showToast("error", err?.message || "Auto-Connect failed");
    } finally {
      setAutoConnecting(false);
    }
  };

  const handlePruneQueue = async () => {
    setPruning(true);
    try {
      const res = await api.pruneQueueJobs(["CANCELLED", "FAILED"], true);
      await Promise.all([loadFleet(), refreshQueue()]);
      showToast("info", `Cleared ${res.removed ?? 0} failed/cancelled queue job(s).`);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to clear old jobs");
    } finally {
      setPruning(false);
    }
  };

  const handleSweep = async () => {
    setSweeping(true);
    try {
      const res = await sweepOrphans();
      await loadFleet();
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

  const handleLaunchHybrid = async (step: "tokenizer" | "prepare" | "train" | "cloud_upload") => {
    setLaunchingStep(step);
    try {
      await api.launchHybridJob({
        step,
        corpus_root: corpusRoot.trim() || undefined,
        phase: trainPhase,
        smoke: prepareSmoke,
        device: device.trim() || "cuda:0",
        resume: trainResume,
      });
      showToast("success", `Launched detached ${step} job.`);
      await loadHybrid();
    } catch (err: any) {
      showToast("error", err?.message || `Failed to launch ${step}`);
    } finally {
      setLaunchingStep(null);
    }
  };

  const handleCancelHybrid = async (jobId: string, force = false) => {
    try {
      await api.cancelHybridJob(jobId, force);
      showToast("info", force ? `Force-stopped ${jobId}.` : `Requested Save & Stop for ${jobId}.`);
      await loadHybrid();
    } catch (err: any) {
      showToast("error", err?.message || "Cancel failed");
    }
  };

  const savePlan = async () => {
    if (!draft) return;
    try {
      const plan = await api.saveHybridPlan(draft);
      setStatus((prev) => (prev ? { ...prev, plan } : prev));
      setMessage({ kind: "ok", text: "Saved on the selected FIT machine. No cloud resources started." });
    } catch (e: any) {
      setMessage({
        kind: "err",
        text: e?.message || "Check the destination and session time limit.",
      });
    }
  };

  const funds = fleet?.funds;
  const vastAvailable = funds?.vast_available_usd;
  const vastSpend = funds?.vast_total_spend_usd;
  const orphansCount = fleet?.orphans?.length ?? 0;
  const saved = draft && status ? JSON.stringify(draft) === JSON.stringify(status.plan) : true;
  const vastConfigured = Boolean(fleet?.providers?.find((p) => p.id === "vast_ai")?.configured);
  const packed = status?.bulk?.tokens;
  const smoke = status?.smoke;
  const audit = status?.audit;

  return (
    <div className="space-y-3 max-w-6xl">
      <PageHeader
        step="tool"
        icon={<Cloud className="h-4 w-4" />}
        title="Cloud Fleet & Keys"
        badge={orphansCount > 0 ? `${orphansCount} ORPHAN${orphansCount === 1 ? "" : "S"}` : vastConfigured ? "VAST READY" : "LOCAL ONLY"}
        badgeTone={orphansCount > 0 ? "danger" : vastConfigured ? "success" : "neutral"}
        meta={
          vastAvailable != null
            ? `Vast $${vastAvailable.toFixed(2)} avail${vastSpend != null ? ` · $${vastSpend.toFixed(2)} spent` : ""}`
            : "Connected nodes, spend, API/SSH keys & hybrid jobs"
        }
        help="Single command dashboard for all connected compute nodes, live spend & burn rate, encrypted API/SSH keys, storage targets, and detached hybrid pipeline launchers."
        actions={
          <Button
            size="sm"
            variant="secondary"
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            loading={loadingFleet}
            onClick={() => {
              loadFleet();
              loadHybrid();
            }}
          >
            Refresh
          </Button>
        }
      />

      <Toolbar className="justify-between gap-2">
        <SegmentedControl<TabId>
          ariaLabel="Cloud fleet section"
          value={tab}
          onChange={setTab}
          options={[
            { value: "fleet", label: "Fleet & Spend" },
            { value: "keys", label: "API Keys, SSH & Storage" },
            { value: "pipeline", label: "Hybrid Pipeline Jobs" },
          ]}
        />
        <div className="flex items-center gap-1.5">
          <Button
            size="xs"
            variant="ghost"
            onClick={() => {
              setMissionTab("queue");
              setWorkspace("mission");
            }}
          >
            Open Mission Control →
          </Button>
        </div>
      </Toolbar>

      {error && (
        <div role="alert" className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* TAB 1: Fleet & Spend */}
      {tab === "fleet" && (
        <div className="space-y-3">
          {orphansCount > 0 && (
            <div className="rounded border border-rose-500/50 bg-rose-500/10 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-rose-200">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" />
                <span>
                  <strong>{orphansCount} orphaned cloud instance(s)</strong> running without an active FIT job.
                </span>
              </div>
              <Button size="xs" variant="danger" loading={sweeping} onClick={handleSweep}>
                Sweep &amp; Destroy Orphans
              </Button>
            </div>
          )}

          {/* KPI Row */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <Panel className="space-y-1">
              <div className="ide-label flex items-center gap-1">
                <DollarSign className="h-3.5 w-3.5 text-emerald-400" />
                Vast.ai Available Funds
              </div>
              <div className="text-xl font-mono font-semibold text-emerald-300 tabular-nums">
                {vastAvailable != null ? `$${vastAvailable.toFixed(2)}` : "—"}
              </div>
              <div className="text-[10px] font-mono text-slate-400 tabular-nums">
                {funds?.vast_credit_usd != null
                  ? `Credit $${funds.vast_credit_usd.toFixed(2)} · Cash $${(funds.vast_cash_usd ?? 0).toFixed(2)}`
                  : "Connect Vast.ai below"}
              </div>
            </Panel>

            <Panel className="space-y-1">
              <div className="ide-label flex items-center gap-1">
                <Zap className="h-3.5 w-3.5 text-cyan-400" />
                Lifetime Spend / Burn
              </div>
              <div className="text-xl font-mono font-semibold text-slate-100 tabular-nums">
                {vastSpend != null ? `$${vastSpend.toFixed(2)}` : "$0.00"}
              </div>
              <div className="text-[10px] font-mono text-slate-400 tabular-nums">
                Active burn: ${(funds?.active_usd_per_hour ?? 0).toFixed(3)}/hr
                {(funds?.active_cu_per_hour ?? 0) > 0 ? ` · ${funds!.active_cu_per_hour.toFixed(1)} CU/hr` : ""}
              </div>
            </Panel>

            <Panel className="space-y-1">
              <div className="ide-label flex items-center gap-1">
                <Cloud className="h-3.5 w-3.5 text-amber-400" />
                Colab Compute Units
              </div>
              <div className="text-xl font-mono font-semibold text-amber-200 tabular-nums">
                {funds?.colab_cu_balance != null ? `${funds.colab_cu_balance.toFixed(1)} CU` : "Launcher"}
              </div>
              <div className="text-[10px] font-mono text-slate-400">
                {funds?.vast_has_ssh_key ? "Vast SSH key synced" : "Vast SSH key not synced"}
              </div>
            </Panel>

            <Panel className="space-y-1">
              <div className="ide-label flex items-center gap-1">
                <Server className="h-3.5 w-3.5 text-cyan-400" />
                Queue &amp; Orphans
              </div>
              <div className="text-xl font-mono font-semibold text-slate-100 tabular-nums">
                {fleet?.jobs?.active ?? 0} active · {fleet?.jobs?.queued ?? 0} queued
              </div>
              <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-slate-400">
                <span className={orphansCount > 0 ? "text-rose-300" : ""}>{orphansCount} orphan(s)</span>
                {(fleet?.jobs?.failed_or_cancelled ?? 0) > 0 && (
                  <button
                    type="button"
                    disabled={pruning}
                    onClick={handlePruneQueue}
                    className="text-cyan-300 hover:underline inline-flex items-center gap-0.5"
                  >
                    <Trash2 className="h-2.5 w-2.5" />
                    Clear {fleet!.jobs.failed_or_cancelled} old
                  </button>
                )}
              </div>
            </Panel>
          </div>

          {/* 1-Click Auto-Connect Vast.ai */}
          <Panel
            header={
              <SectionHeader
                icon={<KeyRound className="h-3.5 w-3.5" />}
                title="1-Click Vast.ai Auto-Connect"
                badge={vastConfigured ? "CONNECTED" : "SETUP"}
                badgeTone={vastConfigured ? "success" : "warning"}
                help="Saves your API key encrypted locally, checks real credit+cash balance, auto-detects or generates & syncs your SSH public key, and imports running rentals."
                right={
                  <Button size="xs" variant="ghost" onClick={() => setTab("keys")}>
                    Full API / SSH / Storage Vault →
                  </Button>
                }
              />
            }
          >
            <div className="flex flex-wrap items-end gap-2">
              <label className="ide-label flex-1 min-w-[220px]">
                Vast.ai API Key
                <input
                  type="password"
                  value={autoKey}
                  onChange={(e) => setAutoKey(e.target.value)}
                  placeholder={vastConfigured ? "Already saved — paste only to replace" : "Paste Vast.ai API key"}
                  className="ide-input w-full mt-1"
                />
              </label>
              <label className="ide-label flex-1 min-w-[200px]">
                SSH Private Key (auto-detected)
                <input
                  value={autoSshPath}
                  onChange={(e) => setAutoSshPath(e.target.value)}
                  placeholder="~/.ssh/id_ed25519 (auto-generated if missing)"
                  className="ide-input w-full mt-1 font-mono"
                />
              </label>
              <Button
                variant="primary"
                size="sm"
                loading={autoConnecting}
                onClick={handleAutoConnect}
                icon={<CheckCircle2 className="h-3.5 w-3.5" />}
              >
                Auto-Connect
              </Button>
            </div>
          </Panel>

          {/* Connected Compute Providers & Nodes Table */}
          <Panel
            padded={false}
            header={
              <SectionHeader
                icon={<Server className="h-3.5 w-3.5" />}
                title="Connected Compute Providers & Nodes"
                help="Unified view of local GPU, Vast.ai, Google Colab, and saved SSH server nodes."
                right={
                  <Button
                    size="xs"
                    variant={orphansCount > 0 ? "danger" : "secondary"}
                    loading={sweeping}
                    onClick={handleSweep}
                  >
                    Orphan Sweep ({orphansCount})
                  </Button>
                }
              />
            }
          >
            <div className="overflow-x-auto">
              <table className="ide-table">
                <thead>
                  <tr>
                    <th className="pl-3.5">Node / Provider</th>
                    <th>Kind</th>
                    <th>Status</th>
                    <th>Funds / Quota</th>
                    <th>Active</th>
                    <th className="text-right pr-3.5">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {(fleet?.providers || []).map((p) => {
                    const quota = p.quota || {};
                    const bal =
                      quota.balance != null
                        ? quota.unit === "CU"
                          ? `${Number(quota.balance).toFixed(1)} CU`
                          : `$${Number(quota.balance).toFixed(2)}`
                        : quota.mode === "launcher"
                        ? "Launcher"
                        : quota.metered === false
                        ? "Local"
                        : "—";
                    return (
                      <tr key={p.id}>
                        <td className="pl-3.5 font-semibold text-slate-100">{p.id}</td>
                        <td className="text-slate-400">provider</td>
                        <td>
                          <Badge tone={p.configured ? "success" : "warning"}>
                            {p.configured ? "READY" : "SETUP"}
                          </Badge>
                        </td>
                        <td className="font-mono text-emerald-300 tabular-nums">{bal}</td>
                        <td className="tabular-nums text-slate-300">{p.active_instances_count ?? 0}</td>
                        <td className="text-right pr-3.5">
                          {p.id !== "auto" && (
                            <Button
                              size="xs"
                              variant="secondary"
                              loading={testingId === p.id}
                              onClick={async () => {
                                setTestingId(p.id);
                                try {
                                  await api.testProvider(p.id);
                                  await loadFleet();
                                  showToast("success", `${p.id} connection verified.`);
                                } catch (err: any) {
                                  showToast("error", err?.message || `Failed to test ${p.id}`);
                                } finally {
                                  setTestingId(null);
                                }
                              }}
                            >
                              Test
                            </Button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                  {(fleet?.ssh_nodes || []).map((n) => (
                    <tr key={`ssh-${n.id}`}>
                      <td className="pl-3.5 font-semibold text-slate-100">{n.name}</td>
                      <td className="text-slate-400">ssh-node</td>
                      <td>
                        <Badge tone="info">{n.transport || "http"}</Badge>
                      </td>
                      <td className="font-mono text-slate-400 truncate max-w-[180px]">{n.url}</td>
                      <td className="text-slate-400">—</td>
                      <td className="text-right pr-3.5">
                        <Button size="xs" variant="ghost" onClick={() => setTab("keys")}>
                          Manage
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      )}

      {/* TAB 2: API Keys, SSH & Storage */}
      {tab === "keys" && <ProvidersManager />}

      {/* TAB 3: Hybrid Pipeline Jobs */}
      {tab === "pipeline" && (
        <div className="space-y-3">
          {!draft || !status ? (
            <p className="text-xs font-mono text-slate-400">Reading hybrid pipeline status…</p>
          ) : (
            <>
              <Toolbar className="text-[11px] font-mono justify-between">
                <span className="text-slate-400 truncate">
                  Workspace: <span className="text-slate-200">{status.root}</span>
                </span>
                {!saved && <Badge tone="warning">UNSAVED PLAN</Badge>}
              </Toolbar>

              {/* Detached Job Launchers */}
              <Panel
                padded={false}
                header={
                  <SectionHeader
                    icon={<Play className="h-3.5 w-3.5" />}
                    title="Detached Hybrid Pipeline Jobs"
                    badge={`${hybridJobs.filter((j) => j.status === "running" || j.status === "queued").length} RUNNING`}
                    badgeTone="info"
                    help="Launches fit.hybrid.* scripts as detached WorkerSupervisor jobs with live logs and graceful Save & Stop via control.json (no manual PowerShell or STOP files)."
                    right={
                      <Button size="xs" variant="secondary" icon={<RefreshCw className="h-3 w-3" />} onClick={loadHybrid}>
                        Refresh Jobs
                      </Button>
                    }
                  />
                }
              >
                <PanelSection className="space-y-3">
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                    <label className="ide-label md:col-span-2">
                      Corpus Root Directory (prefilled from FIT_THAI_CORPUS / projects_root)
                      <input
                        value={corpusRoot}
                        onChange={(e) => setCorpusRoot(e.target.value)}
                        className="ide-input w-full mt-1 font-mono"
                      />
                    </label>
                    <label className="ide-label">
                      Device
                      <select
                        value={device}
                        onChange={(e) => setDevice(e.target.value)}
                        className="ide-input w-full mt-1 font-mono"
                      >
                        <option value="cuda:0">cuda:0 (GPU)</option>
                        <option value="cpu">cpu</option>
                      </select>
                    </label>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      size="sm"
                      variant="secondary"
                      loading={launchingStep === "tokenizer"}
                      onClick={() => handleLaunchHybrid("tokenizer")}
                    >
                      1. Train Tokenizer
                    </Button>
                    <div className="inline-flex items-center gap-1.5 border border-fit-border rounded px-2 py-0.5 bg-fit-canvas/50">
                      <label className="inline-flex items-center gap-1 text-[11px] font-mono text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={prepareSmoke}
                          onChange={(e) => setPrepareSmoke(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        Smoke
                      </label>
                      <Button
                        size="xs"
                        variant="secondary"
                        loading={launchingStep === "prepare"}
                        onClick={() => handleLaunchHybrid("prepare")}
                      >
                        2. Prepare Shards
                      </Button>
                    </div>
                    <div className="inline-flex items-center gap-1.5 border border-fit-border rounded px-2 py-0.5 bg-fit-canvas/50">
                      <select
                        value={trainPhase}
                        onChange={(e) => setTrainPhase(e.target.value as any)}
                        className="ide-input h-6 text-[11px]"
                      >
                        <option value="smoke">smoke</option>
                        <option value="cooldown">cooldown</option>
                        <option value="bulk">bulk</option>
                      </select>
                      <label className="inline-flex items-center gap-1 text-[11px] font-mono text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={trainResume}
                          onChange={(e) => setTrainResume(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        Resume
                      </label>
                      <Button
                        size="xs"
                        variant="primary"
                        loading={launchingStep === "train"}
                        onClick={() => handleLaunchHybrid("train")}
                      >
                        3. Run Train
                      </Button>
                    </div>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={!status.ready}
                      loading={launchingStep === "cloud_upload"}
                      onClick={() => handleLaunchHybrid("cloud_upload")}
                    >
                      4. Cloud Upload
                    </Button>
                  </div>

                  {hybridJobs.length > 0 && (
                    <div className="overflow-x-auto border border-fit-border rounded">
                      <table className="ide-table">
                        <thead>
                          <tr className="bg-fit-canvas/50">
                            <th className="pl-2.5">Job</th>
                            <th>Step</th>
                            <th>Status</th>
                            <th>Progress</th>
                            <th className="text-right pr-2.5">Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {hybridJobs.slice(0, 12).map((j) => {
                            const active = j.status === "running" || j.status === "queued" || j.status === "stopping";
                            return (
                              <tr key={j.job_id}>
                                <td className="pl-2.5 font-mono text-slate-200">{j.job_id}</td>
                                <td>{j.kind}</td>
                                <td>
                                  <Badge
                                    tone={
                                      j.status === "completed"
                                        ? "success"
                                        : j.status === "failed"
                                        ? "danger"
                                        : active
                                        ? "info"
                                        : "neutral"
                                    }
                                  >
                                    {j.status}
                                  </Badge>
                                </td>
                                <td className="text-slate-400 truncate max-w-[260px]">
                                  {j.progress?.message || "—"}
                                </td>
                                <td className="text-right pr-2.5 whitespace-nowrap space-x-1">
                                  {active && (
                                    <Button
                                      size="xs"
                                      variant="danger"
                                      icon={<Pause className="h-3 w-3" />}
                                      onClick={() => handleCancelHybrid(j.job_id, false)}
                                    >
                                      Save &amp; Stop
                                    </Button>
                                  )}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </PanelSection>
              </Panel>

              {/* Shard Readiness & Cloud Destination */}
              <div className="grid lg:grid-cols-2 gap-3">
                <Panel
                  padded={false}
                  header={
                    <SectionHeader
                      icon={<HardDrive className="h-3.5 w-3.5" />}
                      title="Thai 470M Shard Readiness"
                      badge={status.gate?.passed ? "GATE PASSED" : "PENDING"}
                      badgeTone={status.gate?.passed ? "success" : "neutral"}
                      help="Counts include completed shards only. Raw Parquet files, validation, and cooldown splits stay local."
                    />
                  }
                >
                  <PanelSection className="space-y-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-400">Thai vocabulary probe</span>
                      <span className="font-mono text-slate-100 tabular-nums">
                        {audit ? `${audit.tokens_per_word.toFixed(2)} tok/word` : "Waiting for audit"}
                      </span>
                    </div>
                    <Meter name="Pretraining shards" n={packed?.train ?? 0} goal={18499999744} />
                    <Meter name="Cooldown shards" n={packed?.cooldown ?? 0} goal={1499998208} />
                    <Meter name="Validation" n={packed?.val ?? 0} goal={4194304} />
                    {status.inventory?.complete === false && (
                      <p className="text-[11px] text-amber-300">
                        Corpus ended below target. Review the manifest before uploading.
                      </p>
                    )}
                  </PanelSection>
                  <PanelSection className="space-y-2 bg-fit-canvas/30">
                    <Meter name="Local smoke test" n={smoke?.tokens ?? 0} goal={50331648} />
                    {smoke && (
                      <p className="text-[11px] font-mono tabular-nums text-slate-400">
                        step {smoke.step} · loss {smoke.loss.toFixed(3)} · grad {smoke.grad_norm.toFixed(2)} ·{" "}
                        {smoke.tokens_s.toLocaleString()} tok/s
                      </p>
                    )}
                    <LossTrace values={status.losses ?? []} />
                  </PanelSection>
                </Panel>

                <Panel
                  padded={false}
                  header={
                    <SectionHeader
                      icon={<Cloud className="h-3.5 w-3.5" />}
                      title="Cloud Bulk Storage Plan"
                      help="Pick the TPU training stack and private bucket where packed shards and checkpoints live."
                    />
                  }
                >
                  <PanelSection className="space-y-3">
                    <label className="block">
                      <span className="ide-label inline-flex items-center gap-1 mb-1">
                        Training Stack
                        <HelpTooltip text={draft.stack === "xla" ? "PyTorch/XLA shares the exact PyTorch model." : "JAX/Flax uses compiled Flax layers."} />
                      </span>
                      <select
                        className="ide-input w-full"
                        value={draft.stack}
                        onChange={(e) => {
                          setDraft({ ...draft, stack: e.target.value as Plan["stack"] });
                          setMessage(null);
                        }}
                      >
                        <option value="xla">PyTorch/XLA (recommended)</option>
                        <option value="jax">JAX/Flax</option>
                      </select>
                    </label>
                    <label className="block">
                      <span className="ide-label block mb-1">Storage Provider</span>
                      <select
                        className="ide-input w-full"
                        value={draft.provider}
                        onChange={(e) => {
                          setDraft({ ...draft, provider: e.target.value as Plan["provider"], location: "" });
                          setMessage(null);
                        }}
                      >
                        <option value="gs">Google Cloud Storage (recommended)</option>
                        <option value="hf">Private Hugging Face dataset</option>
                        <option value="sb">Supabase Storage</option>
                      </select>
                    </label>
                    <label className="block">
                      <span className="ide-label block mb-1">
                        {draft.provider === "gs" ? "Bucket / Folder" : draft.provider === "sb" ? "Project Ref / Bucket / Folder" : "Owner / Dataset / Folder"}
                      </span>
                      <input
                        className="ide-input w-full font-mono"
                        list="fit-hybrid-storage-suggestions"
                        placeholder={draft.provider === "gs" ? "my-bucket/thai470" : draft.provider === "sb" ? "projectref/private-bucket/thai470" : "owner/thai470"}
                        value={draft.location}
                        onChange={(e) => {
                          setDraft({ ...draft, location: e.target.value.trim() });
                          setMessage(null);
                        }}
                      />
                      <datalist id="fit-hybrid-storage-suggestions">
                        {(fleet?.storage_targets || [])
                          .filter((t) => t.id !== "local" && t.uri)
                          .map((t) => (
                            <option key={t.id} value={String(t.uri).replace(/^[a-z0-9]+:\/\//i, "")}>
                              {t.id} ({t.kind})
                            </option>
                          ))}
                      </datalist>
                    </label>
                    <label className="block">
                      <span className="ide-label block mb-1">Session time limit (hours)</span>
                      <input
                        className="ide-input w-36 tabular-nums"
                        type="number"
                        min=".1"
                        max="45"
                        step=".1"
                        value={draft.hours || ""}
                        onChange={(e) => {
                          setDraft({ ...draft, hours: Number(e.target.value) });
                          setMessage(null);
                        }}
                      />
                    </label>
                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      <Button variant="primary" disabled={!draft.hours} onClick={savePlan} icon={<Save className="h-3.5 w-3.5" />}>
                        Save Cloud Settings
                      </Button>
                      {message && (
                        <span role="status" className={`text-[11px] font-mono ${message.kind === "ok" ? "text-emerald-300" : "text-rose-300"}`}>
                          {message.text}
                        </span>
                      )}
                    </div>
                  </PanelSection>
                  <PanelSection className="bg-fit-canvas/30">
                    <StorageCheck
                      key={draft.provider + draft.location}
                      provider={draft.provider}
                      location={draft.location}
                      ready={saved && status.ready}
                    />
                  </PanelSection>
                </Panel>
              </div>

              <CloudProviderGuides storageProvider={draft.provider} storageLocation={draft.location} />

              <Panel
                header={
                  <SectionHeader
                    icon={<Cpu className="h-3.5 w-3.5" />}
                    title="CLI Commands (Optional Fallback)"
                    badge={status.ready ? "UNLOCKED" : "LOCKED"}
                    badgeTone={status.ready ? "success" : "warning"}
                  />
                }
              >
                <details className="text-xs">
                  <summary className="cursor-pointer font-mono text-slate-300 hover:text-cyan-300">
                    Show copyable cloud transfer &amp; resume commands
                  </summary>
                  <div className="space-y-2 mt-2.5">
                    <Command text={`python -m fit.hybrid.cloud upload --root "${status.root}"`} />
                    <Command text={`python -m fit.hybrid.cloud train --storage ${draft.provider}://${draft.location || "<bucket/path>"}`} />
                    <Command text={`python -m fit.hybrid.cloud export --storage ${draft.provider}://${draft.location || "<bucket/path>"}`} />
                    <Command text={`python -m fit.hybrid.storage download --root "${status.root}" --storage ${draft.provider}://${draft.location || "<bucket/path>"}`} />
                  </div>
                </details>
              </Panel>
            </>
          )}
        </div>
      )}
    </div>
  );
}
