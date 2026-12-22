import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cloud,
  Database,
  HardDrive,
  KeyRound,
  Play,
  Plus,
  RefreshCw,
  Server,
  Square,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useUiStore } from "../stores/useUiStore";
import type { VastInstance, VastOffer, VastVolume } from "../types/fit";
import { Badge, Button, HelpTooltip, Panel, PanelSection, SectionHeader } from "./ui";

export function ProvidersManager() {
  const {
    providers,
    storageTargets,
    orphans,
    refreshProviders,
    refreshOrphans,
    sweepOrphans,
  } = useQueueStore();
  const showToast = useUiStore((s) => s.showToast);
  const activeProject = useProjectStore((s) => s.activeProject);
  const projSlug = (activeProject?.split(/[\\/]/).pop() || "fit")
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/^_|_$/g, "") || "fit";

  const [testingId, setTestingId] = useState<string | null>(null);
  const [vastKeyInput, setVastKeyInput] = useState("");
  const [vastSshKeyPath, setVastSshKeyPath] = useState("");
  const [savingCred, setSavingCred] = useState(false);
  const [sshInfo, setSshInfo] = useState<{
    local_keys: Array<{ name: string; private_key_path: string; public_key_path: string; public_key: string; fingerprint?: string }>;
    saved_private_key_path: string | null;
    account_has_ssh_key: boolean;
    account_ssh_preview: string;
  } | null>(null);
  const [sshBusy, setSshBusy] = useState(false);
  const [autoConnecting, setAutoConnecting] = useState(false);

  // Vast fleet & volume management
  const [vastOffers, setVastOffers] = useState<VastOffer[]>([]);
  const [vastInstances, setVastInstances] = useState<VastInstance[]>([]);
  const [vastVolumes, setVastVolumes] = useState<VastVolume[]>([]);
  const [loadingVast, setLoadingVast] = useState(false);
  const [offerGpuFilter, setOfferGpuFilter] = useState("");
  const [offerMaxDph, setOfferMaxDph] = useState("");
  const [rentDiskGb, setRentDiskGb] = useState("40");
  const [rentVolumeId, setRentVolumeId] = useState("");
  const [rentInterruptible, setRentInterruptible] = useState(false);
  const [newVolSize, setNewVolSize] = useState("50");
  const [newVolName, setNewVolName] = useState("fit-data");

  // Storage target form
  const [storageId, setStorageId] = useState("");
  const [storageKind, setStorageKind] = useState<"hf_hub" | "s3_compatible" | "gdrive">("hf_hub");
  const [storageUri, setStorageUri] = useState("");
  const [storageEndpoint, setStorageEndpoint] = useState("");
  const [storageRegion, setStorageRegion] = useState("auto");
  const [storageRcloneRemote, setStorageRcloneRemote] = useState("");
  const [storageToken, setStorageToken] = useState("");
  const [storageAccessKey, setStorageAccessKey] = useState("");
  const [storageSecretKey, setStorageSecretKey] = useState("");
  const [savingStorage, setSavingStorage] = useState(false);
  const [sweeping, setSweeping] = useState(false);

  const vastProvider = providers.find((p) => p.id === "vast_ai");

  const refreshVastFleet = async () => {
    if (!vastProvider?.configured) return;
    setLoadingVast(true);
    try {
      const [offersRes, instRes, volRes] = await Promise.all([
        api.listVastOffers({
          gpu_name: offerGpuFilter.trim() || undefined,
          max_dph: offerMaxDph ? Number(offerMaxDph) : undefined,
          disk_gb: Number(rentDiskGb) || 40,
          interruptible: rentInterruptible,
          limit: 15,
        }),
        api.listVastInstances(),
        api.listVastVolumes().catch(() => ({ volumes: [] })),
      ]);
      setVastOffers(offersRes.offers || []);
      setVastInstances(instRes.instances || []);
      setVastVolumes(volRes.volumes || []);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to refresh Vast.ai fleet");
    } finally {
      setLoadingVast(false);
    }
  };

  const [storageEdited, setStorageEdited] = useState(false);

  const suggestStorage = (kind: "hf_hub" | "s3_compatible" | "gdrive") => {
    if (kind === "hf_hub") return { id: `hf_${projSlug}`, uri: `hf://<owner>/${projSlug}` };
    if (kind === "gdrive") return { id: `gdrive_${projSlug}`, uri: `gdrive://FIT/${projSlug}` };
    return { id: `s3_${projSlug}`, uri: `r2://<bucket>/${projSlug}` };
  };

  useEffect(() => {
    if (!storageEdited) {
      const next = suggestStorage(storageKind);
      setStorageId(next.id);
      setStorageUri(next.uri);
    }
  }, [storageKind, projSlug, storageEdited]);

  const refreshSshKeys = async () => {
    try {
      const info = await api.getVastSshKeys();
      setSshInfo(info);
      setVastSshKeyPath((cur) => {
        if (cur) return cur;
        if (info?.saved_private_key_path) return info.saved_private_key_path;
        const first = info?.local_keys?.[0];
        return first?.private_key_path || "~/.ssh/id_ed25519";
      });
    } catch {
      setVastSshKeyPath((cur) => cur || "~/.ssh/id_ed25519");
    }
  };

  useEffect(() => {
    refreshProviders();
    refreshOrphans();
    refreshSshKeys();
  }, []);

  useEffect(() => {
    if (vastProvider?.configured) {
      refreshVastFleet();
    }
  }, [vastProvider?.configured]);

  const handleSaveVastKey = async () => {
    if (!vastKeyInput.trim()) return;
    setSavingCred(true);
    try {
      const creds: Record<string, string> = { api_key: vastKeyInput.trim() };
      if (vastSshKeyPath.trim()) creds.ssh_key_path = vastSshKeyPath.trim();
      await api.setProviderCredentials("vast_ai", creds);
      setVastKeyInput("");
      await refreshProviders();
      showToast("success", "Saved Vast.ai API key securely (encrypted outside fit.yaml).");
    } catch (err: any) {
      showToast("error", err?.message || "Failed to save Vast.ai credentials");
    } finally {
      setSavingCred(false);
    }
  };

  const handleTestProvider = async (pid: string) => {
    setTestingId(pid);
    try {
      const res = await api.testProvider(pid);
      await refreshProviders();
      await refreshOrphans();
      const bal = res.quota?.balance;
      showToast(
        "success",
        `${pid} connected${bal != null ? ` (balance: ${res.quota?.unit === "CU" ? `${bal} CU` : `$${Number(bal).toFixed(2)}`})` : ""}.`,
      );
    } catch (err: any) {
      showToast("error", err?.message || `Connection test failed for ${pid}`);
    } finally {
      setTestingId(null);
    }
  };

  const handleLimitChange = async (pid: string, maxConc: number) => {
    if (!Number.isFinite(maxConc) || maxConc < 1) return;
    try {
      await api.updateProviderLimit(pid, Math.floor(maxConc));
      await refreshProviders();
      showToast("info", `Updated ${pid} concurrency limit to ${Math.floor(maxConc)}.`);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to update concurrency");
    }
  };

  const handleSweep = async () => {
    setSweeping(true);
    try {
      const res = await sweepOrphans();
      showToast(
        res.errors?.length ? "error" : "success",
        `Orphan sweep destroyed ${res.destroyed?.length || 0} instance(s), ${res.errors?.length || 0} error(s).`,
      );
      if (vastProvider?.configured) refreshVastFleet();
    } catch (err: any) {
      showToast("error", err?.message || "Orphan sweep failed");
    } finally {
      setSweeping(false);
    }
  };

  const handleRentOffer = async (offer: VastOffer) => {
    try {
      await api.createVastInstance({
        offer_id: offer.id,
        disk_gb: Number(rentDiskGb) || 40,
        volume_id: rentVolumeId ? Number(rentVolumeId) : null,
        interruptible: rentInterruptible,
        label: `fit:manual:${offer.id}`,
      });
      showToast("success", `Provisioned ${offer.gpu_name} (#${offer.id}) on Vast.ai.`);
      await refreshVastFleet();
      await refreshOrphans();
    } catch (err: any) {
      showToast("error", err?.message || "Failed to rent Vast.ai offer");
    }
  };

  const handleInstanceAction = async (id: number, action: "stop" | "start" | "destroy") => {
    if (action === "destroy" && !confirm(`Destroy Vast.ai instance #${id}? Unsynced disk data will be lost.`)) {
      return;
    }
    try {
      await api.controlVastInstance(id, action);
      showToast("success", `Sent ${action} to Vast.ai instance #${id}.`);
      await refreshVastFleet();
      await refreshOrphans();
    } catch (err: any) {
      showToast("error", err?.message || `Failed to ${action} instance`);
    }
  };

  const handleCreateVolume = async () => {
    try {
      await api.createVastVolume({
        size_gb: Number(newVolSize) || 50,
        name: newVolName.trim() || "fit-data",
      });
      showToast("success", `Created ${newVolSize} GB Vast.ai volume.`);
      await refreshVastFleet();
    } catch (err: any) {
      showToast("error", err?.message || "Failed to create volume");
    }
  };

  const handleSaveStorage = async () => {
    if (!storageId.trim() || !storageUri.trim()) return;
    setSavingStorage(true);
    try {
      const config: Record<string, any> = {};
      const credentials: Record<string, string> = {};
      if (storageKind === "s3_compatible") {
        if (storageEndpoint.trim()) config.endpoint_url = storageEndpoint.trim();
        if (storageRegion.trim()) config.region = storageRegion.trim();
        if (storageRcloneRemote.trim()) config.rclone_remote = storageRcloneRemote.trim();
        if (storageAccessKey.trim()) credentials.access_key_id = storageAccessKey.trim();
        if (storageSecretKey.trim()) credentials.secret_access_key = storageSecretKey.trim();
      } else if (storageKind === "hf_hub") {
        if (storageToken.trim()) credentials.token = storageToken.trim();
      } else if (storageKind === "gdrive") {
        config.colab_drivemount = true;
      }
      await api.upsertQueueStorage({
        id: storageId.trim(),
        kind: storageKind,
        uri: storageUri.trim(),
        config,
        credentials,
      });
      setStorageId("");
      setStorageUri("");
      setStorageToken("");
      setStorageAccessKey("");
      setStorageSecretKey("");
      await refreshProviders();
      showToast("success", "Saved storage target.");
    } catch (err: any) {
      showToast("error", err?.message || "Failed to save storage target");
    } finally {
      setSavingStorage(false);
    }
  };

  return (
    <div className="space-y-3">
      {/* Orphan Warning Banner */}
      {orphans.length > 0 && (
        <div className="rounded border border-rose-500/50 bg-rose-500/10 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-rose-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" />
            <span>
              <strong>{orphans.length} orphaned cloud instance(s)</strong> detected without an active FIT job.
            </span>
          </div>
          <Button size="xs" variant="danger" loading={sweeping} onClick={handleSweep}>
            Sweep &amp; Destroy Orphans
          </Button>
        </div>
      )}

      {/* Compute Providers Table */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Compute Providers"
            icon={<Server className="h-3.5 w-3.5" />}
            help="Configure credentials (stored encrypted outside fit.yaml), concurrency limits, and run 1-click connection tests."
            right={
              <div className="flex items-center gap-1.5">
                <Button size="xs" variant="secondary" icon={<RefreshCw className="h-3 w-3" />} onClick={() => { refreshProviders(); refreshOrphans(); }}>
                  Refresh
                </Button>
                <Button size="xs" variant={orphans.length > 0 ? "danger" : "secondary"} loading={sweeping} onClick={handleSweep}>
                  Orphan Sweep ({orphans.length})
                </Button>
              </div>
            }
          />
        }
      >
        <div className="overflow-x-auto">
          <table className="ide-table">
            <thead>
              <tr>
                <th className="pl-3.5">Provider</th>
                <th>Status</th>
                <th>Balance / Quota</th>
                <th>Max Parallel</th>
                <th>Active Instances</th>
                <th className="text-right pr-3.5">Actions</th>
              </tr>
            </thead>
            <tbody>
              {providers.map((p) => {
                const quota = p.quota || {};
                const balLabel =
                  quota.balance != null
                    ? quota.unit === "CU"
                      ? `${Number(quota.balance).toFixed(1)} CU`
                      : `$${Number(quota.balance).toFixed(2)}`
                    : quota.mode === "launcher"
                    ? "Launcher Mode"
                    : quota.metered === false
                    ? "Local (free)"
                    : "—";
                return (
                  <tr key={p.id}>
                    <td className="pl-3.5 font-semibold text-slate-100">{p.id}</td>
                    <td>
                      <Badge tone={p.configured ? "success" : "warning"}>
                        {p.configured ? "READY" : "SETUP NEEDED"}
                      </Badge>
                    </td>
                    <td className="font-mono text-emerald-300 tabular-nums">{balLabel}</td>
                    <td>
                      <input
                        type="number"
                        min={1}
                        max={16}
                        value={p.max_concurrent}
                        onChange={(e) => handleLimitChange(p.id, Number(e.target.value))}
                        className="ide-input w-16 h-6 text-[11px] tabular-nums"
                      />
                    </td>
                    <td className="tabular-nums text-slate-300">{p.active_instances_count}</td>
                    <td className="text-right pr-3.5 whitespace-nowrap">
                      {p.id !== "auto" && (
                        <Button
                          size="xs"
                          variant="secondary"
                          loading={testingId === p.id}
                          onClick={() => handleTestProvider(p.id)}
                          icon={<CheckCircle2 className="h-3 w-3 text-emerald-400" />}
                        >
                          Test Connection
                        </Button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Vast.ai API Key & SSH Key Vault */}
        <PanelSection className="bg-fit-canvas/40 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="ide-label font-semibold text-slate-200 inline-flex items-center gap-1.5">
              <KeyRound className="h-3.5 w-3.5 text-cyan-400" />
              Vast.ai API Key &amp; SSH Key Setup
              <HelpTooltip text="Encrypted locally via OS keyring or Fernet (.fit_secrets.enc). Never saved in fit.yaml or job bundles. Auto-Connect verifies real credit+cash balance, syncs your SSH public key, and imports active rentals." />
            </span>
            <div className="flex flex-wrap items-center gap-2">
              {vastProvider?.has_credentials && (
                <>
                  <Badge tone="success">
                    API Key: {vastProvider.credential_summary.api_key || "••••"}
                  </Badge>
                  <Button
                    size="xs"
                    variant="ghost"
                    onClick={async () => {
                      await api.deleteProviderCredentials("vast_ai");
                      await refreshProviders();
                      await refreshSshKeys();
                      showToast("info", "Cleared Vast.ai API key.");
                    }}
                  >
                    Clear Key
                  </Button>
                </>
              )}
              <Badge tone={sshInfo?.account_has_ssh_key ? "success" : "warning"}>
                {sshInfo?.account_has_ssh_key ? "SSH Key Synced" : "SSH Key Missing on Account"}
              </Badge>
            </div>
          </div>

          {/* API Key row */}
          <div className="flex flex-wrap items-end gap-2">
            <label className="ide-label flex-1 min-w-[240px]">
              1. Vast.ai API Key
              <input
                type="password"
                value={vastKeyInput}
                onChange={(e) => setVastKeyInput(e.target.value)}
                placeholder={vastProvider?.has_credentials ? "Saved — paste new key to rotate" : "Paste Vast.ai API key (or set VAST_API_KEY env var)"}
                className="ide-input w-full mt-1"
              />
            </label>
            <Button
              size="sm"
              variant="secondary"
              loading={savingCred}
              disabled={!vastKeyInput.trim()}
              onClick={handleSaveVastKey}
            >
              Save Key
            </Button>
            <Button
              size="sm"
              variant="primary"
              loading={autoConnecting}
              disabled={!vastKeyInput.trim() && !vastProvider?.configured && !vastProvider?.has_credentials}
              onClick={async () => {
                setAutoConnecting(true);
                try {
                  const res = await api.vastAutoConnect({
                    api_key: vastKeyInput.trim() || undefined,
                    ssh_key_path: vastSshKeyPath.trim() || undefined,
                    sync_ssh: true,
                    import_instances: true,
                  });
                  setVastKeyInput("");
                  await refreshProviders();
                  await refreshSshKeys();
                  await refreshOrphans();
                  const bal = res?.user?.balance;
                  const note = res?.ssh_note ? ` · ${res.ssh_note}` : "";
                  showToast(
                    "success",
                    `Connected Vast.ai${bal != null ? ` ($${Number(bal).toFixed(2)} available)` : ""}${note}`,
                  );
                } catch (err: any) {
                  showToast("error", err?.message || "Vast.ai Auto-Connect failed");
                } finally {
                  setAutoConnecting(false);
                }
              }}
            >
              Auto-Connect Vast.ai
            </Button>
          </div>

          {/* SSH Key row */}
          <div className="pt-2 border-t border-fit-border/60 space-y-2">
            <div className="flex flex-wrap items-end gap-2">
              <label className="ide-label flex-1 min-w-[240px]">
                2. Vast.ai SSH Private Key Path (auto-detected)
                <input
                  value={vastSshKeyPath}
                  onChange={(e) => setVastSshKeyPath(e.target.value)}
                  placeholder="~/.ssh/id_ed25519"
                  className="ide-input w-full mt-1 font-mono"
                  list="fit-detected-ssh-keys"
                />
                <datalist id="fit-detected-ssh-keys">
                  {(sshInfo?.local_keys || []).map((k) => (
                    <option key={k.private_key_path} value={k.private_key_path}>
                      {k.name}
                    </option>
                  ))}
                </datalist>
              </label>
              <Button
                size="sm"
                variant="secondary"
                loading={sshBusy}
                disabled={!vastSshKeyPath.trim()}
                onClick={async () => {
                  setSshBusy(true);
                  try {
                    await api.manageVastSshKey({ action: "save", private_key_path: vastSshKeyPath.trim() });
                    await refreshSshKeys();
                    showToast("success", "Saved SSH private key path.");
                  } catch (err: any) {
                    showToast("error", err?.message || "Failed to save SSH key path");
                  } finally {
                    setSshBusy(false);
                  }
                }}
              >
                Save Path
              </Button>
              <Button
                size="sm"
                variant="secondary"
                loading={sshBusy}
                onClick={async () => {
                  setSshBusy(true);
                  try {
                    const res = await api.manageVastSshKey({ action: "generate" });
                    if (res?.generated?.private_key_path) setVastSshKeyPath(res.generated.private_key_path);
                    await refreshSshKeys();
                    showToast(
                      "success",
                      res?.synced
                        ? "Generated FIT ed25519 keypair and synced public key to Vast.ai."
                        : `Generated FIT ed25519 keypair${res?.sync_error ? ` (sync pending: ${res.sync_error})` : ""}.`,
                    );
                  } catch (err: any) {
                    showToast("error", err?.message || "SSH key generation failed");
                  } finally {
                    setSshBusy(false);
                  }
                }}
              >
                Generate Keypair
              </Button>
              <Button
                size="sm"
                variant="primary"
                loading={sshBusy}
                disabled={!vastProvider?.configured}
                onClick={async () => {
                  setSshBusy(true);
                  try {
                    await api.manageVastSshKey({
                      action: "sync",
                      private_key_path: vastSshKeyPath.trim() || undefined,
                    });
                    await refreshSshKeys();
                    showToast("success", "Synced SSH public key to Vast.ai account.");
                  } catch (err: any) {
                    showToast("error", err?.message || "Failed to sync SSH key to Vast.ai");
                  } finally {
                    setSshBusy(false);
                  }
                }}
              >
                Sync to Vast
              </Button>
            </div>
            {(sshInfo?.local_keys?.length ?? 0) > 0 && (
              <div className="text-[11px] font-mono text-slate-400">
                Detected local key(s):{" "}
                {sshInfo!.local_keys.map((k) => k.name).join(", ")}
                {sshInfo?.account_ssh_preview ? ` · On Vast: ${sshInfo.account_ssh_preview}` : ""}
              </div>
            )}
          </div>
        </PanelSection>
      </Panel>

      {/* Vast.ai Fleet, Rentals & Persistent Volumes */}
      {vastProvider?.configured && (
        <Panel
          padded={false}
          header={
            <SectionHeader
              title="Vast.ai Fleet, Marketplace & Persistent Volumes"
              icon={<Cloud className="h-3.5 w-3.5" />}
              help="Search verified GPUs, rent instances directly, manage running rentals, and create/delete persistent storage volumes."
              right={
                <Button size="xs" variant="secondary" loading={loadingVast} icon={<RefreshCw className="h-3 w-3" />} onClick={refreshVastFleet}>
                  Refresh Fleet
                </Button>
              }
            />
          }
        >
          <PanelSection className="space-y-3">
            {/* Active Rentals */}
            <div className="space-y-1.5">
              <div className="ide-label font-semibold text-slate-300">Active Rentals ({vastInstances.length})</div>
              {vastInstances.length === 0 ? (
                <p className="text-[11px] font-mono text-slate-500">No active Vast.ai rentals.</p>
              ) : (
                <div className="overflow-x-auto border border-fit-border rounded">
                  <table className="ide-table">
                    <thead>
                      <tr className="bg-fit-canvas/50">
                        <th className="pl-2.5">ID / Label</th>
                        <th>GPU</th>
                        <th>Status</th>
                        <th>SSH</th>
                        <th>Rate</th>
                        <th className="text-right pr-2.5">Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {vastInstances.map((inst) => (
                        <tr key={inst.id}>
                          <td className="pl-2.5">
                            <span className="text-slate-100">#{inst.id}</span>{" "}
                            <span className="text-slate-500">{inst.label}</span>
                          </td>
                          <td>{inst.num_gpus}× {inst.gpu_name}</td>
                          <td><Badge tone={inst.status === "running" ? "success" : "warning"}>{inst.status}</Badge></td>
                          <td className="text-slate-400">{inst.ssh_host ? `${inst.ssh_host}:${inst.ssh_port}` : "—"}</td>
                          <td className="text-emerald-300">${inst.dph_total.toFixed(3)}/h</td>
                          <td className="text-right pr-2.5 whitespace-nowrap space-x-1">
                            {inst.status === "running" ? (
                              <Button size="xs" variant="secondary" icon={<Square className="h-3 w-3" />} onClick={() => handleInstanceAction(inst.id, "stop")}>
                                Stop
                              </Button>
                            ) : (
                              <Button size="xs" variant="secondary" icon={<Play className="h-3 w-3" />} onClick={() => handleInstanceAction(inst.id, "start")}>
                                Start
                              </Button>
                            )}
                            <Button size="xs" variant="danger" icon={<Trash2 className="h-3 w-3" />} onClick={() => handleInstanceAction(inst.id, "destroy")}>
                              Destroy
                            </Button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Marketplace Offers */}
            <div className="space-y-1.5 pt-2 border-t border-fit-border">
              <div className="flex flex-wrap items-end gap-2">
                <label className="ide-label">
                  GPU Filter
                  <input value={offerGpuFilter} onChange={(e) => setOfferGpuFilter(e.target.value)} placeholder="RTX 4090" className="ide-input w-28 mt-1" />
                </label>
                <label className="ide-label">
                  Max $/hr
                  <input type="number" step="0.05" value={offerMaxDph} onChange={(e) => setOfferMaxDph(e.target.value)} placeholder="any" className="ide-input w-20 mt-1 tabular-nums" />
                </label>
                <label className="ide-label">
                  Disk GB
                  <input type="number" min={10} value={rentDiskGb} onChange={(e) => setRentDiskGb(e.target.value)} className="ide-input w-20 mt-1 tabular-nums" />
                </label>
                <label className="ide-label">
                  Mount Vol
                  <select value={rentVolumeId} onChange={(e) => setRentVolumeId(e.target.value)} className="ide-input w-28 mt-1">
                    <option value="">None</option>
                    {vastVolumes.map((v) => <option key={v.id} value={String(v.id)}>#{v.id} {v.name}</option>)}
                  </select>
                </label>
                <label className="flex items-center gap-1.5 pb-1 text-[11px] font-mono text-slate-300 cursor-pointer">
                  <input type="checkbox" checked={rentInterruptible} onChange={(e) => setRentInterruptible(e.target.checked)} className="accent-cyan-400" />
                  Spot
                </label>
                <Button size="sm" variant="secondary" loading={loadingVast} onClick={refreshVastFleet}>
                  Search Offers
                </Button>
              </div>
              {vastOffers.length > 0 && (
                <div className="max-h-52 overflow-y-auto fit-scroll border border-fit-border rounded">
                  <table className="ide-table">
                    <thead>
                      <tr className="bg-fit-canvas/50">
                        <th className="pl-2.5">GPU</th>
                        <th>VRAM</th>
                        <th>Disk</th>
                        <th>Net ↓/↑</th>
                        <th>Rel</th>
                        <th>$/hr</th>
                        <th className="text-right pr-2.5">Rent</th>
                      </tr>
                    </thead>
                    <tbody>
                      {vastOffers.map((o) => (
                        <tr key={o.id}>
                          <td className="pl-2.5 text-slate-100">{o.num_gpus}× {o.gpu_name}</td>
                          <td>{o.vram_gb} GB</td>
                          <td>{o.disk_gb} GB</td>
                          <td className="text-slate-400">{Math.round(o.inet_down_mbps)}/{Math.round(o.inet_up_mbps)}</td>
                          <td>{(o.reliability * 100).toFixed(1)}%</td>
                          <td className="text-emerald-300">${o.dph_total.toFixed(3)}</td>
                          <td className="text-right pr-2.5">
                            <Button size="xs" variant="primary" onClick={() => handleRentOffer(o)}>
                              Rent
                            </Button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Persistent Volumes */}
            <div className="space-y-1.5 pt-2 border-t border-fit-border">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="ide-label font-semibold text-slate-300 inline-flex items-center gap-1.5">
                  <HardDrive className="h-3.5 w-3.5 text-cyan-400" />
                  Persistent Volumes ({vastVolumes.length})
                </span>
                <div className="flex items-center gap-1.5">
                  <input value={newVolName} onChange={(e) => setNewVolName(e.target.value)} placeholder="name" className="ide-input w-24 h-6" />
                  <input type="number" min={1} value={newVolSize} onChange={(e) => setNewVolSize(e.target.value)} className="ide-input w-16 h-6 tabular-nums" />
                  <span className="text-[10px] font-mono text-slate-500">GB</span>
                  <Button size="xs" variant="secondary" icon={<Plus className="h-3 w-3" />} onClick={handleCreateVolume}>
                    Create Volume
                  </Button>
                </div>
              </div>
              {vastVolumes.length > 0 && (
                <div className="overflow-x-auto border border-fit-border rounded">
                  <table className="ide-table">
                    <thead>
                      <tr className="bg-fit-canvas/50">
                        <th className="pl-2.5">ID</th>
                        <th>Name</th>
                        <th>Size</th>
                        <th>Status</th>
                        <th className="text-right pr-2.5">Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {vastVolumes.map((v) => (
                        <tr key={v.id}>
                          <td className="pl-2.5">#{v.id}</td>
                          <td className="text-slate-100">{v.name}</td>
                          <td>{v.size_gb} GB</td>
                          <td><Badge tone="neutral">{v.status}</Badge></td>
                          <td className="text-right pr-2.5">
                            <Button
                              size="xs"
                              variant="danger"
                              onClick={async () => {
                                await api.deleteVastVolume(v.id);
                                showToast("info", `Deleted volume #${v.id}.`);
                                refreshVastFleet();
                              }}
                            >
                              Delete
                            </Button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </PanelSection>
        </Panel>
      )}

      {/* Storage Targets Manager */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title={`Artifact Storage Targets (${storageTargets.length})`}
            icon={<Database className="h-3.5 w-3.5" />}
            help="Register Google Drive, S3/R2/B2/GCS, or Hugging Face Hub repos for direct Cloud Storage ↔ Compute Node sync with SHA-256 skip-existing manifests."
          />
        }
      >
        <div className="overflow-x-auto">
          <table className="ide-table">
            <thead>
              <tr>
                <th className="pl-3.5">ID</th>
                <th>Kind</th>
                <th>URI</th>
                <th>Credentials</th>
                <th className="text-right pr-3.5">Actions</th>
              </tr>
            </thead>
            <tbody>
              {storageTargets.map((s) => (
                <tr key={s.id}>
                  <td className="pl-3.5 font-semibold text-slate-100">{s.id}</td>
                  <td><Badge tone="info">{s.kind}</Badge></td>
                  <td className="text-cyan-300 truncate max-w-[260px]" title={s.uri}>{s.uri}</td>
                  <td className="text-slate-400">
                    {s.id === "local" ? "Built-in" : s.has_credentials ? "Encrypted" : "ADC / env"}
                  </td>
                  <td className="text-right pr-3.5 whitespace-nowrap space-x-1">
                    <Button
                      size="xs"
                      variant="secondary"
                      onClick={async () => {
                        try {
                          await api.testQueueStorage(s.id);
                          showToast("success", `Storage target "${s.id}" verified.`);
                        } catch (err: any) {
                          showToast("error", err?.message || "Storage test failed");
                        }
                      }}
                    >
                      Test
                    </Button>
                    {s.id !== "local" && (
                      <Button
                        size="xs"
                        variant="ghost"
                        className="text-rose-300"
                        onClick={async () => {
                          try {
                            await api.deleteQueueStorage(s.id);
                            await refreshProviders();
                            showToast("info", `Deleted storage target "${s.id}".`);
                          } catch (err: any) {
                            showToast("error", err?.message || "Delete failed");
                          }
                        }}
                      >
                        Remove
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <PanelSection className="bg-fit-canvas/40 space-y-2.5">
          <div className="ide-label font-semibold text-slate-300">Add Storage Target</div>
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-2">
            <label className="ide-label">
              ID
              <input value={storageId} onChange={(e) => { setStorageId(e.target.value); setStorageEdited(true); }} placeholder={`hf_${projSlug}`} className="ide-input w-full mt-1" />
            </label>
            <label className="ide-label">
              Type
              <select value={storageKind} onChange={(e) => setStorageKind(e.target.value as any)} className="ide-input w-full mt-1">
                <option value="hf_hub">Hugging Face Hub</option>
                <option value="s3_compatible">S3 / R2 / B2 / GCS</option>
                <option value="gdrive">Google Drive</option>
              </select>
            </label>
            <label className="ide-label sm:col-span-2">
              URI
              <input
                value={storageUri}
                onChange={(e) => { setStorageUri(e.target.value); setStorageEdited(true); }}
                placeholder={
                  storageKind === "hf_hub"
                    ? `hf://owner/${projSlug}`
                    : storageKind === "gdrive"
                    ? `gdrive://FIT/${projSlug}`
                    : `r2://bucket/${projSlug}`
                }
                className="ide-input w-full mt-1"
              />
            </label>
          </div>
          {storageKind === "hf_hub" && (
            <label className="ide-label block max-w-md">
              HF Token (encrypted)
              <input type="password" value={storageToken} onChange={(e) => setStorageToken(e.target.value)} placeholder="hf_..." className="ide-input w-full mt-1" />
            </label>
          )}
          {storageKind === "s3_compatible" && (
            <div className="grid grid-cols-1 sm:grid-cols-5 gap-2">
              <label className="ide-label sm:col-span-2">
                Endpoint URL
                <input value={storageEndpoint} onChange={(e) => setStorageEndpoint(e.target.value)} placeholder="https://<account>.r2.cloudflarestorage.com" className="ide-input w-full mt-1" />
              </label>
              <label className="ide-label">
                Region
                <input value={storageRegion} onChange={(e) => setStorageRegion(e.target.value)} className="ide-input w-full mt-1" />
              </label>
              <label className="ide-label">
                Access Key
                <input type="password" value={storageAccessKey} onChange={(e) => setStorageAccessKey(e.target.value)} className="ide-input w-full mt-1" />
              </label>
              <label className="ide-label">
                Secret Key
                <input type="password" value={storageSecretKey} onChange={(e) => setStorageSecretKey(e.target.value)} className="ide-input w-full mt-1" />
              </label>
              <label className="ide-label sm:col-span-2">
                rclone remote name (optional)
                <input value={storageRcloneRemote} onChange={(e) => setStorageRcloneRemote(e.target.value)} placeholder="r2fit" className="ide-input w-full mt-1" />
              </label>
            </div>
          )}
          <Button
            size="sm"
            variant="primary"
            loading={savingStorage}
            disabled={!storageId.trim() || !storageUri.trim()}
            icon={<Plus className="h-3.5 w-3.5" />}
            onClick={handleSaveStorage}
          >
            Save Storage Target
          </Button>
        </PanelSection>
      </Panel>
    </div>
  );
}
