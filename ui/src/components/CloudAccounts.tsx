import { useEffect, useState } from "react";
import { Cloud, ExternalLink, KeyRound, Server, Terminal, Upload } from "lucide-react";
import { LOCAL_NODE_ID } from "../api/client";
import { useQueueStore } from "../stores/useQueueStore";
import { useServerStore } from "../stores/useServerStore";
import { useUiStore } from "../stores/useUiStore";
import {
  Badge,
  Button,
  HelpTooltip,
  Panel,
  PanelSection,
  SectionHeader,
  SegmentedControl,
} from "./ui";

async function send(path: string, key: string, body: object) {
  const r = await fetch("/api/server/local/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-FIT-Provider-Key": key.trim() },
    body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) {
    throw Error(typeof data.detail === "string" ? data.detail : "Check your settings and retry.");
  }
  return data;
}

export function StorageCheck({
  provider,
  location,
  ready,
}: {
  provider: string;
  location: string;
  ready: boolean;
}) {
  const [key, setKey] = useState("");
  const [message, setMessage] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [checked, setChecked] = useState(false);
  const [busy, setBusy] = useState(false);
  const local = useServerStore(
    (s) => s.activeNodeId === LOCAL_NODE_ID && s.serverMode === "local",
  );

  if (!local) {
    return (
      <div className="rounded-sm border-l-2 border-amber-400 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
        Switch to Local to verify storage access and upload from this computer.
      </div>
    );
  }

  async function check(upload = false) {
    if (
      upload &&
      !confirm(
        `Upload packed training data, tokenizer, and plan to ${location}? Storage and transfer charges may apply.`,
      )
    ) {
      return;
    }
    setBusy(true);
    setMessage(null);
    setChecked(false);
    try {
      await send(upload ? "transfer" : "account", key, { provider, location });
      setChecked(!upload);
      setMessage({
        kind: "ok",
        text: upload
          ? "Upload started. Follow progress in the bottom status bar and keep FIT running."
          : "Private destination verified. Upload requires write access.",
      });
      if (upload) setKey("");
    } catch (e) {
      setMessage({ kind: "err", text: String(e) });
    } finally {
      setBusy(false);
    }
  }

  const keyLabel =
    provider === "hf"
      ? "Hugging Face write token"
      : provider === "sb"
        ? "Supabase service role JWT"
        : "Google OAuth access token";

  return (
    <div className="space-y-2.5">
      <label className="block">
        <span className="ide-label inline-flex items-center gap-1 mb-1">
          {keyLabel}
          <HelpTooltip
            text={
              provider === "gs"
                ? "Optional — leave blank to use local Application Default Credentials. Keys are sent in memory only and never written to disk."
                : "Sent in memory only to check access or upload. Never written to saved plans or logs."
            }
          />
        </span>
        <input
          className="ide-input w-full font-mono"
          type="password"
          autoComplete="off"
          placeholder={provider === "gs" ? "Optional (blank uses local gcloud auth)" : "In-memory only"}
          value={key}
          disabled={busy}
          onChange={(e) => {
            setKey(e.target.value);
            setChecked(false);
            setMessage(null);
          }}
        />
      </label>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant="secondary"
          loading={busy}
          disabled={!location || (provider !== "gs" && !key)}
          onClick={() => check()}
          icon={<Cloud className="h-3.5 w-3.5" />}
        >
          {busy ? "Connecting…" : "Check Storage"}
        </Button>
        {checked && ready && (
          <Button
            variant="primary"
            onClick={() => check(true)}
            icon={<Upload className="h-3.5 w-3.5" />}
          >
            Upload Packed Data
          </Button>
        )}
      </div>
      {message && (
        <p
          role="status"
          className={`text-[11px] font-mono ${
            message.kind === "ok" ? "text-emerald-300" : "text-rose-300"
          }`}
        >
          {message.text}
        </p>
      )}
    </div>
  );
}

interface VastGpuOffer {
  gpu: string;
  min_hourly_usd: number;
  median_hourly_usd: number;
  offers: number;
}

interface ProviderInfoResponse {
  colab?: {
    name: string;
    pricing_url: string;
    console_url: string;
    live_pricing_tiers?: string[] | null;
    check_credits_note?: string;
    supports_api_balance?: boolean;
  };
  vast?: {
    name: string;
    pricing_url: string;
    keys_url: string;
    billing_url: string;
    live_gpu_prices?: VastGpuOffer[] | null;
    supports_api_balance?: boolean;
  };
  ssh_gpu?: {
    name: string;
    pricing_url: string;
    console_url: string;
    supports_api_balance?: boolean;
  };
}

type Instance = { id: number; gpu: string; host: string; port: number; hourly: number | null };
type ProviderTab = "colab" | "vast" | "ssh_gpu";

function ExternalDocLink({ href, label }: { href: string; label: string }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="inline-flex items-center gap-1 text-[11px] font-mono text-cyan-300 hover:text-cyan-200 underline underline-offset-2"
    >
      {label}
      <ExternalLink className="h-3 w-3 shrink-0" />
    </a>
  );
}

export function CloudProviderGuides({
  storageProvider,
  storageLocation,
}: {
  storageProvider: string;
  storageLocation: string;
}) {
  const [providerTab, setProviderTab] = useState<ProviderTab>("colab");
  const [info, setInfo] = useState<ProviderInfoResponse | null>(null);
  const [loadingInfo, setLoadingInfo] = useState(false);

  const [key, setKey] = useState("");
  const [instances, setInstances] = useState<Instance[]>([]);
  const [credit, setCredit] = useState<number | undefined>(undefined);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  const setWorkspace = useUiStore((s) => s.setWorkspace);
  const setMissionTab = useQueueStore((s) => s.setMissionTab);
  const local = useServerStore(
    (s) => s.activeNodeId === LOCAL_NODE_ID && s.serverMode === "local",
  );

  useEffect(() => {
    let alive = true;
    setLoadingInfo(true);
    fetch("/api/server/local/provider-info")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (alive && data) setInfo(data);
      })
      .catch(() => {
        // Offline or unavailable — guide links remain usable via defaults.
      })
      .finally(() => {
        if (alive) setLoadingInfo(false);
      });
    return () => {
      alive = false;
    };
  }, []);

  async function checkVast() {
    setBusy(true);
    setMessage("");
    setCredit(undefined);
    setInstances([]);
    try {
      const d = await send("account", key, {
        provider: "vast",
        list_instances: true,
      });
      setCredit(typeof d.balance === "number" ? d.balance : undefined);
      setKey("");
      setInstances(Array.isArray(d.instances) ? d.instances : []);
      if (!Array.isArray(d.instances)) {
        setMessage("Balance fetched. Could not list running GPUs — check key read permissions.");
      } else if (!d.instances.length) {
        setMessage("No running SSH machines found on your account.");
      }
    } catch (e) {
      setMessage(String(e));
    } finally {
      setBusy(false);
    }
  }

  const dest = storageLocation ? `${storageProvider}://${storageLocation}` : "<provider>://<bucket/path>";

  return (
    <div data-guide-id="hybrid-provider-guides">
      <Panel
        padded={false}
        header={
          <SectionHeader
            icon={<Server className="h-3.5 w-3.5" />}
            title="Provider Setup & Training Guides"
            help="Step-by-step guides for checking your credits and running training on each cloud provider. No manual billing or unit math required — FIT reads public rates or account balances directly where APIs allow."
            right={
              <SegmentedControl
                ariaLabel="Cloud provider guide"
                value={providerTab}
                onChange={setProviderTab}
                options={[
                  { value: "colab", label: "Google Colab (TPU / GPU)" },
                  { value: "vast", label: "Vast.ai (Rented GPU)" },
                  { value: "ssh_gpu", label: "RunPod / Custom SSH" },
                ]}
              />
            }
          />
        }
      >
        {providerTab === "colab" && (
          <>
            <PanelSection className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-100">
                    {info?.colab?.name || "Google Colab (TPU / GPU)"}
                  </span>
                  <Badge tone="neutral">NO PUBLIC BALANCE API</Badge>
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <ExternalDocLink
                    href={info?.colab?.console_url || "https://colab.research.google.com/"}
                    label="Open Colab"
                  />
                  <ExternalDocLink
                    href={info?.colab?.pricing_url || "https://colab.research.google.com/signup/pricing"}
                    label="Colab Pricing"
                  />
                </div>
              </div>

              {info?.colab?.live_pricing_tiers && info.colab.live_pricing_tiers.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="ide-label mr-1">Public Tiers</span>
                  {info.colab.live_pricing_tiers.map((tier) => (
                    <Badge key={tier} tone="info">
                      {tier}
                    </Badge>
                  ))}
                </div>
              )}

              <p className="text-xs text-slate-300 leading-relaxed">
                {info?.colab?.check_credits_note ||
                  "Open any Colab notebook and select Runtime → View resources to check your remaining Compute Units and live burn rate for the active TPU or GPU."}
              </p>
            </PanelSection>

            <PanelSection className="bg-fit-canvas/30 space-y-2">
              <div className="ide-label">How to Train on Colab</div>
              <ol className="list-decimal pl-5 space-y-1.5 text-xs text-slate-300 leading-relaxed">
                <li>
                  Finish local packing and stability checks above, then select a private storage bucket and
                  run <code className="font-mono text-cyan-300">upload</code> once from this computer.
                </li>
                <li>
                  In Colab, choose <b className="text-slate-100">Runtime → Change runtime type</b> and select{" "}
                  <b className="text-slate-100">v6e-1 TPU</b> (or a high-memory GPU). Check{" "}
                  <b className="text-slate-100">Runtime → View resources</b> to confirm units and burn rate.
                </li>
                <li>
                  Install FIT and authenticate your private bucket inside the Colab session, then launch:
                  <code className="block mt-1 px-2 py-1.5 rounded-sm bg-fit-canvas font-mono text-[11px] text-cyan-200 select-all">
                    python -m fit.hybrid.cloud train --storage {dest}
                  </code>
                </li>
                <li>
                  Before disconnecting or when your time limit finishes, export the latest checkpoint back
                  to storage, download locally, run cooldown, and continue in{" "}
                  <b className="text-slate-100">SFT &amp; Adaptation</b>.
                </li>
              </ol>
            </PanelSection>
          </>
        )}

        {providerTab === "vast" && (
          <>
            <PanelSection className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-100">
                    {info?.vast?.name || "Vast.ai (Rented GPU)"}
                  </span>
                  <Badge tone="success">AUTO BALANCE API</Badge>
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <Button
                    size="xs"
                    variant="secondary"
                    onClick={() => {
                      setMissionTab("providers");
                      setWorkspace("mission");
                    }}
                  >
                    Open Full Vast.ai Manager →
                  </Button>
                  <ExternalDocLink
                    href={info?.vast?.keys_url || "https://cloud.vast.ai/manage-keys/"}
                    label="Manage API Keys"
                  />
                  <ExternalDocLink
                    href={info?.vast?.billing_url || "https://cloud.vast.ai/billing/"}
                    label="Billing & Credits"
                  />
                  <ExternalDocLink
                    href={info?.vast?.pricing_url || "https://cloud.vast.ai/"}
                    label="Marketplace"
                  />
                </div>
              </div>

              {!local ? (
                <div className="rounded-sm border-l-2 border-amber-400 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
                  Switch to Local to check your Vast.ai balance and discover running GPUs.
                </div>
              ) : (
                <div className="flex flex-wrap items-end gap-2">
                  <label className="flex-1 min-w-[240px]">
                    <span className="ide-label inline-flex items-center gap-1 mb-1">
                      Vast.ai API Key
                      <HelpTooltip text="Used once in memory to fetch your account credit balance and running SSH instances. Never stored on disk and never rents anything." />
                    </span>
                    <input
                      className="ide-input w-full font-mono"
                      type="password"
                      autoComplete="off"
                      placeholder="Paste key from Manage API Keys"
                      disabled={busy}
                      value={key}
                      onChange={(e) => {
                        setKey(e.target.value);
                        setCredit(undefined);
                        setInstances([]);
                        setMessage("");
                      }}
                    />
                  </label>
                  <Button
                    variant="primary"
                    loading={busy}
                    disabled={!key}
                    onClick={checkVast}
                    icon={<KeyRound className="h-3.5 w-3.5" />}
                  >
                    {busy ? "Checking…" : "Check credit & running GPUs"}
                  </Button>
                </div>
              )}

              {credit !== undefined && (
                <div className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums">
                  <span className="text-slate-400">Available credit:</span>
                  <Badge tone={credit > 0 ? "success" : "danger"}>${credit.toFixed(2)}</Badge>
                </div>
              )}

              {message && (
                <p role="status" className="text-[11px] font-mono text-amber-200">
                  {message}
                </p>
              )}

              {instances.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="ide-table">
                    <thead>
                      <tr>
                        <th>Instance</th>
                        <th>GPU</th>
                        <th>SSH Endpoint</th>
                        <th>Rate</th>
                        <th className="text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {instances.map((inst) => (
                        <tr key={inst.id}>
                          <td className="font-mono text-slate-300">#{inst.id}</td>
                          <td className="text-slate-100">{inst.gpu}</td>
                          <td className="font-mono text-slate-400">
                            {inst.host}:{inst.port}
                          </td>
                          <td className="font-mono tabular-nums text-emerald-300">
                            {inst.hourly ? `$${inst.hourly.toFixed(3)}/h` : "—"}
                          </td>
                          <td className="text-right">
                            <Button
                              variant="secondary"
                              size="xs"
                              icon={<Terminal className="h-3 w-3" />}
                              onClick={() =>
                                window.dispatchEvent(
                                  new CustomEvent("fit:add-server", { detail: inst }),
                                )
                              }
                            >
                              Set up SSH
                            </Button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </PanelSection>

            {info?.vast?.live_gpu_prices && info.vast.live_gpu_prices.length > 0 && (
              <PanelSection className="bg-fit-canvas/30 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="ide-label">Live On-Demand Market Rates</span>
                  <span className="text-[10px] font-mono text-slate-500">
                    Fetched from public Vast.ai offers
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="ide-table">
                    <thead>
                      <tr>
                        <th>GPU</th>
                        <th>Min $/hr</th>
                        <th>Median $/hr</th>
                        <th>Offers</th>
                      </tr>
                    </thead>
                    <tbody>
                      {info.vast.live_gpu_prices.map((row) => (
                        <tr key={row.gpu}>
                          <td className="font-medium text-slate-100">{row.gpu}</td>
                          <td className="font-mono tabular-nums text-emerald-300">
                            ${row.min_hourly_usd.toFixed(3)}
                          </td>
                          <td className="font-mono tabular-nums text-slate-300">
                            ${row.median_hourly_usd.toFixed(3)}
                          </td>
                          <td className="font-mono tabular-nums text-slate-400">{row.offers}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </PanelSection>
            )}

            <PanelSection className="space-y-1.5">
              <div className="ide-label">How to Train on Vast.ai</div>
              <ol className="list-decimal pl-5 space-y-1 text-xs text-slate-300 leading-relaxed">
                <li>
                  Rent a verified Linux GPU instance with SSH enabled on the Vast.ai Marketplace.
                </li>
                <li>
                  Paste your API key above to verify balance and list running instances — or add the SSH
                  host/port directly via the top-bar server menu.
                </li>
                <li>
                  Click <b className="text-slate-100">Set up SSH</b>; FIT automatically installs itself on
                  the remote host over the SSH tunnel if missing.
                </li>
                <li>
                  Destroy or stop your rental in Vast.ai Billing when finished to end charges.
                </li>
              </ol>
              {loadingInfo && (
                <p className="text-[10px] font-mono text-slate-500">Refreshing live market rates…</p>
              )}
            </PanelSection>
          </>
        )}

        {providerTab === "ssh_gpu" && (
          <>
            <PanelSection className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-100">
                    {info?.ssh_gpu?.name || "RunPod / Custom Linux SSH GPU"}
                  </span>
                  <Badge tone="info">AUTO-INSTALL OVER SSH</Badge>
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <ExternalDocLink
                    href={info?.ssh_gpu?.console_url || "https://www.runpod.io/console/pods"}
                    label="RunPod Console"
                  />
                  <ExternalDocLink
                    href={info?.ssh_gpu?.pricing_url || "https://www.runpod.io/pricing"}
                    label="RunPod Pricing"
                  />
                </div>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                Use any Linux GPU machine (RunPod, Lambda, Paperspace, or a lab box) with SSH key login.
                Check credit balance and hourly billing directly in your provider&apos;s console.
              </p>
            </PanelSection>

            <PanelSection className="bg-fit-canvas/30 space-y-2.5">
              <div className="ide-label">Connect &amp; Train Steps</div>
              <ol className="list-decimal pl-5 space-y-1.5 text-xs text-slate-300 leading-relaxed">
                <li>
                  Deploy a Linux CUDA pod and confirm SSH key access works from your terminal.
                </li>
                <li>
                  Copy the SSH host, port, and username from your provider console (and note your host key
                  fingerprint).
                </li>
                <li>
                  Click <b className="text-slate-100">Add SSH Server</b> below. If FIT is not installed on
                  the remote machine yet, enable automatic install over SSH.
                </li>
                <li>
                  Once connected in the top-bar server menu, run training normally and stop/terminate the
                  pod in your provider console when done.
                </li>
              </ol>
              {local && (
                <div>
                  <Button
                    variant="primary"
                    icon={<Terminal className="h-3.5 w-3.5" />}
                    onClick={() => window.dispatchEvent(new Event("fit:add-server"))}
                  >
                    Add SSH Server
                  </Button>
                </div>
              )}
            </PanelSection>
          </>
        )}
      </Panel>
    </div>
  );
}
