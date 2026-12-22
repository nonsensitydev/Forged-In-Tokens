import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Cpu,
  HardDrive,
  Play,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useUiStore } from "../stores/useUiStore";
import type { PreflightResult, QueueTaskKind, VastOffer, VastVolume } from "../types/fit";
import { formatBytes } from "../utils/format";
import { Badge, Button, HelpTooltip, Modal } from "./ui";

const JOB_KINDS: Array<{ id: QueueTaskKind; label: string }> = [
  { id: "prep", label: "Data Prep (Clean)" },
  { id: "tokenize", label: "Tokenizer" },
  { id: "pack", label: "Pack Shards" },
  { id: "pretrain", label: "Pretrain Base Model" },
  { id: "sft", label: "SFT Fine-Tune" },
  { id: "eval", label: "Eval Benchmark" },
  { id: "export", label: "Export (HF / GGUF / Card)" },
];

const COLAB_SHAPES = ["T4", "L4", "G4", "A100", "H100", "v5e1", "v6e1"];

export function DispatchJobModal() {
  const {
    dispatchModalOpen,
    dispatchDraft,
    closeDispatchModal,
    providers,
    storageTargets,
    jobs,
    defaultProviderId,
    defaultStorageId,
    enqueueJob,
    refreshProviders,
    setMissionTab,
  } = useQueueStore();
  const activeProject = useProjectStore((s) => s.activeProject);
  const { setWorkspace, showToast } = useUiStore();

  const [kind, setKind] = useState<QueueTaskKind>("pretrain");
  const [providerId, setProviderId] = useState(defaultProviderId || "local_gpu");
  const [storageId, setStorageId] = useState(defaultStorageId || "local");
  const [dependsOn, setDependsOn] = useState<string>("");
  const [runName, setRunName] = useState("fit_run");
  const [maxSteps, setMaxSteps] = useState("");
  const [dataMode, setDataMode] = useState<"packed" | "streaming_parquet">("packed");
  const [streamingTok, setStreamingTok] = useState(false);
  const [datasetPath, setDatasetPath] = useState("");
  const [benchmarkPath, setBenchmarkPath] = useState("");
  const [exportOp, setExportOp] = useState<"hf" | "gguf" | "model_card">("hf");
  const [checkpointPath, setCheckpointPath] = useState("");

  // Provider-specific options
  const [vastOfferId, setVastOfferId] = useState<number | null>(null);
  const [vastDiskGb, setVastDiskGb] = useState("40");
  const [vastInterruptible, setVastInterruptible] = useState(false);
  const [vastMaxDph, setVastMaxDph] = useState("");
  const [vastVolumeId, setVastVolumeId] = useState<string>("");
  const [vastOffers, setVastOffers] = useState<VastOffer[]>([]);
  const [vastVolumes, setVastVolumes] = useState<VastVolume[]>([]);
  const [loadingVast, setLoadingVast] = useState(false);

  const [colabShape, setColabShape] = useState("T4");
  const [colabMountDrive, setColabMountDrive] = useState(true);
  const [sshNodeId, setSshNodeId] = useState("");
  const [sshNodes, setSshNodes] = useState<Array<{ id: string; name: string; device?: string }>>([]);

  // Safety limits
  const [maxRuntimeMin, setMaxRuntimeMin] = useState("");
  const [maxBudgetUsd, setMaxBudgetUsd] = useState("");
  const [maxComputeUnits, setMaxComputeUnits] = useState("");
  const [idleTimeoutMin, setIdleTimeoutMin] = useState("20");
  const [keepAliveOnFailure, setKeepAliveOnFailure] = useState(false);
  const [jumpToMission, setJumpToMission] = useState(true);

  const [preflight, setPreflight] = useState<PreflightResult | null>(null);
  const [preflightErr, setPreflightErr] = useState<string | null>(null);
  const [checkingPreflight, setCheckingPreflight] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!dispatchModalOpen) return;
    refreshProviders();
    const d = dispatchDraft;
    const t = d?.task || {};
    const cfg = useConfigStore.getState().config;
    const arts = useProjectStore.getState().artifacts || [];
    const hasPacked = arts.some((a) => /pack|shards?/i.test(String(a.kind || a.path || "")));
    const hasSources = Boolean(cfg?.data?.sources?.length);
    const nextKind = (d?.taskKind || t.kind || "pretrain") as QueueTaskKind;
    setKind(nextKind);
    const nextProvider = d?.providerId || defaultProviderId || "local_gpu";
    setProviderId(nextProvider);
    setStorageId(d?.storageId || defaultStorageId || "local");
    setDependsOn(d?.dependsOn || "");
    setRunName(String(t.run_name || cfg?.experiment?.run_name || "fit_run"));
    setMaxSteps(t.max_steps ? String(t.max_steps) : "");
    setDataMode(
      t.data_mode === "streaming_parquet"
        ? "streaming_parquet"
        : t.data_mode === "packed"
        ? "packed"
        : !hasPacked && hasSources
        ? "streaming_parquet"
        : "packed",
    );
    setStreamingTok(Boolean(t.streaming));
    if (t.dataset_path) setDatasetPath(String(t.dataset_path));
    if (t.benchmark_path) setBenchmarkPath(String(t.benchmark_path));
    if (t.op) setExportOp(t.op);
    if (t.checkpoint_path) setCheckpointPath(String(t.checkpoint_path));
    if (nextProvider === "vast_ai" && !maxBudgetUsd) setMaxBudgetUsd("5");
    setPreflight(null);
    setPreflightErr(null);
  }, [dispatchModalOpen, dispatchDraft]);

  useEffect(() => {
    if (dispatchModalOpen && providerId === "vast_ai" && !maxBudgetUsd) {
      setMaxBudgetUsd("5");
    }
  }, [dispatchModalOpen, providerId]);

  const vastProvider = providers.find((p) => p.id === "vast_ai");
  const colabProvider = providers.find((p) => p.id === "google_colab");

  const loadVastOptions = async () => {
    if (!vastProvider?.configured) return;
    setLoadingVast(true);
    try {
      const [offerRes, volRes] = await Promise.all([
        api.listVastOffers({
          disk_gb: Number(vastDiskGb) || 40,
          interruptible: vastInterruptible,
          max_dph: vastMaxDph ? Number(vastMaxDph) : undefined,
          limit: 12,
        }),
        api.listVastVolumes().catch(() => ({ volumes: [] })),
      ]);
      setVastOffers(offerRes.offers || []);
      setVastVolumes(volRes.volumes || []);
    } catch {
      setVastOffers([]);
    } finally {
      setLoadingVast(false);
    }
  };

  useEffect(() => {
    if (dispatchModalOpen && providerId === "vast_ai" && vastProvider?.configured) {
      loadVastOptions();
    }
    if (dispatchModalOpen && providerId === "generic_ssh") {
      api
        .listProviderHardware("generic_ssh")
        .then((res) => {
          const hw = res.hardware || [];
          setSshNodes(hw);
          if (hw.length && !sshNodeId) setSshNodeId(hw[0].id);
        })
        .catch(() => setSshNodes([]));
    }
  }, [dispatchModalOpen, providerId, vastInterruptible]);

  const taskPayload = useMemo(() => {
    const base = { ...(dispatchDraft?.task || {}) };
    if (kind === "prep" || kind === "tokenize" || kind === "pack") {
      return {
        kind,
        workers: Number(base.workers || 1),
        streaming: kind === "tokenize" ? streamingTok : false,
        prune_clean_after_pack: kind === "pack" ? Boolean(base.prune_clean_after_pack) : false,
        ...(base.parquet ? { parquet: base.parquet } : {}),
      };
    }
    if (kind === "pretrain") {
      return {
        kind: "pretrain",
        run_name: runName.trim() || "fit_run",
        data_mode: dataMode,
        ...(maxSteps.trim() ? { max_steps: Number(maxSteps) } : {}),
        ...(base.pack_dir ? { pack_dir: base.pack_dir } : {}),
        ...(base.tokenizer_path ? { tokenizer_path: base.tokenizer_path } : {}),
      };
    }
    if (kind === "sft") {
      return {
        ...base,
        kind: "sft",
        dataset_path: datasetPath.trim() || base.dataset_path || "sft.jsonl",
      };
    }
    if (kind === "eval") {
      return {
        ...base,
        kind: "eval",
        benchmark_path: benchmarkPath.trim() || base.benchmark_path || "eval.jsonl",
        ...(checkpointPath.trim() ? { checkpoint_path: checkpointPath.trim() } : {}),
      };
    }
    return {
      ...base,
      kind: "export",
      op: exportOp,
      ...(checkpointPath.trim() ? { checkpoint_path: checkpointPath.trim() } : {}),
    };
  }, [kind, dispatchDraft, streamingTok, runName, dataMode, maxSteps, datasetPath, benchmarkPath, exportOp, checkpointPath]);

  const targetOptions = useMemo(() => {
    if (providerId === "vast_ai") {
      const selected = vastOffers.find((o) => o.id === vastOfferId);
      return {
        ...(vastOfferId ? { offer_id: vastOfferId } : {}),
        ...(selected ? { hourly_rate: selected.dph_total } : {}),
        disk_gb: Number(vastDiskGb) || 40,
        interruptible: vastInterruptible,
        ...(vastMaxDph ? { max_dph: Number(vastMaxDph) } : {}),
        ...(vastVolumeId ? { volume_id: Number(vastVolumeId) } : {}),
      };
    }
    if (providerId === "google_colab") {
      return { runtime_shape: colabShape, mount_drive: colabMountDrive };
    }
    if (providerId === "generic_ssh" && sshNodeId) {
      return { node_id: sshNodeId };
    }
    if (providerId === "auto") {
      return { prefer_cloud: false };
    }
    return {};
  }, [providerId, vastOfferId, vastOffers, vastDiskGb, vastInterruptible, vastMaxDph, vastVolumeId, colabShape, colabMountDrive, sshNodeId]);

  const limitsPayload = useMemo(
    () => ({
      ...(maxRuntimeMin.trim() ? { max_runtime_minutes: Number(maxRuntimeMin) } : {}),
      ...(idleTimeoutMin.trim() ? { idle_timeout_minutes: Number(idleTimeoutMin) } : {}),
      ...(maxBudgetUsd.trim() ? { max_budget_usd: Number(maxBudgetUsd) } : {}),
      ...(maxComputeUnits.trim() ? { max_compute_units: Number(maxComputeUnits) } : {}),
      keep_alive_on_failure: keepAliveOnFailure,
    }),
    [maxRuntimeMin, idleTimeoutMin, maxBudgetUsd, maxComputeUnits, keepAliveOnFailure],
  );

  const runPreflight = async () => {
    if (!activeProject) return;
    setCheckingPreflight(true);
    setPreflightErr(null);
    try {
      const res = await api.preflightQueueJob({
        task: taskPayload,
        provider_id: providerId,
        storage_id: storageId,
        depends_on: dependsOn || null,
        limits: limitsPayload,
        target_options: targetOptions,
      });
      setPreflight(res);
    } catch (err: any) {
      setPreflight(null);
      setPreflightErr(err?.message || "Pre-flight check failed");
    } finally {
      setCheckingPreflight(false);
    }
  };

  useEffect(() => {
    if (!dispatchModalOpen || !activeProject) return;
    const t = window.setTimeout(() => {
      runPreflight();
    }, 250);
    return () => window.clearTimeout(t);
  }, [dispatchModalOpen, activeProject, kind, providerId, storageId, dependsOn, dataMode, vastOfferId, colabShape]);

  const handleEnqueue = async () => {
    if (!activeProject) {
      showToast("error", "Open or create a project first.");
      return;
    }
    setSubmitting(true);
    try {
      const job = await enqueueJob({
        task: taskPayload,
        provider_id: providerId,
        storage_id: storageId,
        depends_on: dependsOn || null,
        limits: limitsPayload,
        target_options: targetOptions,
      });
      showToast("success", `Enqueued ${job.kind} job ${job.id.slice(0, 12)} on ${job.provider_id}.`);
      closeDispatchModal();
      if (jumpToMission) {
        setMissionTab("queue");
        setWorkspace("mission");
      }
    } catch (err: any) {
      showToast("error", err?.message || "Failed to enqueue job");
    } finally {
      setSubmitting(false);
    }
  };

  const projectJobs = jobs.filter(
    (j) =>
      j.project === activeProject &&
      !["COMPLETED", "FAILED", "CANCELLED", "PREEMPTED"].includes(j.state),
  );

  return (
    <Modal
      open={dispatchModalOpen}
      onClose={closeDispatchModal}
      title="Dispatch Job to Mission Control Queue"
      icon={<Sparkles className="h-4 w-4 text-cyan-400" />}
      maxWidth="max-w-3xl"
      footer={
        <div className="flex flex-wrap items-center justify-between gap-2 w-full">
          <label className="flex items-center gap-1.5 text-[11px] font-mono text-slate-400 cursor-pointer">
            <input
              type="checkbox"
              checked={jumpToMission}
              onChange={(e) => setJumpToMission(e.target.checked)}
              className="accent-cyan-400"
            />
            Open Mission Control after queuing
          </label>
          <div className="flex items-center gap-2">
            <Button variant="ghost" onClick={closeDispatchModal}>
              Cancel
            </Button>
            <Button
              variant="secondary"
              loading={checkingPreflight}
              onClick={runPreflight}
              icon={<RefreshCw className="h-3.5 w-3.5" />}
            >
              Re-check Pre-Flight
            </Button>
            <Button
              variant="primary"
              loading={submitting}
              disabled={!activeProject || Boolean(preflightErr)}
              onClick={handleEnqueue}
              icon={<Play className="h-3.5 w-3.5" />}
            >
              Enqueue Job
            </Button>
          </div>
        </div>
      }
    >
      <div className="space-y-3 text-xs">
        {dispatchDraft?.sourceLabel && (
          <div className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1.5 text-[11px] font-mono text-cyan-200">
            Pre-filled from: <strong>{dispatchDraft.sourceLabel}</strong> (frozen fit.yaml snapshot will be attached)
          </div>
        )}

        {/* Row 1: Job Type + Compute + Storage + Dependency */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <label className="ide-label">
            Job Type
            <select
              value={kind}
              onChange={(e) => setKind(e.target.value as QueueTaskKind)}
              className="ide-input w-full mt-1 text-cyan-300"
            >
              {JOB_KINDS.map((jk) => (
                <option key={jk.id} value={jk.id}>
                  {jk.label}
                </option>
              ))}
            </select>
          </label>

          <label className="ide-label">
            Compute Target
            <HelpTooltip text="Pick Auto-Provision to let FIT select the best GPU/provider that fits VRAM, or target a specific machine/cloud." />
            <select
              value={providerId}
              onChange={(e) => setProviderId(e.target.value)}
              className="ide-input w-full mt-1"
            >
              <option value="auto">Auto-Provision (FIT chooses)</option>
              <option value="local_gpu">Local GPU / CPU</option>
              <option value="vast_ai">
                Vast.ai {vastProvider?.configured ? "(Ready)" : "(Add key)"}
              </option>
              <option value="google_colab">
                Google Colab ({colabProvider?.quota?.mode === "cli" ? "CLI" : "Launcher"})
              </option>
              <option value="generic_ssh">Generic SSH Node</option>
            </select>
          </label>

          <label className="ide-label">
            Artifact Storage
            <HelpTooltip text="Large shards and checkpoints sync directly between storage and compute node (zero PC re-upload)." />
            <select
              value={storageId}
              onChange={(e) => setStorageId(e.target.value)}
              className="ide-input w-full mt-1"
            >
              {storageTargets.length ? (
                storageTargets.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.id} ({s.kind})
                  </option>
                ))
              ) : (
                <option value="local">local</option>
              )}
            </select>
          </label>

          <label className="ide-label">
            Chain After Job
            <select
              value={dependsOn}
              onChange={(e) => setDependsOn(e.target.value)}
              className="ide-input w-full mt-1"
            >
              <option value="">None (run immediately)</option>
              {projectJobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.id.slice(0, 10)} · {j.kind} ({j.state})
                </option>
              ))}
            </select>
          </label>
        </div>

        {/* Job-specific concise options */}
        {kind === "pretrain" && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
            <label className="ide-label">
              Run Name
              <input value={runName} onChange={(e) => setRunName(e.target.value)} className="ide-input w-full mt-1" />
            </label>
            <label className="ide-label">
              Max Steps (optional)
              <input
                type="number"
                min={1}
                placeholder="full schedule"
                value={maxSteps}
                onChange={(e) => setMaxSteps(e.target.value)}
                className="ide-input w-full mt-1 tabular-nums"
              />
            </label>
            <label className="ide-label">
              Data Mode
              <select
                value={dataMode}
                onChange={(e) => setDataMode(e.target.value as any)}
                className="ide-input w-full mt-1"
              >
                <option value="packed">Pre-packed shards</option>
                <option value="streaming_parquet">Streaming Parquet</option>
              </select>
            </label>
          </div>
        )}

        {kind === "tokenize" && (
          <label className="flex items-center gap-2 text-[11px] font-mono text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={streamingTok}
              onChange={(e) => setStreamingTok(e.target.checked)}
              className="accent-cyan-400"
            />
            Streaming tokenizer (zero dataset duplication)
          </label>
        )}

        {kind === "sft" && (
          <label className="ide-label">
            Dataset Path (relative to project)
            <input value={datasetPath} onChange={(e) => setDatasetPath(e.target.value)} placeholder="data/sft.jsonl" className="ide-input w-full mt-1" />
          </label>
        )}

        {kind === "eval" && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <label className="ide-label">
              Benchmark JSONL Path
              <input value={benchmarkPath} onChange={(e) => setBenchmarkPath(e.target.value)} placeholder="benchmarks/eval.jsonl" className="ide-input w-full mt-1" />
            </label>
            <label className="ide-label">
              Checkpoint Path (or chain after train job)
              <input value={checkpointPath} onChange={(e) => setCheckpointPath(e.target.value)} placeholder="checkpoints/..." className="ide-input w-full mt-1" />
            </label>
          </div>
        )}

        {kind === "export" && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <label className="ide-label">
              Export Format
              <select value={exportOp} onChange={(e) => setExportOp(e.target.value as any)} className="ide-input w-full mt-1">
                <option value="hf">HuggingFace Safetensors</option>
                <option value="gguf">GGUF</option>
                <option value="model_card">Model Card</option>
              </select>
            </label>
            <label className="ide-label">
              Checkpoint Path (or chain after train job)
              <input value={checkpointPath} onChange={(e) => setCheckpointPath(e.target.value)} placeholder="checkpoints/..." className="ide-input w-full mt-1" />
            </label>
          </div>
        )}

        {/* Vast.ai Offer Picker */}
        {providerId === "vast_ai" && (
          <div className="rounded border border-fit-border bg-fit-canvas/60 p-2.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-slate-200 inline-flex items-center gap-1.5">
                <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                Vast.ai Instance Options
              </span>
              {vastProvider?.configured && (
                <Button size="xs" variant="secondary" loading={loadingVast} onClick={loadVastOptions}>
                  Refresh Offers
                </Button>
              )}
            </div>
            {!vastProvider?.configured ? (
              <div className="text-[11px] font-mono text-amber-300">
                Add your Vast.ai API key in Mission Control → Providers &amp; Storage to browse offers and auto-provision.
              </div>
            ) : (
              <>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                  <label className="ide-label">
                    Disk (GB)
                    <input type="number" min={10} value={vastDiskGb} onChange={(e) => setVastDiskGb(e.target.value)} className="ide-input w-full mt-1 tabular-nums" />
                  </label>
                  <label className="ide-label">
                    Max $/hr
                    <input type="number" step="0.05" placeholder="any" value={vastMaxDph} onChange={(e) => setVastMaxDph(e.target.value)} className="ide-input w-full mt-1 tabular-nums" />
                  </label>
                  <label className="ide-label">
                    Persistent Volume
                    <select value={vastVolumeId} onChange={(e) => setVastVolumeId(e.target.value)} className="ide-input w-full mt-1">
                      <option value="">None (ephemeral)</option>
                      {vastVolumes.map((v) => (
                        <option key={v.id} value={String(v.id)}>
                          #{v.id} {v.name} ({v.size_gb} GB)
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="flex items-center gap-1.5 pt-4 text-[11px] font-mono text-slate-300 cursor-pointer">
                    <input type="checkbox" checked={vastInterruptible} onChange={(e) => setVastInterruptible(e.target.checked)} className="accent-cyan-400" />
                    Spot / Interruptible
                  </label>
                </div>
                {vastOffers.length > 0 && (
                  <div className="max-h-36 overflow-y-auto fit-scroll border border-fit-border rounded">
                    <table className="ide-table">
                      <thead>
                        <tr className="bg-fit-surface">
                          <th className="pl-2">Pick</th>
                          <th>GPU</th>
                          <th>VRAM</th>
                          <th>$/hr</th>
                          <th>Rel</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr
                          className={`cursor-pointer ${vastOfferId === null ? "bg-cyan-500/10" : ""}`}
                          onClick={() => setVastOfferId(null)}
                        >
                          <td className="pl-2">
                            <input type="radio" readOnly checked={vastOfferId === null} className="accent-cyan-400" />
                          </td>
                          <td colSpan={4} className="text-cyan-300">Auto-select cheapest verified offer matching VRAM</td>
                        </tr>
                        {vastOffers.map((o) => (
                          <tr
                            key={o.id}
                            className={`cursor-pointer ${vastOfferId === o.id ? "bg-cyan-500/10" : ""}`}
                            onClick={() => setVastOfferId(o.id)}
                          >
                            <td className="pl-2">
                              <input type="radio" readOnly checked={vastOfferId === o.id} className="accent-cyan-400" />
                            </td>
                            <td className="text-slate-100">{o.num_gpus}× {o.gpu_name}</td>
                            <td>{o.vram_gb} GB</td>
                            <td className="text-emerald-300">${o.dph_total.toFixed(3)}</td>
                            <td className="text-slate-400">{(o.reliability * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* Google Colab options */}
        {providerId === "google_colab" && (
          <div className="rounded border border-fit-border bg-fit-canvas/60 p-2.5 flex flex-wrap items-center gap-3">
            <label className="ide-label">
              Runtime Shape
              <select value={colabShape} onChange={(e) => setColabShape(e.target.value)} className="ide-input ml-2">
                {COLAB_SHAPES.map((s) => (
                  <option key={s} value={s}>{s}</option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-[11px] font-mono text-slate-300 cursor-pointer">
              <input type="checkbox" checked={colabMountDrive} onChange={(e) => setColabMountDrive(e.target.checked)} className="accent-cyan-400" />
              Mount Google Drive
            </label>
            <Badge tone={colabProvider?.quota?.mode === "cli" ? "success" : "warning"}>
              {colabProvider?.quota?.mode === "cli" ? "COLAB CLI READY" : "LAUNCHER .IPYNB FALLBACK"}
            </Badge>
          </div>
        )}

        {/* Generic SSH node options */}
        {providerId === "generic_ssh" && (
          <div className="rounded border border-fit-border bg-fit-canvas/60 p-2.5 flex flex-wrap items-center gap-2">
            <HardDrive className="h-3.5 w-3.5 text-cyan-400" />
            <span className="ide-label">SSH Node:</span>
            {sshNodes.length ? (
              <select value={sshNodeId} onChange={(e) => setSshNodeId(e.target.value)} className="ide-input">
                {sshNodes.map((n) => (
                  <option key={n.id} value={n.id}>
                    {n.name} {n.device ? `(${n.device})` : ""}
                  </option>
                ))}
              </select>
            ) : (
              <span className="text-[11px] font-mono text-amber-300">No SSH nodes registered yet. Add one in the top-bar server menu.</span>
            )}
          </div>
        )}

        {/* Safety Guardrails */}
        <div className="rounded border border-fit-border bg-fit-canvas/40 p-2.5 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-mono font-semibold text-slate-300 uppercase">
            <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
            {providerId === "local_gpu" ? "Runtime Kill Switches" : "Budget & Auto-Teardown Kill Switches"}
          </div>
          <div className={`grid gap-2 ${providerId === "local_gpu" ? "grid-cols-2" : "grid-cols-2 sm:grid-cols-4"}`}>
            <label className="ide-label">
              Max Runtime (min)
              <input type="number" min={1} placeholder="unlimited" value={maxRuntimeMin} onChange={(e) => setMaxRuntimeMin(e.target.value)} className="ide-input w-full mt-1 tabular-nums" />
            </label>
            <label className="ide-label">
              Idle Timeout (min)
              <input type="number" min={1} placeholder="20" value={idleTimeoutMin} onChange={(e) => setIdleTimeoutMin(e.target.value)} className="ide-input w-full mt-1 tabular-nums" />
            </label>
            {providerId !== "local_gpu" && (
              <label className="ide-label">
                Max Budget (USD)
                <input type="number" min={0.1} step="0.5" placeholder="5.00" value={maxBudgetUsd} onChange={(e) => setMaxBudgetUsd(e.target.value)} className="ide-input w-full mt-1 tabular-nums" />
              </label>
            )}
            {providerId === "google_colab" && (
              <label className="ide-label">
                Max Colab CU
                <input type="number" min={1} step="1" placeholder="unlimited" value={maxComputeUnits} onChange={(e) => setMaxComputeUnits(e.target.value)} className="ide-input w-full mt-1 tabular-nums" />
              </label>
            )}
          </div>
          {providerId !== "local_gpu" && (
            <label className="flex items-center gap-1.5 text-[11px] font-mono text-slate-400 cursor-pointer">
              <input type="checkbox" checked={keepAliveOnFailure} onChange={(e) => setKeepAliveOnFailure(e.target.checked)} className="accent-cyan-400" />
              Keep cloud instance alive on failure (default: auto-destroy to prevent billing)
            </label>
          )}
        </div>

        {/* Pre-flight summary */}
        <div className="rounded border border-fit-border bg-fit-surface px-3 py-2 space-y-1.5 font-mono text-[11px] tabular-nums">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-slate-300 font-semibold uppercase text-[10px]">Pre-Flight Summary</span>
            {preflight && (
              <Badge tone="info">Resolved: {preflight.resolved_provider_id}</Badge>
            )}
          </div>
          {preflightErr ? (
            <div className="text-rose-300 flex items-center gap-1.5">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              {preflightErr}
            </div>
          ) : preflight ? (
            <>
              <div className="flex flex-wrap gap-x-5 gap-y-1 text-slate-300">
                <span>
                  Transfer: <strong className="text-cyan-300">{formatBytes(preflight.estimate.transfer_bytes)}</strong>
                </span>
                <span>
                  VRAM:{" "}
                  <strong className={preflight.estimate.vram_fits === false ? "text-rose-300" : "text-emerald-300"}>
                    {preflight.estimate.vram_required_gb != null ? `${preflight.estimate.vram_required_gb} GB` : "—"}
                    {preflight.estimate.vram_fits === true ? " (FITS)" : preflight.estimate.vram_fits === false ? " (TOO SMALL)" : ""}
                  </strong>
                </span>
                <span>
                  Rate:{" "}
                  <strong className="text-emerald-300">
                    {preflight.estimate.hourly_rate > 0
                      ? preflight.estimate.unit === "USD"
                        ? `$${preflight.estimate.hourly_rate.toFixed(3)}/hr`
                        : `${preflight.estimate.hourly_rate.toFixed(2)} CU/hr`
                      : "Free (local)"}
                  </strong>
                </span>
                <span>
                  Est. Total:{" "}
                  <strong className="text-slate-100">
                    {preflight.estimate.total != null
                      ? preflight.estimate.unit === "USD"
                        ? `$${preflight.estimate.total.toFixed(2)}`
                        : `${preflight.estimate.total.toFixed(2)} CU`
                      : "—"}
                  </strong>
                </span>
              </div>
              {preflight.estimate.warnings?.map((w, idx) => (
                <div key={idx} className="text-amber-300 flex items-center gap-1.5">
                  <AlertTriangle className="h-3 w-3 shrink-0" />
                  {w}
                </div>
              ))}
            </>
          ) : (
            <span className="text-slate-500">Checking VRAM fit, transfer size, and rate…</span>
          )}
        </div>
      </div>
    </Modal>
  );
}
