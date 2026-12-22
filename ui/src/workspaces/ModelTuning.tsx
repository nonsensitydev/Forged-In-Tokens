import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  Layers,
  Loader2,
  RefreshCw,
  Repeat,
  Scissors,
  Search,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { PathBrowserModal } from "../components/PathBrowserModal";
import {
  Badge,
  Button,
  HelpTooltip,
  PageHeader,
  Panel,
  PanelSection,
  SectionHeader,
  SegmentedControl,
} from "../components/ui";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import { formatBytes, jobKindLabel } from "../utils/format";

type TuningTab = "import" | "arch" | "prune" | "qat";

interface HfSearchHit {
  repo_id: string;
  downloads: number;
  likes: number;
  gated: boolean;
  private: boolean;
  pipeline_tag: string;
  library_name: string;
  model_type: string | null;
  architectures: string[];
  has_safetensors: boolean;
  param_count: number | null;
  dtypes: string[];
  last_modified: string;
  compatible_hint: "native" | "unknown" | "unsupported";
}

interface WeightInspection {
  source_kind: "hf_hub" | "local_dir";
  source: string;
  repo_id: string | null;
  gated: boolean;
  gated_access_required: boolean;
  downloads: number | null;
  likes: number | null;
  compatible: boolean;
  compatibility_notes: string[];
  has_config_json: boolean;
  has_tokenizer_json: boolean;
  safetensors: {
    shard_count: number;
    total_bytes: number;
    dtypes: string[];
    param_count: number | null;
    files: Array<{ filename: string; size_bytes: number }>;
  };
  gguf_files: Array<{ filename: string; size_bytes: number }>;
  pytorch_bin_files: Array<{ filename: string; size_bytes: number }>;
  config_summary: {
    model_type: string | null;
    architectures: string[];
    d_model: number | null;
    n_layers: number | null;
    n_heads: number | null;
    n_kv_heads: number | null;
    head_dim: number | null;
    mlp_hidden_dim: number | null;
    vocab_size: number | null;
    max_position_embeddings: number | null;
    torch_dtype: string | null;
    tie_word_embeddings: boolean;
  } | null;
  vram_estimates: {
    full_bf16_gb: number;
    lora_bf16_gb: number;
    qlora_4bit_gb: number;
  } | null;
  suggested_name: string;
  suggested_max_seq_len: number;
}

interface CheckpointSummary {
  id: string;
  stage: string;
  step: number;
  path: string;
  posttrain_meta?: {
    arch_adapt?: {
      loop_count?: number;
      mtp_num_predict?: number;
    };
    hf_arch?: {
      model_type?: string;
      n_layers?: number;
      d_model?: number;
      loop_count?: number;
      mtp_num_predict?: number;
    };
    model_type?: string;
    source_repo?: string;
  } | null;
}

interface TuningJob {
  job_id: string;
  kind: string;
  status: string;
  run_id?: string;
  progress?: {
    phase_label?: string;
    message?: string;
    overall_pct?: number | null;
  };
  error?: string | null;
}

const TUNING_JOB_KINDS = new Set([
  "posttrain_import_hf",
  "posttrain_arch_adapt",
  "posttrain_prune",
  "posttrain_qat",
]);

async function tuningFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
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
    const msg =
      typeof parsed?.detail === "string"
        ? parsed.detail
        : parsed?.detail?.message || parsed?.error || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return parsed as T;
}

function formatParamCount(n?: number | null): string {
  if (!n || n <= 0) return "—";
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  return n.toLocaleString();
}

function formatDownloads(n?: number | null): string {
  if (n === undefined || n === null) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

export function ModelTuning({ project }: { project: string | null }) {
  const { setWorkspace, setSftTab, showToast, tuningTab, setTuningTab } = useUiStore();
  const { refreshJobs } = useTelemetryStore();

  const [tab, setTab] = useState<TuningTab>(() => tuningTab || "import");
  useEffect(() => {
    if (tuningTab) {
      setTab(tuningTab);
      setTuningTab(undefined);
    }
  }, [tuningTab, setTuningTab]);
  const [checkpoints, setCheckpoints] = useState<CheckpointSummary[]>([]);
  const [jobs, setJobs] = useState<TuningJob[]>([]);
  const [defaultDatasetPath, setDefaultDatasetPath] = useState("");
  const [loadingMeta, setLoadingMeta] = useState(false);

  // HF Search & Weight Detection state
  const [sourceKind, setSourceKind] = useState<"hf_hub" | "local_dir">("hf_hub");
  const [searchQuery, setSearchQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchResults, setSearchResults] = useState<HfSearchHit[]>([]);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);

  const [source, setSource] = useState("");
  const [ckptName, setCkptName] = useState("");
  const [maxSeqLen, setMaxSeqLen] = useState(2048);
  const [hfToken, setHfToken] = useState("");
  const inspectEpoch = useRef(0);
  const [inspecting, setInspecting] = useState(false);
  const [inspection, setInspection] = useState<WeightInspection | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [importMsg, setImportMsg] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [localBrowseOpen, setLocalBrowseOpen] = useState(false);

  // Architecture Upgrades (Looped Transformers & MTP) state
  const [archParentId, setArchParentId] = useState("");
  const [enableLoop, setEnableLoop] = useState(true);
  const [loopCount, setLoopCount] = useState(2);
  const [loopStartLayer, setLoopStartLayer] = useState("");
  const [loopEndLayer, setLoopEndLayer] = useState("");
  const [loopGate, setLoopGate] = useState(true);
  const [loopStepEmbed, setLoopStepEmbed] = useState(true);
  const [enableMtp, setEnableMtp] = useState(true);
  const [mtpNumPredict, setMtpNumPredict] = useState(2);
  const [mtpLossWeight, setMtpLossWeight] = useState("0.3");
  const [mtpInitFromLast, setMtpInitFromLast] = useState(true);
  const [archTuningMode, setArchTuningMode] = useState<"heads_only" | "qlora" | "lora" | "full">(
    "heads_only",
  );
  const [archQuantize4Bit, setArchQuantize4Bit] = useState(false);
  const [archLoraRank, setArchLoraRank] = useState(16);
  const [archDatasetPath, setArchDatasetPath] = useState("");
  const [archValidationPath, setArchValidationPath] = useState("");
  const [archMaxSteps, setArchMaxSteps] = useState(20);
  const [archLr, setArchLr] = useState("2e-4");
  const [archBatchSize, setArchBatchSize] = useState(2);
  const [archRunName, setArchRunName] = useState("");
  const [archLaunching, setArchLaunching] = useState(false);
  const [archBrowseOpen, setArchBrowseOpen] = useState(false);

  // Pruning state
  const [pruneParentId, setPruneParentId] = useState("");
  const [pruneMethod, setPruneMethod] = useState<
    "wanda" | "magnitude" | "structured_depth" | "structured_width"
  >("wanda");
  const [sparsity, setSparsity] = useState(0.3);
  const [pattern24, setPattern24] = useState(false);
  const [dropLayers, setDropLayers] = useState(2);
  const [widthKeepRatio, setWidthKeepRatio] = useState(0.75);
  const [calibPath, setCalibPath] = useState("");
  const [calibSamples, setCalibSamples] = useState(16);
  const [pruneRunName, setPruneRunName] = useState("");
  const [pruning, setPruning] = useState(false);
  const [pruneBrowseOpen, setPruneBrowseOpen] = useState(false);

  // QAT state
  const [qatParentId, setQatParentId] = useState("");
  const [qatScheme, setQatScheme] = useState<"w4a16" | "w8a16" | "w8a8">("w4a16");
  const [groupSize, setGroupSize] = useState<64 | 128>(64);
  const [qatUseLora, setQatUseLora] = useState(true);
  const [qatLoraRank, setQatLoraRank] = useState(16);
  const [qatMaxSteps, setQatMaxSteps] = useState(50);
  const [qatLr, setQatLr] = useState("1e-5");
  const [qatBatchSize, setQatBatchSize] = useState(2);
  const [qatDatasetPath, setQatDatasetPath] = useState("");
  const [qatRunName, setQatRunName] = useState("");
  const [launchingQat, setLaunchingQat] = useState(false);
  const [qatBrowseOpen, setQatBrowseOpen] = useState(false);

  const loadWorkspaceData = useCallback(async () => {
    if (!project) return;
    setLoadingMeta(true);
    try {
      const qs = `?project_dir=${encodeURIComponent(project)}`;
      const [ckptRes, jobsRes, libRes] = await Promise.all([
        tuningFetch<{ checkpoints: CheckpointSummary[] }>(`/api/posttrain/checkpoints${qs}`).catch(
          () => ({ checkpoints: [] }),
        ),
        tuningFetch<{ jobs: TuningJob[] }>(`/api/posttrain/jobs${qs}`).catch(() => ({ jobs: [] })),
        tuningFetch<{ datasets: Array<{ path: string }> }>(
          `/api/conversations/library${qs}`,
        ).catch(() => ({ datasets: [] })),
      ]);
      const ckpts = ckptRes.checkpoints || [];
      setCheckpoints(ckpts);
      setJobs((jobsRes.jobs || []).filter((j) => TUNING_JOB_KINDS.has(j.kind)));
      const firstDs = libRes.datasets?.[0]?.path || "";
      if (firstDs) {
        setDefaultDatasetPath(firstDs);
        setArchDatasetPath((prev) => prev || firstDs);
        setCalibPath((prev) => prev || firstDs);
        setQatDatasetPath((prev) => prev || firstDs);
      }
      if (ckpts.length > 0) {
        const latest = ckpts[ckpts.length - 1].id;
        setArchParentId((prev) => (prev && ckpts.some((c) => c.id === prev) ? prev : latest));
        setPruneParentId((prev) => (prev && ckpts.some((c) => c.id === prev) ? prev : latest));
        setQatParentId((prev) => (prev && ckpts.some((c) => c.id === prev) ? prev : latest));
      }
    } finally {
      setLoadingMeta(false);
    }
  }, [project]);

  useEffect(() => {
    loadWorkspaceData();
  }, [loadWorkspaceData]);

  useEffect(() => {
    const slug = (project?.split(/[\\/]/).pop() || "fit")
      .toLowerCase()
      .replace(/[^a-z0-9_]+/g, "_")
      .replace(/^_|_$/g, "") || "fit";
    setArchRunName((cur) => {
      if (!cur || /_loop\d+_mtp\d+$/.test(cur)) {
        return `${slug}_loop${enableLoop ? loopCount : 1}_mtp${enableMtp ? mtpNumPredict : 1}`;
      }
      return cur;
    });
  }, [project, enableLoop, loopCount, enableMtp, mtpNumPredict]);

  // Poll active tuning jobs automatically while any are running
  const hasRunningJob = jobs.some((j) => j.status === "running" || j.status === "pending");
  useEffect(() => {
    if (!project || !hasRunningJob) return;
    const id = window.setInterval(() => {
      loadWorkspaceData();
    }, 3000);
    return () => window.clearInterval(id);
  }, [project, hasRunningJob, loadWorkspaceData]);

  const handleSearchHf = async (e?: React.FormEvent) => {
    e?.preventDefault();
    setSearching(true);
    setSearchError(null);
    setHasSearched(true);
    try {
      const token = hfToken.trim();
      const qs = new URLSearchParams({ q: searchQuery.trim(), limit: "24" });
      const res = await tuningFetch<{ models: HfSearchHit[] }>(
        `/api/posttrain/pretrained/search?${qs.toString()}`,
        {
          headers: token ? { "X-HF-Token": token } : undefined,
        },
      );
      setSearchResults(res.models || []);
    } catch (err: any) {
      setSearchError(err?.message || "Search failed.");
      setSearchResults([]);
    } finally {
      setSearching(false);
    }
  };

  const inspectSource = useCallback(
    async (targetSource: string, kind: "hf_hub" | "local_dir") => {
      const clean = targetSource.trim();
      if (!clean) return;
      const epoch = ++inspectEpoch.current;
      setInspecting(true);
      setInspectError(null);
      setInspection(null);
      setImportMsg(null);
      try {
        const token = hfToken.trim();
        const res = await tuningFetch<WeightInspection>("/api/posttrain/pretrained/inspect", {
          method: "POST",
          headers: token ? { "X-HF-Token": token } : undefined,
          body: JSON.stringify({ source: clean, source_kind: kind }),
        });
        if (epoch !== inspectEpoch.current) return;
        setInspection(res);
        if (res.suggested_name) setCkptName(res.suggested_name);
        if (res.suggested_max_seq_len) setMaxSeqLen(res.suggested_max_seq_len);
      } catch (err: any) {
        if (epoch !== inspectEpoch.current) return;
        setInspectError(err?.message || "Could not detect weights for this source.");
      } finally {
        if (epoch === inspectEpoch.current) setInspecting(false);
      }
    },
    [hfToken],
  );

  const handleSelectRepo = (repoId: string) => {
    setSourceKind("hf_hub");
    setSource(repoId);
    const slug = (repoId.split("/").pop() || repoId)
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "");
    setCkptName(slug.slice(0, 32));
    inspectSource(repoId, "hf_hub");
  };

  const handleImport = async () => {
    if (!source.trim()) {
      setImportMsg({ kind: "err", text: "Select a Hugging Face repo or local folder first." });
      return;
    }
    setImporting(true);
    setImportMsg(null);
    try {
      const token = hfToken.trim();
      const res = await tuningFetch<any>("/api/posttrain/pretrained/import", {
        method: "POST",
        headers: token ? { "X-HF-Token": token } : undefined,
        body: JSON.stringify({
          project_dir: project || undefined,
          source: source.trim(),
          source_kind: sourceKind,
          name: ckptName.trim() || undefined,
          max_seq_len: maxSeqLen,
          async_job: !token,
        }),
      });
      setHfToken("");
      if (res.async && res.job?.job_id) {
        showToast("info", `Started model import (${res.job.job_id}).`);
        setImportMsg({
          kind: "ok",
          text: `Import job ${res.job.job_id} running in background — progress shown below.`,
        });
      } else {
        setImportMsg({
          kind: "ok",
          text: `Imported ${res.result?.checkpoint_id || ckptName || "model"} (linked weights).`,
        });
        showToast("success", "Model imported into project checkpoints.");
      }
      await loadWorkspaceData();
      refreshJobs();
    } catch (err: any) {
      setImportMsg({ kind: "err", text: err?.message || "Import failed." });
    } finally {
      setImporting(false);
    }
  };

  const handleArchAdapt = async () => {
    if (!archParentId) {
      showToast("error", "Import or select a parent checkpoint first.");
      return;
    }
    if ((!enableLoop || loopCount < 2) && (!enableMtp || mtpNumPredict < 2)) {
      showToast("error", "Enable Looped Transformer (loops ≥ 2) or MTP (tokens ≥ 2).");
      return;
    }
    if (archMaxSteps > 0 && !archDatasetPath.trim()) {
      showToast("error", "Choose training data or set Max Steps to 0 to convert only.");
      return;
    }
    const lrNum = Number(archLr);
    const mtpW = Number(mtpLossWeight);
    if (!Number.isFinite(lrNum) || lrNum <= 0) {
      showToast("error", "Learning rate must be positive.");
      return;
    }
    if (!Number.isFinite(mtpW) || mtpW < 0) {
      showToast("error", "MTP loss weight must be >= 0.");
      return;
    }
    const startL = loopStartLayer.trim() === "" ? null : Number(loopStartLayer);
    const endL = loopEndLayer.trim() === "" ? null : Number(loopEndLayer);
    if (startL !== null && (!Number.isInteger(startL) || startL < 0)) {
      showToast("error", "Loop start layer must be a non-negative integer.");
      return;
    }
    if (endL !== null && (!Number.isInteger(endL) || endL < 1)) {
      showToast("error", "Loop end layer must be an integer >= 1.");
      return;
    }

    setArchLaunching(true);
    try {
      const res = await tuningFetch<any>("/api/posttrain/arch-adapt/launch", {
        method: "POST",
        body: JSON.stringify({
          project_dir: project || undefined,
          parent_checkpoint_id: archParentId,
          enable_loop: enableLoop,
          loop_count: enableLoop ? loopCount : 1,
          loop_start_layer: enableLoop ? startL : null,
          loop_end_layer: enableLoop ? endL : null,
          loop_gate: enableLoop ? loopGate : false,
          loop_step_embedding: enableLoop ? loopStepEmbed : false,
          enable_mtp: enableMtp,
          mtp_num_predict: enableMtp ? mtpNumPredict : 1,
          mtp_loss_weight: mtpW,
          mtp_init_from_last_layer: mtpInitFromLast,
          tuning_mode: archTuningMode,
          quantize_base_4bit: archTuningMode === "heads_only" ? archQuantize4Bit : archTuningMode === "qlora",
          lora_rank: archLoraRank,
          dataset_path: archMaxSteps > 0 ? archDatasetPath.trim() || undefined : undefined,
          validation_path: archMaxSteps > 0 ? archValidationPath.trim() || undefined : undefined,
          max_steps: archMaxSteps,
          learning_rate: lrNum,
          batch_size: archBatchSize,
          run_name: archRunName.trim() || undefined,
          async_job: true,
        }),
      });
      showToast(
        "info",
        `Started Loop/MTP architecture upgrade (${res.job?.job_id || res.run_id}).`,
      );
      await loadWorkspaceData();
      refreshJobs();
    } catch (err: any) {
      showToast("error", err?.message || "Failed to launch architecture upgrade.");
    } finally {
      setArchLaunching(false);
    }
  };

  const handlePrune = async () => {
    if (!pruneParentId) {
      showToast("error", "Import or select a parent checkpoint first.");
      return;
    }
    setPruning(true);
    try {
      const res = await tuningFetch<any>("/api/posttrain/prune/launch", {
        method: "POST",
        body: JSON.stringify({
          project_dir: project || undefined,
          parent_checkpoint_id: pruneParentId,
          method: pruneMethod,
          sparsity,
          pattern_2_4: pattern24,
          drop_layers: dropLayers,
          width_keep_ratio: widthKeepRatio,
          calibration_path: calibPath.trim() || undefined,
          calibration_samples: calibSamples,
          run_name: pruneRunName.trim() || undefined,
          async_job: true,
        }),
      });
      showToast("info", `Started ${pruneMethod} pruning job (${res.job?.job_id || res.run_id}).`);
      await loadWorkspaceData();
      refreshJobs();
    } catch (err: any) {
      showToast("error", err?.message || "Failed to launch pruning job.");
    } finally {
      setPruning(false);
    }
  };

  const handleQat = async () => {
    if (!qatParentId) {
      showToast("error", "Import or select a parent checkpoint first.");
      return;
    }
    if (!qatDatasetPath.trim()) {
      showToast("error", "Select a training JSONL dataset for QAT.");
      return;
    }
    const lrNum = Number(qatLr);
    if (!Number.isFinite(lrNum) || lrNum <= 0) {
      showToast("error", "Learning rate must be a positive number.");
      return;
    }
    setLaunchingQat(true);
    try {
      const res = await tuningFetch<any>("/api/posttrain/qat/launch", {
        method: "POST",
        body: JSON.stringify({
          project_dir: project || undefined,
          parent_checkpoint_id: qatParentId,
          dataset_path: qatDatasetPath.trim(),
          scheme: qatScheme,
          group_size: groupSize,
          use_lora: qatUseLora,
          lora_rank: qatLoraRank,
          max_steps: qatMaxSteps,
          learning_rate: lrNum,
          batch_size: qatBatchSize,
          run_name: qatRunName.trim() || undefined,
          async_job: true,
        }),
      });
      showToast(
        "info",
        `Started ${qatScheme.toUpperCase()} QAT job (${res.job?.job_id || res.run_id}).`,
      );
      await loadWorkspaceData();
      refreshJobs();
    } catch (err: any) {
      showToast("error", err?.message || "Failed to launch QAT job.");
    } finally {
      setLaunchingQat(false);
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      await tuningFetch(`/api/posttrain/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST",
        body: JSON.stringify({ project_dir: project || undefined }),
      });
      showToast("info", `Cancellation requested for ${jobId}.`);
      loadWorkspaceData();
    } catch (err: any) {
      showToast("error", err?.message || "Cancel failed.");
    }
  };

  const jumpToSftTrain = () => {
    setSftTab("train");
    setWorkspace("conversations");
  };

  const jumpToSftChat = () => {
    setSftTab("chat");
    setWorkspace("conversations");
  };

  const TABS: Array<{ id: TuningTab; label: string; icon: any; guideId?: string }> = [
    { id: "import", label: "Import Model", icon: Download, guideId: "tuning-import-tab" },
    { id: "arch", label: "Loop & MTP", icon: Repeat, guideId: "tuning-arch-tab" },
    { id: "prune", label: "Model Pruning", icon: Scissors },
    { id: "qat", label: "Quantization-Aware (QAT)", icon: ShieldCheck },
  ];

  return (
    <div className="space-y-3">
      <PageHeader
        step="tool"
        icon={<Cpu className="h-4 w-4" />}
        title="Model Tuning"
        help="Import a compatible model, test repeated layers or multi-token prediction, or explore compression. For language or chat quality, start with SFT Training."
        actions={
          <Button
            size="sm"
            variant="ghost"
            icon={<RefreshCw className={`h-3.5 w-3.5 ${loadingMeta ? "animate-spin" : ""}`} />}
            onClick={loadWorkspaceData}
          >
            Refresh
          </Button>
        }
        prevStep={{ label: "SFT Training", workspace: "conversations" }}
        nextStep={{ label: "Mission Control", workspace: "mission" }}
      />

      {!project ? (
        <Panel className="max-w-xl" bodyClassName="space-y-3">
          <h2 className="text-sm font-semibold text-white">Open or Create a FIT Project</h2>
          <p className="text-xs text-slate-300 leading-relaxed">
            Select a project to search &amp; import Hugging Face models, retrofit Looped
            Transformers &amp; MTP, prune checkpoints, or launch QAT runs.
          </p>
          <Button variant="primary" onClick={() => setWorkspace("overview")}>
            Go to Overview
          </Button>
        </Panel>
      ) : (
        <>
          <nav
            aria-label="Model tuning tools"
            className="flex flex-wrap items-center gap-0.5 border-b border-fit-border overflow-x-auto"
          >
            {TABS.map(({ id, label, icon: Icon, guideId }) => {
              const active = id === tab;
              return (
                <button
                  key={id}
                  type="button"
                  data-guide-id={guideId}
                  aria-current={active ? "page" : undefined}
                  onClick={() => setTab(id)}
                  className={`h-8 px-3 text-xs font-mono inline-flex items-center gap-1.5 whitespace-nowrap border-b-2 transition-colors ${
                    active
                      ? "border-cyan-400 text-cyan-300 bg-fit-surface"
                      : "border-transparent text-slate-400 hover:text-slate-100 hover:bg-fit-surface/50"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  {label}
                </button>
              );
            })}
          </nav>

          {/* TAB 1: HF Search + Auto-Detect Weights + Import */}
          {tab === "import" && (
            <Panel
              padded={false}
              header={
                <SectionHeader
                  icon={<Search className="h-3.5 w-3.5" />}
                  title="Hugging Face Model Search & Import"
                  badge="ZERO-COPY"
                  badgeTone="success"
                  help="Search any model on Hugging Face Hub or select a local safetensors folder. FIT automatically inspects available weight shards, architecture dimensions, tokenizer files, and VRAM requirements before importing."
                  right={
                    <SegmentedControl
                      ariaLabel="Model source"
                      value={sourceKind}
                      onChange={(v) => {
                        ++inspectEpoch.current;
                        setInspecting(false);
                        setSourceKind(v);
                        setInspection(null);
                        setInspectError(null);
                        setImportMsg(null);
                      }}
                      options={[
                        { value: "hf_hub", label: "Hugging Face Hub" },
                        { value: "local_dir", label: "Local Folder" },
                      ]}
                    />
                  }
                />
              }
            >
              {sourceKind === "hf_hub" && (
                <PanelSection className="space-y-2.5 bg-fit-canvas/30">
                  <form onSubmit={handleSearchHf} className="grid grid-cols-1 md:grid-cols-12 gap-2 items-end">
                    <label className="md:col-span-7 block">
                      <span className="ide-label block mb-1">Search Hugging Face Models</span>
                      <div className="flex gap-1.5">
                        <input
                          data-guide-id="tuning-hf-search"
                          value={searchQuery}
                          onChange={(e) => setSearchQuery(e.target.value)}
                          placeholder="Type model name or owner/repo (e.g. Qwen2.5, openthaigpt, typhoon, llama)…"
                          className="ide-input-md flex-1 font-mono"
                        />
                        <Button
                          type="submit"
                          variant="primary"
                          size="md"
                          loading={searching}
                          icon={<Search className="h-3.5 w-3.5" />}
                        >
                          Search
                        </Button>
                      </div>
                    </label>

                    <label className="md:col-span-5 block">
                      <span className="ide-label inline-flex items-center gap-1 mb-1">
                        HF Token (optional)
                        <HelpTooltip text="Needed only for gated/private repos (e.g., Meta Llama). Sent in memory via request header and never saved to disk or job files." />
                      </span>
                      <input
                        type="password"
                        autoComplete="off"
                        value={hfToken}
                        onChange={(e) => setHfToken(e.target.value)}
                        placeholder="In-memory only for gated/private repos"
                        className="ide-input-md w-full font-mono"
                      />
                    </label>
                  </form>

                  {searchError && (
                    <p role="alert" className="text-[11px] font-mono text-rose-300">
                      {searchError}
                    </p>
                  )}

                  {hasSearched && !searching && searchResults.length === 0 && !searchError && (
                    <p className="text-[11px] font-mono text-slate-400">
                      No matching text-generation repositories found. Try a broader query or enter
                      an exact <span className="text-slate-200">owner/repo</span> below.
                    </p>
                  )}

                  {searchResults.length > 0 && (
                    <div className="border border-fit-border rounded overflow-hidden">
                      <div className="max-h-60 overflow-y-auto fit-scroll">
                        <table className="w-full text-left border-collapse text-xs">
                          <thead className="sticky top-0 bg-fit-surface border-b border-fit-border text-[10px] font-mono uppercase text-slate-400">
                            <tr>
                              <th className="py-1.5 px-2.5">Repository</th>
                              <th className="py-1.5 px-2">Arch / Params</th>
                              <th className="py-1.5 px-2">Weights</th>
                              <th className="py-1.5 px-2 text-right">Downloads</th>
                              <th className="py-1.5 px-2.5 text-right">Action</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-fit-border/60 font-mono">
                            {searchResults.map((hit) => {
                              const selected = source === hit.repo_id;
                              return (
                                <tr
                                  key={hit.repo_id}
                                  className={`hover:bg-fit-elevated/60 transition-colors ${
                                    selected ? "bg-cyan-950/25" : ""
                                  }`}
                                >
                                  <td className="py-1.5 px-2.5 text-slate-200">
                                    <div className="flex items-center gap-1.5 flex-wrap">
                                      <span className="truncate max-w-[300px]" title={hit.repo_id}>
                                        {hit.repo_id}
                                      </span>
                                      {hit.gated && <Badge tone="warning">GATED</Badge>}
                                    </div>
                                  </td>
                                  <td className="py-1.5 px-2 text-slate-400 whitespace-nowrap">
                                    {hit.model_type || "—"}
                                    {hit.param_count ? ` · ${formatParamCount(hit.param_count)}` : ""}
                                  </td>
                                  <td className="py-1.5 px-2 whitespace-nowrap">
                                    {hit.has_safetensors ? (
                                      <Badge
                                        tone={
                                          hit.compatible_hint === "unsupported" ? "warning" : "success"
                                        }
                                      >
                                        safetensors
                                      </Badge>
                                    ) : (
                                      <Badge tone="neutral">inspect</Badge>
                                    )}
                                  </td>
                                  <td className="py-1.5 px-2 text-right text-slate-400 tabular-nums">
                                    {formatDownloads(hit.downloads)}
                                  </td>
                                  <td className="py-1.5 px-2.5 text-right">
                                    <Button
                                      size="xs"
                                      variant={selected ? "primary" : "secondary"}
                                      onClick={() => handleSelectRepo(hit.repo_id)}
                                    >
                                      {selected ? "Selected" : "Select"}
                                    </Button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </PanelSection>
              )}

              {/* Selected Repo / Local Folder + Weight Detection */}
              <PanelSection className="space-y-3">
                <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end">
                  <label className="md:col-span-6 block">
                    <span className="ide-label block mb-1">
                      {sourceKind === "hf_hub" ? "Selected Hugging Face Repo ID" : "Local Model Folder"}
                    </span>
                    <div className="flex gap-1.5">
                      <input
                        value={source}
                        onChange={(e) => {
                          ++inspectEpoch.current;
                          setInspecting(false);
                          setInspection(null);
                          setInspectError(null);
                          setSource(e.target.value);
                        }}
                        placeholder={
                          sourceKind === "hf_hub"
                            ? "Select from search above or enter owner/repo"
                            : "./models/qwen2.5-7b-instruct"
                        }
                        className="ide-input flex-1 font-mono"
                      />
                      {sourceKind === "local_dir" && (
                        <Button
                          variant="secondary"
                          size="sm"
                          icon={<FolderOpen className="h-3.5 w-3.5" />}
                          onClick={() => setLocalBrowseOpen(true)}
                        >
                          Browse…
                        </Button>
                      )}
                      <Button
                        variant="secondary"
                        size="sm"
                        loading={inspecting}
                        disabled={!source.trim()}
                        onClick={() => inspectSource(source, sourceKind)}
                      >
                        Detect Weights
                      </Button>
                    </div>
                  </label>

                  <label className="md:col-span-3 block">
                    <span className="ide-label inline-flex items-center gap-1 mb-1">
                      Checkpoint Name
                      <HelpTooltip text="Short label saved in this project's checkpoint list. Auto-filled from the selected repository." />
                    </span>
                    <input
                      value={ckptName}
                      onChange={(e) => setCkptName(e.target.value)}
                      placeholder="auto"
                      className="ide-input w-full font-mono"
                    />
                  </label>

                  <label className="md:col-span-3 block">
                    <span className="ide-label block mb-1">Max Context Length</span>
                    <input
                      type="number"
                      min={64}
                      max={32768}
                      step={64}
                      value={maxSeqLen}
                      onChange={(e) => setMaxSeqLen(Math.max(64, Number(e.target.value) || 2048))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                </div>

                {inspecting && (
                  <div className="flex items-center gap-2 text-xs font-mono text-cyan-300 py-1">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Inspecting repository files, config.json, and available weights…
                  </div>
                )}

                {inspectError && (
                  <p role="alert" className="text-[11px] font-mono text-rose-300">
                    {inspectError}
                  </p>
                )}

                {inspection && (
                  <div className="border-t border-fit-border pt-3 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-xs font-mono">
                        <span className="text-slate-300 font-medium">Detected Weights</span>
                        <Badge tone={inspection.compatible ? "success" : "warning"}>
                          {inspection.compatible ? "COMPATIBLE" : "CHECK REQUIRED"}
                        </Badge>
                        {inspection.gated && <Badge tone="warning">GATED</Badge>}
                      </div>
                      <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-400">
                        <span className="inline-flex items-center gap-1">
                          {inspection.has_config_json ? (
                            <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                          ) : (
                            <XCircle className="h-3 w-3 text-rose-400" />
                          )}
                          config.json
                        </span>
                        <span className="inline-flex items-center gap-1">
                          {inspection.has_tokenizer_json ? (
                            <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                          ) : (
                            <XCircle className="h-3 w-3 text-rose-400" />
                          )}
                          tokenizer.json
                        </span>
                        <span className="inline-flex items-center gap-1">
                          {inspection.safetensors.shard_count > 0 ? (
                            <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                          ) : (
                            <XCircle className="h-3 w-3 text-rose-400" />
                          )}
                          safetensors ({inspection.safetensors.shard_count})
                        </span>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-fit-border bg-fit-canvas/50 border border-fit-border rounded text-xs font-mono">
                      <div className="p-2.5 space-y-0.5">
                        <div className="text-[10px] uppercase text-slate-500">Weight Shards</div>
                        <div className="text-slate-100">
                          {inspection.safetensors.shard_count > 0
                            ? `${inspection.safetensors.shard_count} safetensors (${formatBytes(inspection.safetensors.total_bytes)})`
                            : "No safetensors found"}
                        </div>
                        <div className="text-[11px] text-slate-400">
                          Params: {formatParamCount(inspection.safetensors.param_count)}
                          {inspection.safetensors.dtypes.length > 0
                            ? ` · ${inspection.safetensors.dtypes.join(", ")}`
                            : ""}
                        </div>
                        {(inspection.gguf_files.length > 0 ||
                          inspection.pytorch_bin_files.length > 0) && (
                          <div className="text-[10px] text-amber-300">
                            Also in repo:{" "}
                            {[
                              inspection.gguf_files.length > 0
                                ? `${inspection.gguf_files.length} GGUF`
                                : "",
                              inspection.pytorch_bin_files.length > 0
                                ? `${inspection.pytorch_bin_files.length} .bin`
                                : "",
                            ]
                              .filter(Boolean)
                              .join(" · ")}
                          </div>
                        )}
                      </div>

                      <div className="p-2.5 space-y-0.5">
                        <div className="text-[10px] uppercase text-slate-500">Architecture</div>
                        <div className="text-slate-100">
                          {inspection.config_summary?.model_type || "unknown"}
                          {inspection.config_summary?.n_layers && inspection.config_summary?.d_model
                            ? ` · ${inspection.config_summary.n_layers}L × ${inspection.config_summary.d_model}d`
                            : ""}
                        </div>
                        <div className="text-[11px] text-slate-400">
                          {inspection.config_summary?.n_heads
                            ? `Heads ${inspection.config_summary.n_heads}/${inspection.config_summary.n_kv_heads ?? inspection.config_summary.n_heads}`
                            : inspection.gated_access_required ? "Access required" : "Dimensions unavailable"}
                          {inspection.config_summary?.vocab_size
                            ? ` · Vocab ${inspection.config_summary.vocab_size.toLocaleString()}`
                            : ""}
                        </div>
                      </div>

                      <div className="p-2.5 space-y-0.5">
                        <div className="text-[10px] uppercase text-slate-500">
                          Estimated Tuning VRAM
                        </div>
                        {inspection.vram_estimates ? (
                          <>
                            <div className="text-emerald-300">
                              QLoRA 4-bit ~{inspection.vram_estimates.qlora_4bit_gb} GB
                            </div>
                            <div className="text-[11px] text-slate-400">
                              LoRA ~{inspection.vram_estimates.lora_bf16_gb} GB · Full ~
                              {inspection.vram_estimates.full_bf16_gb} GB
                            </div>
                          </>
                        ) : (
                          <div className="text-slate-400">—</div>
                        )}
                      </div>
                    </div>

                    {inspection.compatibility_notes.length > 0 && (
                      <div className="space-y-0.5 text-[11px] font-mono text-slate-300">
                        {inspection.compatibility_notes.map((note, idx) => (
                          <div
                            key={idx}
                            className={inspection.compatible ? "text-emerald-300" : "text-amber-300"}
                          >
                            • {note}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <span className="text-[11px] font-mono text-slate-500">
                    Remote weights download once. FIT references the original files. Choose SFT Training to adapt a language.
                  </span>
                  <Button
                    variant="primary"
                    data-guide-id="tuning-import-btn"
                    loading={importing}
                    disabled={!source.trim() || inspecting || (inspection !== null && (!inspection.compatible || inspection.gated_access_required))}
                    onClick={handleImport}
                    icon={<Download className="h-3.5 w-3.5" />}
                  >
                    {importing ? "Importing…" : "Import Model"}
                  </Button>
                </div>

                {importMsg && (
                  <p
                    role="status"
                    className={`text-[11px] font-mono ${
                      importMsg.kind === "ok" ? "text-emerald-300" : "text-rose-300"
                    }`}
                  >
                    {importMsg.text}
                  </p>
                )}
              </PanelSection>
            </Panel>
          )}

          {/* TAB 2: Architecture Upgrades (Looped Transformers & MTP Retrofit) */}
          {tab === "arch" && (
            <Panel
              padded={false}
              header={
                <SectionHeader
                  icon={<Repeat className="h-3.5 w-3.5" />}
                  title="Looped Transformers & Multi-Token Prediction (MTP) — Adapt Existing Checkpoint"
                  badge="RETROFIT"
                  badgeTone="info"
                  help="Retrofits an already-trained checkpoint with recurrent loop depth or MTP heads. To design a brand-new looped/MTP model for pretraining from scratch, use Model & Config."
                  right={
                    <Button
                      size="xs"
                      variant="ghost"
                      onClick={() => useUiStore.getState().setWorkspace("config")}
                      title="Open Model & Config to configure loops/MTP for a fresh model"
                    >
                      New model config →
                    </Button>
                  }
                />
              }
            >
              <PanelSection className="space-y-3">
                <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end">
                  <label className="md:col-span-5 block">
                    <span className="ide-label block mb-1">Parent Checkpoint (Existing Model)</span>
                    <select
                      value={archParentId}
                      onChange={(e) => setArchParentId(e.target.value)}
                      className="ide-input w-full font-mono"
                    >
                      {!checkpoints.length && (
                        <option value="">No checkpoints — import a model first</option>
                      )}
                      {checkpoints.map((c) => (
                        <option key={c.id} value={c.id}>
                          [{c.stage}] {c.id} (s{c.step})
                        </option>
                      ))}
                    </select>
                    {!checkpoints.length && (
                      <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
                        <Button size="xs" variant="secondary" onClick={() => setTab("import")}>
                          Import Model →
                        </Button>
                        <Button size="xs" variant="ghost" onClick={() => setWorkspace("mission")}>
                          Train Base Model →
                        </Button>
                      </div>
                    )}
                  </label>

                  <div className="md:col-span-7 flex flex-wrap items-center justify-end gap-2">
                    <SegmentedControl
                      ariaLabel="Architecture retrofit tuning mode"
                      value={archTuningMode}
                      onChange={setArchTuningMode}
                      options={[
                        { value: "heads_only", label: "Heads & Gates Only" },
                        { value: "qlora", label: "QLoRA + Heads" },
                        { value: "lora", label: "LoRA + Heads" },
                        { value: "full", label: "Full" },
                      ]}
                      help="Heads & Gates Only freezes the base model and trains only the new loop gates, step embeddings, and MTP heads (lowest VRAM). QLoRA + Heads quantizes the base to 4-bit NF4 and co-adapts both backbone LoRA weights and new heads."
                    />
                  </div>
                </div>

                {/* Split Row: Looped Transformer vs Multi-Token Prediction */}
                <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-fit-border border-y border-fit-border py-3 gap-4">
                  {/* Left: Looped Transformer */}
                  <div className="space-y-2.5 lg:pr-4">
                    <div className="flex items-center justify-between">
                      <label className="inline-flex items-center gap-2 text-xs font-mono font-medium text-slate-100 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={enableLoop}
                          onChange={(e) => setEnableLoop(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        Looped Transformer (Recurrent Depth)
                        <HelpTooltip text="Repeats shared layers. Extra passes cost more time and can make replies worse." />
                      </label>
                      {enableLoop && <Badge tone="info">{loopCount}× passes</Badge>}
                    </div>

                    <div
                      className={`grid grid-cols-3 gap-2 ${
                        enableLoop ? "" : "opacity-45 pointer-events-none"
                      }`}
                    >
                      <label className="block">
                        <span className="ide-label block mb-1">Loop Count</span>
                        <input
                          type="number"
                          min={2}
                          max={16}
                          value={loopCount}
                          onChange={(e) =>
                            setLoopCount(Math.min(16, Math.max(2, Number(e.target.value) || 2)))
                          }
                          className="ide-input w-full tabular-nums"
                        />
                      </label>
                      <label className="block">
                        <span className="ide-label inline-flex items-center gap-1 mb-1">
                          Start Layer
                          <HelpTooltip text="Leave blank for automatic middle core (layer 1..L-1)." />
                        </span>
                        <input
                          value={loopStartLayer}
                          onChange={(e) => setLoopStartLayer(e.target.value)}
                          placeholder="auto"
                          className="ide-input w-full tabular-nums font-mono"
                        />
                      </label>
                      <label className="block">
                        <span className="ide-label inline-flex items-center gap-1 mb-1">
                          End Layer
                          <HelpTooltip text="Exclusive end layer index. Leave blank for auto (L-1)." />
                        </span>
                        <input
                          value={loopEndLayer}
                          onChange={(e) => setLoopEndLayer(e.target.value)}
                          placeholder="auto"
                          className="ide-input w-full tabular-nums font-mono"
                        />
                      </label>
                    </div>

                    <div
                      className={`flex flex-wrap items-center gap-4 text-xs text-slate-300 ${
                        enableLoop ? "" : "opacity-45 pointer-events-none"
                      }`}
                    >
                      <label className="inline-flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={loopGate}
                          onChange={(e) => setLoopGate(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        Zero-init residual gate
                        <HelpTooltip text="Starts the extra pass at zero influence. Train the gates to learn how much of it to use." />
                      </label>
                      <label className="inline-flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={loopStepEmbed}
                          onChange={(e) => setLoopStepEmbed(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        Per-loop step embeddings
                      </label>
                    </div>
                  </div>

                  {/* Right: Multi-Token Prediction (MTP) */}
                  <div className="space-y-2.5 pt-3 lg:pt-0 lg:pl-4">
                    <div className="flex items-center justify-between">
                      <label className="inline-flex items-center gap-2 text-xs font-mono font-medium text-slate-100 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={enableMtp}
                          onChange={(e) => setEnableMtp(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        Multi-Token Prediction (MTP)
                        <HelpTooltip text="Trains extra heads to predict later tokens. Regular chat still generates one token at a time." />
                      </label>
                      {enableMtp && <Badge tone="info">{mtpNumPredict} tokens</Badge>}
                    </div>

                    <div
                      className={`grid grid-cols-2 gap-2 ${
                        enableMtp ? "" : "opacity-45 pointer-events-none"
                      }`}
                    >
                      <label className="block">
                        <span className="ide-label block mb-1">Tokens to Predict (k)</span>
                        <input
                          type="number"
                          min={2}
                          max={8}
                          value={mtpNumPredict}
                          onChange={(e) =>
                            setMtpNumPredict(Math.min(8, Math.max(2, Number(e.target.value) || 2)))
                          }
                          className="ide-input w-full tabular-nums"
                        />
                      </label>
                      <label className="block">
                        <span className="ide-label block mb-1">MTP Loss Weight (λ)</span>
                        <input
                          value={mtpLossWeight}
                          onChange={(e) => setMtpLossWeight(e.target.value)}
                          className="ide-input w-full tabular-nums font-mono"
                        />
                      </label>
                    </div>

                    <div
                      className={`flex flex-wrap items-center gap-4 text-xs text-slate-300 ${
                        enableMtp ? "" : "opacity-45 pointer-events-none"
                      }`}
                    >
                      <label className="inline-flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={mtpInitFromLast}
                          onChange={(e) => setMtpInitFromLast(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        Warm-start MTP blocks from last layer
                        <HelpTooltip text="Keep an existing compatible prediction head when available. Initialize new heads from the final layer where shapes match." />
                      </label>
                    </div>
                  </div>
                </div>

                {/* Warmup Training & Launch */}
                <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end">
                  <label className="md:col-span-5 block">
                    <span className="ide-label inline-flex items-center gap-1 mb-1">
                      Warmup Dataset (JSONL, optional if steps = 0)
                      <HelpTooltip text='Accepts either FIT conversation JSONL or plain {"text": "..."} JSONL. Set Max Steps = 0 to convert the checkpoint structure immediately without warmup steps.' />
                    </span>
                    <div className="flex gap-1.5">
                      <input
                        value={archDatasetPath}
                        onChange={(e) => setArchDatasetPath(e.target.value)}
                        placeholder={defaultDatasetPath || "Chat or text JSONL for training"}
                        className="ide-input flex-1 font-mono"
                      />
                      <Button
                        variant="secondary"
                        size="sm"
                        icon={<FolderOpen className="h-3.5 w-3.5" />}
                        onClick={() => setArchBrowseOpen(true)}
                      >
                        Browse…
                      </Button>
                    </div>
                  </label>

                  {archMaxSteps > 0 && (
                    <label className="md:col-span-6 block">
                      <span className="ide-label block mb-1">Validation JSONL (optional)</span>
                      <input className="ide-input w-full" value={archValidationPath}
                        onChange={e => setArchValidationPath(e.target.value)}
                        placeholder="Separate examples in the same format" />
                    </label>
                  )}
                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Max Steps (0=Convert)</span>
                    <input
                      type="number"
                      min={0}
                      value={archMaxSteps}
                      onChange={(e) => setArchMaxSteps(Math.max(0, Number(e.target.value) || 0))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Learning Rate</span>
                    <input
                      value={archLr}
                      onChange={(e) => setArchLr(e.target.value)}
                      className="ide-input w-full font-mono tabular-nums"
                    />
                  </label>

                  <label className="md:col-span-1 block">
                    <span className="ide-label block mb-1">Batch</span>
                    <input
                      type="number"
                      min={1}
                      value={archBatchSize}
                      onChange={(e) => setArchBatchSize(Math.max(1, Number(e.target.value) || 2))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Run Name</span>
                    <input
                      value={archRunName}
                      onChange={(e) => setArchRunName(e.target.value)}
                      placeholder="optional"
                      className="ide-input w-full font-mono"
                    />
                  </label>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2.5 pt-1">
                  <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
                    {archTuningMode === "heads_only" && (
                      <label className="inline-flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={archQuantize4Bit}
                          onChange={(e) => setArchQuantize4Bit(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        4-bit NF4 frozen base (saves VRAM on 7B+ models)
                      </label>
                    )}
                    {(archTuningMode === "lora" || archTuningMode === "qlora") && (
                      <label className="inline-flex items-center gap-1.5">
                        <span className="ide-label">LoRA Rank</span>
                        <input
                          type="number"
                          min={1}
                          max={256}
                          value={archLoraRank}
                          onChange={(e) =>
                            setArchLoraRank(Math.max(1, Number(e.target.value) || 16))
                          }
                          className="ide-input w-16 tabular-nums"
                        />
                      </label>
                    )}
                  </div>

                  <Button
                    variant="primary"
                    loading={archLaunching}
                    disabled={!archParentId || (!enableLoop && !enableMtp)}
                    onClick={handleArchAdapt}
                    icon={<Repeat className="h-3.5 w-3.5" />}
                  >
                    {archMaxSteps === 0 ? "Convert Checkpoint" : "Apply Upgrade & Warm Up"}
                  </Button>
                </div>
              </PanelSection>
            </Panel>
          )}

          {/* TAB 3: Model Pruning */}
          {tab === "prune" && (
            <Panel
              padded={false}
              header={
                <SectionHeader
                  icon={<Scissors className="h-3.5 w-3.5" />}
                  title="Model Pruning"
                  help="Pruning can hurt quality. Zeroing individual weights does not reduce the size of dense files. Check validation results before using a pruned copy."
                  right={
                    <Button
                      variant="ghost"
                      size="xs"
                      onClick={jumpToSftTrain}
                      icon={<ArrowRight className="h-3 w-3" />}
                    >
                      Recover with QLoRA
                    </Button>
                  }
                />
              }
            >
              <PanelSection className="space-y-3">
                <SegmentedControl
                  ariaLabel="Pruning method"
                  value={pruneMethod}
                  onChange={setPruneMethod}
                  options={[
                    { value: "wanda", label: "Wanda" },
                    { value: "magnitude", label: "Magnitude" },
                    { value: "structured_depth", label: "Prune Layers" },
                    { value: "structured_width", label: "Prune MLP Width" },
                  ]}
                  help="Wanda weights parameters by activation magnitude; Magnitude zeroes small weights directly; Prune Layers drops low-influence middle blocks; Prune MLP Width slices hidden width rounded to multiples of 16."
                />

                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 items-end">
                  <label className="block lg:col-span-2">
                    <span className="ide-label block mb-1">Parent Checkpoint</span>
                    <select
                      value={pruneParentId}
                      onChange={(e) => setPruneParentId(e.target.value)}
                      className="ide-input w-full font-mono"
                    >
                      {!checkpoints.length && <option value="">No checkpoints available</option>}
                      {checkpoints.map((c) => (
                        <option key={c.id} value={c.id}>
                          [{c.stage}] {c.id} (s{c.step})
                        </option>
                      ))}
                    </select>
                    {!checkpoints.length && (
                      <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
                        <Button size="xs" variant="secondary" onClick={() => setTab("import")}>
                          Import Model →
                        </Button>
                        <Button size="xs" variant="ghost" onClick={() => setWorkspace("mission")}>
                          Train Base Model →
                        </Button>
                      </div>
                    )}
                  </label>

                  {(pruneMethod === "wanda" || pruneMethod === "magnitude") && (
                    <>
                      <label className="block">
                        <span className="ide-label block mb-1">
                          Sparsity ({Math.round(sparsity * 100)}%)
                        </span>
                        <input
                          type="number"
                          min={0.05}
                          max={0.9}
                          step={0.05}
                          disabled={pattern24}
                          value={pattern24 ? 0.5 : sparsity}
                          onChange={(e) =>
                            setSparsity(Math.min(0.9, Math.max(0.05, Number(e.target.value) || 0.3)))
                          }
                          className="ide-input w-full tabular-nums disabled:opacity-50"
                        />
                      </label>
                      <label className="flex items-center gap-2 h-7 text-xs text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={pattern24}
                          onChange={(e) => setPattern24(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        2:4 semi-structured (50%)
                      </label>
                    </>
                  )}

                  {pruneMethod === "structured_depth" && (
                    <label className="block">
                      <span className="ide-label inline-flex items-center gap-1 mb-1">
                        Drop Layers
                        <HelpTooltip text="Removes the lowest-influence middle transformer blocks while keeping the first and last bookend layers intact." />
                      </span>
                      <input
                        type="number"
                        min={1}
                        max={64}
                        value={dropLayers}
                        onChange={(e) => setDropLayers(Math.max(1, Number(e.target.value) || 2))}
                        className="ide-input w-full tabular-nums"
                      />
                    </label>
                  )}

                  {pruneMethod === "structured_width" && (
                    <label className="block">
                      <span className="ide-label inline-flex items-center gap-1 mb-1">
                        Width Keep Ratio
                        <HelpTooltip text="Fraction of each MLP hidden dimension to retain (rounded down to a multiple of 16 for GPU alignment)." />
                      </span>
                      <input
                        type="number"
                        min={0.25}
                        max={0.95}
                        step={0.05}
                        value={widthKeepRatio}
                        onChange={(e) =>
                          setWidthKeepRatio(
                            Math.min(0.95, Math.max(0.25, Number(e.target.value) || 0.75)),
                          )
                        }
                        className="ide-input w-full tabular-nums"
                      />
                    </label>
                  )}
                </div>

                <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end">
                  <label className="md:col-span-6 block">
                    <span className="ide-label inline-flex items-center gap-1 mb-1">
                      Calibration Dataset (optional)
                      <HelpTooltip text="Small JSONL/Parquet sample used to measure layer activations for Wanda, Depth, and Width pruning." />
                    </span>
                    <div className="flex gap-1.5">
                      <input
                        value={calibPath}
                        onChange={(e) => setCalibPath(e.target.value)}
                        placeholder={defaultDatasetPath || "Optional JSONL or Parquet file"}
                        className="ide-input flex-1 font-mono"
                      />
                      <Button
                        variant="secondary"
                        size="sm"
                        icon={<FolderOpen className="h-3.5 w-3.5" />}
                        onClick={() => setPruneBrowseOpen(true)}
                      >
                        Browse…
                      </Button>
                    </div>
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Samples</span>
                    <input
                      type="number"
                      min={1}
                      max={256}
                      value={calibSamples}
                      onChange={(e) => setCalibSamples(Math.max(1, Number(e.target.value) || 16))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Run Name</span>
                    <input
                      value={pruneRunName}
                      onChange={(e) => setPruneRunName(e.target.value)}
                      placeholder="optional"
                      className="ide-input w-full font-mono"
                    />
                  </label>

                  <div className="md:col-span-2 flex justify-end">
                    <Button
                      variant="primary"
                      loading={pruning}
                      disabled={!pruneParentId}
                      onClick={handlePrune}
                      icon={<Scissors className="h-3.5 w-3.5" />}
                    >
                      Run Pruning
                    </Button>
                  </div>
                </div>
              </PanelSection>
            </Panel>
          )}

          {/* TAB 4: Quantization-Aware Training (QAT) */}
          {tab === "qat" && (
            <Panel
              padded={false}
              header={
                <SectionHeader
                  icon={<ShieldCheck className="h-3.5 w-3.5" />}
                  title="Quantization-Aware Training (QAT)"
                  help="Fine-tune while simulating 4-bit or 8-bit rounding with straight-through gradients so the model stays accurate after quantization."
                />
              }
            >
              <PanelSection className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <SegmentedControl
                    ariaLabel="QAT scheme"
                    value={qatScheme}
                    onChange={setQatScheme}
                    options={[
                      { value: "w4a16", label: "W4A16 (4-bit weights)" },
                      { value: "w8a16", label: "W8A16 (8-bit weights)" },
                      { value: "w8a8", label: "W8A8 (int8 weights+acts)" },
                    ]}
                  />
                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <label className="inline-flex items-center gap-1.5 text-slate-300">
                      <span className="ide-label">Group Size</span>
                      <select
                        value={groupSize}
                        onChange={(e) => setGroupSize(Number(e.target.value) === 128 ? 128 : 64)}
                        className="ide-input w-20 tabular-nums"
                      >
                        <option value={64}>64</option>
                        <option value={128}>128</option>
                      </select>
                    </label>
                    <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={qatUseLora}
                        onChange={(e) => setQatUseLora(e.target.checked)}
                        className="accent-cyan-400"
                      />
                      Use LoRA
                    </label>
                    {qatUseLora && (
                      <label className="inline-flex items-center gap-1.5 text-slate-300">
                        <span className="ide-label">Rank</span>
                        <input
                          type="number"
                          min={1}
                          max={256}
                          value={qatLoraRank}
                          onChange={(e) => setQatLoraRank(Math.max(1, Number(e.target.value) || 16))}
                          className="ide-input w-16 tabular-nums"
                        />
                      </label>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end">
                  <label className="md:col-span-4 block">
                    <span className="ide-label block mb-1">Parent Checkpoint</span>
                    <select
                      value={qatParentId}
                      onChange={(e) => setQatParentId(e.target.value)}
                      className="ide-input w-full font-mono"
                    >
                      {!checkpoints.length && <option value="">No checkpoints available</option>}
                      {checkpoints.map((c) => (
                        <option key={c.id} value={c.id}>
                          [{c.stage}] {c.id} (s{c.step})
                        </option>
                      ))}
                    </select>
                    {!checkpoints.length && (
                      <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
                        <Button size="xs" variant="secondary" onClick={() => setTab("import")}>
                          Import Model →
                        </Button>
                        <Button size="xs" variant="ghost" onClick={() => setWorkspace("mission")}>
                          Train Base Model →
                        </Button>
                      </div>
                    )}
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Max Steps</span>
                    <input
                      type="number"
                      min={1}
                      value={qatMaxSteps}
                      onChange={(e) => setQatMaxSteps(Math.max(1, Number(e.target.value) || 50))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Learning Rate</span>
                    <input
                      value={qatLr}
                      onChange={(e) => setQatLr(e.target.value)}
                      className="ide-input w-full font-mono tabular-nums"
                    />
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Batch Size</span>
                    <input
                      type="number"
                      min={1}
                      value={qatBatchSize}
                      onChange={(e) => setQatBatchSize(Math.max(1, Number(e.target.value) || 2))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>

                  <label className="md:col-span-2 block">
                    <span className="ide-label block mb-1">Run Name</span>
                    <input
                      value={qatRunName}
                      onChange={(e) => setQatRunName(e.target.value)}
                      placeholder="optional"
                      className="ide-input w-full font-mono"
                    />
                  </label>
                </div>

                <div className="flex flex-wrap items-end justify-between gap-2.5">
                  <label className="flex-1 min-w-[260px] block">
                    <span className="ide-label block mb-1">Training Dataset (JSONL)</span>
                    <div className="flex gap-1.5">
                      <input
                        value={qatDatasetPath}
                        onChange={(e) => setQatDatasetPath(e.target.value)}
                        placeholder={defaultDatasetPath || "Select JSONL conversation file"}
                        className="ide-input flex-1 font-mono"
                      />
                      <Button
                        variant="secondary"
                        size="sm"
                        icon={<FolderOpen className="h-3.5 w-3.5" />}
                        onClick={() => setQatBrowseOpen(true)}
                      >
                        Browse…
                      </Button>
                    </div>
                  </label>

                  <Button
                    variant="primary"
                    loading={launchingQat}
                    disabled={!qatParentId || !qatDatasetPath.trim()}
                    onClick={handleQat}
                    icon={<ShieldCheck className="h-3.5 w-3.5" />}
                  >
                    Start QAT
                  </Button>
                </div>
              </PanelSection>
            </Panel>
          )}

          {/* Bottom Split: Project Checkpoints + Active Tuning Jobs */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <Panel
              padded={false}
              header={
                <SectionHeader
                  icon={<Layers className="h-3.5 w-3.5" />}
                  title={`Project Checkpoints (${checkpoints.length})`}
                  right={
                    <Button size="xs" variant="ghost" onClick={jumpToSftChat}>
                      Chat &amp; Compare →
                    </Button>
                  }
                />
              }
            >
              {checkpoints.length === 0 ? (
                <PanelSection>
                  <p className="text-xs font-mono text-slate-500">
                    No checkpoints yet. Search &amp; import a model from Hugging Face above or train
                    a base model in Mission Control.
                  </p>
                </PanelSection>
              ) : (
                <div className="max-h-52 overflow-y-auto fit-scroll">
                  <table className="w-full text-left border-collapse text-xs font-mono">
                    <tbody className="divide-y divide-fit-border/60">
                      {[...checkpoints].reverse().map((c) => {
                        const aa = c.posttrain_meta?.arch_adapt || c.posttrain_meta?.hf_arch;
                        const loops = aa?.loop_count && aa.loop_count > 1 ? aa.loop_count : null;
                        const mtp =
                          aa?.mtp_num_predict && aa.mtp_num_predict > 1
                            ? aa.mtp_num_predict
                            : null;
                        return (
                          <tr key={c.id} className="hover:bg-fit-elevated/40">
                            <td className="py-1.5 px-3 text-slate-200 truncate max-w-[200px]">
                              {c.id}
                            </td>
                            <td className="py-1.5 px-2 whitespace-nowrap">
                              <div className="flex items-center gap-1">
                                <Badge tone="neutral">{c.stage}</Badge>
                                {loops && <Badge tone="info">{loops}× loop</Badge>}
                                {mtp && <Badge tone="info">MTP-{mtp}</Badge>}
                              </div>
                            </td>
                            <td className="py-1.5 px-3 text-right text-slate-400 tabular-nums">
                              step {c.step}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </Panel>

            <Panel
              padded={false}
              header={
                <SectionHeader
                  icon={<Cpu className="h-3.5 w-3.5" />}
                  title={`Tuning Jobs (${jobs.length})`}
                />
              }
            >
              {jobs.length === 0 ? (
                <PanelSection>
                  <p className="text-xs font-mono text-slate-500">
                    No tuning jobs launched yet. Import, Loop/MTP, Pruning, and QAT jobs appear here
                    with live status.
                  </p>
                </PanelSection>
              ) : (
                <div className="max-h-52 overflow-y-auto fit-scroll divide-y divide-fit-border/60">
                  {jobs.slice(0, 12).map((j) => {
                    const active = j.status === "running" || j.status === "pending";
                    const pct = j.progress?.overall_pct;
                    return (
                      <div key={j.job_id} className="px-3 py-2 space-y-1 text-xs font-mono">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-slate-200 truncate">
                            {jobKindLabel(j.kind)}{" "}
                            <span className="text-slate-500">({j.job_id.slice(0, 12)})</span>
                          </span>
                          <div className="flex items-center gap-1.5">
                            <Badge
                              tone={
                                j.status === "completed"
                                  ? "success"
                                  : j.status === "failed"
                                  ? "danger"
                                  : active
                                  ? "info"
                                  : "warning"
                              }
                            >
                              {j.status}
                            </Badge>
                            {active && (
                              <Button
                                size="xs"
                                variant="ghost"
                                onClick={() => handleCancelJob(j.job_id)}
                              >
                                Cancel
                              </Button>
                            )}
                          </div>
                        </div>
                        {j.progress?.message && (
                          <div className="text-[11px] text-slate-400 truncate">
                            {j.progress.message}
                          </div>
                        )}
                        {active && typeof pct === "number" && (
                          <div className="h-1 bg-fit-border rounded overflow-hidden">
                            <div
                              className="h-full bg-cyan-400 transition-all"
                              style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                            />
                          </div>
                        )}
                        {j.error && <div className="text-[11px] text-rose-300">{j.error}</div>}
                      </div>
                    );
                  })}
                </div>
              )}
            </Panel>
          </div>

          <PathBrowserModal
            open={localBrowseOpen}
            mode="directory"
            title="Select Local Model Folder"
            subtitle="Folder containing config.json, tokenizer.json, and safetensors weights"
            initialPath={sourceKind === "local_dir" ? source : ""}
            onSelect={(p) => {
              setSource(p);
              const leaf = p.split(/[\\/]/).filter(Boolean).pop() || "";
              if (leaf) {
                setCkptName(leaf.toLowerCase().replace(/[^a-z0-9]+/g, "_").slice(0, 32));
              }
              setLocalBrowseOpen(false);
              inspectSource(p, "local_dir");
            }}
            onClose={() => setLocalBrowseOpen(false)}
          />

          <PathBrowserModal
            open={archBrowseOpen}
            mode="file"
            title="Select Warmup Dataset"
            subtitle="JSONL conversation dataset or plain text JSONL for Loop/MTP adaptation"
            extensions={["jsonl", "ndjson"]}
            initialPath={archDatasetPath}
            onSelect={(p) => {
              setArchDatasetPath(p);
              setArchBrowseOpen(false);
            }}
            onClose={() => setArchBrowseOpen(false)}
          />

          <PathBrowserModal
            open={pruneBrowseOpen}
            mode="file"
            title="Select Calibration File"
            subtitle="JSONL or Parquet sample for activation-aware pruning"
            extensions={["jsonl", "ndjson", "parquet"]}
            initialPath={calibPath}
            onSelect={(p) => {
              setCalibPath(p);
              setPruneBrowseOpen(false);
            }}
            onClose={() => setPruneBrowseOpen(false)}
          />

          <PathBrowserModal
            open={qatBrowseOpen}
            mode="file"
            title="Select QAT Dataset"
            subtitle="JSONL conversation dataset for quantization-aware fine-tuning"
            extensions={["jsonl", "ndjson"]}
            initialPath={qatDatasetPath}
            onSelect={(p) => {
              setQatDatasetPath(p);
              setQatBrowseOpen(false);
            }}
            onClose={() => setQatBrowseOpen(false)}
          />
        </>
      )}
    </div>
  );
}
