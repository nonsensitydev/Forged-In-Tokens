import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Columns2,
  GitMerge,
  MessageSquare,
  Play,
  RefreshCw,
  Send,
  Square,
  Trash2,
} from "lucide-react";
import { ApiError } from "../api/client";
import { QueueTargetBar } from "../components/QueueTargetBar";
import { useUiStore } from "../stores/useUiStore";
import {
  Badge,
  Button,
  HelpTooltip,
  Panel,
  PanelSection,
  SectionHeader,
  SegmentedControl,
  Toolbar,
  type BadgeTone,
} from "../components/ui";
import { formatDuration } from "../utils/format";
import { weatherTools } from "./toolSample";

export interface PostTrainProps {
  projectDir: string;
  datasetPath: string;
  validationPath: string;
  activeTab: WorkspaceTab;
  setActiveTab: (key: WorkspaceTab) => void;
  datasetKind?: "SFT" | "DPO";
  refreshKey?: number;
  focusJobId?: string;
  onFocusJobHandled?: () => void;
}

type Call = { id: string; function: { name: string; arguments: string }; type: "function" };
interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  tool_calls?: Call[];
  tool_call_id?: string;
  content: string;
}

interface ChatTemplateState {
  preset: string;
  system_header: string;
  user_header: string;
  assistant_header: string;
  turn_separator: string;
  default_system_prompt: string;
  add_bos: boolean;
  append_eos_to_assistant: boolean;
}

interface CheckpointItem {
  id: string;
  run_id: string;
  parent_id: string | null;
  step: number;
  tokens_seen: number;
  phase: string;
  stage: string;
  path: string;
  abs_path: string;
  created_at: string;
  posttrain_meta?: Record<string, any> | null;
}

interface TemplatePreset {
  preset: string;
  label: string;
  system_header: string;
  user_header: string;
  assistant_header: string;
  turn_separator: string;
  add_bos: boolean;
  append_eos_to_assistant: boolean;
}

type WorkspaceTab = "template" | "train" | "jobs" | "chat";
type StageKind = "sft" | "dpo";
type TuningMethod = "full" | "lora" | "qlora";

const ATTN_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"];
const ALL_LINEAR_TARGETS = [
  ...ATTN_TARGETS,
  "gate_proj",
  "up_proj",
  "down_proj",
];

function stageBadgeTone(stage: string): BadgeTone {
  const s = stage.toLowerCase();
  if (s.includes("qlora") || s.includes("lora")) return "info";
  if (s.includes("pretrained")) return "success";
  if (s.includes("prune") || s.includes("qat")) return "warning";
  if (s.includes("dpo") || s.includes("sft")) return "success";
  return "neutral";
}

function isAdapterCheckpoint(c: CheckpointItem): boolean {
  const s = (c.stage || "").toLowerCase();
  return s === "lora" || s === "qlora" || Boolean(c.posttrain_meta?.is_adapter);
}

function jobKindLabel(kind: string): string {
  switch (kind) {
    case "posttrain_sft":
      return "SFT";
    case "posttrain_dpo":
      return "DPO";
    case "posttrain_compare":
      return "COMPARE";
    case "posttrain_import_hf":
      return "IMPORT HF";
    case "posttrain_qat":
      return "QAT";
    case "posttrain_prune":
      return "PRUNE";
    default:
      return kind.replace("posttrain_", "").toUpperCase();
  }
}

async function ptRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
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

function buildQuery(params: Record<string, string | number | boolean | undefined>): string {
  const qs = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") {
      qs.set(key, String(value));
    }
  }
  const encoded = qs.toString();
  return encoded ? `?${encoded}` : "";
}

function isJobRunning(job: any | null | undefined): boolean {
  if (!job) return false;
  return job.status === "starting" || job.status === "running" || job.status === "cancelling";
}

function escapeVisibleText(text: string): string {
  return text.replace(/\r/g, "\\r").replace(/\n/g, "\\n\n");
}

function LossSparkline({
  points,
  valPoints,
}: {
  points: { step: number; value: number }[];
  valPoints?: { step: number; value: number }[];
}) {
  if (!points.length) {
    return (
      <div className="h-24 flex items-center justify-center text-xs font-mono text-slate-500 rounded-sm bg-fit-canvas">
        Waiting for first logged step
      </div>
    );
  }

  const allVals = [
    ...points.map((p) => p.value),
    ...(valPoints || []).map((p) => p.value),
  ].filter((v) => Number.isFinite(v));
  const minY = Math.min(...allVals);
  const maxY = Math.max(...allVals);
  const spanY = Math.max(1e-6, maxY - minY);
  const minX = points[0].step;
  const maxX = Math.max(points[points.length - 1].step, minX + 1);

  const width = 420;
  const height = 108;
  const padX = 10;
  const padY = 12;

  const toXY = (pt: { step: number; value: number }) => {
    const x = padX + ((pt.step - minX) / (maxX - minX)) * (width - 2 * padX);
    const y = height - padY - ((pt.value - minY) / spanY) * (height - 2 * padY);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  };

  const trainPath = points.map((p, i) => `${i === 0 ? "M" : "L"}${toXY(p)}`).join(" ");
  const valPath =
    valPoints && valPoints.length
      ? valPoints.map((p, i) => `${i === 0 ? "M" : "L"}${toXY(p)}`).join(" ")
      : "";

  return (
    <div className="rounded-sm bg-fit-canvas p-2.5">
      <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-1 tabular-nums">
        <span>Loss ({points.length} steps)</span>
        <span>
          {minY.toFixed(4)} – {maxY.toFixed(4)}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-24 overflow-visible"
        role="img"
        aria-label="Training loss curve"
      >
        <path
          d={trainPath}
          fill="none"
          stroke="#22D3EE"
          strokeWidth="2"
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        {valPath && (
          <path
            d={valPath}
            fill="none"
            stroke="#10B981"
            strokeWidth="2"
            strokeDasharray="4 3"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}
      </svg>
    </div>
  );
}

const DEFAULT_SAMPLE_MESSAGES: ChatMessage[] = [
  { role: "system", content: "You are a helpful, concise assistant." },
  { role: "user", content: "สวัสดีครับ ช่วยอธิบายเรื่องการนอนหลับสั้นๆ หน่อยครับ" },
  {
    role: "assistant",
    content: "การนอนหลับที่เพียงพอช่วยฟื้นฟูสมอง เสริมความจำ และปรับสมดุลร่างกายครับ",
  },
  { role: "user", content: "ควรนอนวันละกี่ชั่วโมงดีครับ?" },
  { role: "assistant", content: "ผู้ใหญ่ส่วนใหญ่ควรนอนประมาณ 7 ถึง 9 ชั่วโมงต่อคืนครับ" },
];

export default function PostTrain({
  projectDir,
  datasetPath,
  validationPath,
  activeTab,
  setActiveTab,
  datasetKind,
  refreshKey = 0,
  focusJobId,
  onFocusJobHandled,
}: PostTrainProps) {
  const [stage, setStage] = useState<StageKind>(datasetKind === "DPO" ? "dpo" : "sft");
  const [tuningMethod, setTuningMethod] = useState<TuningMethod>("full");
  const [discouraged, setDiscouraged] = useState<string[]>([]);
  const [loraRank, setLoraRank] = useState(16);
  const [loraAlpha, setLoraAlpha] = useState(32);
  const [loraDropout, setLoraDropout] = useState(0.05);
  const [loraTargetPreset, setLoraTargetPreset] = useState<"all" | "attn">("all");
  const [nf4Blocksize, setNf4Blocksize] = useState(64);
  const [mergeOnSave, setMergeOnSave] = useState(false);
  const [mergingCkptId, setMergingCkptId] = useState<string | null>(null);

  // Overview state
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [overviewError, setOverviewError] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ kind: "info" | "success" | "error"; text: string } | null>(
    null,
  );
  const [overview, setOverview] = useState<any | null>(null);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [presets, setPresets] = useState<TemplatePreset[]>([]);

  // Dataset validation state
  const [datasetAudit, setDatasetAudit] = useState<any | null>(null);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [auditing, setAuditing] = useState(false);

  // Template & mask preview state
  const [template, setTemplate] = useState<ChatTemplateState>({
    preset: "default_chat",
    system_header: "System:\n",
    user_header: "User:\n",
    assistant_header: "Assistant:\n",
    turn_separator: "\n",
    default_system_prompt: "",
    add_bos: true,
    append_eos_to_assistant: true,
  });
  const [previewSource, setPreviewSource] = useState<"dataset" | "custom">(
    datasetPath ? "dataset" : "custom",
  );
  const [sampleIndex, setSampleIndex] = useState(0);
  const [customMessages, setCustomMessages] = useState<ChatMessage[]>(DEFAULT_SAMPLE_MESSAGES);
  const [previewMaxSeqLen, setPreviewMaxSeqLen] = useState(512);
  const [maskPreview, setMaskPreview] = useState<any | null>(null);
  const [previewingMask, setPreviewingMask] = useState(false);

  // Train config state
  const [parentCkptId, setParentCkptId] = useState("");
  const [refCkptId, setRefCkptId] = useState("");
  const [runName, setRunName] = useState("");
  useEffect(() => {
    const slug = (projectDir?.split(/[\\/]/).pop() || "fit")
      .toLowerCase()
      .replace(/[^a-z0-9_]+/g, "_")
      .replace(/^_|_$/g, "") || "fit";
    setRunName((cur) => {
      if (!cur || /_(sft|dpo)_v1$/.test(cur)) {
        return `${slug}_${stage}_v1`;
      }
      return cur;
    });
  }, [projectDir, stage]);
  const [device, setDevice] = useState("auto");
  const [dtype, setDtype] = useState("auto");
  const [maxSeqLen, setMaxSeqLen] = useState(512);
  const [batchSize, setBatchSize] = useState(2);
  const [gradAccumSteps, setGradAccumSteps] = useState(2);
  const [epochs, setEpochs] = useState(1);
  const [maxSteps, setMaxSteps] = useState<string>("");
  const [learningRate, setLearningRate] = useState("2e-5");
  const [warmupRatio, setWarmupRatio] = useState(0.1);
  const [weightDecay, setWeightDecay] = useState(0.01);
  const [gradClipNorm, setGradClipNorm] = useState(1.0);
  const [evalEverySteps, setEvalEverySteps] = useState(500);
  const [saveEverySteps, setSaveEverySteps] = useState(1000);
  const [beta, setBeta] = useState(0.1);
  const [labelSmoothing, setLabelSmoothing] = useState(0.0);
  const [averageLogProb, setAverageLogProb] = useState(false);
  const [precomputeRef, setPrecomputeRef] = useState(false);
  const [seed, setSeed] = useState(1337);
  const [launching, setLaunching] = useState(false);

  // Jobs state
  const [jobs, setJobs] = useState<any[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>("");
  const [selectedJobDetail, setSelectedJobDetail] = useState<any | null>(null);
  const [cancellingJobId, setCancellingJobId] = useState<string | null>(null);

  // Chat & Compare state
  const [evalMode, setEvalMode] = useState<"chat" | "compare">("chat");
  const [chatCkptId, setChatCkptId] = useState("");
  const [chatSystemPrompt, setChatSystemPrompt] = useState("");
  const [chatHistory, setChatHistory] = useState<ChatMessage[]>([]);
  const [toolSchema, setToolSchema] = useState("");
  const [chatInput, setChatInput] = useState("");
  const [chatLastMeta, setChatLastMeta] = useState<any | null>(null);
  const [chatBusy, setChatBusy] = useState(false);

  const [genMaxNewTokens, setGenMaxNewTokens] = useState(96);
  const [genTemperature, setGenTemperature] = useState(0.7);
  const [genTopP, setGenTopP] = useState(0.95);
  const [genTopK, setGenTopK] = useState(40);
  const [genRepPenalty, setGenRepPenalty] = useState(1.05);
  const [genSeed, setGenSeed] = useState(1337);

  const [compareCkptIds, setCompareCkptIds] = useState<string[]>([]);
  const [comparePromptsText, setComparePromptsText] = useState(
    "สวัสดีครับ ช่วยแนะนำวิธีฝึกสมาธิแบบสั้น ๆ หน่อยครับ\nช่วยแต่งประโยคสุภาพเพื่อขอเลื่อนนัดไปวันพรุ่งนี้\nฝนเกิดขึ้นได้อย่างไร อธิบายให้เด็กห้าขวบเข้าใจ",
  );
  const [comparing, setComparing] = useState(false);
  const [activeComparison, setActiveComparison] = useState<any | null>(null);
  const [savedComparisons, setSavedComparisons] = useState<any[]>([]);

  const pollTimerRef = useRef<number | null>(null);
  const launchedRun = useRef("");
  const presetInitialized = useRef(false);

  const defaultLrFor = (st: StageKind, tm: TuningMethod) => {
    if (st === "dpo") return tm === "full" ? "5e-6" : "5e-5";
    return tm === "full" ? "2e-5" : "2e-4";
  };

  useEffect(() => {
    const nextStage: StageKind = datasetKind === "DPO" ? "dpo" : "sft";
    setStage(nextStage);
    setLearningRate(defaultLrFor(nextStage, tuningMethod));
    setSampleIndex(0);
    setDatasetAudit(null);
  }, [datasetPath, datasetKind]);

  const loadOverview = useCallback(async () => {
    setLoadingOverview(true);
    setOverviewError(null);
    try {
      const qs = buildQuery({ project_dir: projectDir || undefined });
      const data = await ptRequest<any>(`/api/posttrain/overview${qs}`);
      setOverview(data);
      const ckpts: CheckpointItem[] = data.checkpoints || [];
      setCheckpoints(ckpts);
      setPresets(data.template_presets || []);
      if (!presetInitialized.current) {
        const preferred = "auto_chat";
        const initial = data.template_presets?.find(
          (item: TemplatePreset) => item.preset === preferred,
        );
        if (initial) setTemplate((prev) => ({ ...prev, ...initial }));
        presetInitialized.current = true;
      }
      setJobs(data.jobs || []);
      setSavedComparisons(data.comparisons || []);

      if (data.default_seq_len) {
        setMaxSeqLen((prev) =>
          prev === 512 ? Math.min(1024, Number(data.default_seq_len)) : prev,
        );
        setPreviewMaxSeqLen((prev) =>
          prev === 512 ? Math.min(1024, Number(data.default_seq_len)) : prev,
        );
      }

      if (ckpts.length > 0) {
        const fresh = [...ckpts].reverse().find((c) => c.run_id === launchedRun.current);
        if (fresh && fresh.parent_id) {
          setChatCkptId(fresh.id);
          setCompareCkptIds([fresh.parent_id, fresh.id]);
          setNotice({
            kind: "success",
            text: "New branch ready. Open Chat & Compare to test the saved checkpoint.",
          });
          launchedRun.current = "";
        }
        setParentCkptId((prev) =>
          prev && ckpts.some((c) => c.id === prev) ? prev : ckpts[ckpts.length - 1].id,
        );
        setChatCkptId((prev) =>
          prev && ckpts.some((c) => c.id === prev) ? prev : ckpts[ckpts.length - 1].id,
        );
        setCompareCkptIds((prev) => {
          const valid = prev.filter((id) => ckpts.some((c) => c.id === id));
          if (valid.length >= 2) return valid;
          return ckpts.slice(-2).map((c) => c.id);
        });
      }
      if (data.jobs?.length) {
        setSelectedJobId((prev) => prev || data.jobs[0].job_id);
      }
    } catch (err: any) {
      setOverviewError(err?.message || "Failed to load post-training project overview");
    } finally {
      setLoadingOverview(false);
    }
  }, [projectDir]);

  useEffect(() => {
    loadOverview();
  }, [loadOverview, refreshKey]);

  useEffect(() => {
    if (focusJobId) {
      setSelectedJobId(focusJobId);
      onFocusJobHandled?.();
    }
  }, [focusJobId, onFocusJobHandled]);

  useEffect(() => {
    if (datasetPath) {
      setPreviewSource("dataset");
    }
  }, [datasetPath]);

  const validateDatasets = useCallback(async () => {
    if (!datasetPath || !datasetPath.trim()) {
      setDatasetAudit(null);
      setAuditError(null);
      return;
    }
    setAuditing(true);
    setAuditError(null);
    try {
      const res = await ptRequest<any>("/api/posttrain/dataset/validate", {
        method: "POST",
        body: JSON.stringify({
          project_dir: projectDir || undefined,
          stage,
          dataset_path: datasetPath,
          validation_path: validationPath || undefined,
          sample_limit: 5,
          enforce_separation: false,
        }),
      });
      setDatasetAudit(res);
    } catch (err: any) {
      setDatasetAudit(null);
      setAuditError(err?.message || "Dataset validation failed");
    } finally {
      setAuditing(false);
    }
  }, [projectDir, datasetPath, validationPath, stage]);

  useEffect(() => {
    validateDatasets();
  }, [validateDatasets]);

  const buildTemplatePayload = useCallback(() => {
    return {
      preset: template.preset,
      system_header: template.system_header,
      user_header: template.user_header,
      assistant_header: template.assistant_header,
      turn_separator: template.turn_separator,
      default_system_prompt: template.default_system_prompt.trim() || null,
      add_bos: template.add_bos,
      append_eos_to_assistant: template.append_eos_to_assistant,
    };
  }, [template]);

  const runMaskPreview = useCallback(async () => {
    setPreviewingMask(true);
    try {
      const payload: Record<string, any> = {
        project_dir: projectDir || undefined,
        stage,
        template: buildTemplatePayload(),
        checkpoint_id: parentCkptId || undefined,
        max_seq_len: previewMaxSeqLen,
      };
      if (previewSource === "dataset" && datasetPath.trim()) {
        payload.dataset_path = datasetPath;
        payload.sample_index = sampleIndex;
      } else {
        payload.messages = customMessages;
      }
      const res = await ptRequest<any>("/api/posttrain/template/preview", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setMaskPreview(res);
    } catch (err: any) {
      setNotice({ kind: "error", text: err?.message || "Failed to render mask preview" });
    } finally {
      setPreviewingMask(false);
    }
  }, [
    projectDir,
    stage,
    buildTemplatePayload,
    parentCkptId,
    previewMaxSeqLen,
    previewSource,
    datasetPath,
    sampleIndex,
    customMessages,
  ]);

  useEffect(() => {
    if (!overview?.tokenizer || activeTab !== "template") return;
    const timer = window.setTimeout(runMaskPreview, 350);
    return () => window.clearTimeout(timer);
  }, [overview?.tokenizer?.path, activeTab, runMaskPreview]);

  const refreshJobs = useCallback(async () => {
    try {
      const qs = buildQuery({
        project_dir: projectDir || undefined,
        include_metrics: false,
      });
      const res = await ptRequest<any>(`/api/posttrain/jobs${qs}`);
      const nextJobs = res.jobs || [];
      setJobs(nextJobs);
      if (selectedJobId) {
        const dqs = buildQuery({ project_dir: projectDir || undefined, log_limit: 120 });
        const detail = await ptRequest<any>(
          `/api/posttrain/jobs/${encodeURIComponent(selectedJobId)}${dqs}`,
        );
        setSelectedJobDetail(detail);
      } else if (nextJobs.length > 0) {
        setSelectedJobId(nextJobs[0].job_id);
      }
    } catch {
      // Ignore transient poll errors
    }
  }, [projectDir, selectedJobId]);

  const hasActiveJob = useMemo(() => jobs.some((j) => isJobRunning(j)), [jobs]);

  useEffect(() => {
    if (selectedJobId) {
      refreshJobs();
    }
  }, [selectedJobId, refreshJobs]);

  useEffect(() => {
    if (!hasActiveJob && activeTab !== "jobs") {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
      return;
    }
    const intervalMs = hasActiveJob ? 1800 : 5000;
    pollTimerRef.current = window.setInterval(() => {
      refreshJobs();
    }, intervalMs);
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, [hasActiveJob, activeTab, refreshJobs]);

  const prevActiveRef = useRef<boolean>(false);
  useEffect(() => {
    if (
      !hasActiveJob &&
      (prevActiveRef.current ||
        (launchedRun.current &&
          jobs.some(
            (j) =>
              j.status === "completed" &&
              (j.run_id === launchedRun.current || j.result?.run_id === launchedRun.current),
          )))
    ) {
      if (!chatHistory.length) setChatCkptId("");
      loadOverview();
    }
    prevActiveRef.current = hasActiveJob;
  }, [hasActiveJob, loadOverview, selectedJobDetail?.job?.status, jobs, chatHistory.length]);

  const thaiPreset = () => {
    setTuningMethod("qlora");
    setLoraRank(16);
    setLoraAlpha(32);
    setLoraDropout(0.05);
    setLoraTargetPreset("all");
    setNf4Blocksize(64);
    setMergeOnSave(false);
    setLearningRate("1e-4");
    setBatchSize(1);
    setGradAccumSteps(8);
    setEpochs(1);
    setMaxSteps("");
    setMaxSeqLen(512);
    setDiscouraged([]);
    applyPreset("auto_chat");
    setTemplate(t => ({ ...t, default_system_prompt: t.default_system_prompt.trim() || "ตอบเป็นภาษาไทยที่ชัดเจนและเป็นธรรมชาติ เว้นแต่ผู้ใช้ขอให้ตอบเป็นภาษาอื่น" }));
  };

  const applyPreset = (presetName: string) => {
    const found = presets.find((p) => p.preset === presetName);
    if (!found) return;
    setTemplate((prev) => ({
      ...prev,
      preset: found.preset,
      system_header: found.system_header,
      user_header: found.user_header,
      assistant_header: found.assistant_header,
      turn_separator: found.turn_separator,
      add_bos: found.add_bos,
      append_eos_to_assistant: found.append_eos_to_assistant,
    }));
  };

  const handleStageSwitch = (next: StageKind) => {
    setStage(next);
    setLearningRate(defaultLrFor(next, tuningMethod));
  };

  const handleTuningMethodSwitch = (next: TuningMethod) => {
    setTuningMethod(next);
    setLearningRate(defaultLrFor(stage, next));
  };

  const handleMergeAdapter = async (ckptId: string) => {
    setMergingCkptId(ckptId);
    setNotice(null);
    try {
      const res = await ptRequest<any>("/api/posttrain/adapters/merge", {
        method: "POST",
        body: JSON.stringify({
          project_dir: projectDir || undefined,
          checkpoint_id: ckptId,
        }),
      });
      setNotice({
        kind: "success",
        text: `Merged adapter into standalone checkpoint ${res.checkpoint?.id || ""}.`,
      });
      await loadOverview();
    } catch (err: any) {
      setNotice({ kind: "error", text: err?.message || "Adapter merge failed." });
    } finally {
      setMergingCkptId(null);
    }
  };

  const handleLaunchTraining = async () => {
    if (!datasetPath.trim()) {
      setNotice({ kind: "error", text: "Provide a prepared training JSONL dataset first." });
      return;
    }
    if (datasetAudit && datasetAudit.separation && !datasetAudit.separation.separated) {
      setNotice({
        kind: "error",
        text: "Validation content overlaps with training data. Separate them before launching.",
      });
      return;
    }
    const lrNum = Number(learningRate);
    if (!Number.isFinite(lrNum) || lrNum <= 0) {
      setNotice({ kind: "error", text: "Learning rate must be a positive number." });
      return;
    }
    const parsedMaxSteps = maxSteps.trim() ? Number(maxSteps) : null;

    setLaunching(true);
    setNotice(null);
    try {
      const common = {
        project_dir: projectDir || undefined,
        parent_checkpoint_id: parentCkptId || undefined,
        dataset_path: datasetPath,
        validation_path: validationPath.trim() || undefined,
        template: buildTemplatePayload(),
        run_name: runName.trim() || undefined,
        device,
        dtype,
        max_seq_len: maxSeqLen,
        batch_size: batchSize,
        grad_accum_steps: gradAccumSteps,
        epochs,
        max_steps: parsedMaxSteps,
        learning_rate: lrNum,
        warmup_ratio: warmupRatio,
        weight_decay: weightDecay,
        grad_clip_norm: gradClipNorm,
        eval_every_steps: evalEverySteps,
        save_every_steps: saveEverySteps,
        seed,
        tuning_method: tuningMethod,
        ...(stage === "sft" ? { discouraged_scripts: discouraged } : {}),
        lora_rank: loraRank,
        lora_alpha: loraAlpha,
        lora_dropout: loraDropout,
        lora_targets: loraTargetPreset === "attn" ? ATTN_TARGETS : ALL_LINEAR_TARGETS,
        nf4_blocksize: nf4Blocksize,
        merge_on_save: mergeOnSave,
        async_job: true,
      };

      const endpoint =
        stage === "sft" ? "/api/posttrain/sft/launch" : "/api/posttrain/dpo/launch";
      const body =
        stage === "dpo"
          ? {
              ...common,
              reference_checkpoint_id: refCkptId || parentCkptId || undefined,
              beta,
              label_smoothing: labelSmoothing,
              average_log_prob: averageLogProb,
              precompute_ref_logprobs: precomputeRef,
            }
          : common;

      const res = await ptRequest<any>(endpoint, {
        method: "POST",
        body: JSON.stringify(body),
      });
      setNotice({
        kind: "success",
        text: `${stage.toUpperCase()} (${tuningMethod.toUpperCase()}) started in the background.`,
      });
      if (res.job?.job_id) {
        if (!chatHistory.length) launchedRun.current = res.run_id;
        setSelectedJobId(res.job.job_id);
      }
      setActiveTab("jobs");
      await refreshJobs();
    } catch (err: any) {
      setNotice({
        kind: "error",
        text: err?.message || `Failed to launch ${stage.toUpperCase()}`,
      });
    } finally {
      setLaunching(false);
    }
  };

  const handleCancelJob = async (jobId: string, force: boolean) => {
    setCancellingJobId(jobId);
    try {
      await ptRequest<any>(`/api/posttrain/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST",
        body: JSON.stringify({ project_dir: projectDir || undefined, force }),
      });
      setNotice({
        kind: "info",
        text: force ? `Force-stopped job ${jobId}.` : `Requested cancellation for ${jobId}.`,
      });
      await refreshJobs();
    } catch (err: any) {
      setNotice({ kind: "error", text: err?.message || "Failed to cancel job" });
    } finally {
      setCancellingJobId(null);
    }
  };

  const lastCallIndex = chatHistory.map((m) => m.role).lastIndexOf("assistant");
  const pending =
    chatHistory[lastCallIndex]?.tool_calls?.filter(
      (c) => !chatHistory.slice(lastCallIndex + 1).some((m) => m.tool_call_id === c.id),
    ) || [];

  const handleSendChat = async () => {
    const content = chatInput.trim();
    if (!content || chatBusy) return;
    const nextMessages: ChatMessage[] = [
      ...chatHistory,
      pending.length
        ? { role: "tool", tool_call_id: pending[0].id, content }
        : { role: "user", content },
    ];
    setChatHistory(nextMessages);
    setChatInput("");
    if (pending.length > 1) return;
    setChatBusy(true);
    setNotice(null);
    try {
      const res = await ptRequest<any>("/api/posttrain/chat/generate", {
        method: "POST",
        body: JSON.stringify({
          project_dir: projectDir || undefined,
          checkpoint_id: chatCkptId || undefined,
          messages: nextMessages,
          tools: toolSchema.trim() ? JSON.parse(toolSchema) : undefined,
          system_prompt: chatSystemPrompt.trim() || undefined,
          max_new_tokens: genMaxNewTokens,
          temperature: genTemperature,
          top_p: genTopP,
          top_k: genTopK,
          repetition_penalty: genRepPenalty,
          seed: genSeed,
          device,
        }),
      });
      setChatHistory([
        ...nextMessages,
        {
          role: "assistant",
          content: res.reply,
          tool_calls: res.tool_calls?.length ? res.tool_calls : undefined,
        },
      ]);
      setChatLastMeta(res);
    } catch (err: any) {
      setChatHistory(nextMessages.slice(0, -1));
      setChatInput(content);
      setNotice({ kind: "error", text: err?.message || "Chat generation failed" });
    } finally {
      setChatBusy(false);
    }
  };

  const toggleCompareCkpt = (id: string) => {
    setCompareCkptIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  };

  const handleRunCompare = async () => {
    const prompts = comparePromptsText
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean);
    if (compareCkptIds.length < 2) {
      setNotice({
        kind: "error",
        text: "Select at least two checkpoints to compare side by side.",
      });
      return;
    }
    if (!prompts.length) {
      setNotice({ kind: "error", text: "Enter at least one prompt to evaluate." });
      return;
    }
    setComparing(true);
    setNotice(null);
    try {
      const res = await ptRequest<any>("/api/posttrain/eval/compare", {
        method: "POST",
        body: JSON.stringify({
          project_dir: projectDir || undefined,
          checkpoints: compareCkptIds,
          prompts,
          system_prompt: chatSystemPrompt.trim() || undefined,
          max_new_tokens: genMaxNewTokens,
          temperature: genTemperature,
          top_p: genTopP,
          top_k: genTopK,
          repetition_penalty: genRepPenalty,
          seed: genSeed,
          device,
          persist: true,
          async_job: false,
        }),
      });
      if (res.comparison) {
        setActiveComparison(res.comparison);
        setSavedComparisons((prev) => [
          res.comparison,
          ...prev.filter((c) => c.comparison_id !== res.comparison.comparison_id),
        ]);
      }
    } catch (err: any) {
      setNotice({ kind: "error", text: err?.message || "Checkpoint comparison failed" });
    } finally {
      setComparing(false);
    }
  };

  const selectedJob =
    selectedJobDetail?.job || jobs.find((j) => j.job_id === selectedJobId) || null;
  const selectedMetrics = selectedJobDetail?.metrics || {};
  const lossSeriesKey =
    selectedJob?.kind === "posttrain_dpo"
      ? "dpo_loss"
      : selectedJob?.kind === "posttrain_qat"
        ? "qat_loss"
        : "sft_loss";
  const valSeriesKey = selectedJob?.kind === "posttrain_dpo" ? "val_dpo_loss" : "val_loss";
  const trainLossPts = selectedMetrics[lossSeriesKey] || selectedMetrics.train_loss || [];
  const valLossPts = selectedMetrics[valSeriesKey] || [];
  const plannedSteps =
    Number(maxSteps) ||
    Math.ceil((datasetAudit?.train_count || 0) / (batchSize * gradAccumSteps)) * epochs;
  const branchCount = plannedSteps ? Math.ceil(plannedSteps / saveEverySteps) : 0;
  const separationBroken = Boolean(
    datasetAudit && datasetAudit.separation && !datasetAudit.separation.separated,
  );

  return (
    <div className="space-y-3 text-slate-200">
      {/* Compact Context Toolbar */}
      <Toolbar className="text-[11px] font-mono gap-x-4 gap-y-1.5">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 min-w-0">
          <Button
            variant="ghost"
            size="xs"
            onClick={loadOverview}
            disabled={loadingOverview}
            icon={<RefreshCw className={`h-3 w-3 ${loadingOverview ? "animate-spin" : ""}`} />}
          >
            Refresh
          </Button>
          <span className="text-slate-400 truncate max-w-[260px]" title={datasetPath}>
            Data: <span className="text-slate-200">{datasetPath ? datasetPath.split(/[\\/]/).pop() : "none"}</span>
            {datasetAudit && (
              <span className="text-slate-500"> ({datasetAudit.train_count.toLocaleString()})</span>
            )}
          </span>
          {overview?.tokenizer && (
            <span className="text-slate-400 tabular-nums">
              Vocab {overview.tokenizer.vocab_size.toLocaleString()} · BOS {overview.tokenizer.bos_id} · EOS{" "}
              {overview.tokenizer.eos_id}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          {auditing ? (
            <Badge tone="neutral">CHECKING SPLIT…</Badge>
          ) : auditError ? (
            <Badge tone="danger">SPLIT ERROR</Badge>
          ) : datasetAudit?.separation?.checked ? (
            datasetAudit.separation.separated ? (
              <Badge tone="success">
                <CheckCircle2 className="h-3 w-3" /> 0 OVERLAP ({datasetAudit.validation_count})
              </Badge>
            ) : (
              <Badge tone="danger">
                <AlertTriangle className="h-3 w-3" /> OVERLAP ({datasetAudit.separation.exact_overlap_count})
              </Badge>
            )
          ) : (
            <Badge tone="neutral">{checkpoints.length} CKPTS</Badge>
          )}
        </div>
      </Toolbar>

      {overviewError && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {overviewError}
        </div>
      )}

      {notice && (
        <div
          className={`rounded border px-3 py-2 text-xs flex items-center justify-between gap-3 ${
            notice.kind === "error"
              ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
              : notice.kind === "success"
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                : "border-cyan-500/40 bg-cyan-500/10 text-cyan-200"
          }`}
        >
          <span>{notice.text}</span>
          <Button variant="ghost" size="xs" onClick={() => setNotice(null)}>
            Dismiss
          </Button>
        </div>
      )}

      {/* TAB 1: TEMPLATE & EXACT MASK PREVIEW */}
      {activeTab === "template" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
          <Panel
            className="lg:col-span-5"
            padded={false}
            header={
              <SectionHeader
                title="Chat Template"
                help="Defines headers and BOS/EOS boundaries formatted around each conversation turn before tokenizing."
                right={
                  <select
                    aria-label="Template preset"
                    value={template.preset}
                    onChange={(e) => applyPreset(e.target.value)}
                    className="ide-input h-6 text-[11px]"
                  >
                    {presets.map((p) => (
                      <option key={p.preset} value={p.preset}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                }
              />
            }
          >
            <PanelSection className="space-y-2.5 text-xs">
              {template.preset === "auto_chat" ? (
                <p className="text-slate-400">Uses ChatML when the tokenizer has its turn markers. Otherwise uses FIT headers. Preview a row to check the format.</p>
              ) : <div className="grid grid-cols-2 gap-2">
                <label className="block">
                  <span className="ide-label block mb-1">System Header</span>
                  <input
                    value={template.system_header}
                    onChange={(e) =>
                      setTemplate((t) => ({ ...t, system_header: e.target.value }))
                    }
                    className="ide-input w-full font-mono"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">User Header</span>
                  <input
                    value={template.user_header}
                    onChange={(e) => setTemplate((t) => ({ ...t, user_header: e.target.value }))}
                    className="ide-input w-full font-mono"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Assistant Header</span>
                  <input
                    value={template.assistant_header}
                    onChange={(e) =>
                      setTemplate((t) => ({ ...t, assistant_header: e.target.value }))
                    }
                    className="ide-input w-full font-mono"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Turn Separator</span>
                  <input
                    value={template.turn_separator}
                    onChange={(e) =>
                      setTemplate((t) => ({ ...t, turn_separator: e.target.value }))
                    }
                    className="ide-input w-full font-mono"
                  />
                </label>
              </div>}
              <label className="block">
                <span className="ide-label block mb-1">Default System Prompt</span>
                <input
                  value={template.default_system_prompt}
                  onChange={(e) =>
                    setTemplate((t) => ({ ...t, default_system_prompt: e.target.value }))
                  }
                  placeholder="Optional fallback when no system message exists"
                  className="ide-input w-full"
                />
              </label>
              {template.preset !== "auto_chat" && <div className="flex flex-wrap items-center gap-4 text-[11px] text-slate-300">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={template.add_bos}
                    onChange={(e) => setTemplate((t) => ({ ...t, add_bos: e.target.checked }))}
                    className="accent-cyan-400"
                  />
                  Prepend BOS
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={template.append_eos_to_assistant}
                    onChange={(e) =>
                      setTemplate((t) => ({ ...t, append_eos_to_assistant: e.target.checked }))
                    }
                    className="accent-cyan-400"
                  />
                  Append EOS to assistant
                </label>
              </div>}
            </PanelSection>

            <PanelSection className="space-y-2.5 bg-fit-canvas/30 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="ide-label">Preview Source</span>
                <SegmentedControl
                  ariaLabel="Preview source"
                  value={previewSource}
                  onChange={setPreviewSource}
                  options={[
                    { value: "dataset", label: "Dataset row", disabled: !datasetPath },
                    { value: "custom", label: "Custom" },
                  ]}
                />
              </div>

              {previewSource === "dataset" && datasetPath ? (
                <div className="grid grid-cols-2 gap-2">
                  <label className="block">
                    <span className="ide-label block mb-1">Row Index</span>
                    <input
                      type="number"
                      min={0}
                      value={sampleIndex}
                      onChange={(e) => setSampleIndex(Math.max(0, Number(e.target.value) || 0))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Max Seq Len</span>
                    <input
                      type="number"
                      min={16}
                      max={4096}
                      value={previewMaxSeqLen}
                      onChange={(e) =>
                        setPreviewMaxSeqLen(Math.max(16, Number(e.target.value) || 256))
                      }
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                </div>
              ) : (
                <div className="space-y-1.5">
                  {customMessages.map((msg, idx) => (
                    <div key={idx} className="flex gap-1.5 items-center">
                      <select
                        value={msg.role}
                        onChange={(e) => {
                          const role = e.target.value as ChatMessage["role"];
                          setCustomMessages((prev) =>
                            prev.map((m, i) => (i === idx ? { ...m, role } : m)),
                          );
                        }}
                        className="ide-input w-24 shrink-0"
                      >
                        <option value="system">system</option>
                        <option value="user">user</option>
                        <option value="assistant">assistant</option>
                      </select>
                      <input
                        value={msg.content}
                        onChange={(e) =>
                          setCustomMessages((prev) =>
                            prev.map((m, i) =>
                              i === idx ? { ...m, content: e.target.value } : m,
                            ),
                          )
                        }
                        className="ide-input flex-1"
                      />
                      <Button
                        variant="ghost"
                        size="xs"
                        aria-label="Remove turn"
                        onClick={() => setCustomMessages((prev) => prev.filter((_, i) => i !== idx))}
                        icon={<Trash2 className="h-3.5 w-3.5 text-rose-300" />}
                      />
                    </div>
                  ))}
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() =>
                      setCustomMessages((prev) => [
                        ...prev,
                        {
                          role: prev[prev.length - 1]?.role === "user" ? "assistant" : "user",
                          content: "",
                        },
                      ])
                    }
                  >
                    + Add turn
                  </Button>
                </div>
              )}

              <Button
                variant="primary"
                className="w-full"
                loading={previewingMask}
                onClick={runMaskPreview}
              >
                {previewingMask ? "Rendering…" : "Update Mask Preview"}
              </Button>
            </PanelSection>
          </Panel>

          <Panel
            className="lg:col-span-7"
            header={
              <SectionHeader
                title="Assistant-Only Loss Mask"
                help="Green/cyan tokens are scored by the loss function. Slate tokens (BOS, headers, system, user, and tool results) are masked out (-100)."
                right={
                  maskPreview?.summary && (
                    <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] tabular-nums">
                      <Badge tone="neutral">Total {maskPreview.summary.total_tokens}</Badge>
                      <Badge tone="success">
                        Scored {maskPreview.summary.supervised_tokens} (
                        {(maskPreview.summary.supervised_ratio * 100).toFixed(1)}%)
                      </Badge>
                      {maskPreview.summary.truncated && <Badge tone="warning">TRUNCATED</Badge>}
                    </div>
                  )
                }
              />
            }
            bodyClassName="space-y-2.5"
          >
            {maskPreview?.tokens ? (
              <div className="rounded-sm bg-fit-canvas p-3 max-h-[460px] overflow-y-auto fit-scroll font-mono text-xs leading-7">
                <div className="flex flex-wrap gap-1">
                  {maskPreview.tokens.map((tok: any) => (
                    <span
                      key={tok.index}
                      title={`#${tok.index} | id=${tok.token_id} | role=${tok.role} (${tok.segment}) | loss=${
                        tok.supervised ? "ON" : "MASKED (-100)"
                      }`}
                      className={`px-1.5 py-0.5 rounded-sm whitespace-pre-wrap break-all ${
                        tok.supervised
                          ? tok.segment === "eos"
                            ? "bg-cyan-500/20 text-cyan-200 font-semibold"
                            : "bg-emerald-500/15 text-emerald-200"
                          : "bg-slate-800/80 text-slate-400"
                      }`}
                    >
                      {escapeVisibleText(tok.text)}
                    </span>
                  ))}
                </div>
              </div>
            ) : (
              <div className="py-8 text-xs font-mono text-slate-400 text-center">
                Click Update Mask Preview to inspect every token ID and mask flag.
              </div>
            )}
          </Panel>
        </div>
      )}

      {/* TAB 2: TRAIN (SFT / DPO + FULL / LORA / QLORA) */}
      {activeTab === "train" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
          <Panel
            className="lg:col-span-7"
            padded={false}
            header={
              <SectionHeader
                title="Fine-Tuning Setup"
                right={
                  <SegmentedControl
                    ariaLabel="Training objective"
                    value={stage}
                    onChange={handleStageSwitch}
                    options={[
                      { value: "sft", label: "SFT (Chat)" },
                      { value: "dpo", label: "DPO (Preference)" },
                    ]}
                  />
                }
              />
            }
          >
            <PanelSection className="space-y-3">
              {stage === "sft" && (
                <div className="space-y-2 border-b border-fit-border pb-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="ide-label">Language adaptation</span>
                    <HelpTooltip text="Use native Thai conversations, verified facts and examples where a user asks for another language. Compare on held-out chats. This uses the selected dataset, adds a Thai fallback prompt if the field is empty and sets rank 16, 512 tokens, one example per batch, eight accumulation steps and one epoch." />
                    <Button variant="secondary" size="xs" onClick={thaiPreset}>Apply Thai QLoRA preset</Button>
                  </div>
                  <details>
                    <summary className="cursor-pointer text-xs text-slate-300">Discourage unwanted scripts · {discouraged.length || "Off"}</summary>
                    <div className="flex flex-wrap gap-x-3 gap-y-1 py-2">
                      {(overview?.script_options ?? []).map((script: string) => (
                        <label key={script} className="flex gap-1 items-center text-xs">
                          <input type="checkbox" checked={discouraged.includes(script)}
                            onChange={(e) => setDiscouraged(e.target.checked ? [...discouraged, script] : discouraged.filter(s => s !== script))} />
                          {script}
                        </label>
                      ))}
                    </div>
                    <span className="text-xs text-slate-400">Only select scripts that appear by mistake. A learned penalty can also affect names, quotes and translations. Leave Thai unchecked for Thai replies.</span>
                  </details>
                </div>
              )}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="ide-label">Adapter Method</span>
                <div data-guide-id="sft-tuning-method">
                  <SegmentedControl
                    ariaLabel="Tuning method"
                    value={tuningMethod}
                    onChange={handleTuningMethodSwitch}
                    options={[
                      { value: "full", label: "Full Fine-Tune" },
                      { value: "lora", label: "LoRA" },
                      { value: "qlora", label: "QLoRA (4-bit NF4)" },
                    ]}
                    help="Full updates every parameter. LoRA freezes the base weights and trains tiny low-rank adapters. QLoRA stores most frozen linear weights in 4-bit NF4. Actual memory use depends on vocabulary size, sequence length and batch size."
                  />
                </div>
              </div>

              {tuningMethod !== "full" && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-fit-border">
                  <label className="block">
                    <span className="ide-label block mb-1">Rank (r)</span>
                    <input
                      type="number"
                      min={1}
                      max={256}
                      value={loraRank}
                      onChange={(e) => setLoraRank(Math.max(1, Number(e.target.value) || 16))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Alpha</span>
                    <input
                      type="number"
                      min={1}
                      max={512}
                      value={loraAlpha}
                      onChange={(e) => setLoraAlpha(Math.max(1, Number(e.target.value) || 32))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Dropout</span>
                    <input
                      type="number"
                      min={0}
                      max={0.5}
                      step={0.01}
                      value={loraDropout}
                      onChange={(e) => setLoraDropout(Math.max(0, Number(e.target.value) || 0))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Targets</span>
                    <select
                      value={loraTargetPreset}
                      onChange={(e) =>
                        setLoraTargetPreset(e.target.value === "attn" ? "attn" : "all")
                      }
                      className="ide-input w-full"
                    >
                      <option value="all">Attention + feed-forward</option>
                      <option value="attn">Attention only</option>
                    </select>
                  </label>
                  {tuningMethod === "qlora" && (
                    <label className="block">
                      <span className="ide-label block mb-1">NF4 Blocksize</span>
                      <select
                        value={nf4Blocksize}
                        onChange={(e) => setNf4Blocksize(Number(e.target.value) || 64)}
                        className="ide-input w-full tabular-nums"
                      >
                        <option value={32}>32</option>
                        <option value={64}>64</option>
                        <option value={128}>128</option>
                      </select>
                    </label>
                  )}
                  <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer sm:col-span-2 pt-4">
                    <input
                      type="checkbox"
                      checked={mergeOnSave}
                      onChange={(e) => setMergeOnSave(e.target.checked)}
                      className="accent-cyan-400"
                    />
                    Merge adapter weights on save
                  </label>
                </div>
              )}

              <div className="grid grid-cols-1 gap-2.5">
                <label className="block">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Parent Checkpoint
                    <HelpTooltip text="Always branched into a new run directory — the parent checkpoint is never overwritten." />
                  </span>
                  <select
                    value={parentCkptId}
                    onChange={(e) => setParentCkptId(e.target.value)}
                    className="ide-input w-full font-mono"
                  >
                    {!checkpoints.length && <option value="">No checkpoints found</option>}
                    {checkpoints.map((c) => (
                      <option key={c.id} value={c.id}>
                        [{c.stage}] {c.id} (s{c.step})
                      </option>
                    ))}
                  </select>
                </label>

                {stage === "dpo" && (
                  <label className="block">
                    <span className="ide-label inline-flex items-center gap-1 mb-1">
                      Reference Checkpoint
                      <HelpTooltip text="With LoRA/QLoRA, leaving this as parent reuses frozen base weights for zero extra VRAM." />
                    </span>
                    <select
                      value={refCkptId}
                      onChange={(e) => setRefCkptId(e.target.value)}
                      className="ide-input w-full font-mono"
                    >
                      <option value="">Same as parent (frozen self-reference)</option>
                      {checkpoints.map((c) => (
                        <option key={c.id} value={c.id}>
                          [{c.stage}] {c.id} (s{c.step})
                        </option>
                      ))}
                    </select>
                  </label>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                <label className="block">
                  <span className="ide-label block mb-1">Run Name</span>
                  <input
                    value={runName}
                    onChange={(e) => setRunName(e.target.value)}
                    placeholder={stage === "sft" ? "thai_sft_v1" : "thai_dpo_v1"}
                    className="ide-input w-full font-mono"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Learning Rate</span>
                  <input
                    value={learningRate}
                    onChange={(e) => setLearningRate(e.target.value)}
                    className="ide-input w-full font-mono tabular-nums"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Max Seq Len</span>
                  <input
                    type="number"
                    min={16}
                    value={maxSeqLen}
                    onChange={(e) => setMaxSeqLen(Math.max(16, Number(e.target.value) || 256))}
                    className="ide-input w-full tabular-nums"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Micro Batch</span>
                  <input
                    type="number"
                    min={1}
                    value={batchSize}
                    onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value) || 1))}
                    className="ide-input w-full tabular-nums"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Grad Accum</span>
                  <input
                    type="number"
                    min={1}
                    value={gradAccumSteps}
                    onChange={(e) => setGradAccumSteps(Math.max(1, Number(e.target.value) || 1))}
                    className="ide-input w-full tabular-nums"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Epochs</span>
                  <input
                    type="number"
                    min={1}
                    value={epochs}
                    onChange={(e) => setEpochs(Math.max(1, Number(e.target.value) || 1))}
                    className="ide-input w-full tabular-nums"
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Max Steps</span>
                  <input
                    type="number"
                    min={1}
                    value={maxSteps}
                    onChange={(e) => setMaxSteps(e.target.value)}
                    placeholder="Auto"
                    className="ide-input w-full tabular-nums"
                  />
                </label>
              </div>

              <details className="text-xs pt-1">
                <summary className="cursor-pointer font-mono text-slate-400 hover:text-cyan-300">
                  Advanced settings (schedule, checkpoints, device)
                </summary>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 mt-2.5">
                  <label className="block">
                    <span className="ide-label block mb-1">Warmup Ratio</span>
                    <input
                      type="number"
                      step={0.05}
                      min={0}
                      max={0.5}
                      value={warmupRatio}
                      onChange={(e) => setWarmupRatio(Number(e.target.value) || 0)}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Weight Decay</span>
                    <input
                      type="number"
                      step={0.01}
                      min={0}
                      value={weightDecay}
                      onChange={(e) => setWeightDecay(Number(e.target.value) || 0)}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Grad Clip</span>
                    <input
                      type="number"
                      step={0.1}
                      min={0}
                      value={gradClipNorm}
                      onChange={(e) => setGradClipNorm(Number(e.target.value) || 0)}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Eval Every</span>
                    <input
                      type="number"
                      min={1}
                      value={evalEverySteps}
                      onChange={(e) => setEvalEverySteps(Math.max(1, Number(e.target.value) || 1))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Save Every</span>
                    <input
                      type="number"
                      min={1}
                      value={saveEverySteps}
                      onChange={(e) => setSaveEverySteps(Math.max(1, Number(e.target.value) || 1))}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Device</span>
                    <select
                      value={device}
                      onChange={(e) => setDevice(e.target.value)}
                      className="ide-input w-full"
                    >
                      <option value="auto">Automatic</option>
                      <option value="cpu">cpu</option>
                      <option value="cuda:0">cuda:0</option>
                    </select>
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Dtype</span>
                    <select
                      value={dtype}
                      onChange={(e) => setDtype(e.target.value)}
                      className="ide-input w-full"
                    >
                      <option value="auto">Automatic</option>
                      <option value="float32">float32</option>
                      <option value="bfloat16">bfloat16</option>
                    </select>
                  </label>
                  <label className="block">
                    <span className="ide-label block mb-1">Seed</span>
                    <input
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(Number(e.target.value) || 1337)}
                      className="ide-input w-full tabular-nums"
                    />
                  </label>
                </div>
              </details>

              {stage === "dpo" && (
                <div className="pt-2.5 border-t border-fit-border space-y-2.5 text-xs">
                  <span className="ide-label block">DPO Preference Settings</span>
                  <div className="grid grid-cols-2 gap-2.5">
                    <label className="block">
                      <span className="ide-label block mb-1">Beta (KL)</span>
                      <input
                        type="number"
                        step={0.05}
                        min={0.01}
                        max={10}
                        value={beta}
                        onChange={(e) => setBeta(Number(e.target.value) || 0.1)}
                        className="ide-input w-full tabular-nums"
                      />
                    </label>
                    <label className="block">
                      <span className="ide-label block mb-1">Label Smoothing</span>
                      <input
                        type="number"
                        step={0.02}
                        min={0}
                        max={0.45}
                        value={labelSmoothing}
                        onChange={(e) => setLabelSmoothing(Number(e.target.value) || 0)}
                        className="ide-input w-full tabular-nums"
                      />
                    </label>
                  </div>
                  <div className="flex flex-wrap gap-4 text-[11px] text-slate-300">
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={averageLogProb}
                        onChange={(e) => setAverageLogProb(e.target.checked)}
                        className="accent-cyan-400"
                      />
                      Length-normalized log-probs
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={precomputeRef}
                        onChange={(e) => setPrecomputeRef(e.target.checked)}
                        className="accent-cyan-400"
                      />
                      Precompute ref log-probs
                    </label>
                  </div>
                </div>
              )}

              {separationBroken && (
                <div className="rounded border border-rose-500/40 bg-rose-500/10 px-2.5 py-2 text-xs text-rose-200">
                  Launch blocked: training and validation files overlap. Create a disjoint validation
                  split first.
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  variant="primary"
                  size="md"
                  data-guide-id="sft-launch-btn"
                  loading={launching}
                  disabled={
                    auditing ||
                    Boolean(auditError) ||
                    !datasetAudit ||
                    !checkpoints.length ||
                    !datasetPath.trim() ||
                    separationBroken
                  }
                  onClick={handleLaunchTraining}
                  icon={<Play className="h-3.5 w-3.5" />}
                >
                  Start {stage.toUpperCase()} ({tuningMethod === "full" ? "Full" : tuningMethod.toUpperCase()})
                </Button>
                {stage === "sft" && (
                  <QueueTargetBar
                    taskKind="sft"
                    buildTask={() => ({
                      kind: "sft",
                      dataset_path: datasetPath.trim() || "sft.jsonl",
                    })}
                    sourceLabel="SFT Training"
                    disabled={!datasetPath.trim() || separationBroken}
                    compact
                  />
                )}
              </div>
            </PanelSection>
          </Panel>

          <Panel
            className="lg:col-span-5"
            padded={false}
            header={
              <SectionHeader
                title="Run Preview & Checkpoints"
                help="FIT always branches a new checkpoint directory. Adapter checkpoints (LoRA/QLoRA) can be merged into standalone weights at any time."
              />
            }
          >
            <PanelSection className="space-y-3">
              {plannedSteps > 0 && (
                <div className="grid grid-cols-3 divide-x divide-fit-border bg-fit-canvas rounded-sm py-2 text-center font-mono tabular-nums">
                  <div>
                    <div className="text-[10px] text-slate-500 uppercase">Steps</div>
                    <div className="text-sm font-semibold text-white">
                      {plannedSteps.toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500 uppercase">Eff. Batch</div>
                    <div className="text-sm font-semibold text-cyan-300">
                      {batchSize * gradAccumSteps}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500 uppercase">Saves</div>
                    <div className="text-sm font-semibold text-slate-100">
                      {branchCount.toLocaleString()}
                    </div>
                  </div>
                </div>
              )}
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <Button variant="ghost" size="xs" onClick={() => setActiveTab("template")}>
                  Inspect template &amp; mask →
                </Button>
              </div>
              {!checkpoints.length && !loadingOverview && (
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-amber-300">
                  <span>No checkpoints yet.</span>
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() => {
                      useUiStore.getState().setTuningTab("import");
                      useUiStore.getState().setWorkspace("tuning");
                    }}
                  >
                    Import Model →
                  </Button>
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => useUiStore.getState().setWorkspace("mission")}
                  >
                    Train Base Model →
                  </Button>
                </div>
              )}
              {auditError && <p className="text-[11px] text-rose-300">{auditError}</p>}
            </PanelSection>

            <PanelSection className="bg-fit-canvas/30 space-y-2">
              <span className="ide-label block">Available Checkpoints ({checkpoints.length})</span>
              <div className="divide-y divide-fit-border max-h-72 overflow-y-auto fit-scroll">
                {checkpoints.map((c) => (
                  <div key={c.id} className="py-2 flex items-center justify-between gap-2 text-xs">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <Badge tone={stageBadgeTone(c.stage)}>
                          {(c.stage || "base").toUpperCase()}
                        </Badge>
                        <span className="font-mono text-slate-100 truncate">{c.id}</span>
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 truncate mt-0.5">
                        step {c.step}
                        {c.parent_id ? ` · from ${c.parent_id}` : ""}
                      </div>
                    </div>
                    {isAdapterCheckpoint(c) && (
                      <Button
                        variant="secondary"
                        size="xs"
                        loading={mergingCkptId === c.id}
                        onClick={() => handleMergeAdapter(c.id)}
                        icon={<GitMerge className="h-3 w-3" />}
                      >
                        Merge Adapter
                      </Button>
                    )}
                  </div>
                ))}
                {!checkpoints.length && (
                  <div className="py-3 text-xs text-slate-500 font-mono">
                    No checkpoints detected.
                  </div>
                )}
              </div>
            </PanelSection>
          </Panel>
        </div>
      )}

      {/* TAB 3: JOBS & PROGRESS */}
      {activeTab === "jobs" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
          <Panel
            className="lg:col-span-4"
            padded={false}
            header={
              <SectionHeader
                title="Jobs"
                badge={`${jobs.length}`}
                right={
                  <Button variant="ghost" size="xs" onClick={refreshJobs}>
                    Poll
                  </Button>
                }
              />
            }
          >
            <div className="divide-y divide-fit-border max-h-[520px] overflow-y-auto fit-scroll">
              {jobs.map((job) => {
                const selected = job.job_id === selectedJob?.job_id;
                const tone: BadgeTone =
                  job.status === "completed"
                    ? "success"
                    : job.status === "failed" || job.status === "crashed"
                      ? "danger"
                      : job.status === "cancelled"
                        ? "warning"
                        : "info";
                return (
                  <button
                    key={job.job_id}
                    type="button"
                    onClick={() => setSelectedJobId(job.job_id)}
                    className={`w-full text-left px-3 py-2 transition-colors ${
                      selected ? "bg-fit-elevated" : "hover:bg-fit-elevated/40"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-mono text-slate-100 truncate">
                        {job.run_id || job.job_id}
                      </span>
                      <Badge tone={tone}>{job.status}</Badge>
                    </div>
                    <div className="text-[11px] font-mono text-slate-400 mt-1 flex items-center justify-between tabular-nums">
                      <span>{jobKindLabel(job.kind)}</span>
                      <span>
                        {job.progress?.overall_pct != null
                          ? `${Number(job.progress.overall_pct).toFixed(0)}%`
                          : ""}
                      </span>
                    </div>
                  </button>
                );
              })}
              {!jobs.length && (
                <div className="p-4 text-xs font-mono text-slate-500">
                  No post-training or adaptation jobs yet.
                </div>
              )}
            </div>
          </Panel>

          <Panel
            className="lg:col-span-8"
            padded={false}
            header={
              <SectionHeader
                title={selectedJob ? selectedJob.run_id || selectedJob.job_id : "Job Details"}
                badge={selectedJob ? jobKindLabel(selectedJob.kind) : undefined}
                badgeTone={selectedJob ? "info" : "neutral"}
                right={
                  selectedJob && isJobRunning(selectedJob) ? (
                    <div className="flex items-center gap-1.5">
                      <Button
                        variant="secondary"
                        size="xs"
                        loading={cancellingJobId === selectedJob.job_id}
                        onClick={() => handleCancelJob(selectedJob.job_id, false)}
                        icon={<Square className="h-3 w-3" />}
                      >
                        Cancel
                      </Button>
                      <Button
                        variant="danger"
                        size="xs"
                        disabled={cancellingJobId === selectedJob.job_id}
                        onClick={() => handleCancelJob(selectedJob.job_id, true)}
                      >
                        Force Stop
                      </Button>
                    </div>
                  ) : null
                }
              />
            }
          >
            {selectedJob ? (
              <>
                <PanelSection className="space-y-2.5">
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 tabular-nums">
                    <span>{selectedJob.progress?.message || selectedJob.status}</span>
                    <span>
                      {selectedJob.progress?.overall_pct != null
                        ? `${Number(selectedJob.progress.overall_pct).toFixed(1)}%`
                        : ""}
                      {selectedJob.progress?.elapsed_s != null
                        ? ` · ${formatDuration(selectedJob.progress.elapsed_s)}`
                        : ""}
                      {selectedJob.progress?.eta_s != null && isJobRunning(selectedJob)
                        ? ` · ETA ${formatDuration(selectedJob.progress.eta_s)}`
                        : ""}
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-sm bg-fit-canvas overflow-hidden">
                    <div
                      className="h-full bg-cyan-500 transition-[width] duration-200"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.max(0, Number(selectedJob.progress?.overall_pct || 0)),
                        )}%`,
                      }}
                    />
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs tabular-nums pt-1">
                    <div>
                      <div className="ide-label">Status</div>
                      <div className="font-mono text-slate-100 mt-0.5">{selectedJob.status}</div>
                    </div>
                    <div>
                      <div className="ide-label">Latest Loss</div>
                      <div className="font-mono text-cyan-300 mt-0.5">
                        {trainLossPts.length
                          ? Number(trainLossPts[trainLossPts.length - 1].value).toFixed(4)
                          : selectedJob.result?.final_loss != null
                            ? Number(selectedJob.result.final_loss).toFixed(4)
                            : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="ide-label">
                        {selectedJob.kind === "posttrain_dpo" ? "Reward Margin" : "Val Loss"}
                      </div>
                      <div className="font-mono text-emerald-300 mt-0.5">
                        {selectedJob.kind === "posttrain_dpo"
                          ? selectedJob.result?.final_reward_margin != null
                            ? Number(selectedJob.result.final_reward_margin).toFixed(4)
                            : selectedJob.progress?.details?.reward_margin != null
                              ? Number(selectedJob.progress.details.reward_margin).toFixed(4)
                              : "—"
                          : valLossPts.length
                            ? Number(valLossPts[valLossPts.length - 1].value).toFixed(4)
                            : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="ide-label">Output Checkpoint</div>
                      <div className="font-mono text-slate-100 truncate mt-0.5">
                        {selectedJob.result?.checkpoint?.id ||
                          selectedJob.result?.checkpoint_id ||
                          "—"}
                      </div>
                    </div>
                  </div>
                  <LossSparkline points={trainLossPts} valPoints={valLossPts} />
                  {selectedJob.error && (
                    <div className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs font-mono text-rose-200 whitespace-pre-wrap">
                      {selectedJob.error.type}: {selectedJob.error.message}
                    </div>
                  )}
                </PanelSection>

                <PanelSection className="bg-fit-canvas/30 space-y-1.5">
                  <span className="ide-label block">Worker Log Tail</span>
                  <div className="rounded-sm bg-fit-canvas p-2.5 max-h-56 overflow-y-auto fit-scroll font-mono text-[11px] space-y-1">
                    {(selectedJobDetail?.logs || []).map((entry: any, i: number) => (
                      <div key={i} className="text-slate-400">
                        <span
                          className={
                            entry.level === "ERROR"
                              ? "text-rose-400"
                              : entry.level === "WARN"
                                ? "text-amber-300"
                                : "text-cyan-400"
                          }
                        >
                          [{entry.level}]
                        </span>{" "}
                        <span className="text-slate-200">{entry.message}</span>
                      </div>
                    ))}
                    {!(selectedJobDetail?.logs || []).length && (
                      <div className="text-slate-500">No worker logs yet.</div>
                    )}
                  </div>
                </PanelSection>
              </>
            ) : (
              <PanelSection>
                <div className="py-8 text-xs font-mono text-slate-500 text-center">
                  Select a job from the list to inspect progress and logs.
                </div>
              </PanelSection>
            )}
          </Panel>
        </div>
      )}

      {/* TAB 4: CHAT & SIDE-BY-SIDE CHECKPOINT COMPARISON */}
      {activeTab === "chat" && (
        <div className="space-y-3">
          <Toolbar>
            <SegmentedControl
              ariaLabel="Evaluation mode"
              value={evalMode}
              onChange={setEvalMode}
              options={[
                { value: "chat", label: "Multi-turn chat", icon: <MessageSquare className="h-3 w-3" /> },
                { value: "compare", label: "Compare checkpoints", icon: <Columns2 className="h-3 w-3" /> },
              ]}
            />
            <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono tabular-nums">
              <label className="inline-flex items-center gap-1.5 text-slate-400">
                Max tok
                <input
                  type="number"
                  min={1}
                  max={1024}
                  value={genMaxNewTokens}
                  onChange={(e) => setGenMaxNewTokens(Math.max(1, Number(e.target.value) || 64))}
                  className="ide-input w-16 h-6"
                />
              </label>
              <label className="inline-flex items-center gap-1.5 text-slate-400">
                Temp
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  max={2}
                  value={genTemperature}
                  onChange={(e) => setGenTemperature(Math.max(0, Number(e.target.value) || 0))}
                  className="ide-input w-16 h-6"
                />
              </label>
              <label className="inline-flex items-center gap-1.5 text-slate-400">
                Top-p
                <input
                  type="number"
                  step={0.05}
                  min={0.05}
                  max={1}
                  value={genTopP}
                  onChange={(e) => setGenTopP(Number(e.target.value) || 0.95)}
                  className="ide-input w-16 h-6"
                />
              </label>
              <label className="inline-flex items-center gap-1.5 text-slate-400">
                Seed
                <input
                  type="number"
                  value={genSeed}
                  onChange={(e) => setGenSeed(Number(e.target.value) || 1337)}
                  className="ide-input w-20 h-6"
                />
              </label>
            </div>
          </Toolbar>

          {evalMode === "chat" ? (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
              <Panel className="lg:col-span-4" padded={false} header={<SectionHeader title="Chat Settings" />}>
                <PanelSection className="space-y-3 text-xs">
                  <label className="block">
                    <span className="ide-label block mb-1">Active Checkpoint</span>
                    <select
                      value={chatCkptId}
                      onChange={(e) => {
                        setChatCkptId(e.target.value);
                        setChatHistory([]);
                        setChatLastMeta(null);
                      }}
                      className="ide-input w-full font-mono"
                    >
                      {checkpoints.map((c) => (
                        <option key={c.id} value={c.id}>
                          [{c.stage}] {c.id} (s{c.step})
                        </option>
                      ))}
                    </select>
                  </label>

                  <details className="text-xs">
                    <summary className="cursor-pointer font-mono text-slate-400 hover:text-cyan-300">
                      Test tool calls
                    </summary>
                    <div className="mt-2 space-y-2">
                      <textarea
                        aria-label="Function definitions"
                        className="ide-textarea w-full font-mono"
                        rows={5}
                        disabled={chatBusy || Boolean(chatHistory.length)}
                        value={toolSchema}
                        onChange={(e) => setToolSchema(e.target.value)}
                      />
                      <button
                        type="button"
                        className="text-[11px] font-mono text-cyan-300 hover:text-cyan-200 underline underline-offset-2 disabled:opacity-40"
                        disabled={chatBusy || Boolean(chatHistory.length)}
                        onClick={() => setToolSchema(JSON.stringify(weatherTools, null, 2))}
                      >
                        Load Thai weather tool example
                      </button>
                    </div>
                  </details>

                  <label className="block">
                    <span className="ide-label block mb-1">System Prompt</span>
                    <textarea
                      rows={3}
                      value={chatSystemPrompt}
                      onChange={(e) => setChatSystemPrompt(e.target.value)}
                      placeholder="Optional instruction prepended to chat"
                      className="ide-textarea w-full"
                    />
                  </label>

                  <div className="grid grid-cols-2 gap-2">
                    <label className="block">
                      <span className="ide-label block mb-1">Top-k</span>
                      <input
                        type="number"
                        min={0}
                        value={genTopK}
                        onChange={(e) => setGenTopK(Math.max(0, Number(e.target.value) || 0))}
                        className="ide-input w-full tabular-nums"
                      />
                    </label>
                    <label className="block">
                      <span className="ide-label block mb-1">Rep. Penalty</span>
                      <input
                        type="number"
                        step={0.05}
                        min={0.8}
                        max={2}
                        value={genRepPenalty}
                        onChange={(e) => setGenRepPenalty(Number(e.target.value) || 1.0)}
                        className="ide-input w-full tabular-nums"
                      />
                    </label>
                  </div>

                  {chatLastMeta && (
                    <div className="pt-2 border-t border-fit-border space-y-0.5 font-mono text-[11px] tabular-nums text-slate-400">
                      <div>Prompt: {chatLastMeta.prompt_tokens} tok</div>
                      <div>Output: {chatLastMeta.num_generated_tokens} tok</div>
                      {chatLastMeta.quantized && <div>4-bit NF4</div>}
                      <div>Stopped: {chatLastMeta.stopped_by}</div>
                      <div>Latency: {chatLastMeta.latency_ms} ms</div>
                    </div>
                  )}

                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => {
                      setChatHistory([]);
                      setChatLastMeta(null);
                    }}
                  >
                    Clear Conversation
                  </Button>
                </PanelSection>
              </Panel>

              <Panel
                className="lg:col-span-8 flex flex-col"
                padded={false}
                header={<SectionHeader title="Multi-Turn Chat" />}
              >
                <div className="p-3.5 space-y-2.5 overflow-y-auto fit-scroll h-[380px]">
                  {!chatHistory.length && (
                    <div className="text-xs font-mono text-slate-500 py-14 text-center">
                      Ask a question and follow up to test conversational context.
                    </div>
                  )}
                  {chatHistory.map((m, idx) => (
                    <div
                      key={idx}
                      className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}
                    >
                      <div className="text-[10px] font-mono uppercase text-slate-500 mb-0.5">
                        {m.role === "tool" ? "Tool result" : m.role}
                      </div>
                      <div
                        className={`max-w-[85%] rounded-sm px-3 py-2 text-xs whitespace-pre-wrap leading-relaxed ${
                          m.role === "user"
                            ? "bg-fit-elevated text-white"
                            : m.role === "tool"
                              ? "bg-amber-500/10 text-amber-100 border-l-2 border-amber-400"
                              : "bg-fit-canvas text-slate-100 border-l-2 border-cyan-500"
                        }`}
                      >
                        {m.content || "(empty response)"}
                      </div>
                    </div>
                  ))}
                </div>
                <div className="border-t border-fit-border px-3 py-2.5 flex items-center gap-2 bg-fit-canvas/30">
                  <input
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        handleSendChat();
                      }
                    }}
                    placeholder={
                      pending.length
                        ? `Enter tool result for ${pending[0].function.name} (${pending[0].id})`
                        : "Type a message and press Enter…"
                    }
                    className="ide-input-md flex-1"
                  />
                  <Button
                    variant="primary"
                    size="md"
                    loading={chatBusy}
                    disabled={!chatInput.trim() || !checkpoints.length}
                    onClick={handleSendChat}
                    icon={<Send className="h-3.5 w-3.5" />}
                  >
                    Send
                  </Button>
                </div>
              </Panel>
            </div>
          ) : (
            <div className="space-y-3">
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
                <Panel
                  className="lg:col-span-5"
                  padded={false}
                  header={<SectionHeader title="Checkpoints to Compare" />}
                >
                  <div className="divide-y divide-fit-border max-h-52 overflow-y-auto fit-scroll">
                    {checkpoints.map((c) => {
                      const checked = compareCkptIds.includes(c.id);
                      return (
                        <label
                          key={c.id}
                          className="flex items-center gap-2 px-3 py-2 cursor-pointer hover:bg-fit-elevated/40 text-xs"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleCompareCkpt(c.id)}
                            className="accent-cyan-400"
                          />
                          <Badge tone={stageBadgeTone(c.stage)}>
                            {(c.stage || "base").toUpperCase()}
                          </Badge>
                          <span className="font-mono text-slate-100 truncate flex-1">{c.id}</span>
                          <span className="font-mono text-[11px] text-slate-500">s{c.step}</span>
                        </label>
                      );
                    })}
                  </div>
                </Panel>

                <Panel
                  className="lg:col-span-7"
                  padded={false}
                  header={<SectionHeader title="Shared Prompts (one per line)" />}
                >
                  <PanelSection className="space-y-2.5">
                    <textarea
                      rows={5}
                      value={comparePromptsText}
                      onChange={(e) => setComparePromptsText(e.target.value)}
                      className="ide-textarea w-full"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <Button
                        variant="primary"
                        loading={comparing}
                        disabled={compareCkptIds.length < 2}
                        onClick={handleRunCompare}
                        icon={<Columns2 className="h-3.5 w-3.5" />}
                      >
                        Run Shared-Seed Comparison
                      </Button>
                      {savedComparisons.length > 0 && (
                        <select
                          aria-label="Load saved comparison"
                          value={activeComparison?.comparison_id || ""}
                          onChange={(e) => {
                            const found = savedComparisons.find(
                              (c) => c.comparison_id === e.target.value,
                            );
                            if (found) setActiveComparison(found);
                          }}
                          className="ide-input font-mono text-[11px]"
                        >
                          <option value="">Saved ({savedComparisons.length})</option>
                          {savedComparisons.map((c) => (
                            <option key={c.comparison_id} value={c.comparison_id}>
                              {c.comparison_id} ({c.checkpoints?.length || 0} ckpts,{" "}
                              {c.rows?.length || 0} prompts)
                            </option>
                          ))}
                        </select>
                      )}
                    </div>
                  </PanelSection>
                </Panel>
              </div>

              {activeComparison && (
                <Panel
                  padded={false}
                  header={
                    <SectionHeader
                      title={`Comparison ${activeComparison.comparison_id}`}
                      right={
                        <div className="flex flex-wrap gap-3 text-[11px] font-mono tabular-nums text-slate-400">
                          {(activeComparison.checkpoints || []).map((c: any) => (
                            <span key={c.checkpoint_id}>
                              {c.checkpoint_id}: {c.avg_generated_tokens} tok · EOS{" "}
                              {(c.eos_stop_rate * 100).toFixed(0)}% · {c.avg_latency_ms} ms
                            </span>
                          ))}
                        </div>
                      }
                    />
                  }
                >
                  <div className="overflow-x-auto">
                    <table className="ide-table">
                      <thead>
                        <tr>
                          <th className="w-64">Prompt</th>
                          {(activeComparison.checkpoints || []).map((c: any) => (
                            <th key={c.checkpoint_id} className="font-mono">
                              {c.checkpoint_id} ({c.stage})
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(activeComparison.rows || []).map((row: any) => (
                          <tr key={row.prompt_id} className="align-top">
                            <td className="text-slate-200 whitespace-pre-wrap">
                              {row.messages.map((m: ChatMessage) => m.content).join("\n")}
                            </td>
                            {(activeComparison.checkpoints || []).map((c: any) => {
                              const cell = row.outputs?.[c.checkpoint_id];
                              return (
                                <td
                                  key={c.checkpoint_id}
                                  className="text-slate-200 whitespace-pre-wrap border-l border-fit-border"
                                >
                                  <div className="leading-relaxed">
                                    {cell?.reply || "(empty)"}
                                  </div>
                                  {cell && (
                                    <div className="mt-1.5 font-mono text-[10px] text-slate-500 tabular-nums">
                                      {cell.quantized && "NF4 · "}{cell.num_generated_tokens} tok · {cell.stopped_by} ·{" "}
                                      {cell.latency_ms} ms
                                      {cell.reference_loss != null
                                        ? ` · NLL ${cell.reference_loss}`
                                        : ""}
                                    </div>
                                  )}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Panel>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
