import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  BarChart3,
  FileCode2,
  FolderOpen,
  Link2,
  Play,
  RefreshCw,
  Sparkles,
  Upload,
} from "lucide-react";
import { api } from "../api/client";
import { ChartCard } from "../components/ChartCard";
import { isJobActive, JobProgressCard } from "../components/JobProgressCard";
import { LiveGpuBar } from "../components/LiveGpuBar";
import { PathBrowserModal } from "../components/PathBrowserModal";
import { QueueTargetBar } from "../components/QueueTargetBar";
import { ResourceEstimateBox } from "../components/ResourceEstimateBox";
import {
  Badge,
  Button,
  PageHeader,
  Panel,
  PanelSection,
  SectionHeader,
  SegmentedControl,
  Toolbar,
  type BadgeTone,
} from "../components/ui";
import { useProjectStore } from "../stores/useProjectStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";

type BenchmarkChartView = "overview" | "thaiexam" | "breakdown" | "generalization";

interface DiscoveredModelResult {
  model_name: string;
  files: string[];
  suite_count: number;
  composite_score: number | null;
  reading: { acc: number; correct: number; n: number; avg_nll: number | null } | null;
  thaiexam: {
    acc: number;
    correct: number;
    n: number;
    avg_nll: number | null;
    subjects: Record<string, { acc: number; correct: number; n: number }>;
  } | null;
  ifeval: {
    prompt_acc: number;
    prompt_passed: number;
    n_prompts: number;
    instruction_acc: number | null;
    instr_passed: number;
    n_instructions: number;
    cjk_leak_rate: number;
    cjk_leak_count: number;
  } | null;
  tools_test: {
    acc: number;
    passed: number;
    n: number;
    by_kind: Record<string, { acc: number; passed: number; n: number }>;
  } | null;
  fresh: {
    acc: number;
    passed: number;
    n: number;
    by_kind: Record<string, { acc: number; passed: number; n: number }>;
  } | null;
  generalization: {
    clean_val_loss: number | null;
    clean_val_ppl: number | null;
    clean_tokens: number | null;
    train_val_loss: number | null;
    train_val_ppl: number | null;
    train_tokens: number | null;
    ppl_gap: number | null;
  } | null;
}

interface CheckpointSummary {
  id: string;
  run_id: string;
  step: number;
  stage: string;
  phase: string;
  path: string;
  mtp_capable?: boolean;
  mtp_num_predict?: number;
}

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

function stageTone(stage: string): BadgeTone {
  const s = (stage || "").toLowerCase();
  if (s.includes("lora") || s.includes("qlora")) return "info";
  if (s.includes("pretrained") || s.includes("sft") || s.includes("dpo")) return "success";
  return "neutral";
}

const SUITE_COLORS = ["#22D3EE", "#10B981", "#A78BFA", "#F59E0B", "#FB7185", "#38BDF8"];

export function Workspace7Evaluation() {
  const { activeProject } = useProjectStore();
  const { runs, activeRunId, jobs, setActiveRunId, refreshRuns, refreshJobs } = useTelemetryStore();
  const { showToast } = useUiStore();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Post-train & checkpoint discovered results state
  const [evalResults, setEvalResults] = useState<{
    results_dir?: string;
    has_results_dir?: boolean;
    models: DiscoveredModelResult[];
    thaiexam_subjects: string[];
    dev_series: any[];
    runnable_files: Array<{ name: string; path: string; rel_path: string; size_bytes: number }>;
  }>({ models: [], thaiexam_subjects: [], dev_series: [], runnable_files: [] });
  const [loadingResults, setLoadingResults] = useState(false);
  const [chartView, setChartView] = useState<BenchmarkChartView>("overview");
  const [selectedModelName, setSelectedModelName] = useState<string | null>(null);

  // Checkpoints for running benchmarks
  const [checkpoints, setCheckpoints] = useState<CheckpointSummary[]>([]);
  const [selectedCkptId, setSelectedCkptId] = useState("");

  // Pretraining eval state (preserved)
  const activeRun = runs.find((r) => r.id === activeRunId) || runs[0] || null;
  const [bpbSeries, setBpbSeries] = useState<Record<string, any[]>>({});
  const [posSplit, setPosSplit] = useState("pos_loss_curve");
  const [posCurve, setPosCurve] = useState<number[]>([]);
  const [samples, setSamples] = useState<any[]>([]);
  const [selectedToken, setSelectedToken] = useState<any | null>(null);
  const [benchmarks, setBenchmarks] = useState<any[]>([]);

  // Benchmark runner controls
  const [benchMode, setBenchMode] = useState<"direct" | "inline">("direct");
  const [benchPath, setBenchPath] = useState("");
  const [benchBrowserOpen, setBenchBrowserOpen] = useState(false);
  const [benchName, setBenchName] = useState("");
  const [benchJsonl, setBenchJsonl] = useState("");
  const [runningBench, setRunningBench] = useState(false);

  const loadDiscoveredResults = useCallback(async () => {
    if (!activeProject) return;
    setLoadingResults(true);
    try {
      const res = await api.getEvalResults();
      const models: DiscoveredModelResult[] = res.models || [];
      setEvalResults({
        results_dir: res.results_dir,
        has_results_dir: res.has_results_dir,
        models,
        thaiexam_subjects: res.thaiexam_subjects || [],
        dev_series: res.dev_series || [],
        runnable_files: res.runnable_files || [],
      });
      if (models.length && !selectedModelName) {
        setSelectedModelName(models[0].model_name);
      }
    } catch {
      setEvalResults({ models: [], thaiexam_subjects: [], dev_series: [], runnable_files: [] });
    } finally {
      setLoadingResults(false);
    }
  }, [activeProject]);

  const loadEvalData = async (runId: string) => {
    try {
      const [mRes, posRes, smpRes, bRes] = await Promise.all([
        api.getScalarMetrics(runId, [
          "val_bpb/overall",
          "val_bpb/th",
          "val_bpb/en",
          "val_bpb/code_switch",
        ]),
        api.getMatrixMetric(runId, posSplit),
        api.getEvalSamples(runId),
        api.getEvalBenchmarks(runId),
      ]);
      setBpbSeries(mRes.series || {});
      setPosCurve(posRes.data?.[0] || []);
      setSamples(smpRes.samples || []);
      setBenchmarks(bRes.benchmarks || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (!activeProject) return;
    refreshRuns();
    loadDiscoveredResults();
    api
      .listPosttrainCheckpoints()
      .then((res) => {
        const list: CheckpointSummary[] = res.checkpoints || [];
        setCheckpoints(list);
        if (list.length) {
          const pref =
            list.find((c) => c.id.toLowerCase().includes("champion")) || list[list.length - 1];
          setSelectedCkptId(pref.id);
        }
      })
      .catch(() => setCheckpoints([]));
  }, [activeProject, loadDiscoveredResults]);

  useEffect(() => {
    if (activeRun?.id) loadEvalData(activeRun.id);
  }, [activeRun?.id, posSplit]);

  const latestEvalJob = jobs.find((j) => j.kind === "eval");
  const evalActive = isJobActive(latestEvalJob);
  useEffect(() => {
    if (latestEvalJob?.status === "completed") {
      if (activeRun?.id) loadEvalData(activeRun.id);
      loadDiscoveredResults();
    }
  }, [latestEvalJob?.status, latestEvalJob?.job_id]);

  // Best value per column for highlighting
  const bestMetrics = useMemo(() => {
    const models = evalResults.models;
    const maxOf = (fn: (m: DiscoveredModelResult) => number | null | undefined) => {
      const vals = models.map(fn).filter((v): v is number => v != null && Number.isFinite(v));
      return vals.length ? Math.max(...vals) : null;
    };
    const minOf = (fn: (m: DiscoveredModelResult) => number | null | undefined) => {
      const vals = models.map(fn).filter((v): v is number => v != null && Number.isFinite(v));
      return vals.length ? Math.min(...vals) : null;
    };
    return {
      reading: maxOf((m) => m.reading?.acc),
      thaiexam: maxOf((m) => m.thaiexam?.acc),
      ifevalPrompt: maxOf((m) => m.ifeval?.prompt_acc),
      ifevalInstr: maxOf((m) => m.ifeval?.instruction_acc),
      tools: maxOf((m) => m.tools_test?.acc),
      fresh: maxOf((m) => m.fresh?.acc),
      cleanPpl: minOf((m) => m.generalization?.clean_val_ppl),
      composite: maxOf((m) => m.composite_score),
    };
  }, [evalResults.models]);

  const selectedModel = useMemo(
    () =>
      evalResults.models.find((m) => m.model_name === selectedModelName) ||
      evalResults.models[0] ||
      null,
    [evalResults.models, selectedModelName],
  );

  // Grouped Bar ECharts option for discovered benchmark results
  const posttrainBenchOption = useMemo<EChartsOption | null>(() => {
    const models = evalResults.models;
    if (!models.length) return null;

    const baseTooltip = {
      trigger: "axis" as const,
      axisPointer: { type: "shadow" as const },
      backgroundColor: "#111622",
      borderColor: "#1E2638",
      textStyle: { color: "#E2E8F0", fontSize: 11 },
    };

    if (chartView === "overview") {
      const withSuites = models.filter(
        (m) => m.reading || m.thaiexam || m.ifeval || m.tools_test || m.fresh,
      );
      if (!withSuites.length) return null;
      const xLabels = withSuites.map((m) => m.model_name);
      const defs = [
        { name: "Belebele", fn: (m: DiscoveredModelResult) => m.reading?.acc },
        { name: "ThaiExam", fn: (m: DiscoveredModelResult) => m.thaiexam?.acc },
        { name: "IFEval Prompt", fn: (m: DiscoveredModelResult) => m.ifeval?.prompt_acc },
        { name: "IFEval Instr", fn: (m: DiscoveredModelResult) => m.ifeval?.instruction_acc },
        { name: "Tools Test", fn: (m: DiscoveredModelResult) => m.tools_test?.acc },
        { name: "Fresh Suite", fn: (m: DiscoveredModelResult) => m.fresh?.acc },
      ];
      return {
        backgroundColor: "transparent",
        tooltip: { ...baseTooltip, valueFormatter: (v: any) => (v != null ? `${Number(v).toFixed(1)}%` : "—") },
        legend: { textStyle: { color: "#CBD5E1", fontSize: 11 }, top: 0 },
        grid: { top: 34, right: 16, bottom: 44, left: 46 },
        xAxis: {
          type: "category",
          data: xLabels,
          axisLabel: { color: "#CBD5E1", fontSize: 10, rotate: xLabels.length > 5 ? 18 : 0 },
        },
        yAxis: {
          type: "value",
          name: "Acc %",
          min: 0,
          max: 100,
          axisLabel: { color: "#94A3B8", fontSize: 10 },
          splitLine: { lineStyle: { color: "#1E2638" } },
        },
        series: defs.map((d, idx) => ({
          name: d.name,
          type: "bar" as const,
          barMaxWidth: 20,
          itemStyle: { color: SUITE_COLORS[idx % SUITE_COLORS.length], borderRadius: [2, 2, 0, 0] },
          data: withSuites.map((m) => {
            const val = d.fn(m);
            return val != null ? Number((val * 100).toFixed(2)) : null;
          }),
        })),
      };
    }

    if (chartView === "thaiexam") {
      const withExam = models.filter((m) => m.thaiexam && Object.keys(m.thaiexam.subjects).length > 0);
      const subjects = evalResults.thaiexam_subjects;
      if (!withExam.length || !subjects.length) return null;
      return {
        backgroundColor: "transparent",
        tooltip: { ...baseTooltip, valueFormatter: (v: any) => (v != null ? `${Number(v).toFixed(1)}%` : "—") },
        legend: { textStyle: { color: "#CBD5E1", fontSize: 11 }, top: 0 },
        grid: { top: 34, right: 16, bottom: 44, left: 46 },
        xAxis: {
          type: "category",
          data: withExam.map((m) => m.model_name),
          axisLabel: { color: "#CBD5E1", fontSize: 10, rotate: withExam.length > 5 ? 18 : 0 },
        },
        yAxis: {
          type: "value",
          name: "Acc %",
          min: 0,
          max: 100,
          axisLabel: { color: "#94A3B8", fontSize: 10 },
          splitLine: { lineStyle: { color: "#1E2638" } },
        },
        series: subjects.map((subj, idx) => ({
          name: subj.toUpperCase(),
          type: "bar" as const,
          barMaxWidth: 20,
          itemStyle: { color: SUITE_COLORS[idx % SUITE_COLORS.length], borderRadius: [2, 2, 0, 0] },
          data: withExam.map((m) => {
            const val = m.thaiexam?.subjects?.[subj]?.acc;
            return val != null ? Number((val * 100).toFixed(2)) : null;
          }),
        })),
      };
    }

    if (chartView === "breakdown") {
      const withFreshOrTools = models.filter((m) => m.fresh || m.tools_test);
      if (!withFreshOrTools.length) return null;
      const defs = [
        { name: "Tools: Call", fn: (m: DiscoveredModelResult) => m.tools_test?.by_kind?.call?.acc },
        { name: "Tools: Clarify", fn: (m: DiscoveredModelResult) => m.tools_test?.by_kind?.clarify?.acc },
        { name: "Tools: Direct", fn: (m: DiscoveredModelResult) => m.tools_test?.by_kind?.direct?.acc },
        { name: "Fresh: Math", fn: (m: DiscoveredModelResult) => m.fresh?.by_kind?.math?.acc },
        { name: "Fresh: Words", fn: (m: DiscoveredModelResult) => m.fresh?.by_kind?.words?.acc },
        { name: "Fresh: Tools", fn: (m: DiscoveredModelResult) => m.fresh?.by_kind?.tools?.acc },
      ];
      return {
        backgroundColor: "transparent",
        tooltip: { ...baseTooltip, valueFormatter: (v: any) => (v != null ? `${Number(v).toFixed(1)}%` : "—") },
        legend: { textStyle: { color: "#CBD5E1", fontSize: 11 }, top: 0 },
        grid: { top: 34, right: 16, bottom: 44, left: 46 },
        xAxis: {
          type: "category",
          data: withFreshOrTools.map((m) => m.model_name),
          axisLabel: { color: "#CBD5E1", fontSize: 10, rotate: withFreshOrTools.length > 5 ? 18 : 0 },
        },
        yAxis: {
          type: "value",
          name: "Acc %",
          min: 0,
          max: 100,
          axisLabel: { color: "#94A3B8", fontSize: 10 },
          splitLine: { lineStyle: { color: "#1E2638" } },
        },
        series: defs.map((d, idx) => ({
          name: d.name,
          type: "bar" as const,
          barMaxWidth: 18,
          itemStyle: { color: SUITE_COLORS[idx % SUITE_COLORS.length], borderRadius: [2, 2, 0, 0] },
          data: withFreshOrTools.map((m) => {
            const val = d.fn(m);
            return val != null ? Number((val * 100).toFixed(2)) : null;
          }),
        })),
      };
    }

    // generalization PPL (lower is better)
    const withGen = models.filter((m) => m.generalization);
    if (!withGen.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: baseTooltip,
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 }, top: 0 },
      grid: { top: 34, right: 16, bottom: 44, left: 46 },
      xAxis: {
        type: "category",
        data: withGen.map((m) => m.model_name),
        axisLabel: { color: "#CBD5E1", fontSize: 10, rotate: withGen.length > 5 ? 18 : 0 },
      },
      yAxis: {
        type: "value",
        name: "PPL (↓)",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: [
        {
          name: "Clean Held-out PPL",
          type: "bar",
          barMaxWidth: 26,
          itemStyle: { color: "#22D3EE", borderRadius: [2, 2, 0, 0] },
          data: withGen.map((m) => m.generalization?.clean_val_ppl ?? null),
        },
        {
          name: "Train Split PPL",
          type: "bar",
          barMaxWidth: 26,
          itemStyle: { color: "#64748B", borderRadius: [2, 2, 0, 0] },
          data: withGen.map((m) => m.generalization?.train_val_ppl ?? null),
        },
      ],
    };
  }, [evalResults, chartView]);

  // Existing pretraining charts
  const bpbOption = useMemo<EChartsOption | null>(() => {
    const keys = Object.keys(bpbSeries).filter((k) => (bpbSeries[k] || []).length > 0);
    if (!keys.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#111622", borderColor: "#1E2638", textStyle: { color: "#E2E8F0", fontSize: 11 } },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      grid: { top: 34, right: 20, bottom: 32, left: 52 },
      xAxis: { type: "value", name: "Step", axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      yAxis: { type: "value", name: "BPB", axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      series: keys.map((k) => ({ name: k, type: "line", symbolSize: 6, data: bpbSeries[k].map((p) => [p.step, p.value]) })),
    };
  }, [bpbSeries]);

  const posLossOption = useMemo<EChartsOption | null>(() => {
    if (!posCurve.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#111622", borderColor: "#1E2638", textStyle: { color: "#E2E8F0", fontSize: 11 } },
      grid: { top: 24, right: 20, bottom: 32, left: 52 },
      xAxis: { type: "category", data: posCurve.map((_, i) => i), axisLabel: { color: "#94A3B8", fontSize: 10 } },
      yAxis: { type: "value", name: "CE", axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      series: [{ name: posSplit, type: "line", showSymbol: false, data: posCurve.map((v) => Number(v.toFixed(4))), lineStyle: { color: "#22D3EE", width: 2 } }],
    };
  }, [posCurve, posSplit]);

  const handleLoadJsonlFile = async (file: File | undefined) => {
    if (!file) return;
    setBenchJsonl(await file.text());
    if (!benchName.trim()) setBenchName(file.name.replace(/\.jsonl?$/i, ""));
    showToast("info", `Loaded ${file.name}.`);
  };

  const handleRunBenchmark = async () => {
    if (!selectedCkptId && !activeRun) return;
    setRunningBench(true);
    try {
      let effectiveName = benchName.trim();
      let payloadItems: any[] | undefined;
      let payloadPath: string | undefined;

      if (benchMode === "direct") {
        if (!benchPath.trim()) return;
        const inferred = benchPath
          .trim()
          .replace(/^["']|["']$/g, "")
          .split(/[\\/]/)
          .pop()
          ?.replace(/\.jsonl?$/i, "");
        effectiveName = effectiveName || inferred || "custom_benchmark";
        payloadPath = benchPath.trim();
      } else {
        if (!benchJsonl.trim()) return;
        payloadItems = benchJsonl
          .split("\n")
          .map((l) => l.trim())
          .filter(Boolean)
          .map((l) => JSON.parse(l));
        effectiveName = effectiveName || "custom_benchmark";
      }

      // Use unified checkpoint benchmark route when a checkpoint is selected (works for HF/LoRA/DPO/pretrain)
      const res = selectedCkptId
        ? await api.runCheckpointBenchmark({
            checkpoint_id: selectedCkptId,
            benchmark_name: effectiveName,
            benchmark_path: payloadPath,
            items: payloadItems,
            run_id: activeRun?.id,
            async_job: true,
          })
        : await api.runBenchmark(activeRun!.id, {
            benchmark_name: effectiveName,
            benchmark_path: payloadPath,
            items: payloadItems,
            async_job: true,
          });

      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Started benchmark "${effectiveName}" (${res.job.job_id}).`);
      } else {
        if (activeRun?.id) await loadEvalData(activeRun.id);
        await loadDiscoveredResults();
        showToast("success", `Evaluated "${effectiveName}".`);
      }
    } catch (err: any) {
      showToast("error", err?.message || "Benchmark evaluation failed");
    } finally {
      setRunningBench(false);
    }
  };

  const selectedCkptObj = useMemo(
    () => checkpoints.find((c) => c.id === selectedCkptId) || null,
    [checkpoints, selectedCkptId],
  );

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 7, total: 9 }}
        title="Eval & Benchmarks"
        icon={<FileCode2 className="h-4 w-4" />}
        help="Compare saved post-train & checkpoint benchmarks (Belebele, ThaiExam, IFEval, Tools, Fresh, Generalization PPL), run checkpoint evaluations locally or via FIT Queue, and inspect pretraining validation BPB & probes."
        actions={
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="ghost"
              loading={loadingResults}
              icon={<RefreshCw className="h-3.5 w-3.5" />}
              onClick={loadDiscoveredResults}
            >
              Rescan Results
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!activeProject}
              onClick={() => useUiStore.getState().setWorkspace("export")}
            >
              Chat in Playground →
            </Button>
          </div>
        }
        prevStep={{ label: "Mission Control", workspace: "mission" }}
        nextStep={{ label: "Surgery", workspace: "surgery" }}
      />

      {/* Live GPU Usage Bar */}
      <LiveGpuBar
        rightExtra={
          evalResults.models.length > 0 ? (
            <Badge tone="info">{evalResults.models.length} benchmarked model(s)</Badge>
          ) : null
        }
      />

      {/* POST-TRAIN & CHECKPOINT BENCHMARKS DASHBOARD */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Post-Train & Checkpoint Benchmarks"
            icon={<BarChart3 className="h-3.5 w-3.5" />}
            badge={evalResults.models.length ? `${evalResults.models.length} models` : "results/"}
            badgeTone={evalResults.models.length ? "success" : "neutral"}
            help="Auto-discovered from <project>/results/ (*_test.jsonl, *_ifeval.jsonl, *_tools_test.jsonl, *_fresh.jsonl, *_generalization.json)."
            right={
              evalResults.models.length > 0 ? (
                <SegmentedControl
                  ariaLabel="Benchmark chart view"
                  value={chartView}
                  onChange={setChartView}
                  options={[
                    { value: "overview", label: "Overview Suites" },
                    { value: "thaiexam", label: "ThaiExam Subjects" },
                    { value: "breakdown", label: "Tools & Fresh" },
                    { value: "generalization", label: "Held-out PPL" },
                  ]}
                />
              ) : undefined
            }
          />
        }
      >
        {!evalResults.models.length ? (
          <PanelSection>
            <div className="py-6 text-center text-xs font-mono text-slate-500">
              No saved benchmark files found in <span className="text-slate-300">results/</span> yet.
              Run a checkpoint benchmark below or save <span className="text-slate-300">*_test.jsonl</span>,{" "}
              <span className="text-slate-300">*_ifeval.jsonl</span>,{" "}
              <span className="text-slate-300">*_tools_test.jsonl</span>,{" "}
              <span className="text-slate-300">*_fresh.jsonl</span>, or{" "}
              <span className="text-slate-300">*_generalization.json</span> files.
            </div>
          </PanelSection>
        ) : (
          <>
            {/* Top KPI Summary Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 divide-x divide-fit-border border-b border-fit-border bg-fit-canvas/40 text-xs font-mono tabular-nums">
              <div className="px-3 py-2">
                <div className="text-[10px] uppercase text-slate-500">Best Belebele</div>
                <div className="text-cyan-300 font-semibold mt-0.5">{fmtPct(bestMetrics.reading)}</div>
              </div>
              <div className="px-3 py-2">
                <div className="text-[10px] uppercase text-slate-500">Best ThaiExam</div>
                <div className="text-emerald-300 font-semibold mt-0.5">{fmtPct(bestMetrics.thaiexam)}</div>
              </div>
              <div className="px-3 py-2">
                <div className="text-[10px] uppercase text-slate-500">Best IFEval (P)</div>
                <div className="text-purple-300 font-semibold mt-0.5">{fmtPct(bestMetrics.ifevalPrompt)}</div>
              </div>
              <div className="px-3 py-2">
                <div className="text-[10px] uppercase text-slate-500">Best Tools</div>
                <div className="text-amber-300 font-semibold mt-0.5">{fmtPct(bestMetrics.tools)}</div>
              </div>
              <div className="px-3 py-2">
                <div className="text-[10px] uppercase text-slate-500">Best Fresh</div>
                <div className="text-sky-300 font-semibold mt-0.5">{fmtPct(bestMetrics.fresh)}</div>
              </div>
              <div className="px-3 py-2">
                <div className="text-[10px] uppercase text-slate-500">Lowest Clean PPL</div>
                <div className="text-emerald-300 font-semibold mt-0.5">
                  {bestMetrics.cleanPpl != null ? bestMetrics.cleanPpl.toFixed(3) : "—"}
                </div>
              </div>
            </div>

            {/* Grouped Bar Chart */}
            <PanelSection className="border-b border-fit-border">
              <ChartCard
                title={
                  chartView === "overview"
                    ? "Suite Accuracy Comparison"
                    : chartView === "thaiexam"
                      ? "ThaiExam Per-Subject Breakdown"
                      : chartView === "breakdown"
                        ? "Tools & Fresh Sub-Category Breakdown"
                        : "Held-Out Generalization Perplexity (Lower is Better)"
                }
                subtitle={evalResults.results_dir}
                option={posttrainBenchOption}
                height={270}
                emptyMessage="No data for selected chart view."
              />
            </PanelSection>

            {/* Clean Flat Comparison Table */}
            <div className="overflow-x-auto">
              <table className="ide-table">
                <thead>
                  <tr className="bg-fit-canvas/50">
                    <th className="pl-3.5">Model / Checkpoint</th>
                    <th>Composite</th>
                    <th>Belebele</th>
                    <th>ThaiExam</th>
                    <th>IFEval (P / I)</th>
                    <th>CJK Leak</th>
                    <th>Tools Test</th>
                    <th>Fresh</th>
                    <th className="pr-3.5">Clean PPL</th>
                  </tr>
                </thead>
                <tbody>
                  {evalResults.models.map((m) => {
                    const isSelected = selectedModel?.model_name === m.model_name;
                    const isBest = (val: number | null | undefined, best: number | null) =>
                      val != null && best != null && Math.abs(val - best) < 1e-6;
                    return (
                      <tr
                        key={m.model_name}
                        onClick={() => setSelectedModelName(m.model_name)}
                        className={`cursor-pointer ${
                          isSelected ? "bg-cyan-500/10" : ""
                        }`}
                      >
                        <td className="pl-3.5 font-semibold text-slate-100">
                          <span className="inline-flex items-center gap-1.5">
                            <span
                              className={`h-1.5 w-1.5 rounded-full ${
                                isSelected ? "bg-cyan-400" : "bg-slate-600"
                              }`}
                            />
                            {m.model_name}
                          </span>
                        </td>
                        <td
                          className={
                            isBest(m.composite_score, bestMetrics.composite)
                              ? "text-emerald-300 font-semibold"
                              : "text-cyan-300"
                          }
                        >
                          {fmtPct(m.composite_score)}
                        </td>
                        <td
                          className={
                            isBest(m.reading?.acc, bestMetrics.reading)
                              ? "text-emerald-300 font-semibold"
                              : "text-slate-200"
                          }
                        >
                          {fmtPct(m.reading?.acc)}
                        </td>
                        <td
                          className={
                            isBest(m.thaiexam?.acc, bestMetrics.thaiexam)
                              ? "text-emerald-300 font-semibold"
                              : "text-slate-200"
                          }
                        >
                          {fmtPct(m.thaiexam?.acc)}
                        </td>
                        <td className="text-slate-200">
                          {m.ifeval ? (
                            <span>
                              <span
                                className={
                                  isBest(m.ifeval.prompt_acc, bestMetrics.ifevalPrompt)
                                    ? "text-emerald-300 font-semibold"
                                    : ""
                                }
                              >
                                {fmtPct(m.ifeval.prompt_acc)}
                              </span>
                              <span className="text-slate-500"> / </span>
                              <span
                                className={
                                  isBest(m.ifeval.instruction_acc, bestMetrics.ifevalInstr)
                                    ? "text-emerald-300 font-semibold"
                                    : "text-slate-300"
                                }
                              >
                                {fmtPct(m.ifeval.instruction_acc)}
                              </span>
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td>
                          {m.ifeval ? (
                            <span
                              className={
                                m.ifeval.cjk_leak_count > 0
                                  ? m.ifeval.cjk_leak_rate > 0.02
                                    ? "text-rose-400 font-semibold"
                                    : "text-amber-300"
                                  : "text-emerald-400"
                              }
                            >
                              {fmtPct(m.ifeval.cjk_leak_rate)} ({m.ifeval.cjk_leak_count})
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td
                          className={
                            isBest(m.tools_test?.acc, bestMetrics.tools)
                              ? "text-emerald-300 font-semibold"
                              : "text-slate-200"
                          }
                        >
                          {fmtPct(m.tools_test?.acc)}
                        </td>
                        <td
                          className={
                            isBest(m.fresh?.acc, bestMetrics.fresh)
                              ? "text-emerald-300 font-semibold"
                              : "text-slate-200"
                          }
                        >
                          {fmtPct(m.fresh?.acc)}
                        </td>
                        <td
                          className={`pr-3.5 ${
                            isBest(m.generalization?.clean_val_ppl, bestMetrics.cleanPpl)
                              ? "text-emerald-300 font-semibold"
                              : "text-slate-200"
                          }`}
                        >
                          {m.generalization?.clean_val_ppl != null
                            ? m.generalization.clean_val_ppl.toFixed(3)
                            : "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Selected Model Detailed Breakdown Strip */}
            {selectedModel && (
              <PanelSection className="bg-fit-canvas/50 border-t border-fit-border space-y-2.5 text-xs font-mono tabular-nums">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-cyan-300 font-semibold">
                    Detailed Breakdown · {selectedModel.model_name}
                  </div>
                  <div className="text-[10px] text-slate-500">
                    Sources: {selectedModel.files.join(", ")}
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
                  {selectedModel.thaiexam && (
                    <div className="border border-fit-border rounded bg-fit-surface px-2.5 py-2 space-y-1">
                      <div className="text-[10px] uppercase text-slate-400">
                        ThaiExam Subjects (n={selectedModel.thaiexam.n})
                      </div>
                      {Object.entries(selectedModel.thaiexam.subjects).map(([subj, st]) => (
                        <div key={subj} className="flex items-center justify-between text-[11px]">
                          <span className="text-slate-300 uppercase">{subj}</span>
                          <span className="text-emerald-300">
                            {fmtPct(st.acc)} <span className="text-slate-500">({st.correct}/{st.n})</span>
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {selectedModel.ifeval && (
                    <div className="border border-fit-border rounded bg-fit-surface px-2.5 py-2 space-y-1">
                      <div className="text-[10px] uppercase text-slate-400">
                        Thai IFEval (n={selectedModel.ifeval.n_prompts})
                      </div>
                      <div className="flex justify-between text-[11px]">
                        <span className="text-slate-300">Prompt Strict</span>
                        <span className="text-purple-300">
                          {fmtPct(selectedModel.ifeval.prompt_acc)} ({selectedModel.ifeval.prompt_passed}/{selectedModel.ifeval.n_prompts})
                        </span>
                      </div>
                      <div className="flex justify-between text-[11px]">
                        <span className="text-slate-300">Instruction</span>
                        <span className="text-cyan-300">
                          {fmtPct(selectedModel.ifeval.instruction_acc)} ({selectedModel.ifeval.instr_passed}/{selectedModel.ifeval.n_instructions})
                        </span>
                      </div>
                      <div className="flex justify-between text-[11px]">
                        <span className="text-slate-300">CJK Leaks</span>
                        <span
                          className={
                            selectedModel.ifeval.cjk_leak_count > 0 ? "text-amber-300" : "text-emerald-400"
                          }
                        >
                          {selectedModel.ifeval.cjk_leak_count} ({fmtPct(selectedModel.ifeval.cjk_leak_rate)})
                        </span>
                      </div>
                    </div>
                  )}

                  {selectedModel.tools_test && (
                    <div className="border border-fit-border rounded bg-fit-surface px-2.5 py-2 space-y-1">
                      <div className="text-[10px] uppercase text-slate-400">
                        Tools Test (n={selectedModel.tools_test.n})
                      </div>
                      {Object.entries(selectedModel.tools_test.by_kind).map(([k, st]) => (
                        <div key={k} className="flex justify-between text-[11px]">
                          <span className="text-slate-300">{k}</span>
                          <span className="text-amber-300">
                            {fmtPct(st.acc)} <span className="text-slate-500">({st.passed}/{st.n})</span>
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {(selectedModel.fresh || selectedModel.generalization) && (
                    <div className="border border-fit-border rounded bg-fit-surface px-2.5 py-2 space-y-1">
                      {selectedModel.fresh && (
                        <>
                          <div className="text-[10px] uppercase text-slate-400">
                            Fresh Suite (n={selectedModel.fresh.n})
                          </div>
                          {Object.entries(selectedModel.fresh.by_kind).map(([k, st]) => (
                            <div key={k} className="flex justify-between text-[11px]">
                              <span className="text-slate-300">{k}</span>
                              <span className="text-sky-300">
                                {fmtPct(st.acc)} <span className="text-slate-500">({st.passed}/{st.n})</span>
                              </span>
                            </div>
                          ))}
                        </>
                      )}
                      {selectedModel.generalization && (
                        <div className="pt-1 mt-1 border-t border-fit-border/60 space-y-0.5">
                          <div className="text-[10px] uppercase text-slate-400">Generalization</div>
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-300">Clean PPL</span>
                            <span className="text-emerald-300">
                              {selectedModel.generalization.clean_val_ppl?.toFixed(4) ?? "—"}
                            </span>
                          </div>
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-300">Train PPL</span>
                            <span className="text-slate-300">
                              {selectedModel.generalization.train_val_ppl?.toFixed(4) ?? "—"}
                            </span>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </PanelSection>
            )}
          </>
        )}
      </Panel>

      {/* RUN CHECKPOINT / JSONL BENCHMARK */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Run Checkpoint Benchmark"
            help='Select any pretraining, HF, SFT, LoRA, or DPO checkpoint and a JSONL multiple-choice file ({"id":"q1","lang":"th","prompt":"...","choices":["A","B"],"answer_idx":0}). Run locally or dispatch to the FIT Queue.'
            right={
              <div className="flex flex-wrap items-center gap-2">
                <SegmentedControl
                  value={benchMode}
                  onChange={setBenchMode}
                  options={[
                    { value: "direct", label: "Read in place", icon: <Link2 className="h-3 w-3" /> },
                    { value: "inline", label: "Paste / upload" },
                  ]}
                />
                <input
                  value={benchName}
                  onChange={(e) => setBenchName(e.target.value)}
                  placeholder="benchmark_name"
                  className="ide-input w-36"
                />
                <Button
                  size="sm"
                  variant="primary"
                  data-guide-id="eval-run-benchmark"
                  loading={runningBench || evalActive}
                  disabled={
                    (!selectedCkptId && !activeRun) ||
                    (benchMode === "direct" ? !benchPath.trim() : !benchJsonl.trim())
                  }
                  icon={<Play className="h-3 w-3" />}
                  onClick={handleRunBenchmark}
                >
                  Run Benchmark
                </Button>
              </div>
            }
          />
        }
      >
        <PanelSection className="space-y-2.5">
          <Toolbar>
            <div className="flex flex-wrap items-center justify-between gap-2 w-full">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-mono text-slate-400">Checkpoint:</span>
                <select
                  aria-label="Benchmark checkpoint"
                  value={selectedCkptId}
                  onChange={(e) => setSelectedCkptId(e.target.value)}
                  className="ide-input text-cyan-300 max-w-[320px]"
                >
                  <option value="">Latest run checkpoint</option>
                  {checkpoints.map((c) => (
                    <option key={c.id} value={c.id}>
                      [{(c.stage || c.phase || "base").toUpperCase()}] {c.id} (s{c.step})
                    </option>
                  ))}
                </select>
                {selectedCkptObj && (
                  <>
                    <Badge tone={stageTone(selectedCkptObj.stage)}>
                      {(selectedCkptObj.stage || "base").toUpperCase()}
                    </Badge>
                    {selectedCkptObj.mtp_capable && (
                      <Badge tone="success">
                        <Sparkles className="h-2.5 w-2.5 mr-0.5 inline" />
                        MTP×{selectedCkptObj.mtp_num_predict || 2}
                      </Badge>
                    )}
                  </>
                )}
              </div>
              <QueueTargetBar
                taskKind="eval"
                buildTask={() => ({
                  kind: "eval",
                  run_id: activeRun?.id || selectedCkptObj?.run_id,
                  checkpoint_path: selectedCkptObj?.path,
                  benchmark_path: benchPath.trim() || "benchmarks/eval.jsonl",
                  benchmark_name: benchName.trim() || "eval",
                })}
                sourceLabel="Eval & Benchmarks"
                disabled={!activeProject || (!activeRun && !selectedCkptObj)}
                compact
              />
            </div>
          </Toolbar>

          <ResourceEstimateBox action="eval" title="Eval Resources" compact />

          {benchMode === "direct" ? (
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={benchPath}
                  onChange={(e) => setBenchPath(e.target.value)}
                  placeholder="./benchmarks/thai_exam.jsonl"
                  className="ide-input-md flex-1 min-w-[240px]"
                />
                <Button
                  size="md"
                  variant="secondary"
                  icon={<FolderOpen className="h-3.5 w-3.5 text-slate-400" />}
                  onClick={() => setBenchBrowserOpen(true)}
                >
                  Browse…
                </Button>
              </div>
              {evalResults.runnable_files.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-slate-400">
                  <span>Project JSONL files:</span>
                  {evalResults.runnable_files.map((f) => (
                    <button
                      key={f.path}
                      type="button"
                      onClick={() => {
                        setBenchPath(f.path);
                        setBenchName(f.name);
                      }}
                      className="px-2 py-0.5 rounded border border-fit-border bg-fit-canvas hover:border-cyan-400 text-cyan-300"
                    >
                      {f.rel_path}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-2">
              <div className="flex justify-end">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".jsonl,.json"
                  className="hidden"
                  onChange={(e) => {
                    handleLoadJsonlFile(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                <Button
                  size="xs"
                  variant="secondary"
                  icon={<Upload className="h-3 w-3" />}
                  onClick={() => fileInputRef.current?.click()}
                >
                  Load File…
                </Button>
              </div>
              <textarea
                value={benchJsonl}
                onChange={(e) => setBenchJsonl(e.target.value)}
                placeholder='{"id":"q1","lang":"en","prompt":"...","choices":["A","B"],"answer_idx":0}'
                rows={3}
                className="ide-textarea"
              />
            </div>
          )}

          {latestEvalJob && <JobProgressCard job={latestEvalJob} title="Benchmark Evaluation" compact />}
        </PanelSection>

        {benchmarks.length > 0 && (
          <PanelSection className="p-0 overflow-x-auto">
            <table className="ide-table">
              <thead>
                <tr className="bg-fit-canvas/50">
                  <th className="pl-3.5">Benchmark</th>
                  <th>Step</th>
                  <th>Lang</th>
                  <th>Metric</th>
                  <th className="pr-3.5">Score</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.map((b, i) => (
                  <tr key={i}>
                    <td className="pl-3.5 text-cyan-300">{b.benchmark_name}</td>
                    <td>{b.step}</td>
                    <td>{b.lang}</td>
                    <td className="text-slate-400">{b.metric_name}</td>
                    <td className="pr-3.5 text-emerald-300 font-semibold">
                      {(b.value * 100).toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </PanelSection>
        )}
      </Panel>

      {/* PRETRAINING VALIDATION & QUALITATIVE PROBES (EXISTING) */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Pretraining Validation & Qualitative Probes"
            right={
              runs.length > 0 ? (
                <label className="inline-flex items-center gap-2 text-xs font-mono text-slate-400">
                  Active run:
                  <select
                    aria-label="Active run"
                    value={activeRun?.id || ""}
                    onChange={(e) => setActiveRunId(e.target.value)}
                    className="ide-input h-6 text-cyan-300"
                  >
                    {runs.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name} ({r.status})
                      </option>
                    ))}
                  </select>
                </label>
              ) : undefined
            }
          />
        }
      >
        <PanelSection className="space-y-3">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <ChartCard
              title="Multi-Split Validation BPB"
              subtitle="UTF-8 bits-per-byte (lower is better)"
              option={bpbOption}
              height={230}
              emptyMessage="No validation BPB recorded yet."
            />
            <ChartCard
              title="Per-Position Validation Loss"
              subtitle={posSplit}
              option={posLossOption}
              height={230}
              emptyMessage="Run validation during training to populate."
              toolbarExtra={
                <select
                  value={posSplit}
                  onChange={(e) => setPosSplit(e.target.value)}
                  className="ide-input h-6 text-[11px] text-cyan-300"
                >
                  <option value="pos_loss_curve">overall</option>
                  <option value="pos_loss_curve/th">th</option>
                  <option value="pos_loss_curve/en">en</option>
                  <option value="pos_loss_curve/code_switch">code_switch</option>
                </select>
              }
            />
          </div>

          <div className="border border-fit-border rounded overflow-hidden">
            <div className="px-3 py-1.5 bg-fit-canvas/50 border-b border-fit-border flex items-center justify-between text-xs font-mono">
              <span className="text-slate-300">Qualitative Probe Completions</span>
              <Badge tone="neutral">{samples.length}</Badge>
            </div>
            {!samples.length ? (
              <div className="px-3.5 py-4 text-xs font-mono text-slate-500 text-center">
                No qualitative probe completions recorded yet.
              </div>
            ) : (
              <div className="divide-y divide-fit-border max-h-64 overflow-y-auto fit-scroll">
                {samples.map((s, idx) => {
                  const tokStats = s.token_logprobs?.sampled || [];
                  return (
                    <div key={`${s.prompt_id}-${s.step}-${idx}`} className="px-3.5 py-2.5 space-y-1 text-xs font-mono">
                      <div className="flex items-center gap-2 text-[11px]">
                        <span className="text-cyan-300 font-semibold">{s.prompt_id}</span>
                        <Badge tone="neutral">{s.lang}</Badge>
                        <span className="text-slate-500">step {s.step}</span>
                      </div>
                      <div className="text-slate-400 truncate">Prompt: {s.prompt_text}</div>
                      <div className="text-emerald-300">Greedy: {s.greedy_output}</div>
                      {tokStats.length > 0 && (
                        <div className="flex flex-wrap gap-1 pt-1">
                          {tokStats.map((t: any, ti: number) => (
                            <button
                              key={ti}
                              type="button"
                              onClick={() => setSelectedToken(t)}
                              className="px-1.5 py-0.5 rounded bg-fit-canvas border border-fit-border hover:border-cyan-400 text-[11px] text-slate-100"
                              title={`p=${(t.prob * 100).toFixed(1)}% H=${t.entropy.toFixed(2)}`}
                            >
                              {(t.token_text || String(t.token_id)).replace(/ /g, "·")}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
            {selectedToken?.top_k && (
              <div className="border-t border-fit-border px-3.5 py-2.5 bg-fit-canvas/50 space-y-1.5 text-xs font-mono">
                <div className="text-cyan-300">
                  Top-5 Probabilities (H={selectedToken.entropy?.toFixed(3)})
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-5 divide-x divide-fit-border border border-fit-border rounded bg-fit-surface">
                  {selectedToken.top_k.map((item: any, idx: number) => (
                    <div key={idx} className="px-2.5 py-1.5">
                      <div className="text-slate-100 truncate">{JSON.stringify(item.token_text)}</div>
                      <div className="text-emerald-300 tabular-nums">{(item.prob * 100).toFixed(2)}%</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </PanelSection>
      </Panel>

      <PathBrowserModal
        open={benchBrowserOpen}
        title="Select Benchmark JSONL"
        subtitle="Reads directly without copying."
        mode="file"
        extensions={[".jsonl", ".json"]}
        initialPath={benchPath}
        onClose={() => setBenchBrowserOpen(false)}
        onSelect={(picked) => {
          setBenchPath(picked);
          if (!benchName.trim()) {
            const stem = picked.split(/[\\/]/).pop()?.replace(/\.jsonl?$/i, "") || "";
            if (stem) setBenchName(stem);
          }
          setBenchBrowserOpen(false);
        }}
      />
    </div>
  );
}
