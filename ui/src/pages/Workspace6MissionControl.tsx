import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  Activity,
  AlertTriangle,
  Bookmark,
  Camera,
  GitFork,
  Pause,
  Play,
  RotateCcw,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import { ChartCard } from "../components/ChartCard";
import { HeatmapMatrix } from "../components/HeatmapMatrix";
import { isJobActive, JobProgressCard } from "../components/JobProgressCard";
import { MissionJobsManager } from "../components/MissionJobsManager";
import { MonacoYamlDiffViewer } from "../components/MonacoYamlEditor";
import { ProvidersManager } from "../components/ProvidersManager";
import { ResourceEstimateBox } from "../components/ResourceEstimateBox";
import {
  Badge,
  Button,
  HelpTooltip,
  PageHeader,
  Panel,
  SectionHeader,
  SegmentedControl,
  Toolbar,
} from "../components/ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import type { ScalarPoint } from "../types/fit";
import { formatDuration } from "../utils/format";

type SubTab = "overview" | "optimization" | "mechanistic" | "forensics" | "compare";

function applyEma(points: ScalarPoint[], alpha: number): ScalarPoint[] {
  if (!alpha || alpha <= 0 || points.length === 0) return points;
  let ema = points[0].value;
  return points.map((pt, i) => {
    if (i === 0) return pt;
    ema = alpha * ema + (1 - alpha) * pt.value;
    return { ...pt, value: ema };
  });
}

function xCoord(pt: ScalarPoint, xAxis: "step" | "tokens_seen" | "wall_time_s"): number {
  if (xAxis === "tokens_seen") return pt.tokens_seen;
  if (xAxis === "wall_time_s") return Number((pt.wall_time_s / 3600).toFixed(5));
  return pt.step;
}

export function Workspace6MissionControl() {
  const { activeProject, artifacts } = useProjectStore();
  const { config, savedConfig } = useConfigStore();
  const {
    runs,
    activeRunId,
    jobs,
    setActiveRunId,
    refreshRuns,
    refreshJobs,
    liveT0ByRun,
    latestT1ByRun,
    latestT2ByRun,
  } = useTelemetryStore();
  const { showToast, setWorkspace } = useUiStore();
  const { missionTab, setMissionTab, orphans } = useQueueStore();

  const [tab, setTab] = useState<SubTab>("overview");
  const [runName, setRunName] = useState("fit_run_01");
  const [maxStepsInput, setMaxStepsInput] = useState<string>("25");
  const [xAxis, setXAxis] = useState<"step" | "tokens_seen" | "wall_time_s">("step");
  const [logLoss, setLogLoss] = useState(false);
  const [emaAlpha, setEmaAlpha] = useState(0);

  const [scalarData, setScalarData] = useState<Record<string, ScalarPoint[]>>({});
  const [uwrRows, setUwrRows] = useState<Array<{ step: number; layer_idx: number; value: number }>>(
    [],
  );
  const [layerKey, setLayerKey] = useState("resid_rms");
  const [t2LayerRows, setT2LayerRows] = useState<
    Array<{ step: number; layer_idx: number; value: number }>
  >([]);
  const [maxLogitMat, setMaxLogitMat] = useState<{
    steps: number[];
    step: number | null;
    data: number[][];
  }>({
    steps: [],
    step: null,
    data: [],
  });
  const [entropyMat, setEntropyMat] = useState<{
    steps: number[];
    step: number | null;
    data: number[][];
  }>({
    steps: [],
    step: null,
    data: [],
  });
  const [incidents, setIncidents] = useState<any[]>([]);
  const [selectedIncidentId, setSelectedIncidentId] = useState<string | null>(null);
  const [replayRes, setReplayRes] = useState<any | null>(null);
  const [traces, setTraces] = useState<Array<{ name: string; bytes: number }>>([]);

  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareData, setCompareData] = useState<any[]>([]);

  const activeRun = runs.find((r) => r.id === activeRunId) || runs[0] || null;
  const activeTrainJob =
    jobs.find((j) => j.kind === "train" && activeRun && j.run_id === activeRun.id) ||
    jobs.find((j) => j.kind === "train") ||
    null;
  const hasPackArtifact = artifacts.some((a) => a.kind === "pack");
  const hasTokenizerArtifact = artifacts.some((a) => a.kind === "tokenizer");
  const hasSources = (config?.data?.sources || []).length > 0;
  const canStreamTrain = hasTokenizerArtifact && hasSources;
  const [dataMode, setDataMode] = useState<"packed" | "streaming_parquet">(
    hasPackArtifact ? "packed" : canStreamTrain ? "streaming_parquet" : "packed",
  );

  useEffect(() => {
    if (!hasPackArtifact && canStreamTrain) {
      setDataMode("streaming_parquet");
    } else if (hasPackArtifact && !canStreamTrain) {
      setDataMode("packed");
    }
  }, [hasPackArtifact, canStreamTrain]);

  const canStartSelectedMode = dataMode === "streaming_parquet" ? canStreamTrain : hasPackArtifact;

  const loadRunTelemetry = async (runId: string) => {
    try {
      const keys = [
        "train_loss",
        "next_token_loss",
        "mtp_loss",
        "z_loss",
        "val_bpb/overall",
        "val_bpb/th",
        "val_bpb/en",
        "val_bpb/code_switch",
        "tok_per_s",
        "mfu_pct",
        "step_time_ms/data_wait",
        "step_time_ms/forward",
        "step_time_ms/backward",
        "step_time_ms/optimizer",
        "step_time_ms/sync",
        "vram_alloc_mb",
        "gpu_temp_c",
        "gpu_power_w",
        "grad_norm/global",
        "grad_norm/embed",
        "grad_norm/attn_qkv",
        "grad_norm/attn_o",
        "grad_norm/mlp_gate_up",
        "grad_norm/mlp_down",
        "grad_norm/lm_head",
        "grad_clip_rate_pct",
        "log_z",
        "normuon_ortho_residual",
        "cautious_wd_active_pct",
        "qk_clip_count",
        "fp8_overflow_pct",
      ];
      const [mRes, uRes, lRes, maxM, entM, incRes, trRes] = await Promise.all([
        api.getScalarMetrics(runId, keys, { maxPoints: 1500, xAxis }),
        api.getLayerMetrics(runId, "update_weight_ratio"),
        api.getLayerMetrics(runId, layerKey),
        api.getMatrixMetric(runId, "attn_max_logit_lxH"),
        api.getMatrixMetric(runId, "attn_entropy_lxH"),
        api.getIncidents(runId),
        api.listTraces(runId),
      ]);
      setScalarData(mRes.series || {});
      setUwrRows(uRes.rows || []);
      setT2LayerRows(lRes.rows || []);
      setMaxLogitMat(maxM);
      setEntropyMat(entM);
      setIncidents(incRes.incidents || []);
      if (incRes.incidents?.length && !selectedIncidentId) {
        setSelectedIncidentId(incRes.incidents[0].id);
      }
      setTraces(trRes.traces || []);
    } catch {
      // ignore if run empty
    }
  };

  useEffect(() => {
    if (activeProject) refreshRuns();
  }, [activeProject]);

  useEffect(() => {
    if (activeRun?.id) {
      loadRunTelemetry(activeRun.id);
    }
  }, [activeRun?.id, xAxis, layerKey]);

  useEffect(() => {
    if (!activeRun?.id || !activeRun.alive) return;
    const id = window.setInterval(() => {
      refreshRuns();
      loadRunTelemetry(activeRun.id);
    }, 2000);
    return () => window.clearInterval(id);
  }, [activeRun?.id, activeRun?.alive, xAxis, layerKey]);

  useEffect(() => {
    if (activeRun?.id && (latestT1ByRun[activeRun.id] || latestT2ByRun[activeRun.id])) {
      loadRunTelemetry(activeRun.id);
    }
  }, [latestT1ByRun, latestT2ByRun]);

  const handleStart = async () => {
    try {
      const parsedSteps = maxStepsInput.trim() ? Number(maxStepsInput.trim()) : null;
      const res = await api.startRun({
        run_name: runName.trim() || "fit_run",
        max_steps: parsedSteps,
        data_mode: dataMode,
      });
      await refreshRuns();
      await refreshJobs();
      setActiveRunId(res.run_id);
      showToast(
        "success",
        `Started training run ${res.run_id} (${res.data_mode || dataMode}) on ${res.device}.`,
      );
    } catch (err: any) {
      showToast("error", err?.message || "Failed to start training");
    }
  };

  const handleControl = async (action: string, extra: Record<string, any> = {}) => {
    if (!activeRun) return;
    try {
      await api.controlRun(activeRun.id, { action, ...extra });
      showToast("info", `Sent ${action} to ${activeRun.id}.`);
      window.setTimeout(() => refreshRuns(), 800);
    } catch (err: any) {
      showToast("error", err?.message || `Failed ${action}`);
    }
  };

  const handleResume = async () => {
    if (!activeRun) return;
    try {
      const parsedSteps = maxStepsInput.trim() ? Number(maxStepsInput.trim()) : null;
      await api.resumeRun(activeRun.id, { max_steps: parsedSteps });
      await refreshRuns();
      await refreshJobs();
      showToast("success", `Resumed ${activeRun.id} from latest checkpoint.`);
    } catch (err: any) {
      showToast("error", err?.message || "Resume failed");
    }
  };

  const handleBranchCooldown = async () => {
    if (!activeRun) return;
    try {
      const res = await api.branchCooldown(activeRun.id, {
        cooldown_tokens: 4096,
        decay_shape: "cosine",
        max_steps: maxStepsInput.trim() ? Number(maxStepsInput.trim()) : 10,
      });
      await refreshRuns();
      await refreshJobs();
      setActiveRunId(res.run_id);
      showToast("success", `Branched cooldown run ${res.run_id}.`);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to branch cooldown");
    }
  };

  const mergedSeries = useMemo(() => {
    const out: Record<string, ScalarPoint[]> = { ...scalarData };
    if (activeRun?.id && liveT0ByRun[activeRun.id]) {
      for (const [k, pts] of Object.entries(liveT0ByRun[activeRun.id])) {
        const dbPts = out[k] || [];
        const maxDbStep = dbPts.length ? dbPts[dbPts.length - 1].step : -1;
        const extra = pts.filter((p) => p.step > maxDbStep);
        if (extra.length) {
          out[k] = [...dbPts, ...extra];
        }
      }
    }
    return out;
  }, [scalarData, liveT0ByRun, activeRun?.id]);

  const lossOption = useMemo<EChartsOption | null>(() => {
    const train = applyEma(mergedSeries.train_loss || [], emaAlpha);
    const valOverall = mergedSeries["val_bpb/overall"] || [];
    const zLoss = applyEma(mergedSeries.z_loss || [], emaAlpha);
    if (!train.length && !valOverall.length) return null;

    const spikePins = train
      .filter((p) => p.is_incident)
      .map((p) => ({
        name: "Incident",
        coord: [xCoord(p, xAxis), p.value],
        value: `s${p.step}`,
        itemStyle: { color: "#F43F5E" },
      }));

    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 18, bottom: 4 }],
      grid: { top: 34, right: 56, bottom: 52, left: 52 },
      xAxis: {
        type: "value",
        name: xAxis,
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: [
        {
          type: logLoss ? "log" : "value",
          name: "Loss",
          axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
          splitLine: { lineStyle: { color: "#1E2638" } },
        },
        {
          type: "value",
          name: "Val BPB",
          axisLabel: { color: "#10B981", fontFamily: "JetBrains Mono", fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "train_loss",
          type: "line",
          showSymbol: false,
          yAxisIndex: 0,
          data: train.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#22D3EE", width: 2 },
          markPoint: spikePins.length ? { data: spikePins } : undefined,
        },
        ...(mergedSeries.mtp_loss?.length ? ["next_token_loss", "mtp_loss"].map((key, i) => ({
          name: key, type: "line" as const, showSymbol: false, yAxisIndex: 0,
          data: applyEma(mergedSeries[key] || [], emaAlpha).map(p => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: i ? "#c4b5fd" : "#6ee7b7", width: 1.5 }
        })) : []),
        {
          name: "z_loss",
          type: "line",
          showSymbol: false,
          yAxisIndex: 0,
          data: zLoss.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#F59E0B", width: 1.5, type: "dashed" },
        },
        {
          name: "val_bpb/overall",
          type: "line",
          symbolSize: 6,
          yAxisIndex: 1,
          data: valOverall.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#10B981", width: 2 },
          itemStyle: { color: "#10B981" },
        },
      ],
    };
  }, [mergedSeries, emaAlpha, xAxis, logLoss]);

  const multiBpbOption = useMemo<EChartsOption | null>(() => {
    const keys = ["val_bpb/overall", "val_bpb/th", "val_bpb/en", "val_bpb/code_switch"];
    const present = keys.filter((k) => (mergedSeries[k] || []).length > 0);
    if (!present.length) return null;
    const thPts = mergedSeries["val_bpb/th"] || [];
    const enPts = mergedSeries["val_bpb/en"] || [];
    const ratioPts = thPts
      .map((tp) => {
        const ep = enPts.find((e) => e.step === tp.step);
        return ep && ep.value > 0
          ? [xCoord(tp, xAxis), Number((tp.value / ep.value).toFixed(4))]
          : null;
      })
      .filter(Boolean);

    const palette: Record<string, string> = {
      "val_bpb/overall": "#E2E8F0",
      "val_bpb/th": "#22D3EE",
      "val_bpb/en": "#10B981",
      "val_bpb/code_switch": "#F59E0B",
    };

    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 10 } },
      grid: { top: 34, right: 54, bottom: 32, left: 52 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: [
        {
          type: "value",
          name: "BPB",
          axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
          splitLine: { lineStyle: { color: "#1E2638" } },
        },
        {
          type: "value",
          name: "TH/EN",
          axisLabel: { color: "#EC4899", fontFamily: "JetBrains Mono", fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        ...present.map((k) => ({
          name: k,
          type: "line" as const,
          yAxisIndex: 0,
          symbolSize: 5,
          data: (mergedSeries[k] || []).map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: palette[k], width: 2 },
          itemStyle: { color: palette[k] },
        })),
        ...(ratioPts.length
          ? [
              {
                name: "TH/EN ratio",
                type: "line" as const,
                yAxisIndex: 1,
                data: ratioPts as any,
                lineStyle: { color: "#EC4899", width: 1.5, type: "dotted" as const },
              },
            ]
          : []),
      ],
    };
  }, [mergedSeries, xAxis]);

  const throughputOption = useMemo<EChartsOption | null>(() => {
    const tps = mergedSeries.tok_per_s || [];
    const mfu = mergedSeries.mfu_pct || [];
    if (!tps.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      grid: { top: 34, right: 52, bottom: 32, left: 56 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: [
        {
          type: "value",
          name: "tok/s",
          axisLabel: { color: "#22D3EE", fontSize: 10 },
          splitLine: { lineStyle: { color: "#1E2638" } },
        },
        {
          type: "value",
          name: "MFU %",
          axisLabel: { color: "#10B981", fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "tok/s",
          type: "line",
          showSymbol: false,
          yAxisIndex: 0,
          data: tps.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#22D3EE" },
        },
        {
          name: "MFU %",
          type: "line",
          showSymbol: false,
          yAxisIndex: 1,
          data: mfu.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#10B981" },
        },
      ],
    };
  }, [mergedSeries, xAxis]);

  const stepBreakdownOption = useMemo<EChartsOption | null>(() => {
    const parts = [
      ["data_wait", "#94A3B8"],
      ["forward", "#22D3EE"],
      ["backward", "#818CF8"],
      ["optimizer", "#10B981"],
      ["sync", "#F59E0B"],
    ] as const;
    const base = mergedSeries["step_time_ms/forward"] || [];
    if (!base.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 10 } },
      grid: { top: 34, right: 20, bottom: 32, left: 52 },
      xAxis: {
        type: "category",
        data: base.map((p) => `s${p.step}`),
        axisLabel: { color: "#94A3B8", fontSize: 10 },
      },
      yAxis: {
        type: "value",
        name: "ms",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: parts.map(([name, color]) => ({
        name,
        type: "bar",
        stack: "ms",
        data: (mergedSeries[`step_time_ms/${name}`] || []).map((p) => Number(p.value.toFixed(2))),
        itemStyle: { color },
      })),
    };
  }, [mergedSeries]);

  const hwTimeSeriesOption = useMemo<EChartsOption | null>(() => {
    const vram = mergedSeries.vram_alloc_mb || [];
    const temp = mergedSeries.gpu_temp_c || [];
    const power = mergedSeries.gpu_power_w || [];
    if (!vram.length && !temp.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 10 } },
      grid: { top: 34, right: 52, bottom: 32, left: 56 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: [
        {
          type: "value",
          name: "MB",
          axisLabel: { color: "#22D3EE", fontSize: 10 },
          splitLine: { lineStyle: { color: "#1E2638" } },
        },
        {
          type: "value",
          name: "°C / W",
          axisLabel: { color: "#F59E0B", fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "VRAM (MB)",
          type: "line",
          showSymbol: false,
          yAxisIndex: 0,
          data: vram.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#22D3EE" },
        },
        {
          name: "Temp (°C)",
          type: "line",
          showSymbol: false,
          yAxisIndex: 1,
          data: temp.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#F43F5E" },
        },
        {
          name: "Power (W)",
          type: "line",
          showSymbol: false,
          yAxisIndex: 1,
          data: power.map((p) => [xCoord(p, xAxis), p.value]),
          lineStyle: { color: "#F59E0B" },
        },
      ],
    };
  }, [mergedSeries, xAxis]);

  const uwrOption = useMemo<EChartsOption | null>(() => {
    if (!uwrRows.length) return null;
    const stepsList = Array.from(new Set(uwrRows.map((r) => r.step))).sort((a, b) => a - b);
    const layersList = Array.from(new Set(uwrRows.map((r) => r.layer_idx))).sort((a, b) => a - b);
    const data = uwrRows.map((r) => [
      stepsList.indexOf(r.step),
      layersList.indexOf(r.layer_idx),
      Number(Math.log10(Math.max(r.value, 1e-9)).toFixed(3)),
    ]);
    return {
      backgroundColor: "transparent",
      tooltip: {
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
        formatter: (p: any) =>
          `Step ${stepsList[p.value[0]]} • L${layersList[p.value[1]]}<br/>log10(ΔW/W): <b>${p.value[2]}</b>`,
      },
      grid: { top: 20, right: 56, bottom: 28, left: 46 },
      xAxis: {
        type: "category",
        data: stepsList.map((s) => `s${s}`),
        axisLabel: { color: "#94A3B8", fontSize: 10 },
      },
      yAxis: {
        type: "category",
        data: layersList.map((l) => `L${l}`),
        axisLabel: { color: "#94A3B8", fontSize: 10 },
      },
      visualMap: {
        min: -6,
        max: -1,
        calculable: true,
        orient: "vertical",
        right: 4,
        top: "center",
        itemHeight: 150,
        textStyle: { color: "#94A3B8", fontSize: 10 },
        inRange: { color: ["#0B0E14", "#155E75", "#10B981", "#F59E0B", "#F43F5E"] },
      },
      series: [{ type: "heatmap", data }],
    };
  }, [uwrRows]);

  const gradNormOption = useMemo<EChartsOption | null>(() => {
    const keys = [
      "grad_norm/global",
      "grad_norm/embed",
      "grad_norm/attn_qkv",
      "grad_norm/attn_o",
      "grad_norm/mlp_gate_up",
      "grad_norm/mlp_down",
      "grad_norm/lm_head",
    ].filter((k) => (mergedSeries[k] || []).length > 0);
    if (!keys.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 10 } },
      grid: { top: 34, right: 20, bottom: 32, left: 52 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: keys.map((k) => ({
        name: k.replace("grad_norm/", ""),
        type: "line",
        showSymbol: false,
        data: (mergedSeries[k] || []).map((p) => [xCoord(p, xAxis), p.value]),
      })),
    };
  }, [mergedSeries, xAxis]);

  const healthOption = useMemo<EChartsOption | null>(() => {
    const keys = [
      "log_z",
      "normuon_ortho_residual",
      "cautious_wd_active_pct",
      "qk_clip_count",
      "grad_clip_rate_pct",
    ].filter((k) => (mergedSeries[k] || []).length > 0);
    if (!keys.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 10 } },
      grid: { top: 34, right: 20, bottom: 32, left: 52 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: keys.map((k) => ({
        name: k,
        type: "line",
        showSymbol: false,
        data: (mergedSeries[k] || []).map((p) => [xCoord(p, xAxis), p.value]),
      })),
    };
  }, [mergedSeries, xAxis]);

  const t2LayerOption = useMemo<EChartsOption | null>(() => {
    if (!t2LayerRows.length) return null;
    const latestStep = Math.max(...t2LayerRows.map((r) => r.step));
    const slice = t2LayerRows
      .filter((r) => r.step === latestStep)
      .sort((a, b) => a.layer_idx - b.layer_idx);
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontSize: 11 },
      },
      grid: { top: 24, right: 20, bottom: 32, left: 52 },
      xAxis: {
        type: "category",
        data: slice.map((r) => `L${r.layer_idx}`),
        axisLabel: { color: "#94A3B8", fontSize: 10 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: [
        {
          name: `${layerKey} (s${latestStep})`,
          type: "bar",
          data: slice.map((r) => r.value),
          itemStyle: { color: "#22D3EE" },
        },
      ],
    };
  }, [t2LayerRows, layerKey]);

  useEffect(() => {
    if (tab !== "compare" || compareIds.length === 0) return;
    api
      .compareRuns(compareIds)
      .then((res) => setCompareData(res.runs || []))
      .catch(() => setCompareData([]));
  }, [tab, compareIds]);

  const compareOption = useMemo<EChartsOption | null>(() => {
    if (!compareData.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontSize: 11 },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      grid: { top: 34, right: 20, bottom: 32, left: 52 },
      xAxis: {
        type: "value",
        name: "Step",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: {
        type: "value",
        name: "Train Loss",
        axisLabel: { color: "#94A3B8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: compareData.map((r) => ({
        name: `${r.name} (${r.id || r.run_id})`,
        type: "line",
        showSymbol: false,
        data: (r.series?.train_loss || []).map((p: ScalarPoint) => [p.step, p.value]),
      })),
    };
  }, [compareData]);

  const selectedIncident =
    incidents.find((inc) => inc.id === selectedIncidentId) || incidents[0] || null;
  const trainDetails = activeTrainJob?.progress?.details || {};

  const tabHelp: Record<SubTab, string> = {
    overview:
      "Training loss, validation bits-per-byte, throughput, step breakdown, and live GPU health.",
    optimization:
      "Per-layer Update-to-Weight Ratios, component gradient norms, and optimizer stability signals.",
    mechanistic:
      "Eager attention max-logit and entropy heatmaps plus layer-wise residual/MLP diagnostics.",
    forensics:
      "Automatic spike/NaN rollbacks, offending document inspection, and deterministic eager replay.",
    compare: "Overlay loss curves and diff fit.yaml configs side-by-side across runs.",
  };

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 6, total: 9 }}
        icon={<Activity className="h-4 w-4" />}
        title="Mission Control"
        help="Unified Jobs Manager for local & cloud compute queues, live run telemetry, and provider/storage infrastructure."
        badge={
          orphans.length > 0
            ? `${orphans.length} ORPHAN`
            : activeRun?.alive
            ? "RUNNING"
            : activeRun
            ? activeRun.status.toUpperCase()
            : undefined
        }
        badgeTone={orphans.length > 0 ? "danger" : activeRun?.alive ? "success" : "neutral"}
        actions={
          <SegmentedControl
            ariaLabel="Mission Control view"
            value={missionTab}
            onChange={setMissionTab}
            options={[
              { value: "queue", label: "Jobs Queue" },
              { value: "telemetry", label: "Run Telemetry" },
              { value: "providers", label: orphans.length > 0 ? `Providers (${orphans.length}!)` : "Providers & Storage" },
            ]}
          />
        }
        prevStep={{ label: "Prober", workspace: "probe" }}
        nextStep={{ label: "Eval", workspace: "eval" }}
      />

      {missionTab === "queue" && <MissionJobsManager />}
      {missionTab === "providers" && <ProvidersManager />}
      {missionTab === "telemetry" && (
      <div className="space-y-3">

      {savedConfig?.model && (
        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
          <span className="ide-label">Saved pretraining settings</span>
          <span>Layer passes ×{savedConfig.model.loop_count ?? 1}{savedConfig.model.loop_count > 1 && savedConfig.model.loop_gate ? " · gated" : ""}</span>
          <span>{savedConfig.model.mtp_num_predict > 1 ? `MTP ×${savedConfig.model.mtp_num_predict} · loss weight ${savedConfig.model.mtp_loss_weight}` : "Next token only"}</span>
          <Button variant="ghost" size="xs" onClick={() => setWorkspace("config")}>Edit in Model &amp; Config</Button>
        </div>
      )}

      {!hasPackArtifact && !canStreamTrain && (
        <div className="rounded border border-amber-500/40 bg-amber-500/10 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-400 shrink-0" />
            <span>
              No tokenizer or packed shards found. Build one in <b>Data &amp; Parquet Lab</b> before training.
            </span>
          </div>
          <Button variant="secondary" size="xs" onClick={() => setWorkspace("data")}>
            Open Data Lab
          </Button>
        </div>
      )}

      <Toolbar className="gap-y-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="ide-label">Data Feed</span>
          <SegmentedControl
            ariaLabel="Training data mode"
            value={dataMode}
            onChange={setDataMode}
            options={[
              {
                value: "streaming_parquet",
                label: "Stream from disk (no copy)",
                disabled: !canStreamTrain,
                title: "Reads raw .parquet batches lazily directly from source folders.",
              },
              {
                value: "packed",
                label: "Pre-packed shards",
                disabled: !hasPackArtifact,
                title: "Reads pre-packed uint16/uint32 memmap shards for maximum GPU speed.",
              },
            ]}
            help="Streaming avoids writing packed shard files to disk; pre-packed shards maximize tokens/second."
          />
        </div>
        <span className="text-[11px] font-mono text-slate-400">
          {dataMode === "streaming_parquet"
            ? "Reads raw .parquet directly from source folders."
            : "Reads pre-packed binary shards from project storage."}
        </span>
      </Toolbar>

      <ResourceEstimateBox
        action="train"
        params={{
          data_mode: dataMode,
          max_steps: maxStepsInput.trim() ? Number(maxStepsInput.trim()) : undefined,
        }}
        title="Estimated Checkpoints, VRAM & Data Feed"
        allowChangeBucket={{
          bucket: "checkpoints_dir",
          label: "Change Checkpoints Folder…",
        }}
        compact
      />

      <Toolbar className="items-end">
        <div className="flex flex-wrap items-end gap-2">
          <label className="text-[11px] font-mono text-slate-400">
            <span className="ide-label block mb-1">Run Name</span>
            <input
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              placeholder="fit_run_01"
              className="ide-input w-36"
            />
          </label>
          <label className="text-[11px] font-mono text-slate-400">
            <span className="ide-label inline-flex items-center gap-1 mb-1">
              Step Cap
              <HelpTooltip text="Optional step cap for quick checks. Leave blank to train for the full optimizer.schedule.total_tokens budget." />
            </span>
            <input
              value={maxStepsInput}
              onChange={(e) => setMaxStepsInput(e.target.value)}
              placeholder="full schedule"
              className="ide-input w-28 tabular-nums"
            />
          </label>
          <Button
            variant="primary"
            disabled={!activeProject || !canStartSelectedMode}
            onClick={handleStart}
            icon={<Play className="h-3.5 w-3.5" />}
          >
            Start Training
          </Button>
          {runs.length > 0 && (
            <label className="text-[11px] font-mono text-slate-400">
              <span className="ide-label block mb-1">Active Run</span>
              <select
                value={activeRun?.id || ""}
                onChange={(e) => setActiveRunId(e.target.value)}
                className="ide-input max-w-[230px] text-cyan-300"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} [{r.status} • s{r.latest_step}]
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            variant="secondary"
            size="xs"
            disabled={!activeRun || !activeRun.alive}
            onClick={() => handleControl("pause")}
            title="Gracefully pause after the current step and save a resumable checkpoint"
            icon={<Pause className="h-3 w-3" />}
          >
            Pause
          </Button>
          <Button
            variant="secondary"
            size="xs"
            disabled={!activeRun || activeRun.alive}
            onClick={handleResume}
            title="Resume deterministically from the latest saved checkpoint"
            icon={<RotateCcw className="h-3 w-3" />}
          >
            Resume
          </Button>
          <Button
            variant="secondary"
            size="xs"
            disabled={!activeRun}
            onClick={handleBranchCooldown}
            title="Fork a new cosine cooldown run from the latest checkpoint"
            icon={<GitFork className="h-3 w-3" />}
          >
            Branch Cooldown
          </Button>
          <Button
            variant="ghost"
            size="xs"
            disabled={!activeRun || !activeRun.alive}
            onClick={() => handleControl("trigger_eager_probe")}
            title="Run an immediate eager diagnostic probe on the next step"
            icon={<Zap className="h-3 w-3" />}
          >
            Probe T2
          </Button>
          <Button
            variant="ghost"
            size="xs"
            disabled={!activeRun || !activeRun.alive}
            onClick={() => handleControl("capture_profiler_trace", { steps: 5 })}
            title="Capture a 5-step Chrome profiler trace JSON"
            icon={<Camera className="h-3 w-3" />}
          >
            Trace 5s
          </Button>
          <Button
            variant="ghost"
            size="xs"
            disabled={!activeRun || !activeRun.alive}
            onClick={() => handleControl("save_milestone")}
            title="Pin a permanent milestone checkpoint exempt from rolling pruning"
            icon={<Bookmark className="h-3 w-3" />}
          >
            Milestone
          </Button>
        </div>
      </Toolbar>

      {activeTrainJob && (
        <div className="space-y-2">
          <JobProgressCard
            job={activeTrainJob}
            title={`Training Run: ${activeRun?.name || activeTrainJob.run_id || "active"}`}
          />
          {isJobActive(activeTrainJob) && trainDetails.target_tokens !== undefined && (
            <Toolbar className="text-[11px] font-mono tabular-nums text-slate-300">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span className="inline-flex items-center gap-1.5">
                  Phase:
                  <Badge tone="info">{(trainDetails.schedule_phase || "train").toUpperCase()}</Badge>
                </span>
                <span>
                  Tokens:{" "}
                  <b className="text-slate-100">
                    {Number(trainDetails.tokens_seen || 0).toLocaleString()}
                  </b>{" "}
                  / {Number(trainDetails.target_tokens || 0).toLocaleString()}
                </span>
                {trainDetails.tok_per_s !== undefined && (
                  <span>
                    Speed:{" "}
                    <b className="text-emerald-300">
                      {Number(trainDetails.tok_per_s).toLocaleString()} tok/s
                    </b>
                  </span>
                )}
                {trainDetails.mfu_pct !== undefined && (
                  <span>
                    MFU: <b className="text-emerald-300">{trainDetails.mfu_pct}%</b>
                  </span>
                )}
                {trainDetails.eta_next_ckpt_s !== undefined && (
                  <span>
                    Next ckpt:{" "}
                    <b className="text-amber-300">~{formatDuration(trainDetails.eta_next_ckpt_s)}</b>
                  </span>
                )}
              </div>
            </Toolbar>
          )}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-fit-border pb-2">
        <SegmentedControl
          ariaLabel="Telemetry tabs"
          value={tab}
          onChange={setTab}
          help={tabHelp[tab]}
          options={[
            { value: "overview", label: "Overview (T0)" },
            { value: "optimization", label: "Optimization (T1)" },
            { value: "mechanistic", label: "Mechanistic (T2)" },
            {
              value: "forensics",
              label: `Forensics (T3)${incidents.length ? ` (${incidents.length})` : ""}`,
            },
            { value: "compare", label: "Compare Runs" },
          ]}
        />

        <div className="flex items-center gap-2">
          <span className="ide-label">X-Axis</span>
          <SegmentedControl
            ariaLabel="X-axis scale"
            value={xAxis}
            onChange={setXAxis}
            options={[
              { value: "step", label: "step" },
              { value: "tokens_seen", label: "tokens" },
              { value: "wall_time_s", label: "hours" },
            ]}
          />
        </div>
      </div>

      {tab === "overview" && (
        <div className="space-y-3">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <ChartCard
              title="Loss & Validation BPB"
              subtitle={`Run: ${activeRun?.name || "none"}`}
              option={lossOption}
              height={300}
              allowLogToggle
              logScale={logLoss}
              onToggleLogScale={() => setLogLoss((v) => !v)}
              allowEma
              emaAlpha={emaAlpha}
              onChangeEmaAlpha={setEmaAlpha}
              emptyMessage="Start a training run to stream loss and validation BPB."
              exportRaw={mergedSeries}
            />
            <ChartCard
              title="Language Validation BPB & TH/EN Ratio"
              subtitle="overall, th, en, code_switch"
              option={multiBpbOption}
              height={300}
              emptyMessage="Waiting for validation split evaluations."
              exportRaw={mergedSeries}
            />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
            <ChartCard
              title="Throughput & MFU%"
              option={throughputOption}
              height={240}
              emptyMessage="No throughput metrics yet."
            />
            <ChartCard
              title="Step-Time Breakdown (ms)"
              option={stepBreakdownOption}
              height={240}
              emptyMessage="No step timing metrics yet."
            />
            <ChartCard
              title="GPU VRAM / Temp / Power"
              option={hwTimeSeriesOption}
              height={240}
              emptyMessage="Hardware telemetry appears when running on CUDA."
            />
          </div>
        </div>
      )}

      {tab === "optimization" && (
        <div className="space-y-3">
          <ChartCard
            title="Update-to-Weight Ratio (log10 ||ΔW||₂ / ||W||₂)"
            subtitle="Target stability band around -3.0 (1e-3)"
            option={uwrOption}
            height={280}
            emptyMessage="Waiting for Tier 1 step metrics."
            exportRows={uwrRows}
          />
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <ChartCard
              title="Component L2 Gradient Norms"
              subtitle="embed, attn_qkv, attn_o, mlp_gate_up, mlp_down, lm_head"
              option={gradNormOption}
              height={260}
              emptyMessage="No gradient norm telemetry yet."
            />
            <ChartCard
              title="Numerical Health & Optimizer Internals"
              subtitle="log_z, ortho residual, cautious WD %, QK-Clip"
              option={healthOption}
              height={260}
              emptyMessage="No optimizer telemetry yet."
            />
          </div>
        </div>
      )}

      {tab === "mechanistic" && (
        <div className="space-y-3">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <HeatmapMatrix
              title="Layer × Head Max Attention Logits"
              steps={maxLogitMat.steps}
              selectedStep={maxLogitMat.step}
              onSelectStep={(s) =>
                activeRun &&
                api.getMatrixMetric(activeRun.id, "attn_max_logit_lxH", s).then(setMaxLogitMat)
              }
              matrix={maxLogitMat.data}
            />
            <HeatmapMatrix
              title="Layer × Head Attention Entropy"
              steps={entropyMat.steps}
              selectedStep={entropyMat.step}
              onSelectStep={(s) =>
                activeRun &&
                api.getMatrixMetric(activeRun.id, "attn_entropy_lxH", s).then(setEntropyMat)
              }
              matrix={entropyMat.data}
              colorRange={["#0B0E14", "#1E3A8A", "#22D3EE", "#10B981"]}
            />
          </div>

          <ChartCard
            title="Layer-Wise Residual & Activation Diagnostics"
            subtitle={`Metric: ${layerKey}`}
            option={t2LayerOption}
            height={260}
            emptyMessage="Trigger Probe T2 to capture layer-wise activation diagnostics."
            exportRows={t2LayerRows}
            toolbarExtra={
              <select
                value={layerKey}
                onChange={(e) => setLayerKey(e.target.value)}
                className="ide-input h-6 text-[11px] text-cyan-300"
              >
                <option value="resid_rms">resid_rms</option>
                <option value="mlp_rms">mlp_rms</option>
                <option value="act_kurtosis">act_kurtosis</option>
                <option value="act_max_to_rms">act_max_to_rms</option>
                <option value="mlp_sparsity">mlp_sparsity</option>
                <option value="resid_cos_sim">resid_cos_sim</option>
              </select>
            }
          />
        </div>
      )}

      {tab === "forensics" && (
        <Panel
          header={
            <SectionHeader
              icon={<AlertTriangle className="h-3.5 w-3.5 text-amber-400" />}
              title="Flight Recorder Incidents"
              badge={`${incidents.length}`}
              badgeTone={incidents.length ? "warning" : "success"}
              help="Automatically captures loss spikes and NaN/Inf events, rolls back safely, and lets you replay the exact offending batch in eager mode."
              right={
                traces.length > 0 && activeRun ? (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                    <span className="text-slate-400">Traces:</span>
                    {traces.map((t) => (
                      <a
                        key={t.name}
                        onClick={async (event) => {
                          event.preventDefault();
                          try {
                            const result = await fetch(event.currentTarget.href);
                            if (!result.ok) {
                              throw new Error("Could not download trace from the selected server.");
                            }
                            const blob = URL.createObjectURL(await result.blob());
                            const link = document.createElement("a");
                            link.href = blob;
                            link.download = t.name;
                            link.click();
                            window.setTimeout(() => URL.revokeObjectURL(blob), 30000);
                          } catch (e) {
                            useUiStore.getState().showToast("error", (e as Error).message);
                          }
                        }}
                        href={`/api/runs/${encodeURIComponent(activeRun.id)}/traces/${encodeURIComponent(t.name)}`}
                        className="px-2 py-0.5 rounded bg-fit-elevated border border-fit-border hover:border-slate-500 text-cyan-300"
                      >
                        {t.name}
                      </a>
                    ))}
                  </div>
                ) : null
              }
            />
          }
          bodyClassName="space-y-3"
        >
          {!incidents.length ? (
            <div className="text-xs font-mono text-slate-500 py-6 text-center">
              No anomalies recorded for this run.
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <select
                  value={selectedIncident?.id || ""}
                  onChange={(e) => setSelectedIncidentId(e.target.value)}
                  className="ide-input text-rose-300"
                >
                  {incidents.map((inc) => (
                    <option key={inc.id} value={inc.id}>
                      Step {inc.step} • {inc.kind} • {inc.action_taken}
                    </option>
                  ))}
                </select>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={async () => {
                    if (!activeRun || !selectedIncident) return;
                    try {
                      const r = await api.replayIncident(activeRun.id, selectedIncident.id);
                      setReplayRes(r);
                      showToast("info", "Replayed offending step in pure eager mode.");
                    } catch (err: any) {
                      showToast("error", err?.message || "Replay failed");
                    }
                  }}
                >
                  Replay in Eager Mode
                </Button>
              </div>

              {replayRes && (
                <div className="flex flex-wrap gap-4 px-3 py-2 rounded-sm bg-fit-canvas text-xs font-mono tabular-nums border-l-2 border-cyan-500">
                  <span>
                    Eager Loss: <b>{replayRes.eager_loss ?? "NaN"}</b>
                  </span>
                  <span>
                    Dispatch Loss: <b>{replayRes.dispatch_loss ?? "NaN"}</b>
                  </span>
                  <span>
                    Grad Cos Sim: <b className="text-emerald-300">{replayRes.grad_cosine_sim ?? "n/a"}</b>
                  </span>
                </div>
              )}

              {selectedIncident?.decoded_docs?.map((doc: any, i: number) => (
                <div
                  key={i}
                  className="pt-2.5 border-t border-fit-border first:border-t-0 space-y-1.5"
                >
                  <div className="text-[11px] font-mono text-slate-400">
                    shard={doc.shard} • seq={doc.seq_idx} • doc={doc.doc_id} • mean_loss=
                    {doc.mean_loss}
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {(doc.tokens || []).slice(0, 120).map((t: any, ti: number) => {
                      const heat = Math.min(1, Math.max(0, (t.loss - 1) / 8));
                      return (
                        <span
                          key={ti}
                          title={`loss=${t.loss}`}
                          style={{ backgroundColor: `rgba(244, 63, 94, ${heat * 0.55})` }}
                          className="px-1 rounded-sm text-xs font-mono text-slate-100"
                        >
                          {t.text.replace(/ /g, "·")}
                        </span>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Panel>
      )}

      {tab === "compare" && (
        <div className="space-y-3">
          <Toolbar className="justify-start gap-2">
            <span className="ide-label mr-1">Runs</span>
            {runs.map((r) => {
              const checked = compareIds.includes(r.id);
              return (
                <label
                  key={r.id}
                  className={`px-2 py-1 rounded-sm text-[11px] font-mono cursor-pointer inline-flex items-center gap-1.5 transition-colors ${
                    checked
                      ? "bg-fit-elevated text-cyan-300"
                      : "bg-fit-canvas text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => {
                      if (e.target.checked) setCompareIds((ids) => [...ids, r.id]);
                      else setCompareIds((ids) => ids.filter((x) => x !== r.id));
                    }}
                    className="accent-cyan-400"
                  />
                  {r.name} ({r.mode})
                </label>
              );
            })}
          </Toolbar>

          <ChartCard
            title="Multi-Run Train Loss Overlay"
            option={compareOption}
            height={280}
            emptyMessage="Select one or more runs above to overlay trajectories."
          />

          {compareData.length >= 2 && (
            <Panel
              padded={false}
              header={
                <SectionHeader
                  title="Configuration Diff"
                  meta={`${compareData[0].name} vs ${compareData[1].name}`}
                />
              }
            >
              <MonacoYamlDiffViewer
                original={compareData[0].config_yaml || ""}
                modified={compareData[1].config_yaml || ""}
                height={320}
              />
            </Panel>
          )}
        </div>
      )}
      </div>
      )}
    </div>
  );
}
