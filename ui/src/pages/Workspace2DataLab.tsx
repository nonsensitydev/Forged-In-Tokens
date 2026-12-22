import { useEffect, useMemo, useRef, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  FolderOpen,
  Link2,
  Play,
  Plus,
  Save,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { api } from "../api/client";
import { ChartCard } from "../components/ChartCard";
import { DiffViewer, type DiffSample } from "../components/DiffViewer";
import { isJobActive, JobProgressCard } from "../components/JobProgressCard";
import { PathBrowserModal } from "../components/PathBrowserModal";
import { ResourceEstimateBox } from "../components/ResourceEstimateBox";
import { QueueTargetBar } from "../components/QueueTargetBar";
import { SchemaParamEditor } from "../components/SchemaParamEditor";
import { InlineActivityBar } from "../components/UiHelpers";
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
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import type { DiscoveredDatasetFolder } from "../types/fit";
import { formatBytes } from "../utils/format";

interface DroppedFileItem {
  file: File;
  relativePath: string;
}

async function readEntryFiles(entry: any, prefix = ""): Promise<DroppedFileItem[]> {
  if (!entry) return [];
  if (entry.isFile) {
    return await new Promise((resolve) => {
      entry.file(
        (file: File) => {
          const rel = prefix ? `${prefix}/${file.name}` : file.name;
          resolve(file.name.toLowerCase().endsWith(".parquet") ? [{ file, relativePath: rel }] : []);
        },
        () => resolve([]),
      );
    });
  }
  if (entry.isDirectory) {
    const reader = entry.createReader();
    const out: DroppedFileItem[] = [];
    const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    while (true) {
      const batch: any[] = await new Promise((resolve) => {
        reader.readEntries(
          (entries: any[]) => resolve(entries || []),
          () => resolve([]),
        );
      });
      if (!batch.length) break;
      for (const child of batch) {
        out.push(...(await readEntryFiles(child, nextPrefix)));
      }
    }
    return out;
  }
  return [];
}

async function collectDroppedParquets(
  dataTransfer: DataTransfer,
): Promise<{ items: DroppedFileItem[]; suggestedName: string }> {
  const collected: DroppedFileItem[] = [];
  let suggestedName = "";
  const dtItems = Array.from(dataTransfer.items || []);
  const entries = dtItems
    .map((it) =>
      typeof (it as any).webkitGetAsEntry === "function" ? (it as any).webkitGetAsEntry() : null,
    )
    .filter(Boolean);

  if (entries.length > 0) {
    if (entries.length === 1 && entries[0].isDirectory) {
      suggestedName = entries[0].name || "";
    }
    for (const entry of entries) {
      collected.push(...(await readEntryFiles(entry, "")));
    }
  }

  if (collected.length === 0) {
    for (const file of Array.from(dataTransfer.files || [])) {
      if (file.name.toLowerCase().endsWith(".parquet")) {
        const rel = (file as any).webkitRelativePath || file.name;
        collected.push({ file, relativePath: rel });
      }
    }
  }
  return { items: collected, suggestedName };
}

const TARGET_STAGE_OPTIONS: Array<{
  id: "tokenizer_streaming" | "clean" | "tokenizer" | "pack";
  label: string;
  badge?: string;
  help: string;
}> = [
  {
    id: "tokenizer_streaming",
    label: "Stream (tokenizer only)",
    badge: "~5–30 MB",
    help: "Trains tokenizer + tiny validation split directly from source Parquet files with zero dataset duplication.",
  },
  {
    id: "pack",
    label: "Full pre-pack",
    badge: "Fastest GPU",
    help: "Cleans, deduplicates (MinHash LSH), trains tokenizer, and packs binary uint16/uint32 training shards.",
  },
  {
    id: "clean",
    label: "Clean only",
    help: "Runs cleaners, deduplication, and creates leak-free train.jsonl and val.jsonl splits.",
  },
  {
    id: "tokenizer",
    label: "Clean + tokenizer",
    help: "Cleans corpus first, then trains the tokenizer on train.jsonl only.",
  },
];

export function Workspace2DataLab() {
  const { activeProject, artifacts, plugins, refreshArtifacts } = useProjectStore();
  const { config, loadConfig, patchConfig, saveConfig, dirty, validationErrors, saving } =
    useConfigStore();
  const { jobs, refreshJobs } = useTelemetryStore();
  const openDispatchModal = useQueueStore((s) => s.openDispatchModal);
  const { showToast, setWorkspace } = useUiStore();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  const [importScope, setImportScope] = useState<"single" | "multi">("single");
  const [multiRootPath, setMultiRootPath] = useState("");
  const [scanningMulti, setScanningMulti] = useState(false);
  const [importingMulti, setImportingMulti] = useState(false);
  const [discovered, setDiscovered] = useState<DiscoveredDatasetFolder[]>([]);
  const [selectedDirs, setSelectedDirs] = useState<Record<string, boolean>>({});
  const [dirNames, setDirNames] = useState<Record<string, string>>({});
  const [dirTextCols, setDirTextCols] = useState<Record<string, string>>({});

  const [importMode, setImportMode] = useState<"direct" | "copy">("direct");
  const [sourcePath, setSourcePath] = useState("");
  const [sourceName, setSourceName] = useState("");
  const [textCol, setTextCol] = useState("text");
  const [idCol, setIdCol] = useState("");
  const [replaceSources, setReplaceSources] = useState(false);
  const [probedCols, setProbedCols] = useState<{
    parquet_glob: string;
    file_count: number;
    total_file_bytes?: number;
    total_rows?: number;
    suggested_name?: string;
    string_columns: string[];
    columns: Array<{ name: string; dtype: string; is_string: boolean }>;
  } | null>(null);
  const [importResult, setImportResult] = useState<any | null>(null);
  const [projectDriveFreeBytes, setProjectDriveFreeBytes] = useState<number | null>(null);
  const [browserTarget, setBrowserTarget] = useState<"import" | "override" | "multi_root" | null>(null);

  const [dragActive, setDragActive] = useState(false);
  const [stagedUpload, setStagedUpload] = useState<{
    items: DroppedFileItem[];
    totalBytes: number;
    suggestedName: string;
  } | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<{
    loaded: number;
    total: number;
    pct: number;
    rateBps: number;
    etaS: number | null;
    phase: "uploading" | "validating";
  } | null>(null);

  const [parquetGlob, setParquetGlob] = useState("");
  const [previewTextCol, setPreviewTextCol] = useState("text");
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [untilStage, setUntilStage] = useState<
    "tokenizer_streaming" | "pack" | "tokenizer" | "clean"
  >("tokenizer_streaming");
  const [pruneCleanAfterPack, setPruneCleanAfterPack] = useState(false);
  const [workers, setWorkers] = useState(1);
  const [inspection, setInspection] = useState<any | null>(null);
  const [cleanStats, setCleanStats] = useState<any | null>(null);
  const [previewDiffs, setPreviewDiffs] = useState<DiffSample[]>([]);
  const [curriculumTimeline, setCurriculumTimeline] = useState<Array<Record<string, any>>>([]);
  const [probingSchema, setProbingSchema] = useState(false);
  const [previewingClean, setPreviewingClean] = useState(false);
  const [busy, setBusy] = useState(false);

  const [expandedCleanerIdx, setExpandedCleanerIdx] = useState<number | null>(null);
  const [newCleanerName, setNewCleanerName] = useState("thai_nfc");

  const loadCleanStats = async () => {
    try {
      const res = await api.getCleanStats();
      if (res.available) {
        setCleanStats(res.stats);
        if (res.stats?.funnel?.sample_diffs) {
          setPreviewDiffs(res.stats.funnel.sample_diffs);
        }
      }
      setCurriculumTimeline(res.curriculum_timeline || []);
    } catch {
      // ignore if no project
    }
  };

  useEffect(() => {
    if (activeProject) loadCleanStats();
    api
      .fsRoots()
      .then((res) => setProjectDriveFreeBytes(res?.project_drive?.free_bytes ?? null))
      .catch(() => setProjectDriveFreeBytes(null));
  }, [activeProject]);

  const latestPrepJob = jobs.find((j) => j.kind === "prepare");
  const latestInspectJob = jobs.find((j) => j.kind === "inspect");
  const latestCopyJob = jobs.find((j) => j.kind === "copy_data");

  useEffect(() => {
    if (latestPrepJob?.status === "completed") {
      loadCleanStats();
      refreshArtifacts();
    }
  }, [latestPrepJob?.status, latestPrepJob?.job_id]);

  useEffect(() => {
    if (latestInspectJob?.status === "completed" && latestInspectJob.result) {
      setInspection(latestInspectJob.result);
    }
  }, [latestInspectJob?.status, latestInspectJob?.job_id]);

  useEffect(() => {
    if (latestCopyJob?.status === "completed" && latestCopyJob.result) {
      setImportResult(latestCopyJob.result);
      if (latestCopyJob.result.source?.name && !sourceName.trim()) {
        setSourceName(latestCopyJob.result.source.name);
      }
      loadConfig();
    }
  }, [latestCopyJob?.status, latestCopyJob?.job_id]);

  const inferSlugFromPath = (p: string): string => {
    const trimmed = p.replace(/^["']|["']$/g, "").replace(/[\\/]+$/, "");
    const last = trimmed.split(/[\\/]/).pop() || "";
    const noExt = last.replace(/\.parquet$/i, "");
    return noExt.replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "");
  };

  const performUpload = async (items: DroppedFileItem[], inferredName?: string) => {
    if (!activeProject || !items.length) return;
    const effectiveName =
      sourceName.trim() ||
      (inferredName
        ? inferredName.replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "")
        : "") ||
      "imported_corpus";

    setUploading(true);
    setUploadProgress({
      loaded: 0,
      total: items.reduce((a, b) => a + Number(b.file.size || 0), 0),
      pct: 0,
      rateBps: 0,
      etaS: null,
      phase: "uploading",
    });
    try {
      const fd = new FormData();
      const relPaths: string[] = [];
      for (const item of items) {
        fd.append("files", item.file, item.file.name);
        relPaths.push(item.relativePath);
      }
      fd.append("source_name", effectiveName);
      fd.append("text_column", textCol.trim());
      fd.append("id_column", idCol.trim());
      fd.append("replace_sources", replaceSources ? "true" : "false");
      fd.append("relative_paths_json", JSON.stringify(relPaths));

      const res = await api.uploadParquets(fd, (p) => setUploadProgress(p));
      setImportResult({ ...res, mode: "copy", files_copied: res.files_uploaded });
      setInspection(res.inspection);
      setSourceName(res.source.name);
      setStagedUpload(null);
      await loadConfig();
      showToast(
        "success",
        `Copied ${res.files_uploaded} file(s) to project directory as "${res.source.name}".`,
      );
    } catch (err: any) {
      showToast("error", err?.message || "Failed to copy Parquet files");
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  };

  const stageDroppedItems = (items: DroppedFileItem[], suggestedName: string) => {
    if (!activeProject) {
      showToast("error", "Create or select a project first.");
      return;
    }
    if (!items.length) {
      showToast("error", "No .parquet files found.");
      return;
    }
    const totalBytes = items.reduce((acc, it) => acc + Number(it.file.size || 0), 0);
    setStagedUpload({ items, totalBytes, suggestedName });
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (uploading || !activeProject) return;
    const { items, suggestedName } = await collectDroppedParquets(e.dataTransfer);
    stageDroppedItems(items, suggestedName);
  };

  const handleFilePick = async (fileList: FileList | null) => {
    if (!fileList || !fileList.length) return;
    const items: DroppedFileItem[] = [];
    let inferred = "";
    for (const file of Array.from(fileList)) {
      if (file.name.toLowerCase().endsWith(".parquet")) {
        const rel = (file as any).webkitRelativePath || file.name;
        if (!inferred && rel.includes("/")) inferred = rel.split("/")[0];
        items.push({ file, relativePath: rel });
      }
    }
    stageDroppedItems(items, inferred);
  };

  useEffect(() => {
    const firstGlob = config?.data?.sources?.[0]?.parquet_glob || "";
    if (!firstGlob) return;
    const norm = firstGlob.replace(/\\/g, "/");
    const idx = norm.lastIndexOf("/");
    const parent = idx > 0 ? firstGlob.slice(0, idx) : "";
    if (!sourcePath && firstGlob) setSourcePath(firstGlob);
    if (!multiRootPath && parent) setMultiRootPath(parent);
  }, [config?.data?.sources]);

  const handleScanMultiPath = async (targetPath: string) => {
    const clean = targetPath.trim();
    if (!clean) return;
    setScanningMulti(true);
    try {
      const res = await api.scanDatasetFolder(clean);
      const rows: DiscoveredDatasetFolder[] = res.datasets || [];
      setDiscovered(rows);
      const sel: Record<string, boolean> = {};
      const names: Record<string, string> = {};
      const cols: Record<string, string> = {};
      for (const r of rows) {
        sel[r.abs_path] = true;
        names[r.abs_path] = r.suggested_name;
        cols[r.abs_path] = r.recommended_text_column || r.string_columns[0] || "text";
      }
      setSelectedDirs(sel);
      setDirNames(names);
      setDirTextCols(cols);
      showToast(
        rows.length ? "success" : "info",
        rows.length
          ? `Discovered ${rows.length} dataset folder(s) (${res.total_files} parquet files, ${formatBytes(res.total_bytes)}).`
          : "No .parquet files found inside that folder.",
      );
    } catch (err: any) {
      showToast("error", err?.message || "Failed to scan folder");
    } finally {
      setScanningMulti(false);
    }
  };

  const handleProbeSchema = async (overridePath?: string) => {
    const target = (overridePath ?? sourcePath).trim();
    if (!target) return;
    setProbingSchema(true);
    setBusy(true);
    try {
      const res = await api.probeColumns(target);
      setProbedCols(res);
      if (!textCol.trim() && res.recommended_text_column) setTextCol(res.recommended_text_column);
      if (!sourceName.trim() && res.suggested_name) setSourceName(res.suggested_name);
      showToast(
        "info",
        `Matched ${res.file_count} file(s) (${formatBytes(res.total_file_bytes)}, ${res.total_rows?.toLocaleString() || "?"} rows).`,
      );
    } catch (err: any) {
      showToast("error", err?.message || "Failed to probe schema");
    } finally {
      setProbingSchema(false);
      setBusy(false);
    }
  };

  const handleLocalImport = async () => {
    if (!activeProject || !sourcePath.trim()) return;
    setBusy(true);
    try {
      const res = await api.importLocalParquets({
        source_path: sourcePath.trim(),
        source_name: sourceName.trim(),
        text_column: textCol.trim(),
        id_column: idCol.trim(),
        mode: importMode,
        replace_sources: replaceSources,
        async_job: importMode === "copy",
      });
      if (res.async && res.job) {
        await refreshJobs();
        showToast(
          "info",
          `Copying ${res.files_matched} file(s) (${formatBytes(res.total_file_bytes)}) to project directory…`,
        );
      } else {
        setImportResult(res);
        if (!sourceName.trim()) setSourceName(res.source.name);
        await loadConfig();
        showToast(
          "success",
          `Linked ${res.files_matched} file(s) as "${res.source.name}" (no files copied).`,
        );
      }
    } catch (err: any) {
      showToast("error", err?.message || "Failed to register source");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveConfig = async () => {
    try {
      await saveConfig();
      showToast("success", "Saved fit.yaml.");
    } catch (err: any) {
      showToast("error", err?.message || "Failed to save fit.yaml");
    }
  };

  const handleInspect = async () => {
    setBusy(true);
    try {
      if (dirty && validationErrors.length === 0) await saveConfig();
      const res = await api.inspectData(
        parquetGlob.trim() || undefined,
        previewTextCol.trim() || undefined,
        true,
      );
      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Inspecting corpus (${res.job.job_id})…`);
      } else {
        setInspection(res);
      }
    } catch (err: any) {
      showToast("error", err?.message || "Inspection failed");
    } finally {
      setBusy(false);
    }
  };

  const handlePreviewClean = async () => {
    setPreviewingClean(true);
    setBusy(true);
    try {
      if (dirty && validationErrors.length === 0) await saveConfig();
      const res = await api.previewClean({
        parquet_glob: parquetGlob.trim() || undefined,
        text_column: previewTextCol.trim() || undefined,
        limit: 25,
      });
      setCleanStats({ funnel: res.funnel });
      setPreviewDiffs(res.sample_diffs || []);
      setCurriculumTimeline(res.curriculum_timeline || []);
      showToast("success", `Preview kept ${res.funnel.kept_docs}/${res.funnel.input_docs} docs.`);
    } catch (err: any) {
      showToast("error", err?.message || "Preview failed");
    } finally {
      setPreviewingClean(false);
      setBusy(false);
    }
  };

  const handlePrepare = async () => {
    setBusy(true);
    try {
      if (dirty) {
        if (validationErrors.length > 0) {
          showToast("error", "Resolve validation errors before running preparation.");
          return;
        }
        await saveConfig();
      }
      const job = await api.prepareData({
        parquet: parquetGlob.trim() || undefined,
        until: untilStage,
        workers,
        prune_clean_after_pack: untilStage === "pack" ? pruneCleanAfterPack : undefined,
      });
      await refreshJobs();
      showToast("info", `Launched prepare job (${job.job_id}).`);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to launch prepare");
    } finally {
      setBusy(false);
    }
  };

  const cleanerRules: any[] = config?.data?.cleaners || [];
  const enabledCleanerCount = cleanerRules.filter((r) => r.enabled !== false).length;
  const dataSources: any[] = config?.data?.sources || [];
  const curriculumStages: any[] = config?.data?.curriculum || [];
  const registeredCleaners = plugins.cleaner || [];

  const hasCleanArtifact = artifacts.some((a) => a.kind === "clean");
  const hasTokenizerArtifact = artifacts.some((a) => a.kind === "tokenizer");
  const hasPackArtifact = artifacts.some((a) => a.kind === "pack");
  const hasAnySourceOrOverride = dataSources.length > 0 || Boolean(parquetGlob.trim());

  const getCleanerDescriptor = (name: string) =>
    registeredCleaners.find((p) => p.name === name);

  const handleAddCleaner = async () => {
    const desc = getCleanerDescriptor(newCleanerName);
    const props = desc?.parameters?.properties || {};
    const required = desc?.parameters?.required || [];
    const newStep: Record<string, any> = { name: newCleanerName, enabled: true };
    for (const reqKey of required) {
      const pMeta = props[reqKey];
      if (pMeta?.default !== undefined) newStep[reqKey] = pMeta.default;
      else if (reqKey === "expr") newStep[reqKey] = "char_count >= 50";
      else if (reqKey === "routes") newStep[reqKey] = { th: [], en: [], mixed: [] };
      else if (pMeta?.type === "string") newStep[reqKey] = "";
      else if (pMeta?.type === "array") newStep[reqKey] = [];
      else if (pMeta?.type === "object") newStep[reqKey] = {};
    }
    await patchConfig((draft) => {
      draft.data.cleaners = [...(draft.data.cleaners || []), newStep];
    });
    setExpandedCleanerIdx(cleanerRules.length);
  };

  const handleMoveCleaner = async (idx: number, delta: -1 | 1) => {
    const target = idx + delta;
    if (target < 0 || target >= cleanerRules.length) return;
    await patchConfig((draft) => {
      const arr = [...draft.data.cleaners];
      const [item] = arr.splice(idx, 1);
      arr.splice(target, 0, item);
      draft.data.cleaners = arr;
    });
    setExpandedCleanerIdx(target);
  };

  const handleRemoveCleaner = async (idx: number) => {
    await patchConfig((draft) => {
      draft.data.cleaners = draft.data.cleaners.filter((_: any, i: number) => i !== idx);
    });
    setExpandedCleanerIdx(null);
  };

  const handleAddCurriculumStage = async () => {
    const srcNames = dataSources.map((s) => s.name);
    if (!srcNames.length) {
      showToast("error", "Add at least one source first.");
      return;
    }
    const equalW = Number((1 / srcNames.length).toFixed(4));
    const weights: Record<string, number> = {};
    let rem = 1;
    srcNames.forEach((n, i) => {
      if (i === srcNames.length - 1) weights[n] = Number(rem.toFixed(4));
      else {
        weights[n] = equalW;
        rem -= equalW;
      }
    });
    const lastTokens = curriculumStages.length
      ? Number(curriculumStages[curriculumStages.length - 1].until_tokens || 0)
      : 0;
    await patchConfig((draft) => {
      draft.data.curriculum = [
        ...(draft.data.curriculum || []),
        { until_tokens: lastTokens + 1_000_000, weights },
      ];
    });
  };

  const funnel = cleanStats?.funnel;

  const funnelOption = useMemo<EChartsOption | null>(() => {
    if (!funnel?.steps?.length) return null;
    const stages = [
      { name: "Input", value: funnel.input_docs },
      ...funnel.steps
        .filter((s: any) => s.enabled)
        .map((s: any) => ({ name: s.name, value: s.kept_docs })),
      { name: "Kept", value: funnel.kept_docs },
    ];
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#111622", borderColor: "#1E2638", textStyle: { color: "#E2E8F0", fontSize: 11 } },
      grid: { top: 20, right: 20, bottom: 56, left: 56 },
      xAxis: { type: "category", data: stages.map((s) => s.name), axisLabel: { color: "#94A3B8", fontSize: 10, rotate: 20 } },
      yAxis: { type: "value", axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      series: [{ name: "Documents", type: "bar", data: stages.map((s) => s.value), itemStyle: { color: "#22D3EE" } }],
    };
  }, [funnel]);

  const lengthScriptOption = useMemo<EChartsOption | null>(() => {
    if (!funnel?.length_histogram) return null;
    const buckets = Object.entries(funnel.length_histogram as Record<string, number>);
    const scripts = Object.entries((funnel.script_composition || {}) as Record<string, number>);
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#111622", borderColor: "#1E2638", textStyle: { color: "#E2E8F0", fontSize: 11 } },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      grid: [
        { left: 50, right: "54%", top: 34, bottom: 42 },
        { left: "58%", right: 20, top: 34, bottom: 42 },
      ],
      xAxis: [
        { gridIndex: 0, type: "category", data: buckets.map(([k]) => k), axisLabel: { color: "#94A3B8", fontSize: 9, rotate: 25 } },
        { gridIndex: 1, type: "category", data: scripts.map(([k]) => k), axisLabel: { color: "#94A3B8", fontSize: 9, rotate: 20 } },
      ],
      yAxis: [
        { gridIndex: 0, type: "value", splitLine: { lineStyle: { color: "#1E2638" } }, axisLabel: { color: "#94A3B8", fontSize: 10 } },
        { gridIndex: 1, type: "value", splitLine: { lineStyle: { color: "#1E2638" } }, axisLabel: { color: "#94A3B8", fontSize: 10 } },
      ],
      series: [
        { name: "Char Buckets", type: "bar", xAxisIndex: 0, yAxisIndex: 0, data: buckets.map(([, v]) => v), itemStyle: { color: "#10B981" } },
        { name: "Scripts", type: "bar", xAxisIndex: 1, yAxisIndex: 1, data: scripts.map(([, v]) => v), itemStyle: { color: "#F59E0B" } },
      ],
    };
  }, [funnel]);

  const curriculumOption = useMemo<EChartsOption | null>(() => {
    if (!curriculumTimeline.length) return null;
    const keys = Object.keys(curriculumTimeline[0]).filter((k) => k !== "tokens");
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#111622", borderColor: "#1E2638", textStyle: { color: "#E2E8F0", fontSize: 11 } },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      grid: { top: 32, right: 20, bottom: 32, left: 48 },
      xAxis: { type: "category", data: curriculumTimeline.map((pt) => `${(pt.tokens / 1e9).toFixed(2)}B`), axisLabel: { color: "#94A3B8", fontSize: 10 } },
      yAxis: { type: "value", max: 1, axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      series: keys.map((k) => ({ name: k, type: "line", stack: "mix", areaStyle: {}, data: curriculumTimeline.map((pt) => pt[k] ?? 0) })),
    };
  }, [curriculumTimeline]);

  const lidOption = useMemo<EChartsOption | null>(() => {
    if (!funnel?.per_language) return null;
    const entries = Object.entries(funnel.per_language as Record<string, any>);
    if (!entries.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#111622", borderColor: "#1E2638", textStyle: { color: "#E2E8F0", fontSize: 11 } },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      grid: { top: 32, right: 20, bottom: 32, left: 48 },
      xAxis: { type: "category", data: entries.map(([lang]) => lang), axisLabel: { color: "#94A3B8", fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      series: [
        { name: "Input", type: "bar", data: entries.map(([, b]) => b.input_docs), itemStyle: { color: "#475569" } },
        { name: "Kept", type: "bar", data: entries.map(([, b]) => b.kept_docs), itemStyle: { color: "#22D3EE" } },
        { name: "Dropped", type: "bar", data: entries.map(([, b]) => b.dropped_docs), itemStyle: { color: "#F43F5E" } },
      ],
    };
  }, [funnel]);

  const prepActive = isJobActive(latestPrepJob);
  const prepResult = latestPrepJob?.status === "completed" ? latestPrepJob.result : null;

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 2, total: 9 }}
        title="Data & Parquet Lab"
        icon={<Database className="h-4 w-4" />}
        help="Link single or nested folders of Parquet datasets, tune cleaning rules, and send preparation jobs to Mission Control."
        actions={
          <>
            {dirty && (
              <Button
                size="sm"
                variant="secondary"
                loading={saving}
                disabled={!activeProject || validationErrors.length > 0}
                icon={<Save className="h-3.5 w-3.5" />}
                onClick={handleSaveConfig}
              >
                Save fit.yaml
              </Button>
            )}
            <Button
              size="sm"
              variant="primary"
              disabled={!activeProject || !hasAnySourceOrOverride}
              onClick={() =>
                openDispatchModal({
                  taskKind:
                    untilStage === "clean"
                      ? "prep"
                      : untilStage === "pack"
                      ? "pack"
                      : "tokenize",
                  task: {
                    workers,
                    streaming: untilStage === "tokenizer_streaming",
                    prune_clean_after_pack: untilStage === "pack" ? pruneCleanAfterPack : false,
                    ...(parquetGlob.trim() ? { parquet: parquetGlob.trim() } : {}),
                  },
                  sourceLabel: "Data & Parquet Lab",
                })
              }
            >
              Send to Queue
            </Button>
          </>
        }
        prevStep={{ label: "Overview", workspace: "overview" }}
        nextStep={{ label: "Tokenizer", workspace: "tokenizer" }}
      />

      {/* Single Unified Pipeline Status Strip (no double-labeling with panel headers) */}
      <Panel padded={false}>
        <div className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-fit-border text-xs font-mono">
          <div className="px-3.5 py-2 flex items-center justify-between gap-2">
            <span className="text-slate-300">1. Sources</span>
            <Badge tone={dataSources.length > 0 ? "success" : "warning"}>
              {dataSources.length > 0 ? `${dataSources.length} LINKED` : "ACTION NEEDED"}
            </Badge>
          </div>
          <div className="px-3.5 py-2 flex items-center justify-between gap-2">
            <span className="text-slate-300">2. Cleaning</span>
            <Badge tone="neutral">
              {enabledCleanerCount}/{cleanerRules.length} ACTIVE
            </Badge>
          </div>
          <div className="px-3.5 py-2 flex items-center justify-between gap-2">
            <span className="text-slate-300">3. Preparation</span>
            <Badge
              tone={
                prepActive
                  ? "info"
                  : hasPackArtifact || hasTokenizerArtifact
                  ? "success"
                  : hasCleanArtifact
                  ? "info"
                  : "neutral"
              }
            >
              {prepActive
                ? `${latestPrepJob?.progress?.overall_pct?.toFixed(0) ?? 0}%`
                : hasPackArtifact
                ? "SHARDS READY"
                : hasTokenizerArtifact
                ? "STREAM READY"
                : hasCleanArtifact
                ? "CLEAN READY"
                : "NOT STARTED"}
            </Badge>
          </div>
        </div>
      </Panel>

      {/* Sources Panel */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Parquet Sources"
            help="Point FIT at a folder of Parquet files on any drive. By default, files stay in place and are not copied to the project directory."
            right={
              <label className="flex items-center gap-1.5 text-[11px] font-mono text-slate-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={replaceSources}
                  onChange={(e) => setReplaceSources(e.target.checked)}
                  className="accent-cyan-400"
                />
                Replace existing
              </label>
            }
          />
        }
      >
        {/* Compact Segmented Mode Toggle */}
        <PanelSection className="flex flex-wrap items-center justify-between gap-2 bg-fit-canvas/30">
          <SegmentedControl
            ariaLabel="File storage mode"
            value={importMode}
            onChange={setImportMode}
            help={
              importMode === "direct"
                ? "Do not copy files to project directory. FIT reads Parquet shards straight from their current folder or external drive."
                : `Copies files to project directory (<project>/data/imported/).${
                    projectDriveFreeBytes !== null
                      ? ` Project drive free: ${formatBytes(projectDriveFreeBytes)}.`
                      : ""
                  }`
            }
            options={[
              {
                value: "direct",
                label: "Do not copy files to project directory",
                icon: <Link2 className="h-3 w-3" />,
              },
              {
                value: "copy",
                label: "Copies files to project directory",
                icon: <UploadCloud className="h-3 w-3" />,
              },
            ]}
          />
          <Badge tone={importMode === "direct" ? "success" : "warning"}>
            {importMode === "direct" ? "DEFAULT · NO COPY" : "DUPLICATES FILES"}
          </Badge>
        </PanelSection>

        {/* Path & Column Form */}
        <PanelSection className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-1 border-b border-fit-border/60">
            <SegmentedControl
              ariaLabel="Dataset import scope"
              value={importScope}
              onChange={setImportScope}
              options={[
                { value: "single", label: "Single Dataset / Glob" },
                { value: "multi", label: "Folder of Datasets (Multi-Import)" },
              ]}
            />
            {importScope === "multi" && discovered.length > 0 && (
              <span className="text-[11px] font-mono text-slate-400">
                Found <strong className="text-cyan-300">{discovered.length}</strong> dataset folder(s)
              </span>
            )}
          </div>

          {importScope === "multi" ? (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-end gap-2">
                <label className="ide-label flex-1 min-w-[260px]">
                  Parent folder containing dataset subfolders
                  <HelpTooltip text="Scans recursively and groups .parquet files by dataset subfolder so you can import dozens of datasets at once." />
                  <input
                    value={multiRootPath}
                    onChange={(e) => setMultiRootPath(e.target.value)}
                    placeholder="./datasets/all_corpora"
                    className="ide-input-md w-full mt-1"
                  />
                </label>
                <Button
                  size="md"
                  variant="secondary"
                  icon={<FolderOpen className="h-3.5 w-3.5 text-slate-400" />}
                  onClick={() => setBrowserTarget("multi_root")}
                >
                  Browse…
                </Button>
                <Button
                  size="md"
                  variant="primary"
                  loading={scanningMulti}
                  disabled={!activeProject || !multiRootPath.trim()}
                  onClick={() => handleScanMultiPath(multiRootPath)}
                >
                  Scan Subfolders
                </Button>
              </div>

              {discovered.length > 0 && (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                    <div className="flex items-center gap-2">
                      <Button
                        size="xs"
                        variant="ghost"
                        onClick={() => {
                          const all: Record<string, boolean> = {};
                          for (const d of discovered) all[d.abs_path] = true;
                          setSelectedDirs(all);
                        }}
                      >
                        Select All
                      </Button>
                      <Button size="xs" variant="ghost" onClick={() => setSelectedDirs({})}>
                        Select None
                      </Button>
                    </div>
                    <Button
                      size="sm"
                      variant="primary"
                      loading={importingMulti}
                      disabled={!discovered.some((d) => selectedDirs[d.abs_path])}
                      onClick={async () => {
                        const chosen = discovered.filter((d) => selectedDirs[d.abs_path]);
                        if (!chosen.length) return;
                        setImportingMulti(true);
                        try {
                          const res = await api.importDatasetFolder({
                            datasets: chosen.map((d) => ({
                              source_path: d.abs_path,
                              source_name: dirNames[d.abs_path] || d.suggested_name,
                              text_column: dirTextCols[d.abs_path] || "",
                            })),
                            mode: importMode,
                            replace_sources: replaceSources,
                          });
                          await loadConfig();
                          showToast(
                            "success",
                            `Imported ${res.imported_count} dataset(s) (${res.total_files} files, ${formatBytes(res.total_bytes)}, ${Number(res.total_rows || 0).toLocaleString()} rows).`,
                          );
                        } catch (err: any) {
                          showToast("error", err?.message || "Bulk import failed");
                        } finally {
                          setImportingMulti(false);
                        }
                      }}
                    >
                      Import Selected ({discovered.filter((d) => selectedDirs[d.abs_path]).length})
                    </Button>
                  </div>
                  <div className="max-h-64 overflow-y-auto fit-scroll border border-fit-border rounded">
                    <table className="ide-table">
                      <thead>
                        <tr className="bg-fit-canvas/60">
                          <th className="pl-2.5 w-8"></th>
                          <th>Folder</th>
                          <th>Source Name</th>
                          <th>Text Column</th>
                          <th>Files</th>
                          <th>Size</th>
                          <th className="pr-2.5">Rows</th>
                        </tr>
                      </thead>
                      <tbody>
                        {discovered.map((d) => (
                          <tr key={d.abs_path}>
                            <td className="pl-2.5">
                              <input
                                type="checkbox"
                                checked={Boolean(selectedDirs[d.abs_path])}
                                onChange={(e) =>
                                  setSelectedDirs((prev) => ({
                                    ...prev,
                                    [d.abs_path]: e.target.checked,
                                  }))
                                }
                                className="accent-cyan-400"
                              />
                            </td>
                            <td className="text-slate-300 truncate max-w-[180px]" title={d.abs_path}>
                              {d.relative_dir}
                            </td>
                            <td>
                              <input
                                value={dirNames[d.abs_path] ?? d.suggested_name}
                                onChange={(e) =>
                                  setDirNames((prev) => ({
                                    ...prev,
                                    [d.abs_path]: e.target.value,
                                  }))
                                }
                                className="ide-input h-6 w-36 text-[11px]"
                              />
                            </td>
                            <td>
                              {d.string_columns.length ? (
                                <select
                                  value={dirTextCols[d.abs_path] ?? d.recommended_text_column ?? ""}
                                  onChange={(e) =>
                                    setDirTextCols((prev) => ({
                                      ...prev,
                                      [d.abs_path]: e.target.value,
                                    }))
                                  }
                                  className="ide-input h-6 text-[11px] text-cyan-300"
                                >
                                  {d.string_columns.map((c) => (
                                    <option key={c} value={c}>{c}</option>
                                  ))}
                                </select>
                              ) : (
                                <span className="text-slate-500 text-[11px]">auto</span>
                              )}
                            </td>
                            <td className="tabular-nums">{d.file_count}</td>
                            <td className="tabular-nums text-emerald-300">{formatBytes(d.total_file_bytes)}</td>
                            <td className="pr-2.5 tabular-nums text-slate-400">{d.total_rows.toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          ) : (
          <>
          <div className="flex flex-wrap items-end gap-2">
            <label className="ide-label flex-1 min-w-[260px]">
              Folder path, .parquet file, or glob
              <HelpTooltip text="Accepts a folder of part-*.parquet files, one .parquet file, or a glob such as E:\\data\\train-*.parquet." />
              <input
                value={sourcePath}
                onChange={(e) => {
                  const val = e.target.value;
                  setSourcePath(val);
                  setProbedCols(null);
                  setImportResult(null);
                  if (!sourceName.trim()) {
                    const guessed = inferSlugFromPath(val);
                    if (guessed) setSourceName(guessed);
                  }
                }}
                placeholder="./datasets/thai_corpus or ./parts/train-*.parquet"
                className="ide-input-md w-full mt-1"
              />
            </label>
            <Button
              size="md"
              variant="secondary"
              disabled={busy || uploading}
              icon={<FolderOpen className="h-3.5 w-3.5 text-slate-400" />}
              onClick={() => setBrowserTarget("import")}
            >
              Browse…
            </Button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-end">
            <label className="ide-label sm:col-span-3">
              Source name
              <HelpTooltip text="Unique name used in fit.yaml and multi-source curriculum mixing." />
              <input
                value={sourceName}
                onChange={(e) => setSourceName(e.target.value)}
                placeholder="auto"
                className="ide-input w-full mt-1"
              />
            </label>
            <label className="ide-label sm:col-span-3">
              Text column
              <HelpTooltip text="Column containing document text. Leave blank to auto-detect text / content / document / body." />
              {probedCols?.string_columns?.length ? (
                <select
                  value={textCol}
                  onChange={(e) => setTextCol(e.target.value)}
                  className="ide-input w-full mt-1 text-cyan-300"
                >
                  <option value="">auto-detect</option>
                  {probedCols.string_columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  value={textCol}
                  onChange={(e) => setTextCol(e.target.value)}
                  placeholder="auto"
                  className="ide-input w-full mt-1"
                />
              )}
            </label>
            <label className="ide-label sm:col-span-2">
              ID column
              <input
                value={idCol}
                onChange={(e) => setIdCol(e.target.value)}
                placeholder="optional"
                className="ide-input w-full mt-1"
              />
            </label>
            <div className="sm:col-span-4 flex items-center gap-1.5 justify-end">
              <Button
                size="sm"
                variant="secondary"
                loading={probingSchema}
                disabled={!activeProject || busy || !sourcePath.trim()}
                onClick={() => handleProbeSchema()}
              >
                Probe Schema
              </Button>
              <Button
                size="sm"
                variant="primary"
                data-guide-id="data-link-folder"
                disabled={!activeProject || busy || !sourcePath.trim()}
                onClick={handleLocalImport}
              >
                {importMode === "direct" ? "Link Folder" : "Copy & Add"}
              </Button>
            </div>
          </div>

          <InlineActivityBar
            active={probingSchema}
            label="Probing Parquet schema…"
            detail={sourcePath}
          />

          {probedCols && (
            <div className="text-[11px] font-mono text-slate-300 flex flex-wrap gap-x-4 gap-y-1 pt-0.5">
              <span>
                Files: <strong className="text-cyan-300">{probedCols.file_count}</strong>
              </span>
              <span>
                Size: <strong className="text-emerald-300">{formatBytes(probedCols.total_file_bytes)}</strong>
              </span>
              {probedCols.total_rows !== undefined && (
                <span>
                  Rows: <strong className="text-emerald-300">{probedCols.total_rows.toLocaleString()}</strong>
                </span>
              )}
              <span className="text-slate-400">
                {probedCols.columns.map((c) => `${c.name}:${c.dtype}`).join(", ")}
              </span>
            </div>
          )}

          <ResourceEstimateBox
            action="import"
            params={{
              mode: importMode,
              source_path: sourcePath.trim() || undefined,
            }}
            title="Disk Footprint"
            compact
          />
          </>
          )}
        </PanelSection>

        {(importMode === "copy" || isJobActive(latestCopyJob)) && latestCopyJob && (
          <PanelSection>
            <JobProgressCard job={latestCopyJob} title="Dataset Copy" compact />
          </PanelSection>
        )}

        {/* Hidden pickers for Copy mode */}
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".parquet"
          className="hidden"
          onChange={(e) => {
            handleFilePick(e.target.files);
            e.target.value = "";
          }}
        />
        <input
          ref={folderInputRef}
          type="file"
          multiple
          {...({ webkitdirectory: "", directory: "" } as any)}
          className="hidden"
          onChange={(e) => {
            handleFilePick(e.target.files);
            e.target.value = "";
          }}
        />

        {/* Drag-and-drop only shown when user explicitly switches to Copy mode */}
        {importMode === "copy" && (
          <PanelSection>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                e.stopPropagation();
                if (!dragActive) setDragActive(true);
              }}
              onDragLeave={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setDragActive(false);
              }}
              onDrop={handleDrop}
              className={`rounded border border-dashed p-4 text-center transition-colors ${
                dragActive
                  ? "border-cyan-400 bg-cyan-500/10"
                  : "border-fit-border bg-fit-canvas/50"
              }`}
            >
              <UploadCloud className="h-5 w-5 mx-auto mb-1 text-slate-400" />
              <div className="text-xs text-slate-300">
                {uploading
                  ? "Copying files to project directory…"
                  : "Drop .parquet files or pick from browser to stage a copy"}
              </div>
              <div className="mt-2 flex flex-wrap items-center justify-center gap-2">
                <Button
                  size="xs"
                  variant="secondary"
                  disabled={!activeProject || uploading}
                  onClick={() => fileInputRef.current?.click()}
                >
                  Select Files…
                </Button>
                <Button
                  size="xs"
                  variant="secondary"
                  disabled={!activeProject || uploading}
                  onClick={() => folderInputRef.current?.click()}
                >
                  Select Folder…
                </Button>
              </div>
            </div>
          </PanelSection>
        )}

        {stagedUpload && (
          <PanelSection className="bg-amber-950/20 space-y-2">
            <div className="flex items-center gap-2 text-xs font-medium text-amber-200">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400 shrink-0" />
              Staged {stagedUpload.items.length} file(s) ({formatBytes(stagedUpload.totalBytes)}) — nothing copied yet.
            </div>
            <InlineActivityBar
              active={uploading}
              label={
                uploadProgress?.phase === "validating"
                  ? "Validating uploaded schemas…"
                  : `Copying ${stagedUpload.items.length} file(s)…`
              }
              pct={uploadProgress?.pct ?? null}
              rateText={uploadProgress?.rateBps ? `${formatBytes(uploadProgress.rateBps)}/s` : undefined}
              etaSeconds={uploadProgress?.etaS ?? null}
            />
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
              <span className="text-slate-300">
                {projectDriveFreeBytes !== null && `Drive free: ${formatBytes(projectDriveFreeBytes)}`}
              </span>
              <div className="flex items-center gap-1.5">
                <Button
                  size="xs"
                  variant="secondary"
                  disabled={uploading}
                  onClick={() => {
                    setStagedUpload(null);
                    setImportMode("direct");
                    setBrowserTarget("import");
                  }}
                >
                  Browse Instead (No Copy)
                </Button>
                <Button
                  size="xs"
                  variant="primary"
                  loading={uploading}
                  onClick={() => performUpload(stagedUpload.items, stagedUpload.suggestedName)}
                >
                  Confirm Copy
                </Button>
                <Button size="xs" variant="ghost" disabled={uploading} onClick={() => setStagedUpload(null)}>
                  Cancel
                </Button>
              </div>
            </div>
          </PanelSection>
        )}

        {importResult && (
          <PanelSection className="bg-emerald-950/10 text-[11px] font-mono text-emerald-300">
            {importResult.mode === "direct"
              ? `Linked ${importResult.files_matched} file(s) in place (not copied)`
              : `Copied ${importResult.files_copied} file(s) (${formatBytes(importResult.bytes_copied)}) to project directory`}{" "}
            → <span className="text-slate-200">{importResult.source.parquet_glob}</span> (col={importResult.source.text_column})
          </PanelSection>
        )}

        {/* Linked Sources List */}
        {dataSources.length > 0 && (
          <PanelSection className="p-0 overflow-x-auto">
            <table className="ide-table">
              <thead>
                <tr className="bg-fit-canvas/50">
                  <th className="pl-3.5">Mode</th>
                  <th>Source</th>
                  <th>Path</th>
                  <th>Columns</th>
                  <th className="text-right pr-3.5" />
                </tr>
              </thead>
              <tbody>
                {dataSources.map((src, idx) => {
                  const isCopied = String(src.parquet_glob || "").startsWith("data/imported/");
                  return (
                    <tr key={`${src.name}-${idx}`}>
                      <td className="pl-3.5">
                        <Badge tone={isCopied ? "warning" : "success"}>
                          {isCopied ? "COPIED" : "NOT COPIED"}
                        </Badge>
                      </td>
                      <td className="text-cyan-300 font-semibold">{src.name}</td>
                      <td className="text-slate-400 truncate max-w-[340px]" title={src.parquet_glob}>
                        {src.parquet_glob}
                      </td>
                      <td className="text-slate-300 whitespace-nowrap">
                        text={src.text_column}
                        {src.id_column ? ` · id=${src.id_column}` : ""}
                      </td>
                      <td className="text-right pr-3.5">
                        <Button
                          size="xs"
                          variant="ghost"
                          className="text-slate-400 hover:text-rose-300 px-1.5"
                          title="Remove source"
                          onClick={() =>
                            patchConfig((draft) => {
                              draft.data.sources = draft.data.sources.filter(
                                (_: any, i: number) => i !== idx,
                              );
                            })
                          }
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </PanelSection>
        )}
      </Panel>

      {/* Cleaning Pipeline & Curriculum */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Cleaning Pipeline & Curriculum"
            badge="OPTIONAL"
            help="Defaults already handle Unicode cleanup, quality filters, deduplication, and validation holdout. Customize any step or preview 25 rows."
            right={
              <>
                <Button
                  size="xs"
                  variant="secondary"
                  data-guide-id="data-preview-clean"
                  loading={previewingClean}
                  disabled={!activeProject || busy || !hasAnySourceOrOverride}
                  onClick={handlePreviewClean}
                >
                  Preview 25 Rows
                </Button>
                <Button
                  size="xs"
                  variant="secondary"
                  disabled={!activeProject || busy || !hasAnySourceOrOverride}
                  icon={<Database className="h-3 w-3 text-cyan-400" />}
                  onClick={handleInspect}
                >
                  Inspect Corpus
                </Button>
              </>
            }
          />
        }
      >
        {(previewingClean || latestInspectJob || inspection) && (
          <PanelSection className="space-y-2">
            <InlineActivityBar active={previewingClean} label="Running cleaner preview on 25 rows…" />
            {latestInspectJob && <JobProgressCard job={latestInspectJob} title="Corpus Inspection" compact />}
            {inspection && (
              <div className="flex flex-wrap gap-4 text-[11px] font-mono tabular-nums text-slate-300">
                <span>Sources: <strong className="text-cyan-300">{inspection.source_count}</strong></span>
                <span>Files: <strong className="text-cyan-300">{inspection.total_files}</strong></span>
                <span>Rows: <strong className="text-emerald-300">{inspection.total_rows?.toLocaleString()}</strong></span>
                <span>Disk: <strong>{formatBytes(inspection.total_file_bytes)}</strong></span>
                <span>Text: <strong>{formatBytes(inspection.total_text_bytes)}</strong></span>
              </div>
            )}
          </PanelSection>
        )}

        <PanelSection className="flex flex-wrap items-center justify-between gap-2 bg-fit-canvas/30 py-2">
          <span className="text-[11px] font-mono text-slate-400">
            {enabledCleanerCount}/{cleanerRules.length} active cleaners ({registeredCleaners.length} available)
          </span>
          <div className="flex items-center gap-1.5">
            <select
              value={newCleanerName}
              onChange={(e) => setNewCleanerName(e.target.value)}
              className="ide-input"
            >
              {registeredCleaners.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.name}
                </option>
              ))}
            </select>
            <Button
              size="xs"
              variant="secondary"
              disabled={!config}
              icon={<Plus className="h-3 w-3" />}
              onClick={handleAddCleaner}
            >
              Add Step
            </Button>
          </div>
        </PanelSection>

        <div className="divide-y divide-fit-border/70">
          {cleanerRules.map((rule, idx) => {
            const { name, enabled, ...stepParams } = rule;
            const desc = getCleanerDescriptor(name);
            const expanded = expandedCleanerIdx === idx;
            return (
              <div key={`${name}-${idx}`}>
                <div className="px-3.5 py-1.5 flex items-center justify-between gap-2 hover:bg-white/[0.02]">
                  <div className="flex items-center gap-2 min-w-0">
                    <input
                      type="checkbox"
                      checked={enabled !== false}
                      onChange={(e) =>
                        patchConfig((draft) => {
                          draft.data.cleaners[idx].enabled = e.target.checked;
                        })
                      }
                      className="accent-cyan-400"
                    />
                    <button
                      type="button"
                      onClick={() => setExpandedCleanerIdx(expanded ? null : idx)}
                      className="flex items-center gap-1 text-xs font-mono text-left min-w-0"
                    >
                      {expanded ? (
                        <ChevronDown className="h-3.5 w-3.5 text-slate-500 shrink-0" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5 text-slate-500 shrink-0" />
                      )}
                      <span
                        className={`truncate ${
                          enabled !== false ? "text-cyan-300 font-medium" : "text-slate-500 line-through"
                        }`}
                      >
                        {name}
                      </span>
                    </button>
                    {desc?.description && <HelpTooltip text={desc.description} title={name} />}
                  </div>
                  <div className="flex items-center gap-0.5 shrink-0">
                    <Button
                      size="xs"
                      variant="ghost"
                      className="px-1"
                      disabled={idx === 0}
                      onClick={() => handleMoveCleaner(idx, -1)}
                      title="Move up"
                    >
                      <ArrowUp className="h-3 w-3" />
                    </Button>
                    <Button
                      size="xs"
                      variant="ghost"
                      className="px-1"
                      disabled={idx === cleanerRules.length - 1}
                      onClick={() => handleMoveCleaner(idx, 1)}
                      title="Move down"
                    >
                      <ArrowDown className="h-3 w-3" />
                    </Button>
                    <Button
                      size="xs"
                      variant="ghost"
                      className="px-1 text-slate-400 hover:text-rose-300"
                      onClick={() => handleRemoveCleaner(idx)}
                      title="Remove"
                    >
                      <Trash2 className="h-3 w-3" />
                    </Button>
                  </div>
                </div>
                {expanded && (
                  <div className="px-3.5 py-2.5 bg-fit-canvas/50 border-t border-fit-border/60">
                    <SchemaParamEditor
                      schema={desc?.parameters}
                      values={stepParams}
                      onChange={(nextParams) =>
                        patchConfig((draft) => {
                          draft.data.cleaners[idx] = {
                            name,
                            enabled: enabled !== false,
                            ...nextParams,
                          };
                        })
                      }
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Holdout & Curriculum */}
        {config && (
          <PanelSection className="bg-fit-canvas/30 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
              <div className="flex items-center gap-1.5 text-slate-300 font-semibold">
                Holdout &amp; Curriculum
                <HelpTooltip text="max_holdout_fraction caps validation data size. Leave curriculum empty for a single dataset stream." />
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <label className="text-slate-400 flex items-center gap-1.5">
                  max_holdout_fraction
                  <input
                    type="number"
                    step={0.01}
                    min={0.01}
                    max={1}
                    value={config.data.max_holdout_fraction ?? 0.1}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.max_holdout_fraction = Number(e.target.value);
                      })
                    }
                    className="ide-input w-20 tabular-nums"
                  />
                </label>
                <Button size="xs" variant="secondary" icon={<Plus className="h-3 w-3" />} onClick={handleAddCurriculumStage}>
                  Add Stage
                </Button>
                {curriculumStages.length > 0 && (
                  <Button
                    size="xs"
                    variant="ghost"
                    onClick={() =>
                      patchConfig((draft) => {
                        draft.data.curriculum = [];
                      })
                    }
                  >
                    Clear
                  </Button>
                )}
              </div>
            </div>

            {curriculumStages.length > 0 && (
              <div className="divide-y divide-fit-border border-t border-fit-border">
                {curriculumStages.map((stage, sIdx) => {
                  const weights: Record<string, number> = stage.weights || {};
                  const sumW = Object.values(weights).reduce((a, b) => a + Number(b || 0), 0);
                  return (
                    <div key={sIdx} className="py-2 space-y-2 text-[11px] font-mono">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <label className="text-slate-400 flex items-center gap-2">
                          Stage {sIdx + 1} until_tokens
                          <input
                            type="number"
                            value={stage.until_tokens}
                            onChange={(e) =>
                              patchConfig((draft) => {
                                draft.data.curriculum[sIdx].until_tokens = Number(e.target.value);
                              })
                            }
                            className="ide-input w-36 tabular-nums"
                          />
                        </label>
                        <div className="flex items-center gap-2">
                          <Badge tone={Math.abs(sumW - 1) < 1e-4 ? "success" : "danger"}>
                            sum={sumW.toFixed(4)}
                          </Badge>
                          <Button
                            size="xs"
                            variant="ghost"
                            onClick={() =>
                              patchConfig((draft) => {
                                const curW = draft.data.curriculum[sIdx].weights || {};
                                const keys = Object.keys(curW);
                                const total = keys.reduce((acc, k) => acc + Number(curW[k] || 0), 0);
                                if (total > 0 && keys.length) {
                                  let rem = 1;
                                  keys.forEach((k, i) => {
                                    if (i === keys.length - 1) curW[k] = Number(rem.toFixed(5));
                                    else {
                                      const v = Number((Number(curW[k] || 0) / total).toFixed(5));
                                      curW[k] = v;
                                      rem -= v;
                                    }
                                  });
                                }
                              })
                            }
                          >
                            Normalize
                          </Button>
                          <Button
                            size="xs"
                            variant="ghost"
                            className="px-1 text-slate-400 hover:text-rose-300"
                            onClick={() =>
                              patchConfig((draft) => {
                                draft.data.curriculum = draft.data.curriculum.filter(
                                  (_: any, i: number) => i !== sIdx,
                                );
                              })
                            }
                          >
                            <Trash2 className="h-3 w-3" />
                          </Button>
                        </div>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                        {Object.entries(weights).map(([srcName, w]) => (
                          <label key={srcName} className="ide-label">
                            {srcName}
                            <input
                              type="number"
                              step={0.05}
                              min={0}
                              max={1}
                              value={w}
                              onChange={(e) =>
                                patchConfig((draft) => {
                                  draft.data.curriculum[sIdx].weights[srcName] = Number(e.target.value);
                                })
                              }
                              className="ide-input w-full mt-0.5 tabular-nums"
                            />
                          </label>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </PanelSection>
        )}
      </Panel>

      {/* Prepare Shards Panel */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Build Training Shards"
            help="Runs in a detached background worker. Choose streaming for minimal disk usage or full pre-pack for maximum GPU throughput."
          />
        }
      >
        <PanelSection className="space-y-3">
          {!hasAnySourceOrOverride && (
            <div className="text-xs text-amber-300 flex items-center gap-2">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              Link a Parquet source above before running preparation.
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <SegmentedControl
              ariaLabel="Preparation target"
              value={untilStage}
              onChange={setUntilStage}
              options={TARGET_STAGE_OPTIONS.map((o) => ({
                value: o.id,
                label: o.label,
                title: o.help,
              }))}
              help={TARGET_STAGE_OPTIONS.find((o) => o.id === untilStage)?.help}
            />
            <div className="flex items-center gap-2">
              {untilStage !== "tokenizer_streaming" && (
                <label className="text-[11px] font-mono text-slate-400 flex items-center gap-1.5">
                  Workers
                  <input
                    type="number"
                    min={1}
                    max={16}
                    value={workers}
                    onChange={(e) => setWorkers(Math.max(1, Number(e.target.value)))}
                    className="ide-input w-16 tabular-nums"
                  />
                </label>
              )}
              <Button
                size="sm"
                variant="ghost"
                onClick={() => setOverrideOpen((v) => !v)}
                icon={
                  overrideOpen ? (
                    <ChevronDown className="h-3 w-3" />
                  ) : (
                    <ChevronRight className="h-3 w-3" />
                  )
                }
              >
                Path Override
              </Button>
              <Button
                size="md"
                variant="primary"
                disabled={!activeProject || busy || !hasAnySourceOrOverride}
                icon={<Play className="h-3.5 w-3.5" />}
                onClick={handlePrepare}
              >
                Run Locally Now
              </Button>
            </div>
          </div>

          <QueueTargetBar
            taskKind={
              untilStage === "clean"
                ? "prep"
                : untilStage === "pack"
                ? "pack"
                : "tokenize"
            }
            buildTask={() => ({
              kind:
                untilStage === "clean"
                  ? "prep"
                  : untilStage === "pack"
                  ? "pack"
                  : "tokenize",
              workers,
              streaming: untilStage === "tokenizer_streaming",
              prune_clean_after_pack: untilStage === "pack" ? pruneCleanAfterPack : false,
              ...(parquetGlob.trim() ? { parquet: parquetGlob.trim() } : {}),
            })}
            sourceLabel="Data & Parquet Lab"
            disabled={!activeProject || !hasAnySourceOrOverride}
            compact
          />

          {untilStage === "pack" && (
            <label className="flex items-center gap-2 text-[11px] font-mono text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={pruneCleanAfterPack}
                onChange={(e) => setPruneCleanAfterPack(e.target.checked)}
                className="accent-cyan-400"
              />
              Remove intermediate train.jsonl after packing completes
              <HelpTooltip text="Saves ~45% disk space because training only reads packed shard_*.bin files." />
            </label>
          )}

          {overrideOpen && (
            <div className="flex flex-wrap items-end gap-2 pt-2 border-t border-fit-border">
              <label className="ide-label flex-1 min-w-[240px]">
                One-off Parquet glob
                <input
                  value={parquetGlob}
                  onChange={(e) => setParquetGlob(e.target.value)}
                  placeholder="leave blank to use fit.yaml sources"
                  className="ide-input w-full mt-1"
                />
              </label>
              <Button size="sm" variant="secondary" onClick={() => setBrowserTarget("override")}>
                Browse…
              </Button>
              <label className="ide-label">
                Text col
                <input
                  value={previewTextCol}
                  onChange={(e) => setPreviewTextCol(e.target.value)}
                  placeholder="text"
                  className="ide-input w-24 mt-1"
                />
              </label>
              {parquetGlob && (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    setParquetGlob("");
                    setPreviewTextCol("");
                  }}
                >
                  Clear
                </Button>
              )}
            </div>
          )}

          <ResourceEstimateBox
            action="prepare"
            params={{
              until: untilStage,
              prune_clean_after_pack: untilStage === "pack" ? pruneCleanAfterPack : false,
              parquet_glob: parquetGlob.trim() || undefined,
            }}
            refreshKey={`${dataSources.length}-${enabledCleanerCount}`}
            title="Prep Storage"
            compact
            allowChangeBucket={{
              bucket: "artifacts_dir",
              label: "Artifacts folder…",
            }}
            secondaryBucket={
              untilStage !== "tokenizer_streaming"
                ? { bucket: "scratch_dir", label: "Scratch folder…" }
                : undefined
            }
          />

          {latestPrepJob && <JobProgressCard job={latestPrepJob} title="Data Preparation" />}

          {prepResult && (
            <div className="pt-2 border-t border-fit-border flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-emerald-300 font-medium inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Preparation complete
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                <Button size="xs" variant="secondary" onClick={() => setWorkspace("tokenizer")}>
                  Tokenizer →
                </Button>
                <Button size="xs" variant="secondary" onClick={() => setWorkspace("config")}>
                  Model Config →
                </Button>
                <Button size="xs" variant="primary" onClick={() => setWorkspace("mission")}>
                  Mission Control →
                </Button>
              </div>
            </div>
          )}
        </PanelSection>
      </Panel>

      {/* Analytics Charts (no arbitrary numbers) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <ChartCard
          title="Cleaning Funnel"
          subtitle="Docs kept per step"
          option={funnelOption}
          height={240}
          emptyMessage="Preview 25 rows or run preparation to populate."
          exportRaw={funnel}
        />
        <ChartCard
          title="Length & Script Distribution"
          option={lengthScriptOption}
          height={240}
          emptyMessage="Preview 25 rows or run preparation to populate."
          exportRaw={funnel}
        />
        <ChartCard
          title="Language Routing & Retention"
          option={lidOption}
          height={240}
          emptyMessage="No per-language routing data yet."
          exportRaw={funnel?.per_language}
        />
        <ChartCard
          title="Curriculum Mix Timeline"
          option={curriculumOption}
          height={240}
          emptyMessage="Single source configured."
          exportRows={curriculumTimeline}
        />
      </div>

      <DiffViewer samples={previewDiffs} />

      <PathBrowserModal
        open={browserTarget !== null}
        title="Select Parquet Folder or File"
        subtitle="Files are not copied unless copy mode is selected."
        mode="any"
        extensions={[".parquet"]}
        initialPath={browserTarget === "override" ? parquetGlob : sourcePath}
        selectLabel="Use Path"
        onClose={() => setBrowserTarget(null)}
        onSelect={(pickedPath) => {
          if (browserTarget === "override") setParquetGlob(pickedPath);
          else if (browserTarget === "multi_root") {
            setMultiRootPath(pickedPath);
            setDiscovered([]);
            handleScanMultiPath(pickedPath);
          } else {
            setSourcePath(pickedPath);
            setProbedCols(null);
            setImportResult(null);
            if (!sourceName.trim()) {
              const guessed = inferSlugFromPath(pickedPath);
              if (guessed) setSourceName(guessed);
            }
            handleProbeSchema(pickedPath);
          }
          setBrowserTarget(null);
        }}
      />
    </div>
  );
}
