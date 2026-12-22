import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { Layers, Play, Save } from "lucide-react";
import { api } from "../api/client";
import { ChartCard } from "../components/ChartCard";
import { JobProgressCard } from "../components/JobProgressCard";
import { ResourceEstimateBox } from "../components/ResourceEstimateBox";
import { SchemaParamEditor } from "../components/SchemaParamEditor";
import { TokenColorizer, type InspectedToken } from "../components/TokenColorizer";
import { InlineActivityBar } from "../components/UiHelpers";
import {
  Badge,
  Button,
  HelpTooltip,
  PageHeader,
  Panel,
  PanelSection,
  SectionHeader,
  Toolbar,
} from "../components/ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";

export function Workspace3TokenizerStudio() {
  const { activeProject, plugins, refreshArtifacts } = useProjectStore();
  const { config, patchConfig, saveConfig, dirty, validationErrors, saving } = useConfigStore();
  const { jobs, refreshJobs } = useTelemetryStore();
  const { showToast } = useUiStore();
  const openDispatchModal = useQueueStore((s) => s.openDispatchModal);

  const [sampleText, setSampleText] = useState("");
  useEffect(() => {
    if (!sampleText && config) {
      const langs = config.project?.languages || [];
      const isThai = langs.includes("th") || (config.project?.language_preset || "").includes("th");
      setSampleText(
        isThai
          ? "สวัสดีครับ Forged In Tokens — ทดสอบตัวตัดคำภาษาไทยและอังกฤษ 2026"
          : "Forged In Tokens tokenizer test — fast BPE inspection 2026.",
      );
    }
  }, [config]);
  const [tokResult, setTokResult] = useState<{
    tokens: InspectedToken[];
    char_count: number;
    byte_count: number;
    byte_fallback_count: number;
  } | null>(null);
  const [audit, setAudit] = useState<any | null>(null);
  const [packPreview, setPackPreview] = useState<any | null>(null);
  const [tokenizing, setTokenizing] = useState(false);
  const [launching, setLaunching] = useState(false);

  const loadAll = async () => {
    try {
      const [a, p] = await Promise.all([api.getTokenizerAudit(), api.getPackPreview(8)]);
      setAudit(a);
      setPackPreview(p);
    } catch {
      // ignore if no project
    }
  };

  useEffect(() => {
    if (activeProject) loadAll();
  }, [activeProject]);

  const latestPrepJob = jobs.find((j) => j.kind === "prepare");
  useEffect(() => {
    if (latestPrepJob?.status === "completed") {
      loadAll();
      refreshArtifacts();
    }
  }, [latestPrepJob?.status, latestPrepJob?.job_id]);

  const handleTokenize = async () => {
    if (!sampleText.trim()) {
      showToast("error", "Enter text to tokenize.");
      return;
    }
    setTokenizing(true);
    try {
      const res = await api.tokenizeText(sampleText);
      setTokResult(res);
    } catch (err: any) {
      showToast("error", err?.message || "Tokenization failed — train the tokenizer first.");
    } finally {
      setTokenizing(false);
    }
  };

  const handleSave = async () => {
    try {
      await saveConfig();
      showToast("success", "Saved tokenizer & packer settings to fit.yaml.");
    } catch (err: any) {
      showToast("error", err?.message || "Failed to save fit.yaml");
    }
  };

  const handleRunStage = async (until: "tokenizer_streaming" | "tokenizer" | "pack") => {
    setLaunching(true);
    try {
      if (dirty) {
        if (validationErrors.length > 0) {
          showToast("error", "Fix configuration validation errors before running preparation.");
          return;
        }
        await saveConfig();
      }
      const job = await api.prepareData({ until, workers: 1 });
      await refreshJobs();
      showToast("info", `Started preparation job (${job.job_id}) until=${until}.`);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to launch prepare job");
    } finally {
      setLaunching(false);
    }
  };

  const tax = audit?.tax || {};
  const perLang = tax?.per_language || {};
  const zipfPoints = tax?.zipf?.top_ranks || tax?.zipf?.points || [];
  const vocabAlloc = tax?.vocab_allocation?.pct || {};

  const zipfOption = useMemo<EChartsOption | null>(() => {
    if (!Array.isArray(zipfPoints) || !zipfPoints.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      grid: { top: 24, right: 20, bottom: 32, left: 52 },
      xAxis: {
        type: "log",
        name: "Rank",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      yAxis: {
        type: "log",
        name: "Freq",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: [
        {
          name: "Token Frequency",
          type: "line",
          showSymbol: false,
          data: zipfPoints.map((pt: any, idx: number) => [
            pt.rank ?? idx + 1,
            Math.max(1, pt.freq ?? pt.count ?? 1),
          ]),
          lineStyle: { color: "#22D3EE", width: 2 },
        },
      ],
    };
  }, [zipfPoints]);

  const utilOption = useMemo<EChartsOption | null>(() => {
    const samples: number[] = packPreview?.utilization_samples || [];
    if (!samples.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      grid: { top: 20, right: 20, bottom: 32, left: 48 },
      xAxis: {
        type: "category",
        data: samples.map((_, i) => `S${i}`),
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        axisLabel: {
          color: "#94A3B8",
          fontFamily: "JetBrains Mono",
          fontSize: 10,
          formatter: "{value}%",
        },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: [
        {
          name: "Packing Utilization %",
          type: "bar",
          data: samples.map((u) => Number((u * 100).toFixed(2))),
          itemStyle: { color: "#10B981" },
        },
      ],
    };
  }, [packPreview]);

  const vocabAllocOption = useMemo<EChartsOption | null>(() => {
    const entries = Object.entries(vocabAlloc as Record<string, number>);
    if (!entries.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      grid: { top: 20, right: 20, bottom: 32, left: 48 },
      xAxis: {
        type: "category",
        data: entries.map(([k]) => k),
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      yAxis: {
        type: "value",
        axisLabel: {
          color: "#94A3B8",
          fontFamily: "JetBrains Mono",
          fontSize: 10,
          formatter: "{value}%",
        },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: [
        {
          name: "Vocab Share %",
          type: "bar",
          data: entries.map(([, v]) => Number(v)),
          itemStyle: { color: "#F59E0B" },
        },
      ],
    };
  }, [vocabAlloc]);

  const tokCfg = config?.data?.tokenizer;
  const packCfg = config?.data?.packing;
  const vocabAligned = tokCfg?.vocab_size ? tokCfg.vocab_size % 16 === 0 : false;

  const tokPlugins = plugins.tokenizer || [];
  const pretokPlugins = plugins.pretokenizer || [];
  const packerPlugins = plugins.packer || [];

  const activeTokDesc = tokPlugins.find((p) => p.name === tokCfg?.plugin);
  const activePretokDesc = pretokPlugins.find((p) => p.name === tokCfg?.pre_tokenizer);
  const activePackerDesc = packerPlugins.find((p) => p.name === packCfg?.plugin);

  const langWeights: Record<string, number> | null = tokCfg?.language_sampling_weights ?? null;
  const langWeightSum = langWeights
    ? Object.values(langWeights).reduce((acc, v) => acc + Number(v || 0), 0)
    : 1;

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 3, total: 9 }}
        icon={<Layers className="h-4 w-4" />}
        title="Tokenizer & Shard Packer"
        help="Configure how text is split into token IDs and packed into fixed-length training shards. Running any build stage reuses your cached clean corpus or dispatches to Mission Control."
        badge={audit?.available ? "READY" : dirty ? "UNSAVED" : undefined}
        badgeTone={audit?.available ? "success" : "warning"}
        actions={
          <>
            {dirty && (
              <Button
                variant="secondary"
                disabled={!activeProject || validationErrors.length > 0 || saving}
                loading={saving}
                onClick={handleSave}
                icon={<Save className="h-3.5 w-3.5" />}
              >
                Save YAML
              </Button>
            )}
            <Button
              variant="secondary"
              disabled={!activeProject || launching}
              onClick={() => handleRunStage("tokenizer")}
            >
              Clean + Tokenizer
            </Button>
            <Button
              variant="secondary"
              disabled={!activeProject || launching}
              onClick={() => handleRunStage("pack")}
            >
              Pack Now
            </Button>
            <Button
              variant="primary"
              data-guide-id="tokenizer-train-btn"
              disabled={!activeProject || launching}
              loading={launching}
              onClick={() =>
                openDispatchModal({
                  taskKind: "tokenize",
                  task: { streaming: true },
                  sourceLabel: "Tokenizer & Shard Packer",
                })
              }
              icon={<Play className="h-3 w-3" />}
            >
              Send to Queue
            </Button>
          </>
        }
        prevStep={{ label: "Data Lab", workspace: "data" }}
        nextStep={{ label: "Model & Config", workspace: "config" }}
      />

      <Toolbar className="text-[11px] font-mono tabular-nums">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="text-slate-400">
            Plugin: <b className="text-slate-100">{tokCfg?.plugin || "—"}</b>
          </span>
          <span className="text-slate-400">
            Pre-tokenizer: <b className="text-cyan-300">{tokCfg?.pre_tokenizer || "—"}</b>
          </span>
          <span className="text-slate-400">
            Packer: <b className="text-slate-100">{packCfg?.plugin || "—"}</b>
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-400">
            Vocab: <b className="text-slate-100">{tokCfg?.vocab_size?.toLocaleString() || "—"}</b>
            <Badge tone={vocabAligned ? "success" : "danger"}>
              {vocabAligned ? "%16 OK" : "%16 FAIL"}
            </Badge>
          </span>
          {audit?.available && (
            <span className="inline-flex items-center gap-1.5 text-slate-400">
              Cross-script glue:
              <Badge tone={(tax.cross_script_glue_token_count ?? 0) === 0 ? "success" : "danger"}>
                {tax.cross_script_glue_token_count ?? 0}
              </Badge>
            </span>
          )}
        </div>
      </Toolbar>

      <ResourceEstimateBox
        action="prepare"
        params={{ until: "tokenizer_streaming" }}
        allowChangeBucket={{
          bucket: "artifacts_dir",
          label: "Change Artifacts Folder…",
        }}
        title="Streaming Tokenizer Artifact Storage"
        compact
      />

      {latestPrepJob && (
        <JobProgressCard job={latestPrepJob} title="Tokenizer & Shard Preparation Job" />
      )}

      {validationErrors.length > 0 && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 space-y-1 text-xs font-mono text-rose-200">
          <div className="font-semibold text-rose-300">Configuration Validation Errors</div>
          {validationErrors.map((err, i) => (
            <div key={i}>
              • <b>{err.loc || "root"}</b>: {err.msg}
            </div>
          ))}
        </div>
      )}

      {config && tokCfg && packCfg && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
          <Panel
            padded={false}
            header={
              <SectionHeader
                title="Tokenizer & Pre-Tokenizer"
                help="Select the tokenizer algorithm, script-aware pre-tokenizer, vocabulary size (multiple of 16 for Tensor Cores), and optional per-language byte sampling weights."
              />
            }
          >
            <PanelSection>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-[11px] font-mono">
                <label className="text-slate-400">
                  <span className="ide-label block mb-1">Tokenizer Plugin</span>
                  <select
                    value={tokCfg.plugin}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.tokenizer.plugin = e.target.value;
                        draft.data.tokenizer.params = {};
                      })
                    }
                    className="ide-input w-full"
                  >
                    {tokPlugins.map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="text-slate-400">
                  <span className="ide-label block mb-1">Pre-Tokenizer</span>
                  <select
                    value={tokCfg.pre_tokenizer}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.tokenizer.pre_tokenizer = e.target.value;
                        draft.data.tokenizer.pre_tokenizer_params = {};
                      })
                    }
                    className="ide-input w-full"
                  >
                    {pretokPlugins.map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="text-slate-400">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Vocab Size
                    <HelpTooltip text="Must be a multiple of 16 for GPU matrix alignment." />
                  </span>
                  <input
                    type="number"
                    step={16}
                    min={256}
                    value={tokCfg.vocab_size}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.tokenizer.vocab_size = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full tabular-nums"
                  />
                </label>

                <label className="text-slate-400">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Sample Budget (GB)
                    <HelpTooltip text="Maximum UTF-8 bytes streamed from training data to fit the tokenizer while keeping RAM bounded." />
                  </span>
                  <input
                    type="number"
                    step={0.1}
                    min={0.01}
                    value={tokCfg.sample_gb}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.tokenizer.sample_gb = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full tabular-nums"
                  />
                </label>

                <label className="flex items-center gap-2 pt-5 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(tokCfg.byte_fallback)}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.tokenizer.byte_fallback = e.target.checked;
                      })
                    }
                    className="accent-cyan-400"
                  />
                  Byte fallback
                  <HelpTooltip text="Reserves 256 raw byte tokens so rare characters and emojis never become <unk>." />
                </label>

                <label className="text-slate-400 col-span-2 sm:col-span-3">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Special Tokens
                    <HelpTooltip text="Comma-separated special tokens in order: index 0 = BOS, 1 = EOS, 2 = PAD." />
                  </span>
                  <input
                    value={(tokCfg.special_tokens || []).join(", ")}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        const list = e.target.value
                          .split(",")
                          .map((s) => s.trim())
                          .filter(Boolean);
                        if (list.length) draft.data.tokenizer.special_tokens = list;
                      })
                    }
                    className="ide-input w-full"
                  />
                </label>
              </div>
            </PanelSection>

            <PanelSection className="space-y-2 bg-fit-canvas/30">
              <div className="text-[11px] font-mono text-slate-400">
                {tokCfg.plugin} parameters
              </div>
              <SchemaParamEditor
                columns={2}
                schema={activeTokDesc?.parameters}
                values={tokCfg.params || {}}
                excludeKeys={["vocab_size", "special_tokens", "byte_fallback"]}
                onChange={(nextParams) =>
                  patchConfig((draft) => {
                    draft.data.tokenizer.params = nextParams;
                  })
                }
              />
            </PanelSection>

            <PanelSection className="space-y-2 bg-fit-canvas/30">
              <div className="text-[11px] font-mono text-slate-400">
                {tokCfg.pre_tokenizer} parameters
              </div>
              <SchemaParamEditor
                columns={2}
                schema={activePretokDesc?.parameters}
                values={tokCfg.pre_tokenizer_params || {}}
                onChange={(nextParams) =>
                  patchConfig((draft) => {
                    draft.data.tokenizer.pre_tokenizer_params = nextParams;
                  })
                }
              />
            </PanelSection>

            <PanelSection className="space-y-2 text-[11px] font-mono">
              <div className="flex items-center justify-between gap-2">
                <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={langWeights !== null}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        if (e.target.checked) {
                          const langs: string[] = draft.language_profile?.languages || ["th", "en"];
                          const w = Number((1 / langs.length).toFixed(4));
                          const map: Record<string, number> = {};
                          let rem = 1;
                          langs.forEach((l, i) => {
                            if (i === langs.length - 1) map[l] = Number(rem.toFixed(4));
                            else {
                              map[l] = w;
                              rem -= w;
                            }
                          });
                          draft.data.tokenizer.language_sampling_weights = map;
                        } else {
                          draft.data.tokenizer.language_sampling_weights = null;
                        }
                      })
                    }
                    className="accent-cyan-400"
                  />
                  Explicit language byte weights
                  <HelpTooltip text="Balances tokenizer training by UTF-8 byte share (e.g. 0.55 Thai / 0.45 English) so multi-byte scripts are represented fairly." />
                </label>
                {langWeights && (
                  <Badge tone={Math.abs(langWeightSum - 1) < 1e-4 ? "success" : "danger"}>
                    sum={langWeightSum.toFixed(4)}
                  </Badge>
                )}
              </div>
              {langWeights && (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {Object.entries(langWeights).map(([lang, weight]) => (
                    <label key={lang} className="text-slate-400">
                      <span className="ide-label block mb-1">{lang}</span>
                      <input
                        type="number"
                        step={0.05}
                        min={0}
                        max={1}
                        value={weight}
                        onChange={(e) =>
                          patchConfig((draft) => {
                            draft.data.tokenizer.language_sampling_weights[lang] = Number(
                              e.target.value,
                            );
                          })
                        }
                        className="ide-input w-full tabular-nums"
                      />
                    </label>
                  ))}
                </div>
              )}
            </PanelSection>
          </Panel>

          <Panel
            padded={false}
            header={
              <SectionHeader
                title="Sequence Packer & Validation Splits"
                help="Controls how tokenized documents are packed into fixed-length binary shards and which held-out language splits are reserved for validation loss tracking."
              />
            }
          >
            <PanelSection>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-[11px] font-mono">
                <label className="text-slate-400">
                  <span className="ide-label block mb-1">Packer Plugin</span>
                  <select
                    value={packCfg.plugin}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.packing.plugin = e.target.value;
                        draft.data.packing.params = {};
                      })
                    }
                    className="ide-input w-full"
                  >
                    {packerPlugins.map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="text-slate-400">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Sequence Length
                    <HelpTooltip text="Context length per packed training sequence (e.g. 2048). Every packed sequence starts with BOS." />
                  </span>
                  <input
                    type="number"
                    min={4}
                    step={16}
                    value={packCfg.seq_len}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.packing.seq_len = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full tabular-nums"
                  />
                </label>

                <label className="text-slate-400">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Tokens per Shard
                    <HelpTooltip text="Target token count per shard_XXXX.bin memmap file before rolling over." />
                  </span>
                  <input
                    type="number"
                    min={4}
                    step={1024}
                    value={packCfg.shard_tokens}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.packing.shard_tokens = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full tabular-nums"
                  />
                </label>

                <label className="text-slate-400">
                  <span className="ide-label block mb-1">Shard Dtype</span>
                  <select
                    value={packCfg.dtype}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.packing.dtype = e.target.value;
                      })
                    }
                    className="ide-input w-full"
                  >
                    <option value="uint16">uint16 (vocab ≤ 65536)</option>
                    <option value="uint32">uint32 (large vocab)</option>
                  </select>
                </label>

                <label className="text-slate-400">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Val Holdout (MB)
                    <HelpTooltip text="Target MiB reserved per validation split (capped by max_holdout_fraction) before tokenizer training." />
                  </span>
                  <input
                    type="number"
                    min={0.01}
                    step={0.5}
                    value={packCfg.val_holdout_mb}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.packing.val_holdout_mb = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full tabular-nums"
                  />
                </label>

                <label className="flex items-center gap-2 pt-5 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(packCfg.doc_boundary_mask)}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        draft.data.packing.doc_boundary_mask = e.target.checked;
                      })
                    }
                    className="accent-cyan-400"
                  />
                  Doc boundary mask
                  <HelpTooltip text="Blocks attention across packed documents so Document B never attends to Document A." />
                </label>

                <label className="text-slate-400 col-span-2 sm:col-span-3">
                  <span className="ide-label inline-flex items-center gap-1 mb-1">
                    Validation Splits
                    <HelpTooltip text="Comma-separated held-out split names (e.g. th, en, code_switch). Generates val_<split>.bin files." />
                  </span>
                  <input
                    value={(packCfg.val_splits || []).join(", ")}
                    onChange={(e) =>
                      patchConfig((draft) => {
                        const splits = e.target.value
                          .split(",")
                          .map((s) => s.trim())
                          .filter(Boolean);
                        if (splits.length) {
                          draft.data.packing.val_splits = splits;
                          draft.telemetry_and_watchdog.eval_val_splits = splits;
                        }
                      })
                    }
                    className="ide-input w-full"
                  />
                </label>
              </div>
            </PanelSection>

            <PanelSection className="space-y-2 bg-fit-canvas/30">
              <div className="text-[11px] font-mono text-slate-400">
                {packCfg.plugin} parameters
              </div>
              <SchemaParamEditor
                columns={2}
                schema={activePackerDesc?.parameters}
                values={packCfg.params || {}}
                excludeKeys={["seq_len", "bos_id", "eos_id", "pad_id", "max_token_id"]}
                onChange={(nextParams) =>
                  patchConfig((draft) => {
                    draft.data.packing.params = nextParams;
                  })
                }
              />
            </PanelSection>
          </Panel>
        </div>
      )}

      <Panel
        header={
          <SectionHeader
            title="Interactive Token Inspector"
            help="Paste any Thai, English, or mixed text to see exact token boundaries, UTF-8 byte counts, and whether any byte fallback tokens fired."
            right={
              <Button
                variant="secondary"
                size="xs"
                onClick={handleTokenize}
                loading={tokenizing}
                disabled={!activeProject || !sampleText.trim()}
              >
                Tokenize Text
              </Button>
            }
          />
        }
        bodyClassName="space-y-2.5"
      >
        <InlineActivityBar active={tokenizing} label="Running tokenizer & UTF-8 byte inspection…" />
        <textarea
          value={sampleText}
          onChange={(e) => setSampleText(e.target.value)}
          placeholder="Paste Thai, English, or mixed text to inspect token splits and UTF-8 bytes…"
          rows={2}
          className="ide-textarea w-full"
        />
        <TokenColorizer
          tokens={tokResult?.tokens || []}
          charCount={tokResult?.char_count || 0}
          byteCount={tokResult?.byte_count || 0}
          byteFallbackCount={tokResult?.byte_fallback_count || 0}
        />
      </Panel>

      {audit?.available && (
        <Panel
          padded={false}
          header={
            <SectionHeader
              title="Cross-Lingual Tokenization Tax"
              help="Compares how efficiently the tokenizer compresses each language. Lower tokens/1k chars and lower byte fallback % mean longer effective context and faster training."
            />
          }
        >
          <div className="overflow-x-auto">
            <table className="ide-table">
              <thead>
                <tr>
                  <th>Language</th>
                  <th>Docs</th>
                  <th>Chars / Token</th>
                  <th>Bytes / Token</th>
                  <th>Tokens / 1k Chars</th>
                  <th>Byte Fallback %</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(perLang).map(([lang, m]: [string, any]) => (
                  <tr key={lang}>
                    <td className="text-cyan-300 font-medium">{lang}</td>
                    <td className="tabular-nums">{m.doc_count}</td>
                    <td className="tabular-nums">{m.chars_per_token?.toFixed(3)}</td>
                    <td className="tabular-nums">{m.bytes_per_token?.toFixed(3)}</td>
                    <td className="tabular-nums">{m.tokens_per_1k_chars?.toFixed(1)}</td>
                    <td className="tabular-nums">{m.byte_fallback_pct?.toFixed(3)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <ChartCard
          title="Zipf Token Frequency"
          subtitle="Log-log rank vs frequency"
          option={zipfOption}
          height={240}
          emptyMessage="Train tokenizer to populate Zipf distribution."
          exportRaw={tax?.zipf}
        />
        <ChartCard
          title="Vocabulary Allocation"
          subtitle="Thai vs Latin vs Digits vs Mixed/Byte"
          option={vocabAllocOption}
          height={240}
          emptyMessage="Train tokenizer to inspect script allocation."
          exportRaw={tax?.vocab_allocation}
        />
        <ChartCard
          title="Packed Sequence Utilization"
          subtitle="Sampled shard_0000 occupancy"
          option={utilOption}
          height={240}
          emptyMessage="Run pack stage to inspect sequence utilization."
          exportRaw={packPreview}
        />
      </div>

      {packPreview?.available && (
        <Panel
          header={
            <SectionHeader
              title="BOS-Aligned Packing Strip"
              meta={`seq_len=${packPreview.seq_len}`}
              help="Shows how individual documents fit inside each fixed-length training sequence with minimal padding waste."
              right={
                <span className="text-[11px] font-mono text-slate-400">
                  Val:{" "}
                  {(packPreview.validation_shards || [])
                    .map((v: any) => `${v.name} (${v.bytes}B)`)
                    .join(", ")}
                </span>
              }
            />
          }
          bodyClassName="space-y-1.5"
        >
          {(packPreview.sequences || []).map((seq: any) => {
            const docColors = [
              "bg-cyan-500/60",
              "bg-emerald-500/60",
              "bg-amber-500/60",
              "bg-indigo-500/60",
            ];
            return (
              <div key={seq.seq_idx} className="flex items-center gap-2">
                <span className="w-14 text-[11px] font-mono tabular-nums text-slate-400">
                  seq[{seq.seq_idx}]
                </span>
                <div className="flex-1 h-5 rounded-sm bg-fit-canvas border border-fit-border flex overflow-hidden">
                  {(seq.docs || []).map((d: any, idx: number) => {
                    const pct = (d.length / Math.max(packPreview.seq_len, 1)) * 100;
                    return (
                      <div
                        key={`${d.doc_id}-${idx}`}
                        style={{ width: `${pct}%` }}
                        title={`<BOS> ${d.doc_id} (${d.lang}, len=${d.length})`}
                        className={`${docColors[idx % docColors.length]} border-r border-slate-950 h-full text-[9px] font-mono text-white px-1 truncate leading-5`}
                      >
                        {d.doc_id}
                      </div>
                    );
                  })}
                  {seq.pad_tokens > 0 && (
                    <div
                      style={{
                        width: `${(seq.pad_tokens / Math.max(packPreview.seq_len, 1)) * 100}%`,
                      }}
                      title={`PAD (${seq.pad_tokens} tokens)`}
                      className="bg-slate-800 h-full"
                    />
                  )}
                </div>
                <span className="w-14 text-right text-[11px] font-mono tabular-nums text-emerald-300">
                  {(seq.utilization * 100).toFixed(1)}%
                </span>
              </div>
            );
          })}
        </Panel>
      )}
    </div>
  );
}
