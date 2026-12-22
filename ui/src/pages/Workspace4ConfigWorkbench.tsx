import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  FileCode2,
  Plus,
  RotateCcw,
  Save,
  Sliders,
  Trash2,
} from "lucide-react";
import { ChartCard } from "../components/ChartCard";
import { MonacoYamlEditor } from "../components/MonacoYamlEditor";
import {
  Badge,
  Button,
  HelpTooltip,
  PageHeader,
  Panel,
  SplitPane,
  Toolbar,
} from "../components/ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useUiStore } from "../stores/useUiStore";
import { MODEL_PRESET_OPTIONS } from "../utils/presets";

type ConfigTab = "experiment" | "model" | "kernels" | "optimizer" | "telemetry";

const YAML_OPEN_KEY = "fit.config.yamlOpen";

export function Workspace4ConfigWorkbench() {
  const { activeProject, plugins } = useProjectStore();
  const {
    config,
    yamlText,
    calculator,
    changedLines,
    validationErrors,
    dirty,
    saving,
    composePresets,
    setYamlText,
    patchConfig,
    saveConfig,
    resetConfig,
  } = useConfigStore();
  const { showToast } = useUiStore();

  const [tab, setTab] = useState<ConfigTab>("model");
  const [yamlOpen, setYamlOpen] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(YAML_OPEN_KEY) === "1";
    } catch {
      return false;
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(YAML_OPEN_KEY, yamlOpen ? "1" : "0");
    } catch {
      // ignore
    }
  }, [yamlOpen]);

  const modelPreset = config?.presets?.model || "340m_deep_thin";
  const langPreset = config?.presets?.language || "th_en";

  const handleCompose = async (model: string, language: string, simple = false) => {
    try {
      await composePresets({ model, language, simple_llm: simple });
      showToast(
        "info",
        simple
          ? `Applied ~2M Quick Starter (${language}). Review & Save fit.yaml.`
          : `Composed ${model} × ${language}. Review & Save fit.yaml.`,
      );
    } catch (err: any) {
      showToast("error", err?.message || "Compose failed");
    }
  };

  const handleSave = async () => {
    try {
      await saveConfig();
      showToast("success", "Validated and saved fit.yaml.");
    } catch (err: any) {
      showToast("error", err?.message || "Failed to save config");
    }
  };

  const treemapOption = useMemo<EChartsOption | null>(() => {
    const bd = calculator?.parameters?.breakdown;
    if (!bd) return null;
    const data = Object.entries(bd).map(([group, vals]) => ({
      name: group,
      value: vals.total || 0,
    }));
    return {
      backgroundColor: "transparent",
      tooltip: {
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
        formatter: (p: any) => `${p.name}: <b>${Number(p.value).toLocaleString()}</b> params`,
      },
      series: [
        {
          type: "treemap",
          roam: false,
          nodeClick: false,
          breadcrumb: { show: false },
          label: {
            show: true,
            fontFamily: "JetBrains Mono",
            fontSize: 11,
            formatter: (p: any) => `${p.name}\n${(Number(p.value) / 1e6).toFixed(2)}M`,
          },
          itemStyle: { borderColor: "#0B0E14", borderWidth: 2 },
          data,
        },
      ],
    };
  }, [calculator]);

  const vramOption = useMemo<EChartsOption | null>(() => {
    const vram = calculator?.vram;
    if (!vram?.components) return null;
    const colors = ["#22D3EE", "#38BDF8", "#818CF8", "#F59E0B", "#10B981", "#64748B"];
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      legend: { type: "scroll", top: 6, textStyle: { color: "#CBD5E1", fontSize: 10 }, pageIconColor: "#22D3EE", pageTextStyle: { color: "#94A3B8" } },
      grid: { top: 48, right: 86, bottom: 28, left: 48 },
      xAxis: {
        type: "category",
        data: [`Est. ${vram.total_gb.toFixed(2)} GB`],
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        max: Math.ceil(Math.max(vram.gpu_vram_gb * 1.05, vram.total_gb * 1.1)),
        axisLabel: {
          color: "#94A3B8",
          fontFamily: "JetBrains Mono",
          fontSize: 10,
          formatter: (val: number) => `${Number(val.toFixed(1))}G`,
        },
        splitLine: { lineStyle: { color: "#1E2638" } },
      },
      series: vram.components.map((c, i) => ({
        name: c.name,
        type: "bar",
        stack: "vram",
        barWidth: 56,
        data: [c.gb],
        itemStyle: { color: colors[i % colors.length] },
        markLine:
          i === 0
            ? {
                symbol: "none",
                lineStyle: { type: "dashed", width: 1.5 },
                data: [
                  {
                    yAxis: vram.safety_limit_gb,
                    name: "88% Safety",
                    lineStyle: { color: "#F59E0B" },
                    label: { formatter: `88% (${vram.safety_limit_gb.toFixed(1)}G)`, color: "#F59E0B" },
                  },
                  {
                    yAxis: vram.gpu_vram_gb,
                    name: "Physical",
                    lineStyle: { color: "#F43F5E" },
                    label: { formatter: `GPU (${vram.gpu_vram_gb.toFixed(1)}G)`, color: "#F43F5E" },
                  },
                ],
              }
            : undefined,
      })),
    };
  }, [calculator]);

  const otherOptimPlugins = (plugins.optimizer || []).filter((p) =>
    ["adamw", "adamw_8bit", "lion"].includes(p.name),
  );

  const mainVisualPane = (
    <div className="space-y-3 min-w-0">
      {/* Unified Flat Top Metric Bar */}
      {calculator && (
        <Panel padded={false}>
          <div className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-fit-border text-xs font-mono tabular-nums">
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">Total Params</div>
              <div className="text-sm font-semibold text-cyan-300">
                {(calculator.parameters.total / 1e6).toFixed(2)}M
              </div>
              <div className="text-[10px] text-slate-500">
                non-emb {(calculator.parameters.non_embedding / 1e6).toFixed(2)}M
                {(calculator.parameters.loop_count ?? 1) > 1
                  ? ` · ${calculator.parameters.effective_depth}L eff`
                  : ""}
                {(calculator.parameters.mtp_num_predict ?? 1) > 1
                  ? ` · MTP-${calculator.parameters.mtp_num_predict}`
                  : ""}
              </div>
            </div>
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">Exact FLOPs / tok</div>
              <div className="text-sm font-semibold text-emerald-300">
                {(calculator.flops.exact_flops_per_tok / 1e9).toFixed(3)}G
              </div>
              <div className="text-[10px] text-slate-500">
                6N {(calculator.flops.approx_6n_total / 1e9).toFixed(3)}G
              </div>
            </div>
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">Est. Peak VRAM</div>
              <div
                className={`text-sm font-semibold ${
                  calculator.vram.fits_safety
                    ? "text-emerald-300"
                    : calculator.vram.fits_physical
                    ? "text-amber-300"
                    : "text-rose-400"
                }`}
              >
                {calculator.vram.total_gb.toFixed(2)} GB
              </div>
              <div className="text-[10px] text-slate-500">
                limit {calculator.vram.safety_limit_gb}G
              </div>
            </div>
            <div className="px-3.5 py-2 flex flex-col justify-center gap-1">
              <div className="text-[10px] uppercase text-slate-500">Tensor Core %16</div>
              <div>
                <Badge tone={calculator.vram.all_dims_fp8_aligned ? "success" : "warning"}>
                  {calculator.vram.all_dims_fp8_aligned ? "ALIGNED" : "CHECK DIMS"}
                </Badge>
              </div>
            </div>
          </div>
        </Panel>
      )}

      {/* Tabbed Form Editor */}
      {config && (
        <Panel
          padded={false}
          header={
            <div className="px-3 border-b border-fit-border flex flex-wrap items-center gap-1">
              {(
                [
                  ["experiment", "Experiment"],
                  ["model", "Model"],
                  ["kernels", "Precision & Kernels"],
                  ["optimizer", "Optimizer & Schedule"],
                  ["telemetry", "Telemetry & Watchdog"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTab(id)}
                  className={`px-2.5 py-2 text-xs font-medium border-b-2 transition-colors whitespace-nowrap ${
                    tab === id
                      ? "border-cyan-400 text-cyan-300"
                      : "border-transparent text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          }
        >
          <div className="p-3.5">
            {tab === "experiment" && (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                <label className="ide-label">
                  Run name
                  <input
                    value={config.experiment.run_name}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.experiment.run_name = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  />
                </label>
                <label className="ide-label">
                  Seed
                  <input
                    type="number"
                    min={0}
                    value={config.experiment.seed}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.experiment.seed = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  Device
                  <input
                    list="fit-device-options"
                    value={config.experiment.device}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.experiment.device = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  />
                  <datalist id="fit-device-options">
                    <option value="cuda:0" />
                    <option value="cuda:1" />
                    <option value="cpu" />
                  </datalist>
                </label>
                <label className="ide-label">
                  Training mode
                  <HelpTooltip text="scratch starts fresh; cpt continues from a parent checkpoint; dus expands layers from a parent checkpoint." />
                  <select
                    value={config.experiment.mode}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.experiment.mode = e.target.value;
                        if (e.target.value === "scratch") d.experiment.parent_checkpoint = null;
                      })
                    }
                    className="ide-input w-full mt-1"
                  >
                    <option value="scratch">scratch</option>
                    <option value="cpt">cpt</option>
                    <option value="dus">dus</option>
                  </select>
                </label>
                <label className="ide-label">
                  Telemetry level
                  <select
                    value={config.experiment.verbosity}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.experiment.verbosity = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1"
                  >
                    <option value={0}>0 · Loss &amp; speed</option>
                    <option value={1}>1 · + Gradients</option>
                    <option value={2}>2 · + Probes</option>
                    <option value={3}>3 · Max diagnostics</option>
                  </select>
                </label>
                <label className="ide-label">
                  Parent checkpoint
                  <input
                    disabled={config.experiment.mode === "scratch"}
                    value={config.experiment.parent_checkpoint || ""}
                    placeholder={config.experiment.mode === "scratch" ? "none" : "checkpoints/..."}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.experiment.parent_checkpoint = e.target.value.trim() || null;
                      })
                    }
                    className="ide-input w-full mt-1"
                  />
                </label>
                <label className="ide-label">
                  Language profile ID
                  <input
                    value={config.language_profile?.id || ""}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.presets.language = "custom";
                        d.language_profile.id = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  />
                </label>
                <label className="ide-label col-span-2">
                  Languages (comma-separated)
                  <input
                    value={(config.language_profile?.languages || []).join(", ")}
                    onChange={(e) =>
                      patchConfig((d) => {
                        const langs = e.target.value
                          .split(",")
                          .map((s) => s.trim())
                          .filter(Boolean);
                        if (langs.length) d.language_profile.languages = langs;
                      })
                    }
                    className="ide-input w-full mt-1"
                  />
                </label>
              </div>
            )}

            {tab === "model" && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <label className="ide-label">
                  d_model
                  <HelpTooltip text="Hidden width. Keep divisible by 16 for Tensor Cores." />
                  <input
                    type="number"
                    step={16}
                    value={config.model.d_model}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.presets.model = "custom";
                        d.model.d_model = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  n_layers
                  <input
                    type="number"
                    min={1}
                    value={config.model.n_layers}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.presets.model = "custom";
                        d.model.n_layers = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  n_heads
                  <input
                    type="number"
                    min={1}
                    value={config.model.n_heads}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.presets.model = "custom";
                        d.model.n_heads = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  n_kv_heads
                  <input
                    type="number"
                    min={1}
                    value={config.model.n_kv_heads}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.presets.model = "custom";
                        d.model.n_kv_heads = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  head_dim
                  <input
                    type="number"
                    step={16}
                    value={config.model.head_dim}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.presets.model = "custom";
                        d.model.head_dim = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  mlp_hidden_dim
                  <input
                    type="number"
                    step={16}
                    value={config.model.mlp_hidden_dim}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.presets.model = "custom";
                        d.model.mlp_hidden_dim = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  MLP type
                  <select
                    value={config.model.mlp_type}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.mlp_type = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  >
                    {(plugins.mlp || []).map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="ide-label">
                  Norm type
                  <select
                    value={config.model.norm_type}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.norm_type = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  >
                    {(plugins.norm || []).map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="ide-label">
                  norm_placement
                  <HelpTooltip text="pre normalizes before sublayers; olmo2_reordered normalizes outputs for extra stability." />
                  <select
                    value={config.model.norm_placement}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.norm_placement = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  >
                    <option value="pre">pre</option>
                    <option value="olmo2_reordered">olmo2_reordered</option>
                  </select>
                </label>
                <label className="ide-label">
                  Positional emb
                  <select
                    value={config.model.pos_emb}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.pos_emb = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  >
                    {(plugins.pos_emb || []).map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="ide-label">
                  rope_theta
                  <input
                    type="number"
                    step={10000}
                    min={10000}
                    max={500000}
                    value={config.model.rope_theta}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.rope_theta = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  init_scheme
                  <select
                    value={config.model.init_scheme}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.init_scheme = e.target.value;
                      })
                    }
                    className="ide-input w-full mt-1"
                  >
                    <option value="depth_scaled">depth_scaled</option>
                    <option value="gpt2">gpt2</option>
                    <option value="mup">mup</option>
                  </select>
                </label>
                <label className="ide-label">
                  norm_eps
                  <input
                    type="number"
                    step="any"
                    value={config.model.norm_eps}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.norm_eps = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="ide-label">
                  z_loss_weight
                  <HelpTooltip text="Keeps output logits bounded for stable BF16/FP8 training (1e-4 recommended)." />
                  <input
                    type="number"
                    step="any"
                    min={0}
                    value={config.model.z_loss_weight}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.z_loss_weight = Number(e.target.value);
                      })
                    }
                    className="ide-input w-full mt-1 tabular-nums"
                  />
                </label>
                <label className="flex items-center gap-2 pt-4 text-xs font-mono text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(config.model.qk_norm)}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.qk_norm = e.target.checked;
                      })
                    }
                    className="accent-cyan-400"
                  />
                  qk_norm
                </label>
                <label className="flex items-center gap-2 pt-4 text-xs font-mono text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(config.model.tie_embeddings)}
                    onChange={(e) =>
                      patchConfig((d) => {
                        d.model.tie_embeddings = e.target.checked;
                      })
                    }
                    className="accent-cyan-400"
                  />
                  tie_embeddings
                </label>

                {/* Looped Transformer & Multi-Token Prediction (MTP) */}
                <div className="col-span-2 sm:col-span-4 border-t border-fit-border pt-3 mt-1 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[11px] font-mono uppercase tracking-wider text-slate-300 inline-flex items-center gap-1">
                      Looped Transformer &amp; Multi-Token Prediction (MTP) — New Model
                      <HelpTooltip text="Configures recurrent depth and MTP heads for a fresh pretraining run from scratch. To retrofit an existing trained checkpoint instead, use Model Tuning → Loop & MTP. Save configuration before launching a run." />
                    </span>
                    <div className="flex items-center gap-1.5">
                      {(config.model.loop_count ?? 1) > 1 && (
                        <Badge tone="info">{config.model.loop_count}× looped</Badge>
                      )}
                      {(config.model.mtp_num_predict ?? 1) > 1 && (
                        <Badge tone="info">MTP-{config.model.mtp_num_predict}</Badge>
                      )}
                      <Button
                        size="xs"
                        variant="ghost"
                        onClick={() => {
                          useUiStore.getState().setTuningTab("arch");
                          useUiStore.getState().setWorkspace("tuning");
                        }}
                        title="Open Model Tuning → Loop & MTP to retrofit an existing checkpoint"
                      >
                        Adapt existing checkpoint →
                      </Button>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    <span className="ide-label mr-1">Pretraining presets</span>
                    {["Standard", "Two gated passes", "Two-token prediction"].map((label, index) => (
                      <Button key={label} variant="secondary" size="xs" onClick={() => patchConfig(d => {
                        d.model.loop_count = index === 1 ? 2 : 1;
                        d.model.loop_start_layer = null;
                        d.model.loop_end_layer = null;
                        d.model.loop_gate = index === 1;
                        d.model.loop_step_embedding = true;
                        d.model.mtp_num_predict = index === 2 ? 2 : 1;
                        d.model.mtp_loss_weight = 0.1;
                      })}>{label}</Button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                    <label className="ide-label">
                      Passes through shared layers
                      <HelpTooltip text="1 = standard Transformer. 2–32 repeats the middle core layers for recurrent depth." />
                      <input
                        type="number"
                        min={1}
                        max={32}
                        value={config.model.loop_count ?? 1}
                        onChange={(e) =>
                          patchConfig((d) => {
                            const val = Math.min(32, Math.max(1, Number(e.target.value) || 1));
                            d.model.loop_count = val;
                            if (val === 1) {
                              d.model.loop_start_layer = null;
                              d.model.loop_end_layer = null;
                            }
                          })
                        }
                        className="ide-input w-full mt-1 tabular-nums"
                      />
                    </label>
                    <label className="ide-label">
                      loop_start_layer
                      <HelpTooltip text="Inclusive start index of the looped core. Leave blank for auto (1 if n_layers >= 3 else 0)." />
                      <input
                        type="number"
                        min={0}
                        max={Math.max(0, (config.model.n_layers || 1) - 1)}
                        disabled={(config.model.loop_count ?? 1) <= 1}
                        placeholder="auto"
                        value={config.model.loop_start_layer ?? ""}
                        onChange={(e) =>
                          patchConfig((d) => {
                            d.model.loop_start_layer =
                              e.target.value.trim() === "" ? null : Number(e.target.value);
                          })
                        }
                        className="ide-input w-full mt-1 tabular-nums disabled:opacity-50"
                      />
                    </label>
                    <label className="ide-label">
                      loop_end_layer
                      <HelpTooltip text="Exclusive end index of the looped core. Leave blank for auto (n_layers - 1 if n_layers >= 3)." />
                      <input
                        type="number"
                        min={1}
                        max={config.model.n_layers || 1}
                        disabled={(config.model.loop_count ?? 1) <= 1}
                        placeholder="auto"
                        value={config.model.loop_end_layer ?? ""}
                        onChange={(e) =>
                          patchConfig((d) => {
                            d.model.loop_end_layer =
                              e.target.value.trim() === "" ? null : Number(e.target.value);
                          })
                        }
                        className="ide-input w-full mt-1 tabular-nums disabled:opacity-50"
                      />
                    </label>
                    <div className="flex flex-col justify-end gap-1.5 pb-1">
                      <label className="flex items-center gap-2 text-xs font-mono text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          disabled={(config.model.loop_count ?? 1) <= 1}
                          checked={Boolean(config.model.loop_gate)}
                          onChange={(e) =>
                            patchConfig((d) => {
                              d.model.loop_gate = e.target.checked;
                            })
                          }
                          className="accent-cyan-400"
                        />
                        loop_gate
                      </label>
                      <label className="flex items-center gap-2 text-xs font-mono text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          disabled={(config.model.loop_count ?? 1) <= 1}
                          checked={config.model.loop_step_embedding !== false}
                          onChange={(e) =>
                            patchConfig((d) => {
                              d.model.loop_step_embedding = e.target.checked;
                            })
                          }
                          className="accent-cyan-400"
                        />
                        loop_step_emb
                      </label>
                    </div>
                    <label className="ide-label">
                      mtp_num_predict
                      <HelpTooltip text="1 = standard next-token prediction. 2–8 adds sequential MTP modules predicting t+1..t+k." />
                      <input
                        type="number"
                        min={1}
                        max={8}
                        value={config.model.mtp_num_predict ?? 1}
                        onChange={(e) =>
                          patchConfig((d) => {
                            d.model.mtp_num_predict = Math.min(
                              8,
                              Math.max(1, Number(e.target.value) || 1),
                            );
                          })
                        }
                        className="ide-input w-full mt-1 tabular-nums"
                      />
                    </label>
                    <label className="ide-label">
                      mtp_loss_weight
                      <HelpTooltip text="Scaling weight λ applied to the mean MTP loss added to main cross-entropy loss (DeepSeek-V3 default: 0.3)." />
                      <input
                        type="number"
                        step="0.05"
                        min={0}
                        max={5}
                        disabled={(config.model.mtp_num_predict ?? 1) <= 1}
                        value={config.model.mtp_loss_weight ?? 0.3}
                        onChange={(e) =>
                          patchConfig((d) => {
                            d.model.mtp_loss_weight = Number(e.target.value);
                          })
                        }
                        className="ide-input w-full mt-1 tabular-nums disabled:opacity-50"
                      />
                    </label>
                  </div>
                </div>
              </div>
            )}

            {tab === "kernels" && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                  <label className="ide-label">
                    Compute dtype
                    <select
                      value={config.precision_and_kernels.compute_dtype}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.precision_and_kernels.compute_dtype = e.target.value;
                          if (e.target.value === "float32") {
                            d.precision_and_kernels.fp8_backend = "none";
                          }
                        })
                      }
                      className="ide-input w-full mt-1"
                    >
                      <option value="bfloat16">bfloat16</option>
                      <option value="float32">float32</option>
                    </select>
                  </label>
                  <label className="ide-label">
                    FP8 backend
                    <select
                      value={config.precision_and_kernels.fp8_backend}
                      disabled={config.precision_and_kernels.compute_dtype === "float32"}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.precision_and_kernels.fp8_backend = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1"
                    >
                      <option value="none">none</option>
                      <option value="torchao_float8">torchao_float8</option>
                      <option value="torchao_mxfp8">torchao_mxfp8</option>
                    </select>
                  </label>
                  <label className="ide-label">
                    Fused linear CE
                    <select
                      value={config.precision_and_kernels.fused_kernels.fused_linear_ce}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.precision_and_kernels.fused_kernels.fused_linear_ce = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1"
                    >
                      <option value="liger_cute">liger_cute</option>
                      <option value="liger_cutile">liger_cutile</option>
                      <option value="chunked_torch">chunked_torch</option>
                      <option value="eager">eager</option>
                    </select>
                  </label>
                  <label className="ide-label">
                    grad_checkpointing
                    <HelpTooltip text="Trades compute for lower GPU memory: none (fastest), selective (balanced), full (lowest VRAM)." />
                    <select
                      value={config.precision_and_kernels.grad_checkpointing}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.precision_and_kernels.grad_checkpointing = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1"
                    >
                      <option value="auto">auto</option>
                      <option value="none">none</option>
                      <option value="selective">selective</option>
                      <option value="full">full</option>
                    </select>
                  </label>
                  <label className="ide-label">
                    torch.compile mode
                    <select
                      value={config.precision_and_kernels.torch_compile.mode}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.precision_and_kernels.torch_compile.mode = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1"
                    >
                      <option value="default">default</option>
                      <option value="reduce-overhead">reduce-overhead</option>
                      <option value="max-autotune">max-autotune</option>
                      <option value="max-autotune-no-cudagraphs">max-autotune-no-cudagraphs</option>
                    </select>
                  </label>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 pt-2 border-t border-fit-border text-xs font-mono">
                  {[
                    ["liger_rmsnorm", (d: any) => d.precision_and_kernels.fused_kernels.liger_rmsnorm, (d: any, v: boolean) => { d.precision_and_kernels.fused_kernels.liger_rmsnorm = v; }],
                    ["liger_rope", (d: any) => d.precision_and_kernels.fused_kernels.liger_rope, (d: any, v: boolean) => { d.precision_and_kernels.fused_kernels.liger_rope = v; }],
                    ["liger_swiglu", (d: any) => d.precision_and_kernels.fused_kernels.liger_swiglu, (d: any, v: boolean) => { d.precision_and_kernels.fused_kernels.liger_swiglu = v; }],
                    ["force_eager_parity", (d: any) => d.precision_and_kernels.force_eager_parity, (d: any, v: boolean) => { d.precision_and_kernels.force_eager_parity = v; }],
                    ["torch_compile.enabled", (d: any) => d.precision_and_kernels.torch_compile.enabled, (d: any, v: boolean) => { d.precision_and_kernels.torch_compile.enabled = v; }],
                    ["torch_compile.dynamic", (d: any) => d.precision_and_kernels.torch_compile.dynamic, (d: any, v: boolean) => { d.precision_and_kernels.torch_compile.dynamic = v; }],
                  ].map(([label, getter, setter]: any) => (
                    <label key={label} className="flex items-center gap-2 text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(getter(config))}
                        onChange={(e) => patchConfig((d) => setter(d, e.target.checked))}
                        className="accent-cyan-400"
                      />
                      {label}
                    </label>
                  ))}
                </div>
              </div>
            )}

            {tab === "optimizer" && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                  <label className="ide-label">
                    2D matrix optimizer
                    <select
                      value={config.optimizer.matrix_2d.plugin}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.plugin = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1 text-cyan-300"
                    >
                      {(plugins.optimizer || []).map((p) => (
                        <option key={p.name} value={p.name}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="ide-label">
                    matrix_2d LR
                    <input
                      type="number"
                      step="any"
                      value={config.optimizer.matrix_2d.lr}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.lr = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    Ortho method
                    <select
                      value={config.optimizer.matrix_2d.ortho_method}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.ortho_method = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1"
                    >
                      <option value="polar_express">polar_express</option>
                      <option value="newton_schulz">newton_schulz</option>
                    </select>
                  </label>
                  <label className="ide-label">
                    ortho_steps
                    <input
                      type="number"
                      min={1}
                      max={20}
                      value={config.optimizer.matrix_2d.ortho_steps}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.ortho_steps = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    momentum
                    <input
                      type="number"
                      step={0.01}
                      min={0}
                      max={0.999}
                      value={config.optimizer.matrix_2d.momentum}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.momentum = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    weight_decay
                    <input
                      type="number"
                      step={0.005}
                      min={0}
                      value={config.optimizer.matrix_2d.weight_decay}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.weight_decay = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    QK-Clip tau
                    <input
                      type="number"
                      step={5}
                      min={1}
                      value={config.optimizer.matrix_2d.qk_clip.tau}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.qk_clip.tau = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    QK-Clip alpha
                    <input
                      type="number"
                      step={0.1}
                      min={0}
                      max={1}
                      value={config.optimizer.matrix_2d.qk_clip.alpha}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.qk_clip.alpha = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                </div>

                <div className="flex flex-wrap gap-4 text-xs font-mono text-slate-300">
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(config.optimizer.matrix_2d.cautious_wd)}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.cautious_wd = e.target.checked;
                        })
                      }
                      className="accent-cyan-400"
                    />
                    cautious_wd
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(config.optimizer.matrix_2d.qk_clip.enabled)}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.matrix_2d.qk_clip.enabled = e.target.checked;
                        })
                      }
                      className="accent-cyan-400"
                    />
                    qk_clip
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(config.optimizer.width_auto_scale)}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.width_auto_scale = e.target.checked;
                        })
                      }
                      className="accent-cyan-400"
                    />
                    width_auto_scale
                  </label>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-2.5 border-t border-fit-border">
                  <label className="ide-label">
                    Embed / 1D opt
                    <select
                      value={config.optimizer.other_params.plugin}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.other_params.plugin = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1"
                    >
                      {otherOptimPlugins.map((p) => (
                        <option key={p.name} value={p.name}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="ide-label">
                    other_params LR
                    <input
                      type="number"
                      step="any"
                      value={config.optimizer.other_params.lr}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.other_params.lr = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    beta1 / beta2
                    <div className="mt-1 flex gap-1">
                      <input
                        type="number"
                        step={0.01}
                        value={config.optimizer.other_params.betas[0]}
                        onChange={(e) =>
                          patchConfig((d) => {
                            d.optimizer.other_params.betas = [
                              Number(e.target.value),
                              d.optimizer.other_params.betas[1],
                            ];
                          })
                        }
                        className="ide-input w-1/2 tabular-nums"
                      />
                      <input
                        type="number"
                        step={0.01}
                        value={config.optimizer.other_params.betas[1]}
                        onChange={(e) =>
                          patchConfig((d) => {
                            d.optimizer.other_params.betas = [
                              d.optimizer.other_params.betas[0],
                              Number(e.target.value),
                            ];
                          })
                        }
                        className="ide-input w-1/2 tabular-nums"
                      />
                    </div>
                  </label>
                  <label className="ide-label">
                    other_params WD
                    <input
                      type="number"
                      step={0.01}
                      min={0}
                      value={config.optimizer.other_params.weight_decay}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.other_params.weight_decay = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-2.5 border-t border-fit-border">
                  <label className="ide-label">
                    LR schedule
                    <select
                      value={config.optimizer.schedule.plugin}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.schedule.plugin = e.target.value;
                        })
                      }
                      className="ide-input w-full mt-1 text-emerald-300"
                    >
                      {(plugins.schedule || []).map((p) => (
                        <option key={p.name} value={p.name}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="ide-label">
                    total_tokens
                    <input
                      type="number"
                      step={1024}
                      value={config.optimizer.schedule.total_tokens}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.schedule.total_tokens = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    warmup_tokens
                    <input
                      type="number"
                      step={256}
                      value={config.optimizer.schedule.warmup_tokens}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.schedule.warmup_tokens = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    decay_fraction
                    <input
                      type="number"
                      step={0.05}
                      min={0}
                      max={0.99}
                      value={config.optimizer.schedule.decay_fraction}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.schedule.decay_fraction = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    min_lr_ratio
                    <input
                      type="number"
                      step={0.01}
                      min={0}
                      max={1}
                      value={config.optimizer.schedule.min_lr_ratio}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.schedule.min_lr_ratio = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    target_tokens_per_step
                    <input
                      type="number"
                      step={config.data.packing.seq_len}
                      value={config.optimizer.batch.target_tokens_per_step}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.batch.target_tokens_per_step = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    micro_batch
                    <input
                      value={String(config.optimizer.batch.micro_batch_size)}
                      onChange={(e) =>
                        patchConfig((d) => {
                          const raw = e.target.value.trim();
                          if (raw === "auto" || raw === "") {
                            d.optimizer.batch.micro_batch_size = "auto";
                          } else {
                            const n = parseInt(raw, 10);
                            if (!Number.isNaN(n) && n > 0) {
                              d.optimizer.batch.micro_batch_size = n;
                            }
                          }
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                  <label className="ide-label">
                    grad_clip_norm
                    <input
                      type="number"
                      step={0.1}
                      min={0}
                      value={config.optimizer.batch.grad_clip_norm}
                      onChange={(e) =>
                        patchConfig((d) => {
                          d.optimizer.batch.grad_clip_norm = Number(e.target.value);
                        })
                      }
                      className="ide-input w-full mt-1 tabular-nums"
                    />
                  </label>
                </div>
              </div>
            )}

            {tab === "telemetry" && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                  {[
                    ["log_t0_every_steps", "T0 every"],
                    ["log_t1_every_steps", "T1 every"],
                    ["eager_probe_t2_every_steps", "T2 probe every"],
                    ["val_eval_every_steps", "Val eval every"],
                    ["samples_every_steps", "Samples every"],
                    ["checkpoint_every_tokens", "Ckpt tokens"],
                    ["keep_rolling_checkpoints", "Rolling ckpts"],
                    ["flight_recorder_steps", "Ring buffer"],
                    ["spike_sigma_threshold", "Spike sigma"],
                    ["max_consecutive_nans", "Max NaNs"],
                    ["thermal_pause_c", "Pause °C"],
                    ["thermal_resume_c", "Resume °C"],
                  ].map(([field, label]) => (
                    <label key={field} className="ide-label">
                      {label}
                      <input
                        type="number"
                        step={field === "spike_sigma_threshold" ? 0.5 : 1}
                        value={config.telemetry_and_watchdog[field]}
                        onChange={(e) =>
                          patchConfig((d) => {
                            d.telemetry_and_watchdog[field] = Number(e.target.value);
                          })
                        }
                        className="ide-input w-full mt-1 tabular-nums"
                      />
                    </label>
                  ))}
                </div>

                <div className="pt-2.5 border-t border-fit-border space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-mono text-slate-300 font-medium">
                      Probe Prompts ({(config.telemetry_and_watchdog.probe_prompts || []).length})
                    </span>
                    <Button
                      size="xs"
                      variant="secondary"
                      icon={<Plus className="h-3 w-3" />}
                      onClick={() =>
                        patchConfig((d) => {
                          const list = d.telemetry_and_watchdog.probe_prompts || [];
                          list.push({
                            id: `probe_${list.length + 1}`,
                            lang: "en",
                            text: "Enter prompt text",
                          });
                          d.telemetry_and_watchdog.probe_prompts = list;
                        })
                      }
                    >
                      Add Probe
                    </Button>
                  </div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto fit-scroll">
                    {(config.telemetry_and_watchdog.probe_prompts || []).map(
                      (p: any, idx: number) => (
                        <div key={idx} className="flex items-center gap-1.5">
                          <input
                            value={p.id}
                            onChange={(e) =>
                              patchConfig((d) => {
                                d.telemetry_and_watchdog.probe_prompts[idx].id = e.target.value;
                              })
                            }
                            className="ide-input w-24 text-cyan-300"
                          />
                          <select
                            value={p.lang}
                            onChange={(e) =>
                              patchConfig((d) => {
                                d.telemetry_and_watchdog.probe_prompts[idx].lang = e.target.value;
                              })
                            }
                            className="ide-input w-20"
                          >
                            <option value="th">th</option>
                            <option value="en">en</option>
                            <option value="mixed">mixed</option>
                            <option value="other">other</option>
                          </select>
                          <input
                            value={p.text}
                            onChange={(e) =>
                              patchConfig((d) => {
                                d.telemetry_and_watchdog.probe_prompts[idx].text = e.target.value;
                              })
                            }
                            className="ide-input flex-1 min-w-0"
                          />
                          <Button
                            size="xs"
                            variant="ghost"
                            className="px-1 text-slate-400 hover:text-rose-300"
                            onClick={() =>
                              patchConfig((d) => {
                                d.telemetry_and_watchdog.probe_prompts =
                                  d.telemetry_and_watchdog.probe_prompts.filter(
                                    (_: any, i: number) => i !== idx,
                                  );
                              })
                            }
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </div>
                      ),
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        </Panel>
      )}

      {/* Balanced Side-by-Side Analytics Charts */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <ChartCard
          title="Parameter Breakdown Treemap"
          subtitle="Updated live with presets"
          option={treemapOption}
          height={230}
          exportRaw={calculator?.parameters}
        />
        <ChartCard
          title="VRAM Budget Estimate"
          subtitle="Weights, grads, optimizer, logits & activations"
          option={vramOption}
          height={230}
          exportRows={calculator?.vram?.components}
        />
      </div>
    </div>
  );

  const yamlPane = (
    <Panel
      padded={false}
      header={
        <div className="px-3 py-2 border-b border-fit-border flex items-center justify-between text-xs font-mono">
          <span className="text-slate-200 flex items-center gap-1.5">
            <FileCode2 className="h-3.5 w-3.5 text-cyan-400" />
            fit.yaml
          </span>
          {changedLines.length > 0 && (
            <Badge tone="info">{changedLines.length} changed</Badge>
          )}
        </div>
      }
    >
      <MonacoYamlEditor
        value={yamlText}
        onChange={(val) => setYamlText(val)}
        changedLines={changedLines}
        errors={validationErrors}
        height={640}
      />
    </Panel>
  );

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 4, total: 9 }}
        title="Model & Config"
        icon={<Sliders className="h-4 w-4" />}
        help="Pick a Two-Axis model × language preset or edit every parameter visually. Toggle fit.yaml anytime for raw two-way YAML editing."
        badge={dirty ? "UNSAVED" : undefined}
        badgeTone="warning"
        actions={
          <>
            <Button
              size="sm"
              variant="secondary"
              data-guide-id="config-yaml-toggle"
              icon={<FileCode2 className="h-3.5 w-3.5 text-cyan-400" />}
              onClick={() => setYamlOpen((v) => !v)}
            >
              fit.yaml
              {(dirty || changedLines.length > 0) && (
                <span className="ml-0.5 inline-flex items-center gap-1">
                  <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                  {changedLines.length > 0 && (
                    <span className="text-[10px] text-amber-300 tabular-nums">
                      {changedLines.length}
                    </span>
                  )}
                </span>
              )}
            </Button>
            <Button size="sm" variant="ghost" disabled={!dirty} icon={<RotateCcw className="h-3.5 w-3.5" />} onClick={resetConfig}>
              Reset
            </Button>
            <Button
              size="sm"
              variant="secondary"
              loading={saving}
              disabled={!activeProject || validationErrors.length > 0}
              icon={<Save className="h-3.5 w-3.5" />}
              onClick={handleSave}
            >
              {dirty ? "Save fit.yaml" : "Saved"}
            </Button>
            <Button
              size="sm"
              variant="primary"
              disabled={!activeProject || validationErrors.length > 0}
              onClick={() =>
                useQueueStore.getState().openDispatchModal({
                  taskKind: "pretrain",
                  sourceLabel: "Model & Config",
                })
              }
            >
              Send to Queue
            </Button>
          </>
        }
        prevStep={{ label: "Tokenizer", workspace: "tokenizer" }}
        nextStep={{ label: "Prober", workspace: "probe" }}
      />

      {/* Two-Axis Preset Composer Toolbar */}
      <Toolbar>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-300 inline-flex items-center">
            Two-Axis Composer
            <HelpTooltip text="Combines any model scale preset (Starter 5M through 7B) with any language profile (Thai, English, or Bilingual) deterministically." />
          </span>
          <select
            aria-label="Model Scale Preset"
            data-guide-id="config-composer-preset"
            value={modelPreset}
            onChange={(e) => handleCompose(e.target.value, langPreset)}
            disabled={!activeProject}
            className="ide-input-md text-cyan-300"
          >
            {MODEL_PRESET_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          <span className="text-slate-500 font-mono text-xs">×</span>
          <select
            aria-label="Language Profile Preset"
            value={langPreset}
            onChange={(e) => handleCompose(modelPreset, e.target.value)}
            disabled={!activeProject}
            className="ide-input-md text-emerald-300"
          >
            <option value="th_en">Bilingual Thai + EN (th_en)</option>
            <option value="th">Thai (th)</option>
            <option value="en">English (en)</option>
            <option value="custom">Custom</option>
          </select>
        </div>
      </Toolbar>

      {validationErrors.length > 0 && (
        <div className="rounded border border-rose-500/40 bg-rose-950/20 px-3.5 py-2 space-y-1 text-xs font-mono text-rose-200">
          <div className="font-semibold text-rose-300">
            Schema Validation Errors ({validationErrors.length})
          </div>
          {validationErrors.map((err, i) => (
            <div key={i}>
              • <strong>{err.loc || "root"}</strong>: {err.msg}
            </div>
          ))}
        </div>
      )}

      <SplitPane
        left={mainVisualPane}
        right={yamlPane}
        rightOpen={yamlOpen}
        storageKey="fit.config.yamlWidthPct"
        defaultRightPct={40}
        minRightPct={26}
        maxRightPct={62}
      />
    </div>
  );
}
