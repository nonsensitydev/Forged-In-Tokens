import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Columns2,
  Download,
  FileText,
  FolderOpen,
  MessageSquare,
  Package,
  Play,
  Rocket,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Terminal,
  Wrench,
} from "lucide-react";
import { api } from "../api/client";
import { isJobActive, JobProgressCard } from "../components/JobProgressCard";
import { LiveGpuBar } from "../components/LiveGpuBar";
import { PathBrowserModal } from "../components/PathBrowserModal";
import { QueueTargetBar } from "../components/QueueTargetBar";
import { ResourceEstimateBox } from "../components/ResourceEstimateBox";
import { InlineActivityBar } from "../components/UiHelpers";
import { McpToolsDrawer, type McpServerItem } from "../components/playground/McpToolsDrawer";
import { TelemetryStrip, type TurnTelemetry } from "../components/playground/TelemetryStrip";
import {
  Badge,
  Button,
  HelpTooltip,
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

type PlaygroundMode = "chat" | "raw" | "compare";

interface CheckpointOption {
  id: string;
  run_id: string;
  step: number;
  phase: string;
  stage: string;
  path: string;
  abs_path?: string;
  mtp_capable?: boolean;
  mtp_num_predict?: number;
  mtp_source?: string | null;
  model_type?: string | null;
  is_hybrid?: boolean;
  default_chat_preset?: string;
  capabilities?: Record<string, any>;
}

interface ParsedToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

interface ChatTurn {
  id: string;
  role: "user" | "assistant" | "tool";
  content: string;
  reasoning_content?: string | null;
  thinking_level?: "off" | "low" | "medium" | "high";
  tool_calls?: ParsedToolCall[];
  tool_call_id?: string;
  tool_name?: string;
  tool_server?: string;
  tool_ok?: boolean;
  tool_latency_ms?: number;
  telemetry?: TurnTelemetry;
}

function stageTone(stage: string): BadgeTone {
  const s = (stage || "").toLowerCase();
  if (s.includes("lora") || s.includes("qlora")) return "info";
  if (s.includes("pretrained") || s.includes("sft") || s.includes("dpo")) return "success";
  if (s.includes("qat") || s.includes("prune")) return "warning";
  return "neutral";
}

function safeFormatArgs(raw: string): string {
  try {
    return JSON.stringify(JSON.parse(raw), null, 2);
  } catch {
    return raw;
  }
}

function safeParseArgsObj(raw: string): Record<string, any> {
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function makeId(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`;
}

const TEMPLATE_OPTIONS = [
  { value: "auto_chat", label: "Auto (detect checkpoint)" },
  { value: "qwen35_chat", label: "Qwen3.5 Chat (native XML tools)" },
  { value: "default_chat", label: "Default Chat (English)" },
  { value: "thai_chat", label: "Thai Chat (ภาษาไทย)" },
  { value: "role_tags", label: "Bracket Role Tags" },
];

export function Workspace9ExportPlayground() {
  const { activeProject } = useProjectStore();
  const { jobs, refreshJobs } = useTelemetryStore();
  const { showToast } = useUiStore();

  // Checkpoints & mode
  const [checkpoints, setCheckpoints] = useState<CheckpointOption[]>([]);
  const [selectedCkpt, setSelectedCkpt] = useState("");
  const [mode, setMode] = useState<PlaygroundMode>("chat");
  const [mcpDrawerOpen, setMcpDrawerOpen] = useState(false);

  // Generation parameters
  const [templatePreset, setTemplatePreset] = useState("auto_chat");
  const [systemPrompt, setSystemPrompt] = useState("You are a helpful, accurate assistant.");
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.95);
  const [topK, setTopK] = useState(40);
  const [repPenalty, setRepPenalty] = useState(1.0);
  const [maxTokens, setMaxTokens] = useState(256);
  const [seed, setSeed] = useState(1337);

  // MTP speculative decoding & Thinking level state
  const [useMtp, setUseMtp] = useState(false);
  const [mtpSteps, setMtpSteps] = useState(1);
  const [thinkingLevel, setThinkingLevel] = useState<"off" | "low" | "medium" | "high">("off");

  // Multi-turn chat state
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [executingToolId, setExecutingToolId] = useState<string | null>(null);
  const [manualToolInputs, setManualToolInputs] = useState<Record<string, string>>({});
  const abortRef = useRef<AbortController | null>(null);
  const chatScrollRef = useRef<HTMLDivElement | null>(null);

  // MCP servers & tools state
  const [mcpServers, setMcpServers] = useState<McpServerItem[]>([]);
  const [enabledMcpTools, setEnabledMcpTools] = useState<Record<string, boolean>>({});
  const [autoExecuteMcp, setAutoExecuteMcp] = useState(false);
  const [customToolsEnabled, setCustomToolsEnabled] = useState(false);
  const [customToolsJson, setCustomToolsJson] = useState("");

  // Raw completion state
  const [rawPrompt, setRawPrompt] = useState("");
  const [rawBusy, setRawBusy] = useState(false);
  const [rawRes, setRawRes] = useState<any | null>(null);
  const [inspectedTok, setInspectedTok] = useState<any | null>(null);

  // Compare mode state
  const [compareCkptIds, setCompareCkptIds] = useState<string[]>([]);
  const [comparePromptsText, setComparePromptsText] = useState(
    "อธิบายความแตกต่างระหว่าง AI และ Machine Learning แบบกระชับ\nWrite a 2-sentence summary of why sleep matters.",
  );
  const [comparing, setComparing] = useState(false);
  const [savedComparisons, setSavedComparisons] = useState<any[]>([]);
  const [activeComparison, setActiveComparison] = useState<any | null>(null);

  // Export state
  const [exportDir, setExportDir] = useState("");
  const [exportBrowserOpen, setExportBrowserOpen] = useState(false);
  const [arch, setArch] = useState<"llama" | "qwen2">("llama");
  const [hfRes, setHfRes] = useState<any | null>(null);
  const [ggufRes, setGgufRes] = useState<any | null>(null);
  const [modelCard, setModelCard] = useState("");

  const refreshMcpServers = useCallback(async () => {
    if (!activeProject) return;
    try {
      const res = await api.listMcpServers();
      const list: McpServerItem[] = res.servers || [];
      setMcpServers(list);
    } catch {
      setMcpServers([]);
    }
  }, [activeProject]);

  useEffect(() => {
    if (!activeProject) return;
    api
      .listPosttrainCheckpoints()
      .then((res) => {
        const list: CheckpointOption[] = res.checkpoints || [];
        setCheckpoints(list);
        if (list.length) {
          // Prefer Champion or latest checkpoint
          const preferred =
            list.find((c) => c.id.toLowerCase().includes("champion")) || list[list.length - 1];
          setSelectedCkpt(preferred.id);
          if (preferred.default_chat_preset) {
            setTemplatePreset(preferred.default_chat_preset);
          }
          if (list.length >= 2) {
            setCompareCkptIds([list[0].id, preferred.id]);
          } else {
            setCompareCkptIds([preferred.id]);
          }
        }
      })
      .catch(() => {
        api
          .listCheckpoints()
          .then((res) => {
            const list: CheckpointOption[] = res.checkpoints || [];
            setCheckpoints(list);
            if (list.length) setSelectedCkpt(list[list.length - 1].id);
          })
          .catch(() => setCheckpoints([]));
      });
    refreshMcpServers();
    api
      .listComparisons(15)
      .then((res) => {
        const items = res.comparisons || [];
        setSavedComparisons(items);
        if (items.length && !activeComparison) setActiveComparison(items[0]);
      })
      .catch(() => setSavedComparisons([]));
  }, [activeProject, refreshMcpServers]);

  const selectedCkptObj = useMemo(
    () => checkpoints.find((c) => c.id === selectedCkpt) || null,
    [checkpoints, selectedCkpt],
  );

  // Automatically disable MTP if user picks a checkpoint with no MTP capability
  useEffect(() => {
    if (!selectedCkptObj) return;
    if (!selectedCkptObj.mtp_capable) {
      setUseMtp(false);
    } else {
      const maxDraft = Math.max(1, (selectedCkptObj.mtp_num_predict || 2) - 1);
      setMtpSteps((prev) => Math.min(prev, maxDraft));
    }
    if (selectedCkptObj.default_chat_preset) {
      setTemplatePreset(selectedCkptObj.default_chat_preset);
    }
  }, [selectedCkptObj?.id]);

  // Auto-scroll chat canvas
  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [turns, chatBusy]);

  // Build active tools list + lookup map from tool name -> MCP server
  const { activeTools, mcpToolLookup } = useMemo(() => {
    const tools: Array<Record<string, any>> = [];
    const lookup = new Map<string, { serverId: string; serverName: string }>();

    for (const srv of mcpServers) {
      for (const t of srv.tools || []) {
        const key = `${srv.id}::${t.name}`;
        if (!enabledMcpTools[key]) continue;
        const openai = (srv.openai_tools || []).find((o) => o?.function?.name === t.name) || {
          type: "function",
          function: {
            name: t.name,
            description: t.description || "",
            parameters: t.inputSchema || { type: "object", properties: {} },
          },
        };
        tools.push(openai);
        lookup.set(t.name, { serverId: srv.id, serverName: srv.name });
      }
    }

    if (customToolsEnabled && customToolsJson.trim()) {
      try {
        const parsed = JSON.parse(customToolsJson);
        if (Array.isArray(parsed)) {
          for (const item of parsed) {
            if (item && typeof item === "object") tools.push(item);
          }
        }
      } catch {
        // Invalid custom JSON handled on send
      }
    }

    return { activeTools: tools, mcpToolLookup: lookup };
  }, [mcpServers, enabledMcpTools, customToolsEnabled, customToolsJson]);

  // Set of already-answered tool_call_ids
  const answeredToolCallIds = useMemo(() => {
    const s = new Set<string>();
    for (const t of turns) {
      if (t.role === "tool" && t.tool_call_id) s.add(t.tool_call_id);
    }
    return s;
  }, [turns]);

  const toApiMessages = (chatTurns: ChatTurn[]): Array<Record<string, any>> => {
    return chatTurns.map((t) => {
      if (t.role === "tool") {
        return {
          role: "tool",
          tool_call_id: t.tool_call_id,
          content: t.content,
        };
      }
      if (t.role === "assistant" && t.tool_calls && t.tool_calls.length > 0) {
        return {
          role: "assistant",
          content: t.content,
          tool_calls: t.tool_calls,
        };
      }
      return { role: t.role, content: t.content };
    });
  };

  const handleStop = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setChatBusy(false);
    setRawBusy(false);
    setComparing(false);
    showToast("info", "Cancelled active generation request.");
  };

  const handleResetChat = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setChatBusy(false);
    setTurns([]);
    setManualToolInputs({});
  };

  const runAssistantTurn = async (
    currentTurns: ChatTurn[],
    autoDepth = 0,
  ): Promise<void> => {
    if (!selectedCkpt) {
      showToast("error", "Select a checkpoint first.");
      return;
    }
    if (customToolsEnabled && customToolsJson.trim()) {
      try {
        const parsed = JSON.parse(customToolsJson);
        if (!Array.isArray(parsed)) throw new Error("Custom tools must be a JSON array.");
      } catch (err: any) {
        showToast("error", err?.message || "Invalid Custom JSON Tool Schemas");
        return;
      }
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setChatBusy(true);

    try {
      const res = await api.chatGenerate(
        {
          checkpoint_id: selectedCkpt,
          messages: toApiMessages(currentTurns),
          tools: activeTools.length > 0 ? activeTools : undefined,
          system_prompt: systemPrompt.trim() || undefined,
          template: templatePreset ? { preset: templatePreset } : undefined,
          max_new_tokens: maxTokens,
          temperature,
          top_p: topP,
          top_k: topK,
          repetition_penalty: repPenalty,
          seed,
          use_mtp: useMtp && Boolean(selectedCkptObj?.mtp_capable),
          mtp_steps: mtpSteps,
          thinking_level: thinkingLevel,
        },
        controller.signal,
      );

      const calls: ParsedToolCall[] = Array.isArray(res.tool_calls) ? res.tool_calls : [];
      const assistantTurn: ChatTurn = {
        id: makeId("asst"),
        role: "assistant",
        content: res.reply ?? "",
        reasoning_content: res.reasoning_content ?? null,
        thinking_level: res.thinking_level ?? thinkingLevel,
        tool_calls: calls.length > 0 ? calls : undefined,
        telemetry: {
          tokens_per_sec: res.tokens_per_sec,
          ttft_ms: res.ttft_ms,
          total_latency_s: res.total_latency_s,
          latency_ms: res.latency_ms,
          prompt_tokens: res.prompt_tokens,
          completion_tokens: res.completion_tokens ?? res.num_generated_tokens,
          peak_vram_gb: res.peak_vram_gb,
          quantized: res.quantized,
          stopped_by: res.stopped_by,
          mtp_requested: res.mtp_requested,
          mtp_active: res.mtp_active,
          mtp_steps: res.mtp_steps,
          mtp_accepted_tokens: res.mtp_accepted_tokens,
          mtp_total_drafts: res.mtp_total_drafts,
          mtp_acceptance_rate: res.mtp_acceptance_rate,
          mtp_note: res.mtp_note,
        },
      };

      const nextTurns = [...currentTurns, assistantTurn];
      setTurns(nextTurns);

      // Optional Auto-Execute for discovered MCP tools (capped at 4 rounds for safety)
      if (autoExecuteMcp && calls.length > 0 && autoDepth < 4) {
        const allMcp = calls.every((c) => mcpToolLookup.has(c.function.name));
        if (allMcp) {
          let updatedTurns = nextTurns;
          for (const call of calls) {
            const binding = mcpToolLookup.get(call.function.name)!;
            setExecutingToolId(call.id);
            const mcpRes = await api.callMcpTool({
              server_id: binding.serverId,
              tool_name: call.function.name,
              arguments: safeParseArgsObj(call.function.arguments),
            });
            setExecutingToolId(null);
            updatedTurns = [
              ...updatedTurns,
              {
                id: makeId("tool"),
                role: "tool",
                tool_call_id: call.id,
                tool_name: call.function.name,
                tool_server: binding.serverName,
                tool_ok: mcpRes.ok,
                tool_latency_ms: mcpRes.latency_ms,
                content: mcpRes.content_text || JSON.stringify(mcpRes.result ?? {}),
              },
            ];
            setTurns(updatedTurns);
          }
          await runAssistantTurn(updatedTurns, autoDepth + 1);
        }
      }
    } catch (err: any) {
      if (err?.name === "AbortError") return;
      showToast("error", err?.message || "Chat generation failed");
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setExecutingToolId(null);
      setChatBusy(false);
    }
  };

  const handleSendChat = async () => {
    const text = chatInput.trim();
    if (!text || chatBusy) return;
    setChatInput("");
    const userTurn: ChatTurn = {
      id: makeId("usr"),
      role: "user",
      content: text,
    };
    const nextTurns = [...turns, userTurn];
    setTurns(nextTurns);
    await runAssistantTurn(nextTurns, 0);
  };

  const handleExecuteMcpCall = async (call: ParsedToolCall, allSiblingCalls: ParsedToolCall[]) => {
    const binding = mcpToolLookup.get(call.function.name);
    if (!binding) {
      showToast("error", `No connected MCP server provides "${call.function.name}".`);
      return;
    }
    setExecutingToolId(call.id);
    try {
      const mcpRes = await api.callMcpTool({
        server_id: binding.serverId,
        tool_name: call.function.name,
        arguments: safeParseArgsObj(call.function.arguments),
      });
      const toolTurn: ChatTurn = {
        id: makeId("tool"),
        role: "tool",
        tool_call_id: call.id,
        tool_name: call.function.name,
        tool_server: binding.serverName,
        tool_ok: mcpRes.ok,
        tool_latency_ms: mcpRes.latency_ms,
        content: mcpRes.content_text || JSON.stringify(mcpRes.result ?? {}),
      };
      const nextTurns = [...turns, toolTurn];
      setTurns(nextTurns);

      // Once every sibling tool call on that assistant turn has a result, automatically continue model turn
      const answeredNow = new Set(answeredToolCallIds);
      answeredNow.add(call.id);
      const allDone = allSiblingCalls.every((c) => answeredNow.has(c.id));
      if (allDone) {
        await runAssistantTurn(nextTurns, 0);
      }
    } catch (err: any) {
      showToast("error", err?.message || "MCP tool execution failed");
    } finally {
      setExecutingToolId(null);
    }
  };

  const handleSubmitManualToolResult = async (
    call: ParsedToolCall,
    allSiblingCalls: ParsedToolCall[],
  ) => {
    const raw = (manualToolInputs[call.id] || "").trim();
    if (!raw) return;
    const toolTurn: ChatTurn = {
      id: makeId("tool"),
      role: "tool",
      tool_call_id: call.id,
      tool_name: call.function.name,
      tool_server: "manual",
      tool_ok: true,
      content: raw,
    };
    const nextTurns = [...turns, toolTurn];
    setTurns(nextTurns);
    setManualToolInputs((prev) => {
      const copy = { ...prev };
      delete copy[call.id];
      return copy;
    });
    const answeredNow = new Set(answeredToolCallIds);
    answeredNow.add(call.id);
    if (allSiblingCalls.every((c) => answeredNow.has(c.id))) {
      await runAssistantTurn(nextTurns, 0);
    }
  };

  // Raw completion handler
  const handleGenerateRaw = async () => {
    if (!rawPrompt.trim()) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setRawBusy(true);
    try {
      const res = await api.generateInference(
        {
          checkpoint_id: selectedCkpt || undefined,
          prompt: rawPrompt,
          max_new_tokens: maxTokens,
          temperature,
          top_p: topP,
          top_k: topK,
          repetition_penalty: repPenalty,
          seed,
          use_mtp: useMtp && Boolean(selectedCkptObj?.mtp_capable),
          mtp_steps: mtpSteps,
        },
        controller.signal,
      );
      setRawRes(res);
      setInspectedTok(res.tokens?.[0] || null);
    } catch (err: any) {
      if (err?.name === "AbortError") return;
      showToast("error", err?.message || "Raw completion failed");
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setRawBusy(false);
    }
  };

  // Side-by-side compare handler
  const handleRunCompare = async () => {
    const prompts = comparePromptsText
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    if (compareCkptIds.length < 2 || !prompts.length) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setComparing(true);
    try {
      const res = await api.compareCheckpoints(
        {
          checkpoints: compareCkptIds,
          prompts,
          system_prompt: systemPrompt.trim() || undefined,
          max_new_tokens: maxTokens,
          temperature,
          top_p: topP,
          top_k: topK,
          repetition_penalty: repPenalty,
          seed,
          use_mtp: useMtp,
          mtp_steps: mtpSteps,
          thinking_level: thinkingLevel,
          persist: true,
          async_job: false,
        },
        controller.signal,
      );
      if (res.comparison) {
        setActiveComparison(res.comparison);
        setSavedComparisons((prev) => [res.comparison, ...prev.filter((c) => c.comparison_id !== res.comparison.comparison_id)]);
        showToast("success", `Compared ${compareCkptIds.length} checkpoints across ${prompts.length} prompts.`);
      }
    } catch (err: any) {
      if (err?.name === "AbortError") return;
      showToast("error", err?.message || "Checkpoint comparison failed");
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setComparing(false);
    }
  };

  // Export handlers
  const latestExportJob = jobs.find((j) => j.kind === "export");
  const exportActive = isJobActive(latestExportJob);
  useEffect(() => {
    if (latestExportJob?.status !== "completed" || !latestExportJob.result) return;
    const res = latestExportJob.result;
    if (res.files && res.architecture) setHfRes(res);
    else if (res.hf_dir !== undefined) setGgufRes(res);
    else if (res.markdown !== undefined) setModelCard(res.markdown);
  }, [latestExportJob?.status, latestExportJob?.job_id]);

  const handleExportHf = async () => {
    try {
      const res = await api.exportHf({
        checkpoint_id: selectedCkpt || undefined,
        architecture: arch,
        output_dir: exportDir.trim() || undefined,
        async_job: true,
      });
      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Started HF export (${res.job.job_id}).`);
      } else {
        setHfRes(res);
        showToast("success", `Exported to ${res.output_dir}`);
      }
    } catch (err: any) {
      showToast("error", err?.message || "HF export failed");
    }
  };

  const handleExportGguf = async () => {
    try {
      const res = await api.exportGguf({
        checkpoint_id: selectedCkpt || undefined,
        output_dir: exportDir.trim() || undefined,
        async_job: true,
      });
      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Started GGUF check/export (${res.job.job_id}).`);
      } else {
        setGgufRes(res);
        showToast(res.available ? "success" : "info", res.available ? "Converted to GGUF." : "llama.cpp not installed.");
      }
    } catch (err: any) {
      showToast("error", err?.message || "GGUF failed");
    }
  };

  const handleModelCard = async () => {
    try {
      const res = await api.exportModelCard({
        checkpoint_id: selectedCkpt || undefined,
        output_dir: exportDir.trim() || undefined,
        async_job: true,
      });
      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Generating Model Card (${res.job.job_id})…`);
      } else {
        setModelCard(res.markdown);
        showToast("success", `Saved ${res.path}`);
      }
    } catch (err: any) {
      showToast("error", err?.message || "Model Card failed");
    }
  };

  const downloadModelCard = () => {
    const blob = new Blob([modelCard], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "MODEL_CARD.md";
    a.click();
  };

  const anyGenerating = chatBusy || rawBusy || comparing;
  const maxDraftOptions = Math.max(1, Math.min(4, (selectedCkptObj?.mtp_num_predict || 2) - 1));

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 9, total: 9 }}
        title="Testing, Playground & Export"
        icon={<Rocket className="h-4 w-4" />}
        help="Unified Inference Chat & Raw Completion workbench for pretraining, HF, SFT, LoRA, and DPO checkpoints with live GPU telemetry, MTP speculative decoding, MCP tool calling, and HF/GGUF export."
        prevStep={{ label: "Surgery", workspace: "surgery" }}
        nextStep={{ label: "SFT Training", workspace: "conversations" }}
      />

      {/* Live GPU Usage Strip */}
      <LiveGpuBar
        rightExtra={
          selectedCkptObj ? (
            <div className="flex items-center gap-1.5">
              <Badge tone={stageTone(selectedCkptObj.stage)}>
                {(selectedCkptObj.stage || "base").toUpperCase()}
              </Badge>
              {selectedCkptObj.model_type && (
                <Badge tone="neutral">{selectedCkptObj.model_type}</Badge>
              )}
              {selectedCkptObj.mtp_capable ? (
                <Badge tone="success">
                  <Sparkles className="h-2.5 w-2.5 mr-0.5 inline" />
                  MTP×{selectedCkptObj.mtp_num_predict || 2}
                </Badge>
              ) : (
                <Badge tone="neutral">No MTP</Badge>
              )}
            </div>
          ) : null
        }
      />

      {/* Unified Inference Toolbar */}
      <Toolbar>
        <div className="flex flex-wrap items-center justify-between gap-2 w-full">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <select
              aria-label="Active checkpoint"
              value={selectedCkpt}
              onChange={(e) => {
                setSelectedCkpt(e.target.value);
                setTurns([]);
                setRawRes(null);
              }}
              className="ide-input text-cyan-300 max-w-[340px]"
            >
              {!checkpoints.length && <option value="">No checkpoints available</option>}
              {checkpoints.map((c) => (
                <option key={c.id} value={c.id}>
                  [{(c.stage || c.phase || "base").toUpperCase()}] {c.id}
                  {c.step ? ` · s${c.step}` : ""}
                  {c.mtp_capable ? ` · MTP×${c.mtp_num_predict || 2}` : ""}
                </option>
              ))}
            </select>

            <SegmentedControl
              ariaLabel="Playground inference mode"
              value={mode}
              onChange={setMode}
              options={[
                { value: "chat", label: "Multi-Turn Chat", icon: <MessageSquare className="h-3 w-3" /> },
                { value: "raw", label: "Raw Completion", icon: <Terminal className="h-3 w-3" /> },
                { value: "compare", label: "Side-by-Side Compare", icon: <Columns2 className="h-3 w-3" /> },
              ]}
            />
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {mode === "chat" && (
              <Button
                size="sm"
                variant={mcpDrawerOpen || activeTools.length > 0 ? "primary" : "secondary"}
                icon={<Wrench className="h-3.5 w-3.5" />}
                onClick={() => setMcpDrawerOpen((v) => !v)}
              >
                MCP &amp; Tools{activeTools.length > 0 ? ` (${activeTools.length})` : ""}
              </Button>
            )}
            {anyGenerating ? (
              <Button
                size="sm"
                variant="danger"
                icon={<Square className="h-3 w-3" />}
                onClick={handleStop}
              >
                Stop
              </Button>
            ) : (
              <Button
                size="sm"
                variant="ghost"
                icon={<RotateCcw className="h-3 w-3" />}
                onClick={() => {
                  if (mode === "chat") handleResetChat();
                  else if (mode === "raw") {
                    setRawRes(null);
                    setInspectedTok(null);
                  }
                }}
              >
                Reset
              </Button>
            )}
          </div>
        </div>
      </Toolbar>

      {/* Main Unified Inference Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-stretch">
        {/* Left Controls Rail */}
        <Panel
          className="lg:col-span-3"
          padded={false}
          header={<SectionHeader title="Inference Controls" />}
        >
          <PanelSection className="space-y-3 text-xs">
            {mode !== "raw" && (
              <>
                <label className="block">
                  <span className="ide-label mb-1">Chat Template</span>
                  <select
                    aria-label="Chat template preset"
                    value={templatePreset}
                    onChange={(e) => setTemplatePreset(e.target.value)}
                    className="ide-input w-full"
                  >
                    {TEMPLATE_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block">
                  <span className="ide-label mb-1">System Prompt</span>
                  <textarea
                    rows={3}
                    value={systemPrompt}
                    onChange={(e) => setSystemPrompt(e.target.value)}
                    placeholder="Optional system instruction…"
                    className="ide-textarea"
                  />
                </label>
              </>
            )}

            <div className="grid grid-cols-2 gap-2 tabular-nums">
              <label className="block">
                <span className="ide-label mb-1">Temperature</span>
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={2}
                  value={temperature}
                  onChange={(e) => setTemperature(Math.max(0, Number(e.target.value) || 0))}
                  className="ide-input w-full"
                />
              </label>
              <label className="block">
                <span className="ide-label mb-1">Max Tokens</span>
                <input
                  type="number"
                  min={1}
                  max={2048}
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Math.max(1, Math.min(2048, Number(e.target.value) || 64)))}
                  className="ide-input w-full"
                />
              </label>
              <label className="block">
                <span className="ide-label mb-1">Top-P</span>
                <input
                  type="number"
                  step={0.05}
                  min={0.05}
                  max={1}
                  value={topP}
                  onChange={(e) => setTopP(Math.max(0.05, Math.min(1, Number(e.target.value) || 0.95)))}
                  className="ide-input w-full"
                />
              </label>
              <label className="block">
                <span className="ide-label mb-1">Top-K</span>
                <input
                  type="number"
                  min={0}
                  max={10000}
                  value={topK}
                  onChange={(e) => setTopK(Math.max(0, Number(e.target.value) || 0))}
                  className="ide-input w-full"
                />
              </label>
              <label className="block">
                <span className="ide-label mb-1">Rep. Penalty</span>
                <input
                  type="number"
                  step={0.05}
                  min={0.5}
                  max={2.5}
                  value={repPenalty}
                  onChange={(e) => setRepPenalty(Math.max(0.5, Number(e.target.value) || 1.0))}
                  className="ide-input w-full"
                />
              </label>
              <label className="block">
                <span className="ide-label mb-1">Seed</span>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 1337)}
                  className="ide-input w-full"
                />
              </label>
            </div>

            {/* MTP Speculative Decoding Controls */}
            <div className="pt-2.5 border-t border-fit-border space-y-2">
              <div className="flex items-center justify-between">
                <span className="ide-label inline-flex items-center gap-1">
                  <Sparkles className="h-3 w-3 text-cyan-400" />
                  MTP Speculative Decoding
                  <HelpTooltip
                    text={
                      selectedCkptObj?.mtp_capable
                        ? `Multi-Token Prediction supported via ${selectedCkptObj.mtp_source || "MTP heads"}. Verifies draft tokens losslessly against the trunk.`
                        : "Disabled: the selected checkpoint does not declare or include MTP head weights."
                    }
                  />
                </span>
                <Badge tone={selectedCkptObj?.mtp_capable ? (useMtp ? "success" : "info") : "neutral"}>
                  {selectedCkptObj?.mtp_capable
                    ? useMtp
                      ? "ON"
                      : "READY"
                    : "UNAVAILABLE"}
                </Badge>
              </div>

              <label
                className={`flex items-center gap-2 text-xs font-mono ${
                  selectedCkptObj?.mtp_capable
                    ? "text-slate-200 cursor-pointer"
                    : "text-slate-500 cursor-not-allowed"
                }`}
                title={
                  selectedCkptObj?.mtp_capable
                    ? "Enable lossless MTP speculative draft + verification"
                    : "Selected checkpoint has no MTP head weights"
                }
              >
                <input
                  type="checkbox"
                  checked={useMtp && Boolean(selectedCkptObj?.mtp_capable)}
                  disabled={!selectedCkptObj?.mtp_capable}
                  onChange={(e) => setUseMtp(e.target.checked)}
                  className="accent-cyan-400"
                />
                <span>Use MTP speculative heads</span>
              </label>

              {selectedCkptObj?.mtp_capable && (
                <label className="flex items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
                  <span>Draft steps</span>
                  <select
                    aria-label="MTP draft steps"
                    disabled={!useMtp}
                    value={mtpSteps}
                    onChange={(e) => setMtpSteps(Number(e.target.value) || 1)}
                    className="ide-input w-24"
                  >
                    {Array.from({ length: maxDraftOptions }, (_, i) => i + 1).map((n) => (
                      <option key={n} value={n}>
                        {n} step{n > 1 ? "s" : ""}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>

            <div className="pt-2.5 border-t border-fit-border space-y-2">
              <div className="flex items-center justify-between">
                <span className="ide-label inline-flex items-center gap-1">
                  Thinking Mode
                  <HelpTooltip text="Toggle chain-of-thought reasoning (<think>...</think>) Off, or select Low / Medium / High reasoning effort." />
                </span>
                <Badge tone={thinkingLevel === "off" ? "neutral" : "info"}>
                  {thinkingLevel.toUpperCase()}
                </Badge>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {(["off", "low", "medium", "high"] as const).map((lvl) => (
                  <button
                    key={lvl}
                    type="button"
                    onClick={() => {
                      setThinkingLevel(lvl);
                      if (lvl !== "off" && maxTokens < 512) {
                        setMaxTokens(lvl === "low" ? 512 : lvl === "medium" ? 1024 : 1536);
                      }
                    }}
                    className={`rounded-sm border px-2 py-1 text-[11px] font-mono uppercase transition ${
                      thinkingLevel === lvl
                        ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                        : "border-fit-border bg-fit-canvas text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {lvl}
                  </button>
                ))}
              </div>
            </div>
          </PanelSection>
        </Panel>

        {/* Center Playground Area */}
        <div
          className={
            mode === "chat" && mcpDrawerOpen ? "lg:col-span-6 flex flex-col" : "lg:col-span-9 flex flex-col"
          }
        >
          {/* MODE 1: MULTI-TURN CHAT */}
          {mode === "chat" && (
            <Panel
              padded={false}
              className="flex-1 flex flex-col min-h-[520px]"
              header={
                <SectionHeader
                  title="Unified Inference Chat"
                  badge={selectedCkptObj ? selectedCkptObj.id : undefined}
                  badgeTone="info"
                  right={
                    activeTools.length > 0 ? (
                      <div className="flex items-center gap-1.5 text-[10px] font-mono text-cyan-300">
                        <Wrench className="h-3 w-3" />
                        <span>
                          {activeTools.length} tool{activeTools.length === 1 ? "" : "s"} bound
                        </span>
                      </div>
                    ) : undefined
                  }
                />
              }
            >
              <div
                ref={chatScrollRef}
                className="flex-1 overflow-y-auto fit-scroll p-3.5 space-y-3 max-h-[540px]"
              >
                {!turns.length && (
                  <div className="py-16 text-center space-y-2">
                    <div className="text-xs font-mono text-slate-400">
                      Send a prompt to test{" "}
                      <span className="text-cyan-300">{selectedCkpt || "the active checkpoint"}</span>
                    </div>
                    <div className="text-[11px] font-mono text-slate-500">
                      Supports Qwen3.5 chat templates, MTP speculative verification, and MCP tool calling.
                    </div>
                  </div>
                )}

                {turns.map((turn) => (
                  <div
                    key={turn.id}
                    className={`flex flex-col ${turn.role === "user" ? "items-end" : "items-start"}`}
                  >
                    <div className="text-[10px] font-mono uppercase text-slate-500 mb-0.5 flex items-center gap-1.5">
                      <span>
                        {turn.role === "tool"
                          ? `Tool Result · ${turn.tool_name || turn.tool_call_id || "mcp"}`
                          : turn.role}
                      </span>
                      {turn.tool_server && <Badge tone="neutral">{turn.tool_server}</Badge>}
                      {turn.tool_latency_ms != null && (
                        <span className="tabular-nums">{turn.tool_latency_ms}ms</span>
                      )}
                    </div>

                    <div
                      className={`max-w-[90%] rounded-sm px-3 py-2 text-xs whitespace-pre-wrap leading-relaxed space-y-2 ${
                        turn.role === "user"
                          ? "bg-fit-elevated text-white border border-fit-border"
                          : turn.role === "tool"
                            ? turn.tool_ok === false
                              ? "bg-rose-500/10 text-rose-200 border-l-2 border-rose-500 font-mono text-[11px]"
                              : "bg-amber-500/10 text-amber-100 border-l-2 border-amber-400 font-mono text-[11px]"
                            : "bg-fit-canvas text-slate-100 border border-fit-border border-l-2 border-l-cyan-500"
                      }`}
                    >
                      {turn.reasoning_content && (
                        <details className="rounded border border-cyan-500/25 bg-fit-surface/70 px-2.5 py-1.5 text-[11px] text-slate-300">
                          <summary className="cursor-pointer font-mono text-[10px] uppercase text-cyan-300 select-none">
                            Thinking ({turn.thinking_level || "on"}) · {turn.reasoning_content.length} chars
                          </summary>
                          <div className="mt-1.5 whitespace-pre-wrap text-slate-400 border-t border-fit-border/60 pt-1.5">
                            {turn.reasoning_content}
                          </div>
                        </details>
                      )}
                      {turn.content && <div>{turn.content}</div>}

                      {/* Structured Tool Call Cards */}
                      {turn.tool_calls && turn.tool_calls.length > 0 && (
                        <div className="space-y-2 pt-1">
                          {turn.tool_calls.map((call) => {
                            const answered = answeredToolCallIds.has(call.id);
                            const binding = mcpToolLookup.get(call.function.name);
                            const running = executingToolId === call.id;
                            return (
                              <div
                                key={call.id}
                                className="rounded border border-cyan-500/35 bg-fit-surface p-2.5 space-y-2 font-mono text-[11px]"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex items-center gap-1.5">
                                    <Wrench className="h-3.5 w-3.5 text-cyan-400" />
                                    <span className="text-cyan-300 font-semibold">
                                      {call.function.name}
                                    </span>
                                    {binding ? (
                                      <Badge tone="info">{binding.serverName}</Badge>
                                    ) : (
                                      <Badge tone="neutral">Custom Schema</Badge>
                                    )}
                                  </div>
                                  {answered ? (
                                    <Badge tone="success">
                                      <CheckCircle2 className="h-2.5 w-2.5 mr-0.5 inline" />
                                      Executed
                                    </Badge>
                                  ) : binding ? (
                                    <Button
                                      size="xs"
                                      variant="primary"
                                      loading={running}
                                      disabled={chatBusy}
                                      icon={<Play className="h-2.5 w-2.5" />}
                                      onClick={() => handleExecuteMcpCall(call, turn.tool_calls!)}
                                    >
                                      Run via MCP
                                    </Button>
                                  ) : (
                                    <Badge tone="warning">Awaiting Result</Badge>
                                  )}
                                </div>

                                <pre className="rounded bg-fit-canvas border border-fit-border px-2 py-1.5 text-[10px] text-slate-200 overflow-x-auto">
                                  {safeFormatArgs(call.function.arguments)}
                                </pre>

                                {!answered && !binding && (
                                  <div className="flex items-center gap-1.5">
                                    <input
                                      value={manualToolInputs[call.id] || ""}
                                      onChange={(e) =>
                                        setManualToolInputs((prev) => ({
                                          ...prev,
                                          [call.id]: e.target.value,
                                        }))
                                      }
                                      placeholder='Provide JSON/text tool result (e.g. {"temp_c": 32})'
                                      className="ide-input flex-1 text-[11px]"
                                    />
                                    <Button
                                      size="xs"
                                      variant="secondary"
                                      disabled={!manualToolInputs[call.id]?.trim() || chatBusy}
                                      onClick={() =>
                                        handleSubmitManualToolResult(call, turn.tool_calls!)
                                      }
                                    >
                                      Return Result
                                    </Button>
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}

                      {turn.telemetry && <TelemetryStrip meta={turn.telemetry} />}
                    </div>
                  </div>
                ))}

                {chatBusy && (
                  <InlineActivityBar
                    active
                    label={
                      executingToolId
                        ? "Executing MCP tool…"
                        : useMtp && selectedCkptObj?.mtp_capable
                          ? `Generating with MTP speculative verification (${mtpSteps} step)…`
                          : "Generating response…"
                    }
                  />
                )}
              </div>

              <div className="border-t border-fit-border px-3 py-2.5 bg-fit-canvas/40 space-y-1.5">
                {activeTools.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1 text-[10px] font-mono text-slate-400">
                    <span>Tools:</span>
                    {activeTools.map((t, idx) => (
                      <Badge key={idx} tone="info">
                        {t?.function?.name || `tool_${idx}`}
                      </Badge>
                    ))}
                  </div>
                )}
                <div className="flex items-end gap-2">
                  <textarea
                    rows={2}
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        handleSendChat();
                      }
                    }}
                    placeholder="Type a message (Enter to send, Shift+Enter for newline)…"
                    className="ide-textarea flex-1 min-h-[40px] max-h-32"
                  />
                  {chatBusy ? (
                    <Button
                      size="md"
                      variant="danger"
                      icon={<Square className="h-3.5 w-3.5" />}
                      onClick={handleStop}
                    >
                      Stop
                    </Button>
                  ) : (
                    <Button
                      size="md"
                      variant="primary"
                      disabled={!chatInput.trim() || !checkpoints.length}
                      icon={<Send className="h-3.5 w-3.5" />}
                      onClick={handleSendChat}
                    >
                      Send
                    </Button>
                  )}
                </div>
              </div>
            </Panel>
          )}

          {/* MODE 2: RAW COMPLETION */}
          {mode === "raw" && (
            <Panel
              padded={false}
              className="flex-1 flex flex-col min-h-[520px]"
              header={
                <SectionHeader
                  title="Raw Completion & Token Probability Inspector"
                  help="Works on both scratch pretraining checkpoints and HF/post-trained checkpoints. Hover or click generated tokens to inspect top-5 probabilities and entropy."
                  right={
                    rawBusy ? (
                      <Button size="sm" variant="danger" icon={<Square className="h-3 w-3" />} onClick={handleStop}>
                        Stop
                      </Button>
                    ) : (
                      <Button
                        size="sm"
                        variant="primary"
                        disabled={!activeProject || !checkpoints.length || !rawPrompt.trim()}
                        icon={<Play className="h-3 w-3" />}
                        onClick={handleGenerateRaw}
                      >
                        Generate
                      </Button>
                    )
                  }
                />
              }
            >
              <PanelSection className="space-y-3 flex-1">
                <InlineActivityBar active={rawBusy} label="Generating raw completion…" detail={rawPrompt.slice(0, 60)} />
                <textarea
                  value={rawPrompt}
                  onChange={(e) => setRawPrompt(e.target.value)}
                  placeholder="Enter a raw text prefix for direct next-token completion…"
                  rows={4}
                  className="ide-textarea"
                />

                {rawRes && (
                  <div className="space-y-3">
                    <div className="rounded bg-fit-canvas border border-fit-border px-3 py-2.5 text-xs font-mono leading-relaxed whitespace-pre-wrap">
                      <span className="text-slate-400">{rawRes.prompt}</span>
                      <span className="text-emerald-300">{rawRes.generated_text}</span>
                    </div>

                    <TelemetryStrip meta={rawRes} />

                    <div className="flex flex-wrap gap-1">
                      {(rawRes.tokens || []).map((t: any, i: number) => {
                        const entHeat = Math.min(1, (t.entropy || 0) / 6);
                        return (
                          <button
                            key={i}
                            type="button"
                            onMouseEnter={() => setInspectedTok(t)}
                            onClick={() => setInspectedTok(t)}
                            style={{ backgroundColor: `rgba(34, 211, 238, ${0.12 + entHeat * 0.35})` }}
                            className="px-1.5 py-0.5 rounded border border-cyan-500/30 text-xs font-mono text-slate-100"
                          >
                            {(t.text || String(t.token_id)).replace(/ /g, "·")}
                          </button>
                        );
                      })}
                    </div>

                    {inspectedTok && (
                      <div className="text-xs font-mono space-y-1.5 pt-2 border-t border-fit-border">
                        <div className="text-cyan-300 tabular-nums">
                          {JSON.stringify(inspectedTok.text)} (id={inspectedTok.token_id}) · p=
                          {(inspectedTok.prob * 100).toFixed(2)}% · H={inspectedTok.entropy.toFixed(3)}
                        </div>
                        <div className="grid grid-cols-2 sm:grid-cols-5 divide-x divide-fit-border border border-fit-border rounded bg-fit-canvas">
                          {(inspectedTok.top_k || []).map((kItem: any, idx: number) => (
                            <div key={idx} className="px-2.5 py-1.5">
                              <div className="truncate text-slate-100">{JSON.stringify(kItem.text)}</div>
                              <div className="text-emerald-300 tabular-nums">
                                {(kItem.prob * 100).toFixed(2)}%
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </PanelSection>
            </Panel>
          )}

          {/* MODE 3: SIDE-BY-SIDE COMPARE */}
          {mode === "compare" && (
            <div className="space-y-3">
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-3 items-start">
                <Panel
                  className="xl:col-span-5"
                  padded={false}
                  header={<SectionHeader title="Select Checkpoints (2+)" badge={`${compareCkptIds.length}`} />}
                >
                  <div className="divide-y divide-fit-border max-h-52 overflow-y-auto fit-scroll">
                    {checkpoints.map((c) => {
                      const checked = compareCkptIds.includes(c.id);
                      return (
                        <label
                          key={c.id}
                          className="flex items-center gap-2 px-3 py-1.5 cursor-pointer hover:bg-fit-elevated/40 text-xs"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() =>
                              setCompareCkptIds((prev) =>
                                prev.includes(c.id) ? prev.filter((x) => x !== c.id) : [...prev, c.id],
                              )
                            }
                            className="accent-cyan-400"
                          />
                          <Badge tone={stageTone(c.stage)}>{(c.stage || "base").toUpperCase()}</Badge>
                          <span className="font-mono text-slate-100 truncate flex-1">{c.id}</span>
                          {c.mtp_capable && <Badge tone="success">MTP</Badge>}
                        </label>
                      );
                    })}
                  </div>
                </Panel>

                <Panel
                  className="xl:col-span-7"
                  padded={false}
                  header={<SectionHeader title="Shared Prompts (one per line)" />}
                >
                  <PanelSection className="space-y-2.5">
                    <textarea
                      rows={5}
                      value={comparePromptsText}
                      onChange={(e) => setComparePromptsText(e.target.value)}
                      className="ide-textarea"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <Button
                        size="sm"
                        variant="primary"
                        loading={comparing}
                        disabled={compareCkptIds.length < 2 || !comparePromptsText.trim()}
                        icon={<Columns2 className="h-3.5 w-3.5" />}
                        onClick={handleRunCompare}
                      >
                        Run Shared-Seed Comparison
                      </Button>
                      {savedComparisons.length > 0 && (
                        <select
                          aria-label="Saved comparisons"
                          value={activeComparison?.comparison_id || ""}
                          onChange={(e) => {
                            const found = savedComparisons.find((c) => c.comparison_id === e.target.value);
                            if (found) setActiveComparison(found);
                          }}
                          className="ide-input text-[11px]"
                        >
                          <option value="">Saved ({savedComparisons.length})</option>
                          {savedComparisons.map((c) => (
                            <option key={c.comparison_id} value={c.comparison_id}>
                              {c.comparison_id} ({c.checkpoints?.length || 0} ckpts · {c.rows?.length || 0} prompts)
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
                              {c.checkpoint_id}: {c.avg_generated_tokens} tok · {c.avg_latency_ms}ms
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
                          <th className="pl-3.5 w-60">Prompt</th>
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
                            <td className="pl-3.5 text-slate-200 whitespace-pre-wrap">
                              {(row.messages || []).map((m: any) => m.content).join("\n")}
                            </td>
                            {(activeComparison.checkpoints || []).map((c: any) => {
                              const cell = row.outputs?.[c.checkpoint_id];
                              return (
                                <td
                                  key={c.checkpoint_id}
                                  className="text-slate-200 whitespace-pre-wrap border-l border-fit-border pl-3"
                                >
                                  <div className="leading-relaxed">{cell?.reply || "(empty)"}</div>
                                  {cell && (
                                    <div className="mt-1.5 font-mono text-[10px] text-slate-500 tabular-nums">
                                      {cell.quantized && "NF4 · "}
                                      {cell.num_generated_tokens} tok · {cell.stopped_by} · {cell.latency_ms}ms
                                      {cell.reference_loss != null ? ` · NLL ${cell.reference_loss}` : ""}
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

        {/* Right MCP & Tools Drawer */}
        {mode === "chat" && mcpDrawerOpen && (
          <div className="lg:col-span-3 min-h-[520px]">
            <McpToolsDrawer
              servers={mcpServers}
              onRefreshServers={refreshMcpServers}
              enabledMcpTools={enabledMcpTools}
              onToggleMcpTool={(serverId, toolName) => {
                const key = `${serverId}::${toolName}`;
                setEnabledMcpTools((prev) => ({ ...prev, [key]: !prev[key] }));
              }}
              autoExecuteMcp={autoExecuteMcp}
              onToggleAutoExecute={setAutoExecuteMcp}
              customToolsJson={customToolsJson}
              onChangeCustomToolsJson={setCustomToolsJson}
              customToolsEnabled={customToolsEnabled}
              onToggleCustomTools={setCustomToolsEnabled}
              onClose={() => setMcpDrawerOpen(false)}
            />
          </div>
        )}
      </div>

      {/* Model Export Strip (HF Safetensors / GGUF / Model Card) */}
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Model Export"
            icon={<Package className="h-3.5 w-3.5" />}
            help="Export the selected checkpoint to HuggingFace safetensors, GGUF (via llama.cpp), or Model Card markdown."
            right={
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={exportDir}
                  onChange={(e) => setExportDir(e.target.value)}
                  placeholder="default exports folder"
                  className="ide-input w-48"
                />
                <Button
                  size="xs"
                  variant="secondary"
                  icon={<FolderOpen className="h-3 w-3 text-slate-400" />}
                  onClick={() => setExportBrowserOpen(true)}
                >
                  Browse…
                </Button>
                <QueueTargetBar
                  taskKind="export"
                  buildTask={() => ({ kind: "export", op: "hf" })}
                  sourceLabel="Export & Playground"
                  disabled={!activeProject || !checkpoints.length}
                  compact
                />
              </div>
            }
          />
        }
      >
        <PanelSection className="space-y-3">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <ResourceEstimateBox
              action="export"
              params={{ op: "hf", output_dir: exportDir.trim() || undefined }}
              allowChangeBucket={{ bucket: "exports_dir", label: "Exports drive…" }}
              title="HF Export"
              compact
            />
            <ResourceEstimateBox
              action="export"
              params={{ op: "gguf", output_dir: exportDir.trim() || undefined }}
              title="GGUF (F16/Q8/Q4)"
              compact
            />
          </div>

          {latestExportJob && <JobProgressCard job={latestExportJob} title="Model Export" compact />}

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
            <div className="rounded border border-fit-border bg-fit-canvas/50 p-3 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono text-slate-200">
                <span>HuggingFace Safetensors</span>
                <select
                  aria-label="Export architecture"
                  value={arch}
                  onChange={(e) => setArch(e.target.value as any)}
                  className="ide-input h-6 text-[11px]"
                >
                  <option value="llama">LlamaForCausalLM</option>
                  <option value="qwen2">Qwen2ForCausalLM</option>
                </select>
              </div>
              <Button
                size="sm"
                variant="primary"
                data-guide-id="export-hf-btn"
                className="w-full"
                disabled={!activeProject || !checkpoints.length || exportActive}
                onClick={handleExportHf}
              >
                Export HF Safetensors
              </Button>
              {hfRes && (
                <div className="text-[11px] font-mono text-emerald-300 break-all">
                  Saved {Object.keys(hfRes.files || {}).length} files → {hfRes.output_dir}
                </div>
              )}
            </div>

            <div className="rounded border border-fit-border bg-fit-canvas/50 p-3 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono text-slate-200">
                <span>GGUF (llama.cpp)</span>
                <HelpTooltip text="Runs convert_hf_to_gguf.py + llama-quantize (F16 / Q8_0 / Q4_K_M) when installed." />
              </div>
              <Button
                size="sm"
                variant="secondary"
                className="w-full"
                disabled={!activeProject || !checkpoints.length || exportActive}
                onClick={handleExportGguf}
              >
                Convert / Check GGUF
              </Button>
              {ggufRes && (
                <div className="text-[11px] font-mono text-slate-300 space-y-1">
                  <Badge tone={ggufRes.available ? "success" : "warning"}>
                    {ggufRes.available ? "CONVERTED" : "MANUAL STEP"}
                  </Badge>
                  {ggufRes.instructions && <div className="text-amber-200">{ggufRes.instructions}</div>}
                </div>
              )}
            </div>

            <div className="rounded border border-fit-border bg-fit-canvas/50 p-3 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono text-slate-200">
                <span className="inline-flex items-center gap-1.5">
                  <FileText className="h-3.5 w-3.5 text-slate-400" />
                  Model Card
                </span>
                {modelCard && (
                  <Button size="xs" variant="ghost" icon={<Download className="h-3 w-3" />} onClick={downloadModelCard}>
                    .md
                  </Button>
                )}
              </div>
              <Button
                size="sm"
                variant="secondary"
                className="w-full"
                disabled={!activeProject || !checkpoints.length || exportActive}
                onClick={handleModelCard}
              >
                Generate Model Card
              </Button>
              {modelCard && (
                <pre className="max-h-24 overflow-y-auto fit-scroll rounded bg-fit-canvas border border-fit-border p-2 text-[10px] font-mono text-slate-200 whitespace-pre-wrap">
                  {modelCard}
                </pre>
              )}
            </div>
          </div>
        </PanelSection>
      </Panel>

      <PathBrowserModal
        open={exportBrowserOpen}
        title="Select Export Folder"
        subtitle="Write exported models directly to this folder."
        mode="directory"
        initialPath={exportDir}
        selectLabel="Export Here"
        onClose={() => setExportBrowserOpen(false)}
        onSelect={(picked) => {
          setExportDir(picked);
          setExportBrowserOpen(false);
        }}
      />
    </div>
  );
}
