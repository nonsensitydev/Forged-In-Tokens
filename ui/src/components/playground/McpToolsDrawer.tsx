import { useState } from "react";
import {
  CheckCircle2,
  Plug,
  Plus,
  RefreshCw,
  Server,
  ShieldAlert,
  Trash2,
  Wrench,
  X,
  XCircle,
} from "lucide-react";
import { api } from "../../api/client";
import { useUiStore } from "../../stores/useUiStore";
import { weatherTools } from "../../workspaces/toolSample";
import { Badge, Button, Panel, PanelSection, SectionHeader } from "../ui";

export interface McpToolItem {
  name: string;
  description?: string;
  inputSchema?: Record<string, any>;
}

export interface McpServerItem {
  id: string;
  name: string;
  transport: "http" | "stdio";
  url?: string | null;
  headers?: Record<string, string>;
  command?: string | null;
  args?: string[];
  env?: Record<string, string>;
  timeout_s?: number;
  enabled: boolean;
  last_status: "idle" | "connected" | "error";
  last_error?: string | null;
  last_checked_at?: string | null;
  tools: McpToolItem[];
  openai_tools?: Array<Record<string, any>>;
}

interface McpToolsDrawerProps {
  servers: McpServerItem[];
  onRefreshServers: () => Promise<void>;
  /** Keys formatted as `${serverId}::${toolName}` */
  enabledMcpTools: Record<string, boolean>;
  onToggleMcpTool: (serverId: string, toolName: string) => void;
  autoExecuteMcp: boolean;
  onToggleAutoExecute: (next: boolean) => void;
  customToolsJson: string;
  onChangeCustomToolsJson: (next: string) => void;
  customToolsEnabled: boolean;
  onToggleCustomTools: (next: boolean) => void;
  onClose?: () => void;
}

export function McpToolsDrawer({
  servers,
  onRefreshServers,
  enabledMcpTools,
  onToggleMcpTool,
  autoExecuteMcp,
  onToggleAutoExecute,
  customToolsJson,
  onChangeCustomToolsJson,
  customToolsEnabled,
  onToggleCustomTools,
  onClose,
}: McpToolsDrawerProps) {
  const { showToast } = useUiStore();
  const [adding, setAdding] = useState(false);
  const [saving, setSaving] = useState(false);
  const [discoveringId, setDiscoveringId] = useState<string | null>(null);

  const [name, setName] = useState("");
  const [transport, setTransport] = useState<"http" | "stdio">("http");
  const [url, setUrl] = useState("http://127.0.0.1:8080/mcp");
  const [headersJson, setHeadersJson] = useState("");
  const [command, setCommand] = useState("python");
  const [argsText, setArgsText] = useState("");
  const [timeoutS, setTimeoutS] = useState(15);

  const handleSaveServer = async () => {
    if (!name.trim()) {
      showToast("error", "Enter a server name.");
      return;
    }
    let headers: Record<string, string> = {};
    if (transport === "http" && headersJson.trim()) {
      try {
        const parsed = JSON.parse(headersJson);
        if (typeof parsed !== "object" || Array.isArray(parsed) || !parsed) {
          throw new Error("Headers must be a JSON object.");
        }
        headers = parsed;
      } catch (err: any) {
        showToast("error", err?.message || "Invalid headers JSON");
        return;
      }
    }

    setSaving(true);
    try {
      const res = await api.upsertMcpServer({
        name: name.trim(),
        transport,
        url: transport === "http" ? url.trim() : undefined,
        headers,
        command: transport === "stdio" ? command.trim() : undefined,
        args:
          transport === "stdio"
            ? argsText
                .split(/\s+/)
                .map((s) => s.trim())
                .filter(Boolean)
            : [],
        timeout_s: timeoutS,
      });
      await onRefreshServers();
      setAdding(false);
      setName("");
      setHeadersJson("");
      setArgsText("");
      showToast("success", `Saved MCP server "${res.server?.name || name}".`);
      if (res.server?.id) {
        await handleDiscover(res.server.id);
      }
    } catch (err: any) {
      showToast("error", err?.message || "Failed to save MCP server");
    } finally {
      setSaving(false);
    }
  };

  const handleDiscover = async (serverId: string) => {
    setDiscoveringId(serverId);
    try {
      const res = await api.discoverMcpServer(serverId);
      await onRefreshServers();
      if (res.ok) {
        showToast("success", `Discovered ${res.tools?.length || 0} tool(s) (${res.latency_ms}ms).`);
      } else {
        showToast("error", res.error || "MCP discovery failed");
      }
    } catch (err: any) {
      showToast("error", err?.message || "MCP discovery failed");
    } finally {
      setDiscoveringId(null);
    }
  };

  const handleDelete = async (serverId: string, srvName: string) => {
    try {
      await api.deleteMcpServer(serverId);
      await onRefreshServers();
      showToast("info", `Removed MCP server "${srvName}".`);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to delete MCP server");
    }
  };

  const enabledCount = Object.values(enabledMcpTools).filter(Boolean).length;

  return (
    <Panel
      padded={false}
      className="h-full flex flex-col"
      header={
        <SectionHeader
          title="MCP & Tools"
          icon={<Wrench className="h-3.5 w-3.5" />}
          badge={enabledCount > 0 ? `${enabledCount} active` : undefined}
          badgeTone={enabledCount > 0 ? "info" : "neutral"}
          help="Connect HTTP/SSE or local stdio MCP servers (persisted per-project in mcp_servers.json) and toggle discovered tools for this chat session."
          right={
            <div className="flex items-center gap-1">
              <Button
                size="xs"
                variant="secondary"
                icon={<Plus className="h-3 w-3" />}
                onClick={() => setAdding((v) => !v)}
              >
                {adding ? "Cancel" : "Add"}
              </Button>
              {onClose && (
                <button
                  type="button"
                  onClick={onClose}
                  className="p-1 text-slate-400 hover:text-white"
                  aria-label="Close MCP drawer"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          }
        />
      }
    >
      <div className="overflow-y-auto fit-scroll flex-1 divide-y divide-fit-border">
        {/* Safety execution policy */}
        <PanelSection className="py-2 bg-fit-canvas/40">
          <label className="flex items-start gap-2 cursor-pointer text-xs">
            <input
              type="checkbox"
              checked={autoExecuteMcp}
              onChange={(e) => onToggleAutoExecute(e.target.checked)}
              className="mt-0.5 accent-cyan-400"
            />
            <div className="min-w-0">
              <div className="font-mono text-slate-200 flex items-center gap-1.5">
                Auto-execute MCP tool calls
                <Badge tone={autoExecuteMcp ? "warning" : "neutral"}>
                  {autoExecuteMcp ? "AUTO" : "MANUAL"}
                </Badge>
              </div>
              <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                {autoExecuteMcp
                  ? "Automatically executes discovered MCP tools and returns results to the model."
                  : "Default safe mode: inspect every <tool_call> and click Run via MCP to execute."}
              </div>
            </div>
          </label>
        </PanelSection>

        {/* Add Server Form */}
        {adding && (
          <PanelSection className="space-y-2 bg-fit-elevated/30 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-mono font-semibold text-cyan-300">New MCP Server</span>
              <span className="text-[10px] font-mono text-slate-500">mcp_servers.json</span>
            </div>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Server name (e.g. Local Files / Search)"
              className="ide-input w-full"
            />
            <div className="grid grid-cols-2 gap-2">
              <select
                aria-label="MCP transport"
                value={transport}
                onChange={(e) => setTransport(e.target.value as "http" | "stdio")}
                className="ide-input w-full"
              >
                <option value="http">HTTP / SSE JSON-RPC</option>
                <option value="stdio">Local Stdio Process</option>
              </select>
              <label className="flex items-center gap-1.5 text-[11px] font-mono text-slate-400">
                Timeout
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={timeoutS}
                  onChange={(e) => setTimeoutS(Math.max(1, Math.min(60, Number(e.target.value) || 15)))}
                  className="ide-input w-16"
                />
                s
              </label>
            </div>
            {transport === "http" ? (
              <>
                <input
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="http://127.0.0.1:8080/mcp"
                  className="ide-input w-full"
                />
                <input
                  value={headersJson}
                  onChange={(e) => setHeadersJson(e.target.value)}
                  placeholder='Optional headers JSON: {"Authorization": "Bearer ..."}'
                  className="ide-input w-full"
                />
              </>
            ) : (
              <>
                <input
                  value={command}
                  onChange={(e) => setCommand(e.target.value)}
                  placeholder="Executable (e.g. python, uvx, npx)"
                  className="ide-input w-full"
                />
                <input
                  value={argsText}
                  onChange={(e) => setArgsText(e.target.value)}
                  placeholder="Arguments (space-separated, e.g. -m my_mcp_server)"
                  className="ide-input w-full"
                />
              </>
            )}
            <Button
              size="sm"
              variant="primary"
              loading={saving}
              onClick={handleSaveServer}
              icon={<Plug className="h-3 w-3" />}
              className="w-full"
            >
              Save &amp; Discover Tools
            </Button>
          </PanelSection>
        )}

        {/* Configured Servers & Discovered Tools */}
        <PanelSection className="space-y-2.5">
          <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span className="inline-flex items-center gap-1.5 uppercase tracking-wider text-[10px]">
              <Server className="h-3 w-3" />
              MCP Servers ({servers.length})
            </span>
          </div>

          {!servers.length && !adding && (
            <div className="rounded border border-dashed border-fit-border px-3 py-4 text-center text-[11px] font-mono text-slate-500">
              No MCP servers configured. Click <span className="text-cyan-300">+ Add</span> to connect an HTTP/SSE or local stdio server.
            </div>
          )}

          {servers.map((srv) => {
            const busy = discoveringId === srv.id;
            return (
              <div
                key={srv.id}
                className="rounded border border-fit-border bg-fit-canvas/70 overflow-hidden"
              >
                <div className="px-2.5 py-2 flex items-center justify-between gap-1.5 border-b border-fit-border/70">
                  <div className="min-w-0 flex items-center gap-1.5">
                    {srv.last_status === "connected" ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                    ) : srv.last_status === "error" ? (
                      <XCircle className="h-3.5 w-3.5 text-rose-400 shrink-0" />
                    ) : (
                      <span className="h-2 w-2 rounded-full bg-slate-500 shrink-0" />
                    )}
                    <span className="font-mono text-xs text-slate-100 truncate font-medium">
                      {srv.name}
                    </span>
                    <Badge tone="neutral">{srv.transport.toUpperCase()}</Badge>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <Button
                      size="xs"
                      variant="ghost"
                      loading={busy}
                      onClick={() => handleDiscover(srv.id)}
                      icon={<RefreshCw className="h-3 w-3" />}
                      title="Connect & discover tools via MCP tools/list"
                    >
                      Discover
                    </Button>
                    <button
                      type="button"
                      onClick={() => handleDelete(srv.id, srv.name)}
                      className="p-1 text-slate-500 hover:text-rose-400"
                      title="Remove MCP server"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>

                <div className="px-2.5 py-1.5 text-[10px] font-mono text-slate-500 truncate">
                  {srv.transport === "http"
                    ? srv.url
                    : `${srv.command || ""} ${(srv.args || []).join(" ")}`.trim()}
                </div>

                {srv.last_error && (
                  <div className="px-2.5 py-1.5 bg-rose-500/10 border-t border-rose-500/30 text-[10px] font-mono text-rose-300 flex items-start gap-1.5">
                    <ShieldAlert className="h-3 w-3 shrink-0 mt-0.5" />
                    <span className="break-words">{srv.last_error}</span>
                  </div>
                )}

                {srv.tools.length > 0 && (
                  <div className="border-t border-fit-border/70 divide-y divide-fit-border/50 max-h-48 overflow-y-auto fit-scroll">
                    {srv.tools.map((t) => {
                      const key = `${srv.id}::${t.name}`;
                      const checked = Boolean(enabledMcpTools[key]);
                      const paramCount = Object.keys(t.inputSchema?.properties || {}).length;
                      return (
                        <label
                          key={key}
                          className="flex items-start gap-2 px-2.5 py-1.5 hover:bg-fit-elevated/40 cursor-pointer"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => onToggleMcpTool(srv.id, t.name)}
                            className="mt-0.5 accent-cyan-400"
                          />
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-1 text-[11px] font-mono">
                              <span className={checked ? "text-cyan-300 font-medium" : "text-slate-200"}>
                                {t.name}
                              </span>
                              <span className="text-[10px] text-slate-500">{paramCount}p</span>
                            </div>
                            {t.description && (
                              <div className="text-[10px] text-slate-400 line-clamp-2">
                                {t.description}
                              </div>
                            )}
                          </div>
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
        </PanelSection>

        {/* Custom / Preset JSON Function Schemas */}
        <PanelSection className="space-y-2 text-xs">
          <div className="flex items-center justify-between">
            <label className="inline-flex items-center gap-1.5 cursor-pointer font-mono text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={customToolsEnabled}
                onChange={(e) => onToggleCustomTools(e.target.checked)}
                className="accent-cyan-400"
              />
              Custom JSON Function Schemas
            </label>
            <button
              type="button"
              onClick={() => {
                onChangeCustomToolsJson(JSON.stringify(weatherTools, null, 2));
                onToggleCustomTools(true);
              }}
              className="text-[10px] font-mono text-cyan-300 hover:text-cyan-200 underline underline-offset-2"
            >
              Load Thai Weather Preset
            </button>
          </div>
          <textarea
            aria-label="Custom JSON tool schemas"
            rows={5}
            value={customToolsJson}
            onChange={(e) => onChangeCustomToolsJson(e.target.value)}
            placeholder='[{"type":"function","function":{"name":"...","parameters":{...}}}]'
            className="ide-textarea text-[11px]"
          />
        </PanelSection>
      </div>
    </Panel>
  );
}
