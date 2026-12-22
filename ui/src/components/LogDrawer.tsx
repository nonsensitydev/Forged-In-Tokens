import { useEffect, useMemo, useRef, useState } from "react";
import { Download, Pause, Play, Search, Trash2, X } from "lucide-react";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";

export function LogDrawer() {
  const { logDrawerOpen, setLogDrawerOpen } = useUiStore();
  const { logs, clearLogs } = useTelemetryStore();
  const [severity, setSeverity] = useState<"ALL" | "INFO" | "WARN" | "ERROR">("ALL");
  const [query, setQuery] = useState("");
  const [paused, setPaused] = useState(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return logs.filter((entry) => {
      if (severity !== "ALL" && entry.level.toUpperCase() !== severity) return false;
      if (q && !entry.message.toLowerCase().includes(q) && !(entry.run_id || "").toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [logs, severity, query]);

  useEffect(() => {
    if (!paused && logDrawerOpen && bodyRef.current) {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [filtered, paused, logDrawerOpen]);

  if (!logDrawerOpen) return null;

  const exportLogs = () => {
    const blob = new Blob(
      [filtered.map((l) => JSON.stringify(l)).join("\n")],
      { type: "application/x-ndjson" }
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `fit_logs_${Date.now()}.jsonl`;
    a.click();
  };

  return (
    <section className="h-56 shrink-0 border-t border-fit-border bg-[#090C11] flex flex-col">
      <div className="h-9 px-3 border-b border-fit-border bg-fit-surface flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono font-semibold text-slate-200">
            Live Worker Logs ({filtered.length})
          </span>
          {(["ALL", "INFO", "WARN", "ERROR"] as const).map((lvl) => (
            <button
              key={lvl}
              type="button"
              onClick={() => setSeverity(lvl)}
              className={`px-2 py-0.5 text-[11px] font-mono rounded border ${
                severity === lvl
                  ? "border-cyan-500/40 bg-cyan-500/15 text-cyan-300"
                  : "border-fit-border text-slate-400 hover:text-slate-200"
              }`}
            >
              {lvl}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-slate-500 absolute left-2 top-1.5" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter logs…"
              className="h-6 pl-7 pr-2 text-xs font-mono rounded border border-fit-border bg-fit-canvas text-slate-200 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <button
            type="button"
            onClick={() => setPaused((p) => !p)}
            className="h-6 px-2 rounded border border-fit-border text-xs font-mono text-slate-300 flex items-center gap-1 hover:border-slate-500"
          >
            {paused ? <Play className="h-3 w-3 text-emerald-400" /> : <Pause className="h-3 w-3 text-amber-400" />}
            {paused ? "Resume" : "Pause"}
          </button>
          <button
            type="button"
            onClick={exportLogs}
            className="h-6 px-2 rounded border border-fit-border text-xs font-mono text-slate-300 flex items-center gap-1 hover:border-slate-500"
          >
            <Download className="h-3 w-3" /> JSONL
          </button>
          <button
            type="button"
            onClick={clearLogs}
            className="h-6 px-1.5 rounded border border-fit-border text-slate-400 hover:text-rose-400"
            title="Clear display"
          >
            <Trash2 className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setLogDrawerOpen(false)}
            className="h-6 px-1.5 rounded border border-fit-border text-slate-400 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div ref={bodyRef} className="flex-1 overflow-y-auto fit-scroll p-2 font-mono text-[11px] space-y-0.5">
        {filtered.length === 0 ? (
          <div className="text-slate-500 p-2">No worker logs recorded yet.</div>
        ) : (
          filtered.map((entry, i) => {
            const lvl = (entry.level || "INFO").toUpperCase();
            const color =
              lvl === "ERROR"
                ? "text-rose-400"
                : lvl === "WARN"
                ? "text-amber-300"
                : "text-cyan-300";
            const tsStr = entry.ts ? new Date(entry.ts * 1000).toLocaleTimeString() : "";
            return (
              <div key={`${entry.ts}-${i}`} className="flex gap-2 leading-5 hover:bg-white/[0.02] px-1 rounded">
                <span className="text-slate-500 shrink-0 tabular-nums">{tsStr}</span>
                <span className={`${color} shrink-0 w-12`}>{lvl}</span>
                {entry.run_id && <span className="text-slate-400 shrink-0">[{entry.run_id}]</span>}
                <span className="text-slate-200 break-all">{entry.message}</span>
              </div>
            );
          })
        )}
      </div>
    </section>
  );
}
