import { useState } from "react";
import { Download } from "lucide-react";

export interface DiffSample {
  doc_id: string;
  source: string;
  lang: string;
  confidence: number;
  kept: boolean;
  dropped_by: string | null;
  reason: string | null;
  modified: boolean;
  raw_preview: string;
  cleaned_preview: string | null;
  codepoint_ops?: Array<{
    op: string;
    raw: string;
    cleaned: string;
    raw_codepoints: string[];
    cleaned_codepoints: string[];
  }>;
}

interface DiffViewerProps {
  samples: DiffSample[];
}

export function DiffViewer({ samples }: DiffViewerProps) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const current = samples[selectedIdx] ?? null;

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(samples, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "cleaning_diffs.json";
    a.click();
  };

  if (!samples.length) {
    return (
      <div className="rounded-lg border border-fit-border bg-fit-surface p-6 text-center text-xs font-mono text-slate-500">
        Click "Preview Cleaning & Diffs" to inspect raw vs. cleaned Unicode changes.
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-fit-border bg-fit-surface overflow-hidden">
      <div className="px-3 py-2 border-b border-fit-border flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 overflow-x-auto">
          <span className="text-xs font-semibold text-slate-100 shrink-0">
            Unicode & Cleaning Diff Inspector ({samples.length} docs)
          </span>
          <select
            value={selectedIdx}
            onChange={(e) => setSelectedIdx(Number(e.target.value))}
            className="h-6 rounded border border-fit-border bg-fit-canvas px-2 text-xs font-mono text-slate-200"
          >
            {samples.map((s, idx) => (
              <option key={`${s.doc_id}-${idx}`} value={idx}>
                #{idx + 1} [{s.lang}] {s.kept ? (s.modified ? "MODIFIED" : "KEPT") : `DROP:${s.dropped_by}`}
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          onClick={exportJson}
          className="h-6 px-2 rounded border border-fit-border bg-fit-canvas text-[11px] font-mono text-slate-300 hover:border-slate-500 flex items-center gap-1"
        >
          <Download className="h-3 w-3" /> JSON
        </button>
      </div>

      {current && (
        <div className="p-3 space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
            <span
              className={`px-2 py-0.5 rounded border ${
                current.kept
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border-rose-500/40 bg-rose-500/15 text-rose-300"
              }`}
            >
              {current.kept ? "PASS" : `REJECT (${current.dropped_by}: ${current.reason})`}
            </span>
            <span className="px-2 py-0.5 rounded border border-fit-border bg-fit-canvas text-slate-300">
              lang={current.lang} (conf={current.confidence})
            </span>
            <span className="px-2 py-0.5 rounded border border-fit-border bg-fit-canvas text-slate-400">
              source={current.source} • id={current.doc_id}
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div className="rounded border border-fit-border bg-fit-canvas p-2.5">
              <div className="text-[11px] font-mono text-slate-400 mb-1">RAW TEXT</div>
              <pre className="text-xs font-mono text-slate-200 whitespace-pre-wrap break-words max-h-40 overflow-y-auto fit-scroll">
                {current.raw_preview}
              </pre>
            </div>
            <div className="rounded border border-fit-border bg-fit-canvas p-2.5">
              <div className="text-[11px] font-mono text-slate-400 mb-1">CLEANED TEXT</div>
              <pre className="text-xs font-mono text-emerald-200 whitespace-pre-wrap break-words max-h-40 overflow-y-auto fit-scroll">
                {current.cleaned_preview ?? "— Dropped by cleaner rule —"}
              </pre>
            </div>
          </div>

          {current.codepoint_ops && current.codepoint_ops.length > 0 && (
            <div className="rounded border border-fit-border bg-fit-canvas p-2.5">
              <div className="text-[11px] font-mono text-cyan-300 mb-1.5">
                Unicode Codepoint Changes ({current.codepoint_ops.length})
              </div>
              <div className="flex flex-wrap gap-1.5">
                {current.codepoint_ops.map((op, i) => (
                  <div
                    key={i}
                    className="rounded border border-fit-border bg-fit-surface px-2 py-1 text-[11px] font-mono"
                  >
                    <span className="text-amber-300">{op.op}</span>:{" "}
                    <span className="text-rose-300">{op.raw_codepoints.join(" ")}</span> →{" "}
                    <span className="text-emerald-300">
                      {op.cleaned_codepoints.length ? op.cleaned_codepoints.join(" ") : "∅"}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
