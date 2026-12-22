import { useState } from "react";

export interface InspectedToken {
  id: number;
  token: string;
  display: string;
  utf8_hex: string;
  byte_len: number;
  merge_rank: number | null;
  is_byte_fallback: boolean;
  is_special: boolean;
  script: string;
  offset: [number, number];
}

interface TokenColorizerProps {
  tokens: InspectedToken[];
  charCount: number;
  byteCount: number;
  byteFallbackCount: number;
}

const SCRIPT_STYLES: Record<string, string> = {
  thai: "bg-cyan-500/20 border-cyan-500/40 text-cyan-100",
  latin: "bg-emerald-500/20 border-emerald-500/40 text-emerald-100",
  mixed: "bg-rose-500/25 border-rose-500/50 text-rose-100",
  digit: "bg-amber-500/20 border-amber-500/40 text-amber-100",
  special: "bg-purple-500/20 border-purple-500/40 text-purple-100",
  punct_ws: "bg-slate-700/40 border-slate-600/40 text-slate-200"
};

export function TokenColorizer({
  tokens,
  charCount,
  byteCount,
  byteFallbackCount
}: TokenColorizerProps) {
  const [hovered, setHovered] = useState<InspectedToken | null>(tokens[0] ?? null);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums text-slate-300">
        <span className="px-2 py-0.5 rounded bg-fit-canvas border border-fit-border">
          Tokens: <b className="text-cyan-300">{tokens.length}</b>
        </span>
        <span className="px-2 py-0.5 rounded bg-fit-canvas border border-fit-border">
          Chars/Tok: <b className="text-emerald-300">{tokens.length ? (charCount / tokens.length).toFixed(2) : "0"}</b>
        </span>
        <span className="px-2 py-0.5 rounded bg-fit-canvas border border-fit-border">
          Bytes/Tok: <b className="text-slate-100">{tokens.length ? (byteCount / tokens.length).toFixed(2) : "0"}</b>
        </span>
        <span className="px-2 py-0.5 rounded bg-fit-canvas border border-fit-border">
          Byte Fallbacks:{" "}
          <b className={byteFallbackCount > 0 ? "text-amber-300" : "text-emerald-300"}>
            {byteFallbackCount}
          </b>
        </span>
      </div>

      <div className="rounded border border-fit-border bg-fit-canvas p-3 flex flex-wrap gap-1 min-h-[88px] leading-relaxed">
        {tokens.length === 0 ? (
          <span className="text-xs font-mono text-slate-500">
            Enter Thai, English, or code-switched text and click Tokenize.
          </span>
        ) : (
          tokens.map((tok, idx) => {
            const cls = SCRIPT_STYLES[tok.script] || SCRIPT_STYLES.punct_ws;
            const visible = tok.display.replace(/\n/g, "↵\n").replace(/ /g, "·");
            return (
              <button
                key={`${tok.id}-${idx}`}
                type="button"
                onMouseEnter={() => setHovered(tok)}
                onClick={() => setHovered(tok)}
                className={`px-1.5 py-0.5 rounded border text-xs font-mono transition-transform hover:scale-[1.03] ${cls} ${
                  tok.is_byte_fallback ? "ring-1 ring-amber-400" : ""
                }`}
              >
                {visible || tok.token}
              </button>
            );
          })
        )}
      </div>

      {hovered && (
        <div className="rounded border border-fit-border bg-fit-canvas p-2.5 grid grid-cols-2 sm:grid-cols-6 gap-2 text-[11px] font-mono tabular-nums">
          <div>
            <div className="text-slate-500">Token ID</div>
            <div className="text-cyan-300 font-semibold">{hovered.id}</div>
          </div>
          <div>
            <div className="text-slate-500">Display</div>
            <div className="text-slate-100 truncate">{JSON.stringify(hovered.display)}</div>
          </div>
          <div>
            <div className="text-slate-500">UTF-8 Hex</div>
            <div className="text-emerald-300 truncate">{hovered.utf8_hex}</div>
          </div>
          <div>
            <div className="text-slate-500">Merge Rank</div>
            <div className="text-slate-200">{hovered.merge_rank ?? "base/special"}</div>
          </div>
          <div>
            <div className="text-slate-500">Script</div>
            <div className="text-slate-200">{hovered.script}</div>
          </div>
          <div>
            <div className="text-slate-500">Byte Fallback</div>
            <div className={hovered.is_byte_fallback ? "text-amber-300" : "text-emerald-300"}>
              {hovered.is_byte_fallback ? "YES (warning)" : "NO"}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
