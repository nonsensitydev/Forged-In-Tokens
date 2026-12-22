import { Cpu, Gauge, Sparkles, Timer } from "lucide-react";
import { Badge } from "../ui";

export interface TurnTelemetry {
  tokens_per_sec?: number | null;
  ttft_ms?: number | null;
  total_latency_s?: number | null;
  latency_ms?: number | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  num_generated_tokens?: number | null;
  peak_vram_gb?: number | null;
  quantized?: boolean;
  stopped_by?: string | null;
  mtp_requested?: boolean;
  mtp_active?: boolean;
  mtp_steps?: number;
  mtp_accepted_tokens?: number;
  mtp_total_drafts?: number;
  mtp_acceptance_rate?: number | null;
  mtp_note?: string | null;
}

export function TelemetryStrip({ meta, compact = false }: { meta: TurnTelemetry; compact?: boolean }) {
  const completionToks = meta.completion_tokens ?? meta.num_generated_tokens ?? 0;
  const totalSec =
    meta.total_latency_s != null
      ? meta.total_latency_s
      : meta.latency_ms != null
        ? meta.latency_ms / 1000
        : null;
  const tps =
    meta.tokens_per_sec != null
      ? meta.tokens_per_sec
      : totalSec && totalSec > 0 && completionToks > 0
        ? completionToks / totalSec
        : null;

  return (
    <div
      className={`flex flex-wrap items-center gap-x-3 gap-y-1 font-mono tabular-nums text-[10px] text-slate-400 ${
        compact ? "" : "pt-1.5 border-t border-fit-border/70"
      }`}
    >
      {tps != null && (
        <span className="inline-flex items-center gap-1 text-cyan-300 font-medium" title="Tokens per second">
          <Gauge className="h-3 w-3" />
          {tps.toFixed(1)} tok/s
        </span>
      )}
      {meta.ttft_ms != null && (
        <span className="inline-flex items-center gap-1" title="Time to first token">
          <Timer className="h-3 w-3 text-slate-500" />
          TTFT {meta.ttft_ms.toFixed(0)}ms
        </span>
      )}
      {totalSec != null && (
        <span title="Total generation latency">{totalSec.toFixed(2)}s</span>
      )}
      {(meta.prompt_tokens != null || completionToks > 0) && (
        <span title="Prompt / Completion tokens">
          {meta.prompt_tokens ?? 0} in / {completionToks} out
        </span>
      )}
      {meta.peak_vram_gb != null && (
        <span className="inline-flex items-center gap-1" title="Peak CUDA VRAM allocated during turn">
          <Cpu className="h-3 w-3 text-slate-500" />
          Peak {meta.peak_vram_gb.toFixed(2)} GB
        </span>
      )}
      {meta.quantized && <Badge tone="info">NF4</Badge>}
      {meta.stopped_by && <span className="text-slate-500">stop:{meta.stopped_by}</span>}
      {meta.mtp_requested && (
        <span
          className="inline-flex items-center gap-1"
          title={meta.mtp_note || (meta.mtp_active ? "MTP speculative decoding active" : "MTP fallback")}
        >
          <Badge tone={meta.mtp_active ? "success" : "warning"}>
            <Sparkles className="h-2.5 w-2.5 mr-0.5 inline" />
            {meta.mtp_active
              ? meta.mtp_acceptance_rate != null
                ? `MTP ${meta.mtp_accepted_tokens}/${meta.mtp_total_drafts} (${(meta.mtp_acceptance_rate * 100).toFixed(0)}%)`
                : `MTP×${meta.mtp_steps || 1}`
              : "MTP Fallback"}
          </Badge>
        </span>
      )}
    </div>
  );
}
