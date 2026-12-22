import { useState } from "react";
import { Clock, RotateCcw } from "lucide-react";
import { Badge, Button, Panel, SectionHeader } from "./ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";

export function estimateTime(
  tokens: number,
  speed: number,
  peak: number,
  percent: number,
  ops: number,
) {
  const rate =
    speed > 0
      ? speed
      : peak > 0 && percent > 0 && percent <= 100 && ops > 0
      ? (peak * 1e12 * percent) / 100 / ops
      : 0;
  if (!(rate > 0 && tokens > 0 && Number.isFinite(tokens / rate))) return null;
  return { rate, hours: tokens / rate / 3600 };
}

export function TrainingTime({
  measured,
  peakMemory,
  probeOps,
  probeDevice,
}: {
  measured?: number;
  peakMemory?: number;
  probeOps?: number;
  probeDevice?: string;
}) {
  const { config, calculator, dirty } = useConfigStore();
  const hw = useProjectStore((s) => s.hardware);
  const [over, set] = useState<Record<string, string>>({});
  const [usePeak, change] = useState(false);

  const ops = calculator?.flops.exact_flops_per_tok || 0;
  const stale =
    dirty ||
    (probeOps != null && probeOps !== ops) ||
    (probeDevice && hw?.uuid && probeDevice !== hw.uuid);
  const speed = stale ? 0 : Number(measured) || 0;
  const compute = usePeak || !speed;

  const defaults: Record<string, number | undefined> = {
    tokens: config?.optimizer?.schedule?.total_tokens,
    peak: hw?.roofline?.fp32_tflops,
    efficiency: 30,
    free: hw?.free_bytes != null ? Number((hw.free_bytes / 2 ** 30).toFixed(2)) : undefined,
    rate: speed,
  };

  function field(k: string, title: string) {
    return (
      <label key={k} className="ide-label">
        {title}
        <input
          type="number"
          min="0"
          step="any"
          className="ide-input w-full mt-1 tabular-nums"
          value={over[k] ?? defaults[k] ?? ""}
          onChange={(e) => set({ ...over, [k]: e.target.value })}
        />
      </label>
    );
  }

  const n = (k: string) => Number(over[k] ?? defaults[k]);
  const need = (!compute && peakMemory) || calculator?.vram.total_gb;
  const free = over.free === "" ? NaN : n("free");
  const result = estimateTime(
    n("tokens"),
    compute ? 0 : n("rate"),
    compute ? n("peak") : 0,
    n("efficiency"),
    ops,
  );

  const overMemory = need != null && Number.isFinite(free) && need > free;

  return (
    <Panel
      header={
        <SectionHeader
          title="Training Time & Memory Estimator"
          icon={<Clock className="h-3.5 w-3.5" />}
          help="Uses your last probe throughput when available, or estimates from peak TFLOPS and usable efficiency."
          right={
            <Button
              size="xs"
              variant="ghost"
              icon={<RotateCcw className="h-3 w-3" />}
              onClick={() => {
                set({});
                change(false);
              }}
            >
              Reset
            </Button>
          }
        />
      }
    >
      <div className="space-y-3">
        <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5 gap-2.5">
          {field("tokens", "Tokens")}
          <label className="ide-label">
            Speed source
            <select
              className="ide-input w-full mt-1"
              value={compute ? "peak" : "probe"}
              onChange={(e) => change(e.target.value === "peak")}
            >
              <option value="probe" disabled={!speed}>
                Last probe
              </option>
              <option value="peak">Peak TFLOPS</option>
            </select>
          </label>
          {compute ? (
            <>
              {field("peak", "Peak TFLOPS")}
              {field("efficiency", "Usable %")}
            </>
          ) : (
            field("rate", "Tokens / s")
          )}
          {field("free", "Free VRAM (GiB)")}
        </div>

        <div
          aria-live="polite"
          className="pt-2.5 border-t border-fit-border flex flex-wrap items-center gap-4 text-xs font-mono tabular-nums"
        >
          {result ? (
            <>
              <span className="text-sm font-semibold text-cyan-300">
                {result.hours < 1
                  ? `${Math.ceil(result.hours * 60)} min`
                  : `${result.hours.toLocaleString(undefined, { maximumFractionDigits: 1 })} h`}
              </span>
              <span className="text-slate-300">
                ~{Math.round(result.rate).toLocaleString()} tok/s
              </span>
              <span className="text-slate-500">
                +10% buffer: {(result.hours * 1.1).toFixed(1)} h
              </span>
            </>
          ) : (
            <span className="text-slate-400">
              Enter positive token count, speed, and efficiency (1–100%).
            </span>
          )}
          {need != null && (
            <Badge tone={overMemory ? "warning" : "success"}>
              {Number(need).toFixed(2)} GiB VRAM {overMemory ? "· TIGHT" : "· FITS"}
            </Badge>
          )}
          {stale && measured != null && (
            <Badge tone="warning">PROBE STALE — RERUN</Badge>
          )}
        </div>
      </div>
    </Panel>
  );
}
