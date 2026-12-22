import { useEffect, useState } from "react";
import { Activity, Cpu, Flame, Zap } from "lucide-react";
import { api } from "../api/client";
import { useProjectStore } from "../stores/useProjectStore";
import type { HardwareProbe } from "../types/fit";

interface LiveGpuBarProps {
  /** Poll interval in milliseconds while mounted. Default: 2000ms. */
  pollMs?: number;
  /** Optional extra status badge on the right side. */
  rightExtra?: React.ReactNode;
}

export function LiveGpuBar({ pollMs = 2000, rightExtra }: LiveGpuBarProps) {
  const storeHw = useProjectStore((s) => s.hardware);
  const setLiveHardware = useProjectStore((s) => s.setLiveHardware);
  const [hw, setHw] = useState<HardwareProbe | null>(storeHw);

  useEffect(() => {
    if (storeHw) setHw(storeHw);
  }, [storeHw]);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const res = await api.getHardwareLive();
        if (active && res?.hardware) {
          setHw(res.hardware);
          setLiveHardware(res.hardware);
        }
      } catch {
        // Keep last known hardware snapshot from WebSocket/store
      }
    };
    poll();
    const id = window.setInterval(poll, pollMs);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [pollMs, setLiveHardware]);

  const totalGb = hw?.total_bytes ? hw.total_bytes / 1024 ** 3 : 0;
  const usedGb = hw?.used_bytes ? hw.used_bytes / 1024 ** 3 : 0;
  const vramPct = totalGb > 0 ? Math.min(100, Math.max(0, (usedGb / totalGb) * 100)) : 0;
  const utilPct = hw?.gpu_util_pct;
  const tempC = hw?.temperature_c;
  const powerW = hw?.power_w;
  const gpuName = hw?.name ? hw.name.replace("NVIDIA GeForce ", "") : hw?.device === "cpu" ? "CPU Mode" : "GPU Unavailable";

  return (
    <div
      aria-label="Live GPU Telemetry"
      className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 rounded border border-fit-border bg-fit-surface px-3 py-1.5 text-[11px] font-mono tabular-nums"
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 min-w-0">
        <div className="flex items-center gap-1.5 text-slate-200 font-medium">
          <span
            className={`h-1.5 w-1.5 rounded-full shrink-0 ${
              hw?.available && totalGb > 0 ? "bg-emerald-400 animate-pulse" : "bg-slate-500"
            }`}
          />
          <Cpu className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
          <span className="truncate max-w-[200px]">{gpuName}</span>
        </div>

        {totalGb > 0 ? (
          <div className="flex items-center gap-2">
            <span className="text-slate-500">VRAM</span>
            <div className="w-24 h-1.5 rounded-sm bg-fit-canvas border border-fit-border overflow-hidden">
              <div
                className={`h-full transition-[width] duration-300 ${
                  vramPct > 88 ? "bg-rose-500" : vramPct > 70 ? "bg-amber-400" : "bg-cyan-400"
                }`}
                style={{ width: `${vramPct}%` }}
              />
            </div>
            <span className="text-slate-200">
              {usedGb.toFixed(1)} / {totalGb.toFixed(1)} GB
            </span>
          </div>
        ) : (
          <span className="text-slate-500">{hw?.device || "cpu"}</span>
        )}

        {utilPct !== undefined && utilPct !== null && (
          <div className="flex items-center gap-1 text-slate-300">
            <Activity className="h-3 w-3 text-cyan-400/80" />
            <span>{Math.round(utilPct)}% util</span>
          </div>
        )}

        {tempC !== undefined && tempC !== null && (
          <div className="flex items-center gap-1 text-slate-300">
            <Flame
              className={`h-3 w-3 ${
                tempC >= 80 ? "text-rose-400" : tempC >= 68 ? "text-amber-400" : "text-emerald-400"
              }`}
            />
            <span>{Math.round(tempC)}°C</span>
          </div>
        )}

        {powerW !== undefined && powerW !== null && (
          <div className="flex items-center gap-1 text-slate-300">
            <Zap className="h-3 w-3 text-amber-300" />
            <span>{powerW.toFixed(0)}W</span>
          </div>
        )}
      </div>

      {rightExtra && <div className="flex items-center gap-2 shrink-0">{rightExtra}</div>}
    </div>
  );
}
