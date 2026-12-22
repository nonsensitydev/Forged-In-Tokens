import { useEffect, useRef, useState, type ReactNode } from "react";
import { CheckCircle2, Loader2 } from "lucide-react";
import { formatDuration } from "../utils/format";
import { Badge, HelpTooltip } from "./ui";

export function useElapsedTicker(active: boolean, startedAtSec?: number | null): number {
  const fallbackStartRef = useRef<number>(Date.now() / 1000);
  const [nowSec, setNowSec] = useState<number>(() => Date.now() / 1000);

  useEffect(() => {
    if (active && (startedAtSec === undefined || startedAtSec === null)) {
      fallbackStartRef.current = Date.now() / 1000;
    }
    if (!active) return;
    setNowSec(Date.now() / 1000);
    const id = window.setInterval(() => {
      setNowSec(Date.now() / 1000);
    }, 1000);
    return () => window.clearInterval(id);
  }, [active, startedAtSec]);

  if (!active) return 0;
  const origin = startedAtSec ?? fallbackStartRef.current;
  return Math.max(0, nowSec - origin);
}

/** Re-export of the unified HelpTooltip primitive under legacy name. */
export const HelpTip = HelpTooltip;

export function StepSectionHeader({
  step,
  title,
  subtitle,
  status,
  badge,
  right,
}: {
  step: number | string;
  title: string;
  subtitle?: string;
  status?: "done" | "ready" | "optional" | "running" | "attention";
  badge?: string;
  right?: ReactNode;
}) {
  const tone =
    status === "done"
      ? "success"
      : status === "running"
      ? "info"
      : status === "attention"
      ? "warning"
      : status === "optional"
      ? "neutral"
      : "info";

  const defaultBadge =
    status === "done"
      ? "DONE"
      : status === "running"
      ? "RUNNING"
      : status === "optional"
      ? "OPTIONAL"
      : status === "attention"
      ? "ACTION NEEDED"
      : status === "ready"
      ? "READY"
      : null;

  const badgeText = badge ?? defaultBadge;

  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex items-center gap-2 min-w-0">
        <span className="h-5 w-5 rounded border border-fit-border bg-fit-canvas text-[10px] font-mono font-semibold text-cyan-300 flex items-center justify-center shrink-0">
          {status === "done" ? <CheckCircle2 className="h-3 w-3 text-emerald-400" /> : step}
        </span>
        <h2 className="text-xs font-semibold text-slate-100 truncate">{title}</h2>
        {badgeText && <Badge tone={tone}>{badgeText}</Badge>}
        {subtitle && <HelpTooltip text={subtitle} title={title} />}
      </div>
      {right && <div className="flex flex-wrap items-center gap-1.5 shrink-0">{right}</div>}
    </div>
  );
}

export function InlineActivityBar({
  active,
  label,
  detail,
  pct,
  rateText,
  etaSeconds,
  startedAtSec,
}: {
  active: boolean;
  label: string;
  detail?: string;
  pct?: number | null;
  rateText?: string | null;
  etaSeconds?: number | null;
  startedAtSec?: number | null;
}) {
  const elapsed = useElapsedTicker(active, startedAtSec);
  if (!active) return null;

  const hasPct = pct !== undefined && pct !== null && Number.isFinite(pct);
  const clampedPct = hasPct ? Math.min(100, Math.max(0, Number(pct))) : 0;

  return (
    <div className="rounded border border-cyan-500/35 bg-cyan-950/20 px-3 py-2 space-y-1.5 text-xs font-mono">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Loader2 className="h-3.5 w-3.5 text-cyan-300 animate-spin shrink-0" />
          <span className="text-cyan-200 font-medium truncate">{label}</span>
          {detail && <span className="text-slate-400 text-[11px] truncate">{detail}</span>}
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px] tabular-nums text-slate-300 shrink-0">
          {hasPct && <span className="text-cyan-300">{clampedPct.toFixed(1)}%</span>}
          {rateText && <span>{rateText}</span>}
          <span>{formatDuration(elapsed)}</span>
          <span className="text-emerald-300">
            {etaSeconds !== undefined && etaSeconds !== null && Number.isFinite(etaSeconds)
              ? `ETA ~${formatDuration(etaSeconds)}`
              : hasPct
              ? "Estimating…"
              : "Working…"}
          </span>
        </div>
      </div>
      <div className="h-1 w-full rounded bg-slate-800/90 overflow-hidden">
        {hasPct ? (
          <div
            className="h-full bg-cyan-400 transition-all duration-300"
            style={{ width: `${clampedPct}%` }}
          />
        ) : (
          <div className="h-full bg-cyan-400/80 rounded fit-indeterminate" />
        )}
      </div>
    </div>
  );
}
