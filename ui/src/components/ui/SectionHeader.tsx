import type { ReactNode } from "react";
import { Badge, type BadgeTone } from "./Badge";
import { HelpTooltip } from "./HelpTooltip";

export function SectionHeader({
  title,
  icon,
  badge,
  badgeTone = "neutral",
  help,
  helpTitle,
  meta,
  right,
  className = "",
}: {
  title: ReactNode;
  icon?: ReactNode;
  badge?: string;
  badgeTone?: BadgeTone;
  help?: string;
  helpTitle?: string;
  meta?: ReactNode;
  right?: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`px-3.5 py-2 border-b border-fit-border flex flex-wrap items-center justify-between gap-2 min-h-[38px] ${className}`}
    >
      <div className="flex items-center gap-2 min-w-0">
        {icon && <span className="text-cyan-400 shrink-0 flex items-center">{icon}</span>}
        <h2 className="text-xs font-semibold text-slate-100 truncate">{title}</h2>
        {badge && <Badge tone={badgeTone}>{badge}</Badge>}
        {help && <HelpTooltip text={help} title={helpTitle} />}
        {meta && <span className="text-[11px] font-mono text-slate-400 truncate">{meta}</span>}
      </div>
      {right && <div className="flex flex-wrap items-center gap-1.5 shrink-0">{right}</div>}
    </div>
  );
}
