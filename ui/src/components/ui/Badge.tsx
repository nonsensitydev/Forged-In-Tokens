import type { ReactNode } from "react";

export type BadgeTone = "neutral" | "info" | "success" | "warning" | "danger";

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: "border-fit-border bg-fit-canvas text-slate-300",
  info: "border-cyan-500/35 bg-cyan-500/10 text-cyan-300",
  success: "border-emerald-500/35 bg-emerald-500/10 text-emerald-300",
  warning: "border-amber-500/35 bg-amber-500/10 text-amber-300",
  danger: "border-rose-500/35 bg-rose-500/10 text-rose-300",
};

export function Badge({
  tone = "neutral",
  icon,
  className = "",
  title,
  children,
}: {
  tone?: BadgeTone;
  icon?: ReactNode;
  className?: string;
  title?: string;
  children: ReactNode;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-mono uppercase tracking-wide leading-none whitespace-nowrap shrink-0 ${TONE_CLASSES[tone]} ${className}`}
    >
      {icon}
      {children}
    </span>
  );
}
