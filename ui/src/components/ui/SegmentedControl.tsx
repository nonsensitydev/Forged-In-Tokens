import type { ReactNode } from "react";
import { HelpTooltip } from "./HelpTooltip";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  icon?: ReactNode;
  disabled?: boolean;
  title?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  help,
  helpTitle,
  ariaLabel,
  className = "",
}: {
  options: Array<SegmentOption<T>>;
  value: T;
  onChange: (next: T) => void;
  help?: string;
  helpTitle?: string;
  ariaLabel?: string;
  className?: string;
}) {
  return (
    <span className={`inline-flex items-center gap-1 ${className}`}>
      <div
        role="radiogroup"
        aria-label={ariaLabel}
        className="inline-flex items-center rounded border border-fit-border bg-fit-canvas p-0.5 gap-0.5"
      >
        {options.map((opt) => {
          const active = opt.value === value;
          return (
            <button
              key={opt.value}
              type="button"
              role="radio"
              aria-checked={active}
              title={opt.title}
              disabled={opt.disabled}
              onClick={() => onChange(opt.value)}
              className={`h-6 px-2.5 rounded-[3px] text-[11px] font-mono inline-flex items-center gap-1.5 whitespace-nowrap transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
                active
                  ? "bg-fit-elevated text-cyan-300 border border-slate-600/70 font-medium"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              {opt.icon}
              {opt.label}
            </button>
          );
        })}
      </div>
      {help && <HelpTooltip text={help} title={helpTitle} />}
    </span>
  );
}
