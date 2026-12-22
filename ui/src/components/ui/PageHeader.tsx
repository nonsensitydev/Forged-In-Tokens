import type { ReactNode } from "react";
import { ArrowLeft, ArrowRight } from "lucide-react";
import { useUiStore } from "../../stores/useUiStore";
import type { WorkspaceId } from "../../types/fit";
import { Badge, type BadgeTone } from "./Badge";
import { Button } from "./Button";
import { HelpTooltip } from "./HelpTooltip";

export interface FlowLink {
  label: string;
  workspace: WorkspaceId;
}

export function PageHeader({
  title,
  icon,
  help,
  helpTitle,
  badge,
  badgeTone = "neutral",
  step,
  meta,
  actions,
  prevStep,
  nextStep,
}: {
  title: string;
  icon?: ReactNode;
  help?: string;
  helpTitle?: string;
  badge?: string;
  badgeTone?: BadgeTone;
  step?: { current: number; total: number } | "tool" | "docs";
  meta?: ReactNode;
  actions?: ReactNode;
  prevStep?: FlowLink;
  nextStep?: FlowLink;
}) {
  const setWorkspace = useUiStore((s) => s.setWorkspace);
  const stepLabel =
    step === "tool"
      ? "TOOL"
      : step === "docs"
      ? "DOCS"
      : step
      ? `STEP ${step.current}/${step.total}`
      : null;

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-fit-border min-h-[42px]">
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        {icon && <span className="text-cyan-400 shrink-0 flex items-center">{icon}</span>}
        {stepLabel && (
          <Badge tone={step === "tool" || step === "docs" ? "neutral" : "info"}>
            {stepLabel}
          </Badge>
        )}
        <h1 className="text-sm font-semibold text-white tracking-tight truncate">{title}</h1>
        {badge && <Badge tone={badgeTone}>{badge}</Badge>}
        {help && <HelpTooltip text={help} title={helpTitle || title} />}
        {meta && <span className="text-[11px] font-mono text-slate-400 truncate">{meta}</span>}
      </div>

      {(actions || prevStep || nextStep) && (
        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          {actions && <div className="flex flex-wrap items-center gap-1.5">{actions}</div>}
          {(prevStep || nextStep) && (
            <div className="flex items-center gap-1 border-l border-fit-border pl-2 ml-1">
              {prevStep && (
                <Button
                  size="sm"
                  variant="ghost"
                  icon={<ArrowLeft className="h-3.5 w-3.5" />}
                  onClick={() => setWorkspace(prevStep.workspace)}
                  title={`Go back to ${prevStep.label}`}
                >
                  <span className="hidden sm:inline">{prevStep.label}</span>
                </Button>
              )}
              {nextStep && (
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => setWorkspace(nextStep.workspace)}
                  title={`Continue to ${nextStep.label}`}
                >
                  <span>Next: {nextStep.label}</span>
                  <ArrowRight className="h-3.5 w-3.5 ml-1" />
                </Button>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
