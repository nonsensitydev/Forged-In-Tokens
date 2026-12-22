import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowLeft, X } from "lucide-react";
import { Button } from "./ui";
import { useUiStore } from "../stores/useUiStore";

export function GuideSpotlight() {
  const spotlight = useUiStore((s) => s.guideSpotlight);
  const workspace = useUiStore((s) => s.workspace);
  const clearGuideSpotlight = useUiStore((s) => s.clearGuideSpotlight);
  const setWorkspace = useUiStore((s) => s.setWorkspace);

  const [rect, setRect] = useState<DOMRect | null>(null);

  useEffect(() => {
    if (!spotlight || workspace !== spotlight.workspace) {
      setRect(null);
      return;
    }

    let cancelled = false;
    let attempts = 0;
    let targetEl: HTMLElement | null = null;
    let rafId = 0;

    const measure = () => {
      if (cancelled) return;
      if (!targetEl || !document.body.contains(targetEl)) {
        targetEl = document.querySelector(
          `[data-guide-id="${spotlight.targetId}"]`,
        ) as HTMLElement | null;
      }
      if (!targetEl) {
        if (attempts < 40) {
          attempts += 1;
          rafId = window.requestAnimationFrame(measure);
        }
        return;
      }
      if (attempts === 0) {
        targetEl.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
      }
      attempts += 1;
      setRect(targetEl.getBoundingClientRect());
    };

    measure();

    const onReflow = () => {
      if (targetEl && document.body.contains(targetEl)) {
        setRect(targetEl.getBoundingClientRect());
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") clearGuideSpotlight();
    };
    const onDocClick = (e: MouseEvent) => {
      if (targetEl && targetEl.contains(e.target as Node)) {
        clearGuideSpotlight();
      }
    };

    window.addEventListener("scroll", onReflow, true);
    window.addEventListener("resize", onReflow);
    document.addEventListener("keydown", onKey);
    document.addEventListener("click", onDocClick, true);
    const interval = window.setInterval(onReflow, 250);

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
      window.clearInterval(interval);
      window.removeEventListener("scroll", onReflow, true);
      window.removeEventListener("resize", onReflow);
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("click", onDocClick, true);
    };
  }, [spotlight, workspace, clearGuideSpotlight]);

  if (!spotlight || workspace !== spotlight.workspace || !rect || typeof document === "undefined") {
    return null;
  }

  const pad = 5;
  const ringTop = Math.max(4, rect.top - pad);
  const ringLeft = Math.max(4, rect.left - pad);
  const ringWidth = rect.width + pad * 2;
  const ringHeight = rect.height + pad * 2;

  const calloutWidth = 288;
  const spaceBelow = window.innerHeight - (rect.bottom + 12);
  const showAbove = spaceBelow < 150 && rect.top > 160;
  const calloutTop = showAbove
    ? Math.max(12, rect.top - 142)
    : Math.min(window.innerHeight - 150, rect.bottom + 12);
  const calloutLeft = Math.max(
    12,
    Math.min(window.innerWidth - calloutWidth - 12, rect.left),
  );

  return createPortal(
    <div className="pointer-events-none fixed inset-0 z-[85]" aria-live="polite">
      <div
        className="fixed rounded-[5px] border-2 border-amber-400 fit-spotlight-ring transition-all duration-150"
        style={{
          top: `${ringTop}px`,
          left: `${ringLeft}px`,
          width: `${ringWidth}px`,
          height: `${ringHeight}px`,
        }}
      />
      <div
        className="pointer-events-auto fixed rounded border border-amber-400/70 bg-[#0F1522] p-3 shadow-2xl space-y-2"
        style={{
          top: `${calloutTop}px`,
          left: `${calloutLeft}px`,
          width: `${calloutWidth}px`,
        }}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="text-xs font-semibold text-amber-300">{spotlight.title}</div>
          <button
            type="button"
            onClick={clearGuideSpotlight}
            aria-label="Close guide highlight"
            className="text-slate-400 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
        <p className="text-xs text-slate-200 leading-relaxed">{spotlight.hint}</p>
        <div className="flex items-center justify-between pt-1 border-t border-fit-border">
          <Button
            size="xs"
            variant="ghost"
            icon={<ArrowLeft className="h-3 w-3" />}
            onClick={() => {
              clearGuideSpotlight();
              setWorkspace("guide");
            }}
          >
            Back to Guide
          </Button>
          <Button size="xs" variant="secondary" onClick={clearGuideSpotlight}>
            Got it
          </Button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
