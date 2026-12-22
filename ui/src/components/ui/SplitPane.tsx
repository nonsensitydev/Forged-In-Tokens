import { useEffect, useRef, useState, type ReactNode } from "react";

export function SplitPane({
  left,
  right,
  rightOpen,
  storageKey = "fit.splitpane.widthPct",
  defaultRightPct = 42,
  minRightPct = 24,
  maxRightPct = 65,
  className = "",
}: {
  left: ReactNode;
  right: ReactNode;
  rightOpen: boolean;
  storageKey?: string;
  defaultRightPct?: number;
  minRightPct?: number;
  maxRightPct?: number;
  className?: string;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const [rightPct, setRightPct] = useState<number>(() => {
    try {
      const saved = Number(window.localStorage.getItem(storageKey));
      if (Number.isFinite(saved) && saved >= minRightPct && saved <= maxRightPct) {
        return saved;
      }
    } catch {
      // ignore storage errors
    }
    return defaultRightPct;
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(storageKey, String(rightPct.toFixed(1)));
    } catch {
      // ignore
    }
  }, [rightPct, storageKey]);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current || !containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((rect.right - e.clientX) / rect.width) * 100;
      setRightPct(Math.max(minRightPct, Math.min(maxRightPct, pct)));
    };
    const onUp = () => {
      if (draggingRef.current) {
        draggingRef.current = false;
        document.body.style.cursor = "";
        document.body.style.userSelect = "";
      }
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [minRightPct, maxRightPct]);

  return (
    <div ref={containerRef} className={`flex flex-col lg:flex-row min-w-0 gap-3 lg:gap-0 ${className}`}>
      <div
        className="min-w-0 flex-1"
        style={rightOpen ? { minWidth: "35%" } : undefined}
      >
        {left}
      </div>
      {rightOpen && (
        <>
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize editor pane"
            onMouseDown={(e) => {
              e.preventDefault();
              draggingRef.current = true;
              document.body.style.cursor = "col-resize";
              document.body.style.userSelect = "none";
            }}
            className="hidden lg:flex w-2 shrink-0 items-center justify-center cursor-col-resize group mx-0.5"
          >
            <span className="w-[2px] h-full rounded bg-fit-border group-hover:bg-cyan-400 transition-colors" />
          </div>
          <div
            className="min-w-0 shrink-0 lg:w-[var(--fit-right-pct)]"
            style={{ ["--fit-right-pct" as any]: `${rightPct}%` }}
          >
            {right}
          </div>
        </>
      )}
    </div>
  );
}
