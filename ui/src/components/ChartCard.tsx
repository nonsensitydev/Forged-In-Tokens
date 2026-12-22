import { useEffect, useRef, useState, type ReactNode } from "react";
import * as echarts from "echarts";
import { ChevronDown, Download, Maximize2, Minimize2 } from "lucide-react";

interface ChartCardProps {
  title: string;
  subtitle?: string;
  option: echarts.EChartsOption | null;
  height?: number;
  emptyMessage?: string;
  exportRows?: Array<Record<string, any>>;
  exportRaw?: any;
  allowLogToggle?: boolean;
  logScale?: boolean;
  onToggleLogScale?: () => void;
  allowEma?: boolean;
  emaAlpha?: number;
  onChangeEmaAlpha?: (alpha: number) => void;
  toolbarExtra?: ReactNode;
}

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function toCsv(rows: Array<Record<string, any>>): string {
  if (!rows.length) return "";
  const headers = Array.from(
    rows.reduce<Set<string>>((acc, row) => {
      Object.keys(row).forEach((k) => acc.add(k));
      return acc;
    }, new Set<string>())
  );
  const escape = (val: any) => {
    const s = val === null || val === undefined ? "" : String(val);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [
    headers.join(","),
    ...rows.map((r) => headers.map((h) => escape(r[h])).join(","))
  ].join("\n");
}

export function ChartCard({
  title,
  subtitle,
  option,
  height = 290,
  emptyMessage = "No telemetry or artifact data available yet.",
  exportRows,
  exportRaw,
  allowLogToggle = false,
  logScale = false,
  onToggleLogScale,
  allowEma = false,
  emaAlpha = 0,
  onChangeEmaAlpha,
  toolbarExtra
}: ChartCardProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const exportMenuRef = useRef<HTMLDivElement | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);

  useEffect(() => {
    if (!exportOpen) return;
    const onDown = (e: MouseEvent) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExportOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [exportOpen]);

  const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, "_");

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !option) return;

    const instance = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = instance;
    instance.setOption(option, { notMerge: true });

    const ro = new ResizeObserver(() => {
      instance.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      instance.dispose();
      chartRef.current = null;
    };
  }, [option, fullscreen]);

  const handleExportPng = () => {
    if (!chartRef.current) return;
    const url = chartRef.current.getDataURL({
      type: "png",
      pixelRatio: 2,
      backgroundColor: "#111622"
    });
    const a = document.createElement("a");
    a.href = url;
    a.download = `${slug}.png`;
    a.click();
  };

  const handleExportSvg = () => {
    if (!option) return;
    const host = document.createElement("div");
    host.style.width = "1000px";
    host.style.height = "520px";
    host.style.position = "fixed";
    host.style.left = "-9999px";
    document.body.appendChild(host);
    try {
      const svgChart = echarts.init(host, undefined, { renderer: "svg" });
      svgChart.setOption({ backgroundColor: "#111622", ...option });
      const svgText = svgChart.renderToSVGString();
      svgChart.dispose();
      downloadBlob(new Blob([svgText], { type: "image/svg+xml;charset=utf-8" }), `${slug}.svg`);
    } finally {
      document.body.removeChild(host);
    }
  };

  const handleExportCsv = () => {
    if (exportRows && exportRows.length > 0) {
      downloadBlob(new Blob([toCsv(exportRows)], { type: "text/csv;charset=utf-8" }), `${slug}.csv`);
      return;
    }
    const seriesList = Array.isArray((option as any)?.series) ? (option as any).series : [];
    const fallbackRows: Array<Record<string, any>> = [];
    for (const s of seriesList) {
      const sName = s.name || "series";
      const data = Array.isArray(s.data) ? s.data : [];
      data.forEach((pt: any, idx: number) => {
        if (Array.isArray(pt)) {
          fallbackRows.push({ series: sName, x: pt[0], y: pt[1] });
        } else if (pt && typeof pt === "object") {
          fallbackRows.push({ series: sName, ...pt });
        } else {
          fallbackRows.push({ series: sName, index: idx, value: pt });
        }
      });
    }
    downloadBlob(
      new Blob([toCsv(fallbackRows)], { type: "text/csv;charset=utf-8" }),
      `${slug}.csv`
    );
  };

  const handleExportJson = () => {
    const payload = exportRaw ?? exportRows ?? option;
    downloadBlob(
      new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
      `${slug}.json`
    );
  };

  const cardBody = (
    <div
      className={`rounded border border-fit-border bg-fit-surface flex flex-col min-w-0 ${
        fullscreen ? "fixed inset-4 z-50 shadow-2xl" : ""
      }`}
    >
      <div className="px-3.5 py-2 border-b border-fit-border flex flex-wrap sm:flex-nowrap items-center justify-between gap-2 min-h-[42px]">
        <div className="flex-1 min-w-0 flex items-center gap-2 overflow-hidden">
          <div className="text-xs font-semibold text-slate-100 truncate">{title}</div>
          {subtitle && (
            <div className="hidden xl:block text-[11px] font-mono text-slate-400 truncate">
              {subtitle}
            </div>
          )}
        </div>
        <div className="shrink-0 flex flex-wrap items-center gap-1.5">
          {toolbarExtra}
          {allowEma && onChangeEmaAlpha && (
            <label className="flex items-center gap-1 text-[11px] font-mono text-slate-400 px-1.5 py-0.5 rounded border border-fit-border bg-fit-canvas">
              <span>EMA</span>
              <input
                type="range"
                min={0}
                max={0.95}
                step={0.05}
                value={emaAlpha}
                onChange={(e) => onChangeEmaAlpha(parseFloat(e.target.value))}
                className="w-14 accent-cyan-400"
              />
              <span className="tabular-nums w-7">{emaAlpha.toFixed(2)}</span>
            </label>
          )}
          {allowLogToggle && onToggleLogScale && (
            <button
              type="button"
              onClick={onToggleLogScale}
              className={`h-6 px-2 rounded border text-[11px] font-mono ${
                logScale
                  ? "border-cyan-500/40 bg-cyan-500/15 text-cyan-300"
                  : "border-fit-border bg-fit-canvas text-slate-400 hover:text-slate-200"
              }`}
            >
              {logScale ? "LOG" : "LIN"}
            </button>
          )}
          <div ref={exportMenuRef} className="relative">
            <button
              type="button"
              disabled={!option && !exportRows?.length && !exportRaw}
              onClick={() => setExportOpen((v) => !v)}
              className="h-6 px-2 rounded border border-fit-border bg-fit-canvas text-[11px] font-mono text-slate-300 hover:bg-fit-elevated disabled:opacity-40 inline-flex items-center gap-1"
              title="Export chart or data"
              aria-haspopup="menu"
              aria-expanded={exportOpen}
            >
              <Download className="h-3 w-3" />
              Export
              <ChevronDown className="h-3 w-3 text-slate-500" />
            </button>
            {exportOpen && (
              <div
                role="menu"
                className="absolute right-0 top-full mt-1 z-50 w-32 rounded border border-slate-600/80 bg-[#0F1522] py-1 shadow-xl text-[11px] font-mono"
              >
                <button
                  type="button"
                  role="menuitem"
                  disabled={!option}
                  onClick={() => {
                    setExportOpen(false);
                    handleExportPng();
                  }}
                  className="w-full px-3 py-1.5 text-left text-slate-200 hover:bg-fit-elevated disabled:opacity-40"
                >
                  PNG image
                </button>
                <button
                  type="button"
                  role="menuitem"
                  disabled={!option}
                  onClick={() => {
                    setExportOpen(false);
                    handleExportSvg();
                  }}
                  className="w-full px-3 py-1.5 text-left text-slate-200 hover:bg-fit-elevated disabled:opacity-40"
                >
                  SVG vector
                </button>
                <button
                  type="button"
                  role="menuitem"
                  disabled={!option && !exportRows?.length}
                  onClick={() => {
                    setExportOpen(false);
                    handleExportCsv();
                  }}
                  className="w-full px-3 py-1.5 text-left text-slate-200 hover:bg-fit-elevated disabled:opacity-40"
                >
                  CSV table
                </button>
                <button
                  type="button"
                  role="menuitem"
                  disabled={!option && !exportRaw}
                  onClick={() => {
                    setExportOpen(false);
                    handleExportJson();
                  }}
                  className="w-full px-3 py-1.5 text-left text-slate-200 hover:bg-fit-elevated disabled:opacity-40"
                >
                  JSON data
                </button>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => setFullscreen((f) => !f)}
            className="h-6 px-1.5 rounded border border-fit-border bg-fit-canvas text-slate-400 hover:text-white"
            title={fullscreen ? "Exit Fullscreen" : "Fullscreen"}
          >
            {fullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>

      <div
        className="w-full relative"
        style={{ height: fullscreen ? "calc(100vh - 7rem)" : `${height}px` }}
      >
        {option ? (
          <div ref={containerRef} className="w-full h-full" />
        ) : (
          <div className="w-full h-full flex items-center justify-center text-xs font-mono text-slate-500 px-4 text-center">
            {emptyMessage}
          </div>
        )}
      </div>
    </div>
  );

  if (fullscreen) {
    return (
      <>
        <div className="fixed inset-0 z-40 bg-black/75" onClick={() => setFullscreen(false)} />
        {cardBody}
      </>
    );
  }
  return cardBody;
}
