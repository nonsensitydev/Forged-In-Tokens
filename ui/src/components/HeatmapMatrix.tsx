import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { Pause, Play } from "lucide-react";
import { ChartCard } from "./ChartCard";

interface HeatmapMatrixProps {
  title: string;
  subtitle?: string;
  steps: number[];
  selectedStep: number | null;
  onSelectStep: (step: number) => void;
  matrix: number[][];
  minVal?: number;
  maxVal?: number;
  colorRange?: string[];
  emptyMessage?: string;
}

export function HeatmapMatrix({
  title,
  subtitle,
  steps,
  selectedStep,
  onSelectStep,
  matrix,
  minVal,
  maxVal,
  colorRange = ["#0B0E14", "#155E75", "#22D3EE", "#F59E0B", "#F43F5E"],
  emptyMessage = "No Tier 2 matrix captured yet."
}: HeatmapMatrixProps) {
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing || steps.length < 2) return;
    const timer = window.setInterval(() => {
      const idx = selectedStep !== null ? steps.indexOf(selectedStep) : -1;
      const next = steps[(idx + 1) % steps.length];
      onSelectStep(next);
    }, 900);
    return () => window.clearInterval(timer);
  }, [playing, steps, selectedStep, onSelectStep]);

  const { option, exportRows } = useMemo(() => {
    if (!matrix || matrix.length === 0 || matrix[0].length === 0) {
      return { option: null, exportRows: [] };
    }
    const rows = matrix.length;
    const cols = matrix[0].length;
    const data: Array<[number, number, number]> = [];
    const flatRows: Array<Record<string, any>> = [];
    let lo = minVal ?? Infinity;
    let hi = maxVal ?? -Infinity;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = Number(matrix[r][c]);
        data.push([c, r, Number(v.toFixed(4))]);
        flatRows.push({ step: selectedStep, layer: r, head: c, value: v });
        if (minVal === undefined && v < lo) lo = v;
        if (maxVal === undefined && v > hi) hi = v;
      }
    }
    if (!Number.isFinite(lo)) lo = 0;
    if (!Number.isFinite(hi) || hi === lo) hi = lo + 1;

    const opt: EChartsOption = {
      backgroundColor: "transparent",
      tooltip: {
        position: "top",
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
        formatter: (p: any) =>
          `Layer ${p.value[1]} • Head ${p.value[0]}<br/>Value: <b>${p.value[2]}</b>`
      },
      grid: { top: 18, right: 56, bottom: 28, left: 46 },
      xAxis: {
        type: "category",
        data: Array.from({ length: cols }, (_, i) => `H${i}`),
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        axisLine: { lineStyle: { color: "#1E2638" } }
      },
      yAxis: {
        type: "category",
        data: Array.from({ length: rows }, (_, i) => `L${i}`),
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        axisLine: { lineStyle: { color: "#1E2638" } }
      },
      visualMap: {
        min: lo,
        max: hi,
        calculable: true,
        orient: "vertical",
        right: 6,
        top: "center",
        itemHeight: 160,
        textStyle: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        inRange: { color: colorRange }
      },
      series: [
        {
          name: title,
          type: "heatmap",
          data,
          emphasis: { itemStyle: { shadowBlur: 6, shadowColor: "rgba(34,211,238,0.6)" } }
        }
      ]
    };
    return { option: opt, exportRows: flatRows };
  }, [matrix, selectedStep, minVal, maxVal, colorRange, title]);

  const stepIdx = selectedStep !== null ? Math.max(0, steps.indexOf(selectedStep)) : 0;

  return (
    <ChartCard
      title={title}
      subtitle={selectedStep !== null ? `${subtitle || "Layer × Head"} • Step ${selectedStep}` : subtitle}
      option={option}
      height={280}
      emptyMessage={emptyMessage}
      exportRows={exportRows}
      toolbarExtra={
        steps.length > 0 ? (
          <div className="flex items-center gap-1.5 rounded border border-fit-border bg-fit-canvas px-2 py-0.5">
            <button
              type="button"
              onClick={() => setPlaying((p) => !p)}
              disabled={steps.length < 2}
              className="text-cyan-400 hover:text-cyan-300 disabled:opacity-30"
              title="Play/Pause Step Scrubber"
            >
              {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
            </button>
            <input
              type="range"
              min={0}
              max={Math.max(0, steps.length - 1)}
              value={stepIdx}
              onChange={(e) => onSelectStep(steps[Number(e.target.value)])}
              className="w-20 accent-cyan-400"
            />
            <span className="text-[11px] font-mono tabular-nums text-slate-300">
              s{selectedStep ?? steps[0]}
            </span>
          </div>
        ) : null
      }
    />
  );
}
