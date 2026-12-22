import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { ChartCard } from "./ChartCard";

interface DagNode {
  id: string;
  run_id: string;
  step: number;
  tokens_seen: number;
  phase: string;
  is_milestone: boolean;
  val_bpb: Record<string, number>;
  layer_map: number[] | null;
}

interface LineageDAGProps {
  nodes: DagNode[];
  edges: Array<{ source: string; target: string }>;
  selectedCheckpointId: string | null;
  onSelectCheckpoint: (id: string) => void;
}

export function LineageDAG({
  nodes,
  edges,
  selectedCheckpointId,
  onSelectCheckpoint
}: LineageDAGProps) {
  const dagOption = useMemo<EChartsOption | null>(() => {
    if (!nodes.length) return null;

    const phaseColors: Record<string, string> = {
      warmup: "#38BDF8",
      stable: "#22D3EE",
      cooldown: "#10B981",
      complete: "#10B981",
      dus: "#F59E0B",
      vocab_resize: "#A855F7",
      cpt: "#EC4899"
    };

    const runOrder = Array.from(new Set(nodes.map((n) => n.run_id)));
    const graphNodes = nodes.map((n, idx) => {
      const yLane = runOrder.indexOf(n.run_id) * 90;
      return {
        name: n.id,
        x: idx * 140,
        y: yLane,
        symbolSize: n.id === selectedCheckpointId ? 24 : n.is_milestone ? 19 : 14,
        itemStyle: {
          color: phaseColors[n.phase] || "#22D3EE",
          borderColor: n.id === selectedCheckpointId ? "#FFFFFF" : "#0B0E14",
          borderWidth: n.id === selectedCheckpointId ? 2 : 1
        },
        label: {
          show: true,
          position: "bottom" as const,
          color: "#CBD5E1",
          fontFamily: "JetBrains Mono",
          fontSize: 10,
          formatter: `s${n.step} (${n.phase})`
        },
        value: n.step
      };
    });

    return {
      backgroundColor: "transparent",
      tooltip: {
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
        formatter: (params: any) => {
          const n = nodes.find((item) => item.id === params?.name);
          if (!n) return "";
          const bpb = n.val_bpb?.["val_bpb/overall"];
          return [
            `<b>${n.id}</b>`,
            `Run: ${n.run_id}`,
            `Phase: ${n.phase}`,
            `Step: ${n.step} • Tokens: ${n.tokens_seen.toLocaleString()}`,
            bpb !== undefined ? `Val BPB: ${bpb.toFixed(4)}` : ""
          ]
            .filter(Boolean)
            .join("<br/>");
        }
      },
      series: [
        {
          type: "graph",
          layout: "none",
          roam: true,
          edgeSymbol: ["none", "arrow"],
          edgeSymbolSize: [4, 8],
          data: graphNodes,
          links: edges.map((e) => ({
            source: e.source,
            target: e.target,
            lineStyle: { color: "#475569", width: 1.5, curveness: 0.15 }
          }))
        }
      ]
    };
  }, [nodes, edges, selectedCheckpointId]);

  const selectedNode = nodes.find((n) => n.id === selectedCheckpointId) || nodes.find((n) => n.layer_map);

  return (
    <div className="space-y-3">
      <ChartCard
        title="Checkpoint Lineage DAG (Scratch → WSD Cooldown → DUS)"
        subtitle={`${nodes.length} checkpoints • ${edges.length} lineage edges`}
        option={dagOption}
        height={280}
        emptyMessage="No checkpoints saved yet. Train a run or run surgery to populate the lineage DAG."
        exportRaw={{ nodes, edges }}
      />

      {nodes.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {nodes.map((n) => (
            <button
              key={n.id}
              type="button"
              onClick={() => onSelectCheckpoint(n.id)}
              className={`px-2 py-1 rounded border text-[11px] font-mono tabular-nums ${
                n.id === selectedCheckpointId
                  ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                  : "border-fit-border bg-fit-surface text-slate-300 hover:border-slate-500"
              }`}
            >
              {n.id} ({n.phase} @ s{n.step})
            </button>
          ))}
        </div>
      )}

      {selectedNode?.layer_map && (
        <div className="rounded-lg border border-fit-border bg-fit-surface p-3">
          <div className="text-xs font-semibold text-amber-300 mb-2">
            DUS Layer-Cloning Map — {selectedNode.id} ({selectedNode.layer_map.length} target layers)
          </div>
          <div className="flex flex-wrap gap-1.5">
            {selectedNode.layer_map.map((srcLayer, dstLayer) => (
              <div
                key={dstLayer}
                className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[11px] font-mono tabular-nums text-amber-200"
              >
                L{dstLayer} ← src[{srcLayer}]
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
