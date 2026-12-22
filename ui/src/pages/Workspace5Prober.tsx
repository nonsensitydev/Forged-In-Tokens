import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { Check, Gauge, Play } from "lucide-react";
import { api } from "../api/client";
import { ChartCard } from "../components/ChartCard";
import { isJobActive, JobProgressCard } from "../components/JobProgressCard";
import { ResourceEstimateBox } from "../components/ResourceEstimateBox";
import { TrainingTime } from "../components/TrainingTime";
import { Badge, Button, PageHeader, Panel, SectionHeader } from "../components/ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import { formatEtaHours } from "../utils/format";

export function Workspace5Prober() {
  const { activeProject } = useProjectStore();
  const { loadConfig } = useConfigStore();
  const { jobs, refreshJobs } = useTelemetryStore();
  const { showToast } = useUiStore();

  const [probe, setProbe] = useState<any | null>(null);
  const [running, setRunning] = useState(false);

  const loadLatest = async () => {
    try {
      const res = await api.getLatestProbe();
      if (res.available) setProbe(res.probe);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (activeProject) loadLatest();
  }, [activeProject]);

  const latestProbeJob = jobs.find((j) => j.kind === "probe");
  const probeActive = isJobActive(latestProbeJob);
  useEffect(() => {
    if (latestProbeJob?.status === "completed") loadLatest();
  }, [latestProbeJob?.status, latestProbeJob?.job_id]);

  const handleRunProbe = async (asyncJob: boolean) => {
    setRunning(true);
    try {
      const res = await api.runProbe({ async_job: asyncJob });
      if (asyncJob) {
        await refreshJobs();
        showToast("info", `Started Pre-Flight Probe (${res.job_id}).`);
      } else {
        setProbe(res.probe);
        showToast("success", "Pre-Flight Probe completed.");
      }
    } catch (err: any) {
      showToast("error", err?.message || "Probe failed");
    } finally {
      setRunning(false);
    }
  };

  const handleApply = async () => {
    try {
      const res = await api.applyProbe({});
      await loadConfig();
      showToast(
        "success",
        `Applied micro_batch_size=${res.applied.micro_batch_size}, grad_checkpointing=${res.applied.grad_checkpointing}`,
      );
    } catch (err: any) {
      showToast("error", err?.message || "Failed to apply settings");
    }
  };

  const paretoOption = useMemo<EChartsOption | null>(() => {
    const sweep: any[] = probe?.sweep || [];
    if (!sweep.length) return null;
    const rec = probe?.recommended;
    const valid = sweep.filter((s) => !s.oom);
    const oom = sweep.filter((s) => s.oom);
    return {
      backgroundColor: "transparent",
      tooltip: {
        backgroundColor: "#111622",
        borderColor: "#1E2638",
        textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
        formatter: (p: any) => {
          const d = p.data.meta;
          return [
            `<b>mbs=${d.micro_batch_size} · ckpt=${d.grad_checkpointing}</b>`,
            d.oom ? "<span style='color:#F43F5E'>OOM</span>" : `Peak VRAM: ${d.peak_vram_gb} GB`,
            `Throughput: ${d.tok_per_s} tok/s (${d.mfu_pct}% MFU)`,
            d.eta_hours !== null ? `ETA: ${formatEtaHours(d.eta_hours)}` : "",
          ]
            .filter(Boolean)
            .join("<br/>");
        },
      },
      legend: { textStyle: { color: "#CBD5E1", fontSize: 11 } },
      grid: { top: 34, right: 24, bottom: 44, left: 56 },
      xAxis: { type: "value", name: "Peak VRAM (GB)", nameLocation: "middle", nameGap: 25, axisLabel: { color: "#94A3B8", fontSize: 10 }, nameTextStyle: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      yAxis: { type: "value", name: "tok/s", axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      series: [
        {
          name: "Valid",
          type: "scatter",
          symbolSize: 13,
          data: valid.map((s) => ({
            value: [s.peak_vram_gb, s.tok_per_s],
            meta: s,
            itemStyle: {
              color:
                rec &&
                s.micro_batch_size === rec.micro_batch_size &&
                s.grad_checkpointing === rec.grad_checkpointing
                  ? "#10B981"
                  : "#22D3EE",
            },
          })),
        },
        ...(oom.length
          ? [
              {
                name: "OOM",
                type: "scatter" as const,
                symbol: "triangle",
                symbolSize: 11,
                data: oom.map((s) => ({
                  value: [s.peak_vram_gb, 0],
                  meta: s,
                  itemStyle: { color: "#F43F5E" },
                })),
              },
            ]
          : []),
      ],
    };
  }, [probe]);

  const parityOption = useMemo<EChartsOption | null>(() => {
    const ops: any[] = probe?.parity?.operators || [];
    if (!ops.length) return null;
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", backgroundColor: "#111622", borderColor: "#1E2638", textStyle: { color: "#E2E8F0", fontSize: 11 } },
      grid: { top: 24, right: 20, bottom: 32, left: 52 },
      xAxis: { type: "category", data: ops.map((o) => o.operator), axisLabel: { color: "#94A3B8", fontSize: 11 } },
      yAxis: { type: "value", min: 0.9, max: 1.0005, axisLabel: { color: "#94A3B8", fontSize: 10 }, splitLine: { lineStyle: { color: "#1E2638" } } },
      series: [
        {
          name: "Grad Cosine",
          type: "bar",
          data: ops.map((o) => ({
            value: o.grad_cosine_sim,
            itemStyle: { color: o.passed ? "#10B981" : "#F43F5E" },
          })),
        },
      ],
    };
  }, [probe]);

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 5, total: 9 }}
        title="Pre-Flight Prober"
        icon={<Gauge className="h-4 w-4" />}
        help="Benchmarks batch size vs VRAM, checks fused kernel parity against eager PyTorch, and estimates total training time."
        actions={
          <>
            <Button
              size="sm"
              variant="secondary"
              disabled={!activeProject || !probe?.recommended}
              icon={<Check className="h-3.5 w-3.5 text-emerald-400" />}
              onClick={handleApply}
            >
              Apply Recommended
            </Button>
            <Button
              size="sm"
              variant="primary"
              data-guide-id="probe-run-btn"
              loading={running || probeActive}
              disabled={!activeProject}
              icon={<Play className="h-3.5 w-3.5" />}
              onClick={() => handleRunProbe(true)}
            >
              Run Probe
            </Button>
          </>
        }
        prevStep={{ label: "Model & Config", workspace: "config" }}
        nextStep={{ label: "Mission Control", workspace: "mission" }}
      />

      <TrainingTime
        key={activeProject}
        probeOps={probe?.exact_flops_per_tok}
        probeDevice={probe?.hardware?.uuid}
        measured={probe?.recommended?.tok_per_s}
        peakMemory={probe?.recommended?.peak_vram_gb}
      />

      <ResourceEstimateBox action="probe" title="Probe Overhead" compact />

      {latestProbeJob && <JobProgressCard job={latestProbeJob} title="Pre-Flight Probe" />}

      {probe?.recommended && (
        <Panel padded={false}>
          <div className="grid grid-cols-2 sm:grid-cols-5 divide-y sm:divide-y-0 sm:divide-x divide-fit-border text-xs font-mono tabular-nums">
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">Recommended</div>
              <div className="text-slate-100 font-semibold">
                mbs={probe.recommended.micro_batch_size} · {probe.recommended.grad_checkpointing}
              </div>
            </div>
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">Peak VRAM</div>
              <div className="text-cyan-300 font-semibold">{probe.recommended.peak_vram_gb} GB</div>
            </div>
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">Throughput</div>
              <div className="text-emerald-300 font-semibold">{probe.recommended.tok_per_s} tok/s</div>
            </div>
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">MFU</div>
              <div className="text-emerald-300 font-semibold">{probe.recommended.mfu_pct}%</div>
            </div>
            <div className="px-3.5 py-2">
              <div className="text-[10px] uppercase text-slate-500">Full-Run ETA</div>
              <div className="text-slate-200 font-semibold">{formatEtaHours(probe.recommended.eta_hours)}</div>
            </div>
          </div>
        </Panel>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <ChartCard
          title="VRAM vs Throughput"
          subtitle="Peak VRAM (GB) vs tok/s"
          option={paretoOption}
          height={270}
          emptyMessage="Run a probe to measure throughput and VRAM."
          exportRows={probe?.sweep}
        />
        <ChartCard
          title="Kernel Numerical Parity"
          subtitle="Gradient cosine similarity vs eager"
          option={parityOption}
          height={270}
          emptyMessage="Run a probe to verify kernel parity."
          exportRows={probe?.parity?.operators}
        />
      </div>

      {probe?.parity && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <Panel
            padded={false}
            header={
              <SectionHeader
                title="Operator Parity"
                badge={probe.parity.all_passed ? "ALL PASS" : "CHECK"}
                badgeTone={probe.parity.all_passed ? "success" : "danger"}
              />
            }
          >
            <table className="ide-table">
              <thead>
                <tr>
                  <th className="pl-3.5">Operator</th>
                  <th>Backend</th>
                  <th>Rel L2</th>
                  <th>Grad Cos</th>
                  <th className="pr-3.5">Status</th>
                </tr>
              </thead>
              <tbody>
                {probe.parity.operators.map((op: any) => (
                  <tr key={op.operator}>
                    <td className="pl-3.5 text-cyan-300">{op.operator}</td>
                    <td className="text-slate-300">{op.active_backend}</td>
                    <td>{op.rel_l2_err}</td>
                    <td>{op.grad_cosine_sim}</td>
                    <td className="pr-3.5">
                      <Badge tone={op.passed ? "success" : "danger"}>
                        {op.passed ? "PASS" : "FAIL"}
                      </Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>

          <Panel padded={false} header={<SectionHeader title="Kernel Dispatch" />}>
            <table className="ide-table">
              <thead>
                <tr>
                  <th className="pl-3.5">Op</th>
                  <th>Requested</th>
                  <th>Active</th>
                  <th className="pr-3.5">Note</th>
                </tr>
              </thead>
              <tbody>
                {probe.parity.dispatch.map((d: any) => (
                  <tr key={d.operator}>
                    <td className="pl-3.5 text-cyan-300">{d.operator}</td>
                    <td className="text-slate-400">{d.requested}</td>
                    <td>
                      <Badge tone={d.fallback ? "warning" : "success"}>{d.active}</Badge>
                    </td>
                    <td className="pr-3.5 text-slate-400 text-[11px]">{d.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        </div>
      )}
    </div>
  );
}
