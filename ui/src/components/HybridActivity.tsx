import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, ChevronRight, Cpu, HardDrive, Loader2 } from "lucide-react";
import { useServerStore } from "../stores/useServerStore";
import { useUiStore } from "../stores/useUiStore";
import { formatDuration } from "../utils/format";

type Activity = {
  kind: string;
  label: string;
  state: "running" | "stale" | "paused" | "interrupted" | "failed" | "completed";
  device: string;
  started: number;
  age: number;
  current?: number;
  total?: number;
  step?: number;
  loss?: number;
  rate?: number;
  eta?: number;
  docs?: number;
  splits?: Record<string,number>;
};

type Snapshot = {node: string; jobs: Activity[]; error: boolean};

export function useHybridActivity() {
  const node = useServerStore(s => s.activeNodeId);
  const switching = useServerStore(s => s.switching);
  const [snapshot, setSnapshot] = useState<Snapshot>();
  useEffect(() => {
    setSnapshot(undefined);
    if (switching) return;
    let active = true;
    let timer: number;
    let request: AbortController;
    const poll = async () => {
      request = new AbortController();
      const deadline = window.setTimeout(() => request.abort(), 10000);
      try {
        const response = await fetch("/api/hybrid/activity", {cache:"no-store", signal:request.signal});
        if (!response.ok) throw Error("Activity unavailable");
        const result = await response.json();
        if (!Array.isArray(result.jobs)) throw Error("Invalid activity");
        if (active) setSnapshot({node, jobs:result.jobs, error:false});
      } catch {
        if (active) setSnapshot({node, jobs:[], error:true});
      } finally {
        window.clearTimeout(deadline);
        if (active) timer = window.setTimeout(poll, 4000);
      }
    };
    void poll();
    return () => {
      active = false;
      request?.abort();
      window.clearTimeout(timer);
    };
  }, [node, switching]);
  return !switching && snapshot?.node === node ? snapshot : undefined;
}

const count = new Intl.NumberFormat("en", {notation:"compact", maximumFractionDigits:2});
const states = {
  running:"Running", stale:"No recent progress", paused:"Paused",
  interrupted:"Interrupted", failed:"Failed", completed:"Completed"
};

export function HybridActivityRow({job}:{job:Activity}) {
  const open = useUiStore(s => s.setWorkspace);
  const running = job.state === "running";
  const done = job.state === "completed";
  const packing = job.kind === "pack" || job.kind === "pilot";
  const Icon = packing ? HardDrive : Cpu;
  const pct = job.total && job.current != null ? Math.min(100,100*job.current/job.total) : null;
  const device = job.device.replace(/^cuda:/,"GPU ").toUpperCase();
  const details = job.splits ? Object.entries(job.splits)
    .map(([name,value]) => name+" "+value.toLocaleString()).join(" · ") : undefined;

  return (
    <button type="button" onClick={() => open("hybrid")}
      title={details ?? "Open Hybrid Training"}
      className="w-full group text-left flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums px-1 py-1 rounded hover:bg-fit-elevated focus-visible:outline-fit-cyan">
      <span className="inline-flex items-center gap-1.5 font-medium text-fit-text">
        <Icon size={14} className="text-fit-cyan"/>{job.label}
        {device && <span className="text-[10px] text-fit-muted font-mono">{device}</span>}
      </span>
      <span className={"inline-flex items-center gap-1 text-[11px] "+(running || done ? "text-emerald-300" : "text-amber-300")}>
        {running ? <Loader2 size={12} className="motion-safe:animate-spin"/> : done ? <CheckCircle2 size={12}/> : <AlertCircle size={12}/>}
        {states[job.state]}
      </span>
      {pct !== null && <span className="inline-flex items-center gap-2 text-[11px] font-mono">
        <progress className="h-1.5 w-20 lg:w-28 accent-fit-cyan" aria-label={job.label} value={pct} max={100}/>
        <span className="text-fit-cyan">{pct.toFixed(1)}%</span>
        <span>{count.format(job.current!)} / {count.format(job.total!)} tokens</span>
      </span>}
      <span className="flex flex-wrap items-center gap-x-3 text-[11px] text-fit-muted">
        {job.step != null && <span>Step {job.step.toLocaleString()}</span>}
        {job.loss != null && <span>Loss {job.loss.toFixed(3)}</span>}
        {running && !!job.rate && <span>{job.rate.toLocaleString()} tok/s</span>}
        {job.docs != null && <span>{count.format(job.docs)} documents</span>}
        {job.eta != null && <span>~{formatDuration(job.eta).replace(/ \d+s$/, "")} left</span>}
        {(packing || job.state === "stale") && !done && <span>Last update {formatDuration(job.age)} ago</span>}
      </span>
      <span className="ml-auto flex items-center text-[11px] text-fit-muted group-hover:text-fit-cyan">
        Hybrid Training <ChevronRight size={14}/>
      </span>
    </button>
  );
}

