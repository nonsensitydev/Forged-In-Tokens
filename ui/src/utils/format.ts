import type { WorkspaceId } from "../types/fit";

export function formatBytes(bytes?: number | null): string {
  if (bytes === undefined || bytes === null || !Number.isFinite(bytes)) return "—";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let val = bytes / 1024;
  let u = 0;
  while (val >= 1024 && u < units.length - 1) {
    val /= 1024;
    u++;
  }
  return `${val >= 100 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[u]}`;
}

export function formatDuration(seconds?: number | null): string {
  if (seconds === undefined || seconds === null || !Number.isFinite(seconds)) return "—";
  const clamped = Math.max(0, seconds);
  if (clamped < 1) return "<1s";
  const totalSec = Math.round(clamped);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m ${String(s).padStart(2, "0")}s`;
  if (m > 0) return `${String(m).padStart(2, "0")}m ${String(s).padStart(2, "0")}s`;
  return `${s}s`;
}

export function formatEtaHours(hours?: number | null): string {
  if (hours === undefined || hours === null || !Number.isFinite(hours)) return "—";
  return formatDuration(hours * 3600);
}

export function formatCount(value?: number | null, unit?: string): string {
  if (value === undefined || value === null || !Number.isFinite(value)) return "—";
  if (unit === "bytes") return formatBytes(value);
  return Math.round(value).toLocaleString();
}

export function formatRate(rate?: number | null, unit?: string): string {
  if (rate === undefined || rate === null || !Number.isFinite(rate) || rate <= 0) return "—";
  if (unit === "bytes") {
    return `${formatBytes(rate)}/s`;
  }
  if (unit === "steps" && rate < 1) {
    return `${(1 / rate).toFixed(2)}s/step`;
  }
  const u = unit || "items";
  if (rate >= 1000) {
    return `${(rate / 1000).toFixed(2)}k ${u}/s`;
  }
  if (rate >= 10) {
    return `${rate.toFixed(1)} ${u}/s`;
  }
  return `${rate.toFixed(2)} ${u}/s`;
}

export function jobKindLabel(kind?: string): string {
  switch (kind) {
    case "prepare":
      return "Data Prepare";
    case "probe":
      return "Pre-Flight Probe";
    case "posttrain_sft":
      return "Fine-tuning (SFT)";
    case "posttrain_dpo":
      return "Preference training (DPO)";
    case "posttrain_compare":
      return "Chat comparison";
    case "posttrain_import_hf":
      return "Import HF Model";
    case "posttrain_arch_adapt":
      return "Loop / MTP Upgrade";
    case "posttrain_qat":
      return "QAT";
    case "posttrain_prune":
      return "Model Pruning";
    case "train":
      return "Training";
    case "eval":
      return "Benchmark Eval";
    case "inspect":
      return "Corpus Inspect";
    case "copy_data":
      return "Copying Dataset";
    case "surgery":
      return "Model Surgery";
    case "export":
      return "Model Export";
    default:
      return kind ? kind.toUpperCase() : "Job";
  }
}

export function jobTargetWorkspace(kind?: string): WorkspaceId {
  switch (kind) {
    case "prepare":
    case "inspect":
    case "copy_data":
      return "data";
    case "posttrain_sft":
    case "posttrain_dpo":
    case "posttrain_compare":
      return "conversations";
    case "posttrain_import_hf":
    case "posttrain_arch_adapt":
    case "posttrain_qat":
    case "posttrain_prune":
      return "tuning";
    case "probe":
      return "probe";
    case "train":
      return "mission";
    case "eval":
      return "eval";
    case "surgery":
      return "surgery";
    case "export":
      return "export";
    default:
      return "overview";
  }
}
