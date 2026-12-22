import { useEffect, useState } from "react";
import { AlertTriangle, Cpu, FolderOpen, HardDrive, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import { PathBrowserModal } from "./PathBrowserModal";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useUiStore } from "../stores/useUiStore";
import type { ActionResourceEstimate } from "../types/fit";
import { formatBytes } from "../utils/format";
import { Button } from "./ui";

type StorageBucketField = "artifacts_dir" | "checkpoints_dir" | "exports_dir" | "scratch_dir";

interface ResourceEstimateBoxProps {
  action: "prepare" | "train" | "probe" | "eval" | "surgery" | "export" | "import";
  params?: Record<string, any>;
  refreshKey?: string | number;
  title?: string;
  allowChangeBucket?: {
    bucket: StorageBucketField;
    label?: string;
  };
  secondaryBucket?: {
    bucket: StorageBucketField;
    label?: string;
  };
  allowCustomDir?: {
    value: string;
    onChange: (path: string) => void;
    label?: string;
  };
  compact?: boolean;
  onEstimated?: (estimate: ActionResourceEstimate) => void;
}

export function ResourceEstimateBox({
  action,
  params,
  refreshKey,
  title,
  allowChangeBucket,
  secondaryBucket,
  allowCustomDir,
  compact = false,
  onEstimated
}: ResourceEstimateBoxProps) {
  const { activeProject } = useProjectStore();
  const { config, loadConfig } = useConfigStore();
  const { showToast } = useUiStore();

  const [estimate, setEstimate] = useState<ActionResourceEstimate | null>(null);
  const [loading, setLoading] = useState(false);
  const [showBreakdown, setShowBreakdown] = useState(false);
  const [browsingTarget, setBrowsingTarget] = useState<
    StorageBucketField | "__custom_dir__" | null
  >(null);

  const paramsKey = JSON.stringify(params || {});
  const storageKey = JSON.stringify(config?.project?.storage || {});

  const fetchEstimate = async () => {
    if (!activeProject) {
      setEstimate(null);
      return;
    }
    setLoading(true);
    try {
      const res: ActionResourceEstimate = await api.estimateStorage({
        action,
        params: params || {}
      });
      setEstimate(res);
      onEstimated?.(res);
    } catch {
      // ignore transient error during project switch
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const timer = window.setTimeout(() => {
      fetchEstimate();
    }, 120);
    return () => window.clearTimeout(timer);
  }, [activeProject, action, paramsKey, storageKey, refreshKey]);

  const handleSaveBucket = async (bucket: StorageBucketField, value: string | null) => {
    try {
      await api.updateStoragePaths({ [bucket]: value });
      await loadConfig();
      await fetchEstimate();
      showToast(
        "success",
        value
          ? `Moved ${bucket.replace("_dir", "")} storage to ${value}.`
          : `Reset ${bucket.replace("_dir", "")} storage to default project folder.`
      );
    } catch (err: any) {
      showToast("error", err?.message || "Failed to update storage folder");
    }
  };

  if (!activeProject) return null;

  const isCustomBucketSet = allowChangeBucket
    ? Boolean(config?.project?.storage?.[allowChangeBucket.bucket])
    : false;
  const diskColor = !estimate
    ? "text-slate-300"
    : !estimate.fits_drive
    ? "text-rose-300"
    : estimate.tight_drive
    ? "text-amber-300"
    : "text-emerald-300";

  const borderTone = !estimate
    ? "border-fit-border bg-fit-canvas/70"
    : !estimate.fits_drive || !estimate.fits_vram
    ? "border-rose-500/40 bg-rose-950/20"
    : estimate.warning
    ? "border-amber-500/35 bg-amber-950/15"
    : "border-fit-border bg-fit-canvas/70";

  return (
    <div className={`rounded border ${borderTone} ${compact ? "px-3 py-1.5" : "px-3 py-2"} space-y-1.5 text-[11px] font-mono`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="text-slate-400 font-semibold flex items-center gap-1">
            <HardDrive className="h-3.5 w-3.5 text-cyan-400" />
            {title || "Est. Resources & Storage"}:
          </span>
          {estimate ? (
            <>
              <span className={diskColor}>
                Disk:{" "}
                <b>
                  {estimate.peak_disk_bytes === 0
                    ? "0 B"
                    : `~${formatBytes(estimate.peak_disk_bytes)}`}
                </b>
                {estimate.final_disk_bytes !== estimate.peak_disk_bytes && (
                  <span className="text-slate-400">
                    {" "}
                    (final ~{formatBytes(estimate.final_disk_bytes)})
                  </span>
                )}
              </span>

              <span className="text-slate-300">
                Drive: <b className="text-cyan-300">{estimate.target_drive}</b>
                {estimate.target_free_bytes !== null && (
                  <span className="text-slate-400">
                    {" "}
                    ({formatBytes(estimate.target_free_bytes)} free)
                  </span>
                )}
              </span>

              {estimate.scratch_drive &&
                estimate.scratch_peak_bytes !== undefined &&
                estimate.scratch_peak_bytes > 0 &&
                estimate.scratch_drive !== estimate.target_drive && (
                  <span className="text-slate-300">
                    Scratch: <b className="text-amber-300">{estimate.scratch_drive}</b>{" "}
                    (~{formatBytes(estimate.scratch_peak_bytes)})
                  </span>
                )}

              {estimate.vram_bytes !== null && (
                <span className={estimate.fits_vram ? "text-slate-300" : "text-rose-300"}>
                  <Cpu className="h-3 w-3 inline mr-0.5 text-cyan-400" />
                  VRAM: <b>~{formatBytes(estimate.vram_bytes)}</b>
                  {estimate.gpu_vram_bytes ? ` / ${formatBytes(estimate.gpu_vram_bytes)}` : ""}
                </span>
              )}

              {estimate.ram_bytes !== null && (
                <span className="text-slate-400">
                  RAM: <b className="text-slate-200">~{formatBytes(estimate.ram_bytes)}</b>
                </span>
              )}
            </>
          ) : (
            <span className="text-slate-500">{loading ? "Calculating…" : "Ready"}</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {estimate?.breakdown && estimate.breakdown.length > 0 && (
            <Button
              size="xs"
              variant="ghost"
              onClick={() => setShowBreakdown((v) => !v)}
            >
              {showBreakdown ? "Hide details" : "Details"}
            </Button>
          )}
          {allowChangeBucket && (
            <>
              <Button
                size="xs"
                variant="secondary"
                icon={<FolderOpen className="h-3 w-3 text-slate-400" />}
                onClick={() => setBrowsingTarget(allowChangeBucket.bucket)}
              >
                {allowChangeBucket.label || "Change folder…"}
              </Button>
              {isCustomBucketSet && (
                <Button
                  size="xs"
                  variant="ghost"
                  icon={<RotateCcw className="h-2.5 w-2.5" />}
                  onClick={() => handleSaveBucket(allowChangeBucket.bucket, null)}
                  title="Reset to default <project>/ subfolder"
                >
                  Reset
                </Button>
              )}
            </>
          )}
          {secondaryBucket && (
            <Button
              size="xs"
              variant="secondary"
              icon={<FolderOpen className="h-3 w-3 text-slate-400" />}
              onClick={() => setBrowsingTarget(secondaryBucket.bucket)}
            >
              {secondaryBucket.label || "Change scratch…"}
            </Button>
          )}
          {allowCustomDir && (
            <Button
              size="xs"
              variant="secondary"
              icon={<FolderOpen className="h-3 w-3 text-slate-400" />}
              onClick={() => setBrowsingTarget("__custom_dir__")}
            >
              {allowCustomDir.label || "Output folder…"}
            </Button>
          )}
        </div>
      </div>

      {estimate && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-400">
          <span className="truncate">
            Writes to: <code className="text-slate-200">{estimate.target_path}</code>
          </span>
          {estimate.note && <span className="text-slate-300">{estimate.note}</span>}
        </div>
      )}

      {estimate?.warning && (
        <div className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-200 flex items-start gap-1.5">
          <AlertTriangle className="h-3.5 w-3.5 text-amber-400 shrink-0 mt-0.5" />
          <span>{estimate.warning}</span>
        </div>
      )}

      {showBreakdown && estimate?.breakdown && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-1.5 pt-1">
          {estimate.breakdown.map((b) => (
            <div
              key={b.label}
              className="rounded border border-fit-border bg-fit-surface/70 px-2 py-1 flex items-center justify-between gap-2 text-[10px]"
            >
              <span className="text-slate-400 truncate">{b.label}</span>
              <span className="text-cyan-300 shrink-0">
                {b.bytes === 0 ? "0 B" : `~${formatBytes(b.bytes)}`}
              </span>
            </div>
          ))}
        </div>
      )}

      <PathBrowserModal
        open={browsingTarget !== null}
        title="Choose Destination Drive or Folder"
        subtitle="Select any folder on a local or external drive. Free space on that drive is used immediately."
        mode="directory"
        initialPath={
          browsingTarget === "__custom_dir__"
            ? allowCustomDir?.value || estimate?.target_path || ""
            : estimate?.target_path || ""
        }
        selectLabel="Use This Folder"
        onClose={() => setBrowsingTarget(null)}
        onSelect={async (picked) => {
          const tgt = browsingTarget;
          setBrowsingTarget(null);
          if (!tgt) return;
          if (tgt === "__custom_dir__" && allowCustomDir) {
            allowCustomDir.onChange(picked);
            return;
          }
          await handleSaveBucket(tgt as StorageBucketField, picked);
        }}
      />
    </div>
  );
}
