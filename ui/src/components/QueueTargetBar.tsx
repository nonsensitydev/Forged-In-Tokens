import { useState } from "react";
import { ListPlus, SlidersHorizontal } from "lucide-react";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useUiStore } from "../stores/useUiStore";
import type { QueueTaskKind } from "../types/fit";
import { Button } from "./ui";

export function QueueTargetBar({
  taskKind,
  buildTask,
  sourceLabel,
  disabled,
  compact,
  label = "Send to Queue",
}: {
  taskKind: QueueTaskKind;
  buildTask: () => Record<string, any>;
  sourceLabel: string;
  disabled?: boolean;
  compact?: boolean;
  label?: string;
}) {
  const activeProject = useProjectStore((s) => s.activeProject);
  const {
    providers,
    storageTargets,
    defaultProviderId,
    defaultStorageId,
    setDefaultTargets,
    openDispatchModal,
    enqueueJob,
    setMissionTab,
  } = useQueueStore();
  const { setWorkspace, showToast } = useUiStore();
  const [busy, setBusy] = useState(false);

  const vastReady = providers.some((p) => p.id === "vast_ai" && p.configured);

  const handleQuickEnqueue = async () => {
    if (!activeProject) {
      showToast("error", "Open or create a project first.");
      return;
    }
    const task = buildTask();
    // Cloud runs open pre-flight modal so user confirms cost/limits before billing.
    if (defaultProviderId === "vast_ai" || defaultProviderId === "google_colab") {
      openDispatchModal({
        taskKind,
        task,
        providerId: defaultProviderId,
        storageId: defaultStorageId,
        sourceLabel,
      });
      return;
    }
    setBusy(true);
    try {
      const job = await enqueueJob({
        task,
        provider_id: defaultProviderId,
        storage_id: defaultStorageId,
      });
      showToast("success", `Queued ${job.kind} job (${job.id.slice(0, 10)}) on ${job.provider_id}.`);
      setMissionTab("queue");
      setWorkspace("mission");
    } catch (err: any) {
      showToast("error", err?.message || "Failed to enqueue job");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className={`flex flex-wrap items-center gap-1.5 rounded border border-fit-border bg-fit-canvas/50 ${
        compact ? "px-2 py-1" : "px-2.5 py-1.5"
      }`}
    >
      <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500 mr-0.5">
        Target
      </span>
      <select
        aria-label="Compute target"
        value={defaultProviderId}
        onChange={(e) => setDefaultTargets(e.target.value, defaultStorageId)}
        className="ide-input h-6 text-[11px] py-0"
      >
        <option value="local_gpu">Local GPU/CPU</option>
        <option value="auto">Auto-Provision</option>
        <option value="vast_ai">Vast.ai{vastReady ? "" : " (Setup)"}</option>
        <option value="google_colab">Google Colab</option>
        <option value="generic_ssh">SSH Node</option>
      </select>
      <select
        aria-label="Storage target"
        value={defaultStorageId}
        onChange={(e) => setDefaultTargets(defaultProviderId, e.target.value)}
        className="ide-input h-6 text-[11px] py-0"
      >
        {storageTargets.length ? (
          storageTargets.map((s) => (
            <option key={s.id} value={s.id}>
              {s.id}
            </option>
          ))
        ) : (
          <option value="local">local</option>
        )}
      </select>
      <Button
        size="xs"
        variant="primary"
        loading={busy}
        disabled={disabled || !activeProject}
        icon={<ListPlus className="h-3 w-3" />}
        onClick={handleQuickEnqueue}
      >
        {label}
      </Button>
      <Button
        size="xs"
        variant="ghost"
        disabled={disabled || !activeProject}
        icon={<SlidersHorizontal className="h-3 w-3" />}
        title="Open full pre-flight & budget options"
        onClick={() =>
          openDispatchModal({
            taskKind,
            task: buildTask(),
            providerId: defaultProviderId,
            storageId: defaultStorageId,
            sourceLabel,
          })
        }
      >
        Options…
      </Button>
    </div>
  );
}
