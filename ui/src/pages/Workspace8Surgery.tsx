import { useEffect, useState } from "react";
import { FolderOpen, GitBranch, Trash2 } from "lucide-react";
import { api } from "../api/client";
import { isJobActive, JobProgressCard } from "../components/JobProgressCard";
import { LineageDAG } from "../components/LineageDAG";
import { PathBrowserModal } from "../components/PathBrowserModal";
import { ResourceEstimateBox } from "../components/ResourceEstimateBox";
import { Badge, Button, PageHeader, Panel, SectionHeader } from "../components/ui";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";

export function Workspace8Surgery() {
  const { activeProject } = useProjectStore();
  const { jobs, refreshRuns, refreshJobs, setActiveRunId } = useTelemetryStore();
  const { showToast, setWorkspace } = useUiStore();

  const [checkpoints, setCheckpoints] = useState<any[]>([]);
  const [dag, setDag] = useState<{ nodes: any[]; edges: any[] }>({ nodes: [], edges: [] });
  const [selectedCkpt, setSelectedCkpt] = useState<string | null>(null);

  const [targetLayers, setTargetLayers] = useState(8);
  const [newVocabSize, setNewVocabSize] = useState(1024);
  const [cooldownTokens, setCooldownTokens] = useState(4096);
  const [cptSource, setCptSource] = useState("");
  const [surgeryOutputDir, setSurgeryOutputDir] = useState("");
  const [cptBrowserOpen, setCptBrowserOpen] = useState(false);

  const loadCheckpoints = async () => {
    try {
      const res = await api.listCheckpoints();
      setCheckpoints(res.checkpoints || []);
      setDag(res.dag || { nodes: [], edges: [] });
      if (res.checkpoints?.length && !selectedCkpt) {
        setSelectedCkpt(res.checkpoints[res.checkpoints.length - 1].id);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (activeProject) loadCheckpoints();
  }, [activeProject]);

  const latestSurgeryJob = jobs.find((j) => j.kind === "surgery");
  const surgeryActive = isJobActive(latestSurgeryJob);
  useEffect(() => {
    if (latestSurgeryJob?.status === "completed") {
      loadCheckpoints();
      if (latestSurgeryJob.result?.checkpoint_id) {
        setSelectedCkpt(latestSurgeryJob.result.checkpoint_id);
      }
    }
  }, [latestSurgeryJob?.status, latestSurgeryJob?.job_id]);

  const currentCkpt = checkpoints.find((c) => c.id === selectedCkpt) || checkpoints[0] || null;

  const handleDus = async () => {
    if (!currentCkpt) return;
    try {
      const res = await api.runDus({
        source_checkpoint_id: currentCkpt.id,
        target_n_layers: targetLayers,
        output_dir: surgeryOutputDir.trim() || undefined,
        async_job: true,
      });
      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Started DUS (${res.job.job_id}).`);
      } else {
        await loadCheckpoints();
        setSelectedCkpt(res.checkpoint_id);
        showToast("success", `Expanded to ${targetLayers} layers.`);
      }
    } catch (err: any) {
      showToast("error", err?.message || "DUS failed");
    }
  };

  const handleVocabResize = async () => {
    if (!currentCkpt) return;
    try {
      const res = await api.runVocabResize({
        source_checkpoint_id: currentCkpt.id,
        new_vocab_size: newVocabSize,
        output_dir: surgeryOutputDir.trim() || undefined,
        async_job: true,
      });
      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Started vocab resize (${res.job.job_id}).`);
      } else {
        await loadCheckpoints();
        setSelectedCkpt(res.checkpoint_id);
        showToast("success", `Resized vocabulary to ${newVocabSize}.`);
      }
    } catch (err: any) {
      showToast("error", err?.message || "Vocab resize failed");
    }
  };

  const handleBranchCooldown = async () => {
    if (!currentCkpt) return;
    try {
      const res = await api.branchCooldown(currentCkpt.run_id, {
        checkpoint_id: currentCkpt.id,
        cooldown_tokens: cooldownTokens,
        decay_shape: "cosine",
        max_steps: 10,
      });
      await refreshRuns();
      await refreshJobs();
      setActiveRunId(res.run_id);
      setWorkspace("mission");
      showToast("success", `Spawned cooldown run ${res.run_id}.`);
    } catch (err: any) {
      showToast("error", err?.message || "Cooldown branch failed");
    }
  };

  const handleCpt = async () => {
    if (!cptSource.trim()) return;
    try {
      const res = await api.runCpt({
        source_path: cptSource.trim(),
        output_dir: surgeryOutputDir.trim() || undefined,
        async_job: true,
      });
      if (res.async && res.job) {
        await refreshJobs();
        showToast("info", `Started CPT import (${res.job.job_id}).`);
      } else {
        await loadCheckpoints();
        setSelectedCkpt(res.checkpoint_id);
        showToast("success", `Imported ${res.checkpoint_id}.`);
      }
    } catch (err: any) {
      showToast("error", err?.message || "CPT import failed");
    }
  };

  return (
    <div className="space-y-3">
      <PageHeader
        step={{ current: 8, total: 9 }}
        title="Checkpoints & Surgery"
        icon={<GitBranch className="h-4 w-4" />}
        help="Inspect checkpoint lineage, branch WSD cooldown runs, expand layers (DUS), resize vocabularies, or import weights for continual pretraining."
        meta={
          currentCkpt ? (
            <Badge tone="info">
              {currentCkpt.id} · s{currentCkpt.step}
            </Badge>
          ) : undefined
        }
        actions={
          <Button
            size="sm"
            variant="primary"
            disabled={!activeProject}
            onClick={() =>
              useQueueStore.getState().openDispatchModal({
                taskKind: "pretrain",
                sourceLabel: "Checkpoints & Surgery",
              })
            }
          >
            Dispatch Job
          </Button>
        }
        prevStep={{ label: "Eval", workspace: "eval" }}
        nextStep={{ label: "Export", workspace: "export" }}
      />

      <LineageDAG
        nodes={dag.nodes}
        edges={dag.edges}
        selectedCheckpointId={selectedCkpt}
        onSelectCheckpoint={setSelectedCkpt}
      />

      {latestSurgeryJob && <JobProgressCard job={latestSurgeryJob} title="Model Surgery" />}

      <ResourceEstimateBox
        action="surgery"
        params={{
          op: "dus",
          target_n_layers: targetLayers,
          new_vocab_size: newVocabSize,
          output_dir: surgeryOutputDir.trim() || undefined,
        }}
        allowChangeBucket={{ bucket: "checkpoints_dir", label: "Checkpoints drive…" }}
        allowCustomDir={{
          value: surgeryOutputDir,
          onChange: setSurgeryOutputDir,
          label: surgeryOutputDir ? "Change folder…" : "One-off folder…",
        }}
        title="Surgery Output"
        compact
      />

      <div data-guide-id="surgery-wizards" className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
        <Panel header={<SectionHeader title="WSD Cooldown" help="Branches a cosine learning-rate decay run from the selected checkpoint." />}>
          <div className="space-y-2.5">
            <label className="ide-label">
              Cooldown tokens
              <input
                type="number"
                min={256}
                value={cooldownTokens}
                onChange={(e) => setCooldownTokens(Number(e.target.value))}
                className="ide-input-md w-full mt-1 tabular-nums"
              />
            </label>
            <Button
              size="md"
              variant="primary"
              className="w-full"
              disabled={!currentCkpt || surgeryActive}
              onClick={handleBranchCooldown}
            >
              Spawn Cooldown Run
            </Button>
          </div>
        </Panel>

        <Panel header={<SectionHeader title="Depth Up-Scaling (DUS)" help="Clones interior Transformer blocks into a deeper checkpoint with provenance tracking." />}>
          <div className="space-y-2.5">
            <label className="ide-label">
              Target layers
              <input
                type="number"
                min={2}
                value={targetLayers}
                onChange={(e) => setTargetLayers(Number(e.target.value))}
                className="ide-input-md w-full mt-1 tabular-nums"
              />
            </label>
            <Button
              size="md"
              variant="secondary"
              className="w-full"
              disabled={!currentCkpt || surgeryActive}
              onClick={handleDus}
            >
              Upscale Layers
            </Button>
          </div>
        </Panel>

        <Panel header={<SectionHeader title="Vocab Resize (%16)" help="Resizes embedding and LM-head rows with mean initialization while keeping Tensor Core %16 alignment." />}>
          <div className="space-y-2.5">
            <label className="ide-label">
              New vocab size
              <input
                type="number"
                step={16}
                min={272}
                value={newVocabSize}
                onChange={(e) => setNewVocabSize(Number(e.target.value))}
                className="ide-input-md w-full mt-1 tabular-nums"
              />
            </label>
            <Button
              size="md"
              variant="secondary"
              className="w-full"
              disabled={!currentCkpt || surgeryActive}
              onClick={handleVocabResize}
            >
              Resize &amp; Mean-Init
            </Button>
          </div>
        </Panel>

        <Panel header={<SectionHeader title="Import Weights (FIT / HF)" help="Loads a local FIT checkpoint or HuggingFace safetensors directory for continual pretraining." />}>
          <div className="space-y-2.5">
            <label className="ide-label">
              Source folder
              <div className="flex gap-1.5 mt-1">
                <input
                  value={cptSource}
                  onChange={(e) => setCptSource(e.target.value)}
                  placeholder="./models/hf_checkpoint"
                  className="ide-input-md flex-1 min-w-0"
                />
                <Button
                  size="md"
                  variant="secondary"
                  className="px-2"
                  onClick={() => setCptBrowserOpen(true)}
                  title="Browse folders"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-slate-400" />
                </Button>
              </div>
            </label>
            <Button
              size="md"
              variant="secondary"
              className="w-full"
              disabled={!activeProject || !cptSource.trim() || surgeryActive}
              onClick={handleCpt}
            >
              Import CPT Checkpoint
            </Button>
          </div>
        </Panel>
      </div>

      <Panel
        padded={false}
        header={<SectionHeader title="Saved Checkpoints" badge={`${checkpoints.length}`} />}
      >
        {checkpoints.length === 0 ? (
          <div className="px-3.5 py-6 text-center text-xs font-mono text-slate-500">
            No checkpoints saved yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="ide-table">
              <thead>
                <tr>
                  <th className="pl-3.5">ID</th>
                  <th>Run</th>
                  <th>Phase</th>
                  <th>Step</th>
                  <th>Size MB</th>
                  <th className="text-right pr-3.5">Action</th>
                </tr>
              </thead>
              <tbody>
                {checkpoints.map((c) => (
                  <tr
                    key={c.id}
                    className={c.id === currentCkpt?.id ? "bg-cyan-500/[0.06]" : ""}
                    onClick={() => setSelectedCkpt(c.id)}
                  >
                    <td className="pl-3.5 text-cyan-300 font-medium cursor-pointer">{c.id}</td>
                    <td className="text-slate-300">{c.run_id}</td>
                    <td>
                      <Badge tone="neutral">{c.phase}</Badge>
                    </td>
                    <td>{c.step}</td>
                    <td>{((c.disk_bytes || 0) / 1024 ** 2).toFixed(2)}</td>
                    <td className="text-right pr-3.5">
                      <Button
                        size="xs"
                        variant="ghost"
                        className="px-1.5 text-slate-400 hover:text-rose-300"
                        title="Delete checkpoint"
                        onClick={async (e) => {
                          e.stopPropagation();
                          await api.deleteCheckpoint(c.id);
                          await loadCheckpoints();
                        }}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <PathBrowserModal
        open={cptBrowserOpen}
        title="Select Weights Folder"
        subtitle="Pick a FIT checkpoint or HuggingFace safetensors directory."
        mode="directory"
        initialPath={cptSource}
        selectLabel="Use Folder"
        onClose={() => setCptBrowserOpen(false)}
        onSelect={(picked) => {
          setCptSource(picked);
          setCptBrowserOpen(false);
        }}
      />
    </div>
  );
}
