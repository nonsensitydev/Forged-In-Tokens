import { useEffect, useState } from "react";
import { FolderOpen, FolderPlus } from "lucide-react";
import { PathBrowserModal } from "./PathBrowserModal";
import { Button, HelpTooltip, Modal } from "./ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";
import { MODEL_PRESET_OPTIONS } from "../utils/presets";

export function CreateProjectModal() {
  const { hardware, projectsRoot, createProject, loading } = useProjectStore();
  const { loadConfig } = useConfigStore();
  const { refreshRuns, refreshJobs } = useTelemetryStore();
  const { createProjectModalOpen, setCreateProjectModalOpen, showToast } = useUiStore();

  const [name, setName] = useState("");
  const [nameEdited, setNameEdited] = useState(false);
  const [parentDir, setParentDir] = useState("");
  const [browserOpen, setBrowserOpen] = useState(false);
  const [modelPreset, setModelPreset] = useState("5m_starter");
  const [langPreset, setLangPreset] = useState("th_en");
  const [deviceChoice, setDeviceChoice] = useState("cpu");

  const projectsList = useProjectStore((s) => s.projects);

  const suggestSlug = (lang: string, preset: string) => {
    const scale = (preset.split("_")[0] || "5m").toLowerCase();
    const existing = new Set(projectsList.map((p) => p.name.toLowerCase()));
    for (let i = 1; i < 100; i++) {
      const cand = `fit_${lang}_${scale}_${i}`;
      if (!existing.has(cand.toLowerCase())) return cand;
    }
    return `fit_${lang}_${scale}_${Date.now() % 1000}`;
  };

  useEffect(() => {
    if (createProjectModalOpen) {
      setDeviceChoice(hardware?.available && hardware.device !== "cpu" ? hardware.device : "cpu");
      setNameEdited(false);
      setName(suggestSlug(langPreset, modelPreset));
    }
  }, [createProjectModalOpen, hardware]);

  useEffect(() => {
    if (createProjectModalOpen && !nameEdited) {
      setName(suggestSlug(langPreset, modelPreset));
    }
  }, [langPreset, modelPreset]);

  const trimmedSlug = name.trim();
  const basePreview = (parentDir.trim() || projectsRoot || "./projects").replace(/[\\/]+$/, "");
  const sep = basePreview.includes("\\") ? "\\" : "/";
  const fullPathPreview = `${basePreview}${sep}${trimmedSlug || "<project_name>"}`;

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!trimmedSlug) {
      showToast("error", "Enter a project name.");
      return;
    }
    try {
      await createProject({
        name: trimmedSlug,
        parent_dir: parentDir.trim() || undefined,
        model_preset: modelPreset,
        language_preset: langPreset,
        overrides: { experiment: { device: deviceChoice } },
      });
      await loadConfig();
      await refreshRuns();
      await refreshJobs();
      setName("");
      setCreateProjectModalOpen(false);
      showToast("success", `Project "${trimmedSlug}" created and activated.`);
    } catch (err: any) {
      showToast("error", err?.message || "Failed to create project");
    }
  };

  return (
    <>
      <Modal
        open={createProjectModalOpen}
        onClose={() => setCreateProjectModalOpen(false)}
        title="New FIT Project"
        icon={<FolderPlus className="h-4 w-4" />}
        maxWidth="max-w-lg"
        footer={
          <>
            <Button variant="ghost" onClick={() => setCreateProjectModalOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              loading={loading}
              disabled={!trimmedSlug}
              onClick={() => handleSubmit()}
            >
              Create Project
            </Button>
          </>
        }
      >
        <form onSubmit={handleSubmit} className="space-y-3.5 text-xs">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="ide-label">
              Project name
              <input
                autoFocus
                required
                value={name}
                onChange={(e) => {
                  setName(e.target.value);
                  setNameEdited(true);
                }}
                placeholder="thai_chat_model"
                className="ide-input-md w-full mt-1"
              />
            </label>

            <label className="ide-label">
              Language
              <HelpTooltip text="Sets cleaner rules, tokenizer pre-split rules, validation splits, and eval prompts for Thai, English, or both." />
              <select
                value={langPreset}
                onChange={(e) => setLangPreset(e.target.value)}
                className="ide-input-md w-full mt-1"
              >
                <option value="th_en">Thai + English (th_en)</option>
                <option value="th">Thai (th)</option>
                <option value="en">English (en)</option>
              </select>
            </label>

            <label className="ide-label">
              Model scale
              <HelpTooltip text="Choose Starter Tiny (~5M) for fast local smoke tests, or scale up to 50M–7B dense architectures." />
              <select
                value={modelPreset}
                onChange={(e) => setModelPreset(e.target.value)}
                className="ide-input-md w-full mt-1"
              >
                {MODEL_PRESET_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="ide-label">
              Compute device
              <select
                value={deviceChoice}
                onChange={(e) => setDeviceChoice(e.target.value)}
                className="ide-input-md w-full mt-1"
              >
                <option value="cuda:0">cuda:0 (GPU)</option>
                <option value="cpu">cpu</option>
              </select>
            </label>
          </div>

          <div className="space-y-1">
            <label className="ide-label">
              Parent folder (optional)
              <HelpTooltip text="Leave blank to use the default FIT projects folder, or choose an external drive to keep checkpoints and shards off your OS drive." />
            </label>
            <div className="flex gap-1.5">
              <input
                value={parentDir}
                onChange={(e) => setParentDir(e.target.value)}
                placeholder={`Default (${projectsRoot || "./projects"})`}
                className="ide-input-md flex-1 min-w-0"
              />
              <Button
                size="md"
                variant="secondary"
                icon={<FolderOpen className="h-3.5 w-3.5 text-slate-400" />}
                onClick={() => setBrowserOpen(true)}
              >
                Browse…
              </Button>
            </div>
            <div className="text-[11px] font-mono text-slate-500 truncate">
              Path: <span className="text-slate-300">{fullPathPreview}</span>
            </div>
          </div>
        </form>
      </Modal>

      <PathBrowserModal
        open={browserOpen}
        title="Select Parent Folder"
        subtitle="Choose any local or external drive folder for this project."
        mode="directory"
        initialPath={parentDir || projectsRoot}
        selectLabel="Use Folder"
        onClose={() => setBrowserOpen(false)}
        onSelect={(picked) => {
          setParentDir(picked);
          setBrowserOpen(false);
        }}
      />
    </>
  );
}
