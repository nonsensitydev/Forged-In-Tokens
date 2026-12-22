import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  FolderOpen,
  FolderPlus,
  Plus,
  Search,
  Terminal,
  Trash2,
} from "lucide-react";
import { PathBrowserModal } from "./PathBrowserModal";
import { ServerSelector } from "./ServerSelector";
import { Badge, Button, Modal } from "./ui";
import { useConfigStore } from "../stores/useConfigStore";
import { useProjectStore } from "../stores/useProjectStore";
import { useQueueStore } from "../stores/useQueueStore";
import { useTelemetryStore } from "../stores/useTelemetryStore";
import { useUiStore } from "../stores/useUiStore";

export function TopRibbon() {
  const { projects, activeProject, projectsRoot, selectProject, deleteProject, loading } =
    useProjectStore();
  const { config, presetDrift, loadConfig } = useConfigStore();
  const { refreshRuns, refreshJobs } = useTelemetryStore();
  const orphans = useQueueStore((s) => s.orphans);
  const setMissionTab = useQueueStore((s) => s.setMissionTab);
  const setWorkspace = useUiStore((s) => s.setWorkspace);
  const {
    setCommandPaletteOpen,
    toggleLogDrawer,
    setCreateProjectModalOpen,
    deleteProjectModalPath,
    setDeleteProjectModalPath,
    showToast,
  } = useUiStore();

  const [menuOpen, setMenuOpen] = useState(false);
  const [manageOpen, setManageOpen] = useState(false);
  const [openBrowser, setOpenBrowser] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const modelLabel =
    presetDrift?.display_label || config?.presets?.model || null;
  const langPreset = config?.presets?.language ?? null;
  const driftTitle = presetDrift?.modified
    ? `Modified from ${presetDrift.preset}: ${presetDrift.diffs
        .map((d) => `${d.field} (${String(d.preset_value)} → ${String(d.actual_value)})`)
        .join(", ")}`
    : modelLabel || undefined;
  const deleteTarget = deleteProjectModalPath
    ? projects.find((p) => p.path === deleteProjectModalPath)
    : null;

  return (
    <>
      <header className="fit-ribbon h-11 shrink-0 border-b border-fit-border bg-fit-surface px-3 flex items-center justify-between gap-2 select-none">
        {/* Left: Brand + Single Consolidated Project Switcher & Manager Menu + Canonical Preset Badge */}
        <div className="flex items-center gap-2 min-w-0">
          <div className="flex items-center gap-1.5 font-semibold tracking-tight text-xs text-white shrink-0 mr-1">
            <span className="inline-flex h-6 px-1.5 items-center justify-center rounded bg-cyan-500/15 border border-cyan-500/35 text-cyan-300 font-mono text-[11px]">
              FIT
            </span>
            <span className="hidden 2xl:inline text-slate-200">Forged In Tokens</span>
          </div>

          <div className="relative flex items-center">
            <select
              aria-label="Project Switcher"
              value={activeProject || ""}
              onChange={(e) => {
                const val = e.target.value;
                if (val) selectProject(val);
              }}
              className="ide-input max-w-[210px] min-w-[120px] pr-6 appearance-none"
            >
              <option value="" disabled>
                Select project…
              </option>
              {projects.map((p) => (
                <option key={p.path} value={p.path}>
                  {p.name}
                </option>
              ))}
            </select>
            <ChevronDown className="h-3.5 w-3.5 text-slate-400 pointer-events-none -ml-5" />
          </div>

          {/* Single consolidated Project Management menu */}
          <div ref={menuRef} className="relative">
            <Button
              size="sm"
              variant="secondary"
              data-guide-id="top-new-project"
              aria-label="Manage Projects"
              aria-haspopup="menu"
              aria-expanded={menuOpen}
              onClick={() => setMenuOpen((v) => !v)}
              icon={<FolderOpen className="h-3.5 w-3.5 text-cyan-400" />}
            >
              <span className="hidden sm:inline">Projects ({projects.length})</span>
              <ChevronDown className="h-3 w-3 text-slate-400 ml-0.5" />
            </Button>
            {menuOpen && (
              <div
                role="menu"
                className="absolute left-0 top-full mt-1 z-50 w-56 rounded border border-slate-600/80 bg-[#0F1522] py-1 shadow-2xl text-xs font-mono"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMenuOpen(false);
                    setCreateProjectModalOpen(true);
                  }}
                  className="w-full px-3 py-1.5 text-left text-slate-200 hover:bg-fit-elevated flex items-center gap-2"
                >
                  <FolderPlus className="h-3.5 w-3.5 text-cyan-400" />
                  New Project…
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMenuOpen(false);
                    setOpenBrowser(true);
                  }}
                  className="w-full px-3 py-1.5 text-left text-slate-200 hover:bg-fit-elevated flex items-center gap-2"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-slate-400" />
                  Open Project Folder…
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMenuOpen(false);
                    setManageOpen(true);
                  }}
                  className="w-full px-3 py-1.5 text-left text-slate-200 hover:bg-fit-elevated flex items-center gap-2"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-emerald-400" />
                  Manage All Projects ({projects.length})…
                </button>
                {activeProject && (
                  <>
                    <div className="my-1 border-t border-fit-border" />
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setMenuOpen(false);
                        setDeleteProjectModalPath(activeProject);
                      }}
                      className="w-full px-3 py-1.5 text-left text-rose-300 hover:bg-rose-500/15 flex items-center gap-2"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Delete Active Project…
                    </button>
                  </>
                )}
              </div>
            )}
          </div>

          {activeProject && modelLabel && (
            <span
              title={driftTitle}
              className={`hidden xl:inline-flex items-center gap-1.5 px-2 py-0.5 rounded border text-[11px] font-mono ${
                presetDrift?.modified
                  ? "bg-amber-500/10 border-amber-500/40 text-amber-200"
                  : "bg-fit-canvas border-fit-border text-slate-400"
              }`}
            >
              <span>{modelLabel}</span>
              {langPreset && <span>· {langPreset}</span>}
              {config?.experiment?.device && <span>· {config.experiment.device}</span>}
            </span>
          )}
        </div>

        {/* Right: Orphan Badge + Server Selector + Logs + Command Palette */}
        <div className="flex items-center gap-1.5 shrink-0">
          {orphans.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setMissionTab("providers");
                setWorkspace("mission");
              }}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-rose-500/60 bg-rose-500/15 text-rose-200 text-[11px] font-mono hover:bg-rose-500/25"
              title="Orphaned cloud GPU instance(s) detected — click to sweep"
            >
              <AlertTriangle className="h-3 w-3 text-rose-400" />
              {orphans.length} Orphan{orphans.length === 1 ? "" : "s"}
            </button>
          )}
          <span data-guide-id="top-server-selector" className="inline-flex">
            <ServerSelector />
          </span>

          <Button
            size="sm"
            variant="ghost"
            icon={<Terminal className="h-3.5 w-3.5 text-cyan-400" />}
            onClick={toggleLogDrawer}
            title="Toggle Live Log Drawer (L)"
          >
            <span className="hidden sm:inline">Logs</span>
          </Button>

          <Button
            size="sm"
            variant="secondary"
            icon={<Search className="h-3.5 w-3.5 text-slate-400" />}
            onClick={() => setCommandPaletteOpen(true)}
            title="Command Palette (Ctrl+K)"
          >
            <span className="hidden md:inline text-[11px] text-slate-400">Ctrl+K</span>
          </Button>
        </div>
      </header>

      {/* Consolidated Manage Projects Modal */}
      <Modal
        open={manageOpen}
        onClose={() => setManageOpen(false)}
        title={`Manage Projects (${projects.length})`}
        icon={<FolderOpen className="h-4 w-4 text-cyan-400" />}
        maxWidth="max-w-2xl"
        footer={
          <div className="flex items-center justify-between w-full">
            <Button
              size="sm"
              variant="secondary"
              icon={<FolderOpen className="h-3.5 w-3.5" />}
              onClick={() => {
                setManageOpen(false);
                setOpenBrowser(true);
              }}
            >
              Open Folder…
            </Button>
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="primary"
                icon={<Plus className="h-3.5 w-3.5" />}
                onClick={() => {
                  setManageOpen(false);
                  setCreateProjectModalOpen(true);
                }}
              >
                New Project
              </Button>
              <Button size="sm" variant="ghost" onClick={() => setManageOpen(false)}>
                Close
              </Button>
            </div>
          </div>
        }
      >
        {projects.length === 0 ? (
          <p className="text-xs text-slate-400 py-4 text-center">No projects found yet.</p>
        ) : (
          <div className="overflow-x-auto max-h-80 overflow-y-auto fit-scroll">
            <table className="ide-table">
              <thead>
                <tr>
                  <th className="pl-2">Project</th>
                  <th>Presets</th>
                  <th>Runs</th>
                  <th className="text-right pr-2">Actions</th>
                </tr>
              </thead>
              <tbody>
                {projects.map((p) => (
                  <tr key={p.path} className={p.active ? "bg-cyan-500/[0.06]" : ""}>
                    <td className="pl-2">
                      <div className="font-semibold text-slate-100">{p.name}</div>
                      <div className="text-[10px] text-slate-500 truncate max-w-[260px]" title={p.path}>
                        {p.path}
                      </div>
                    </td>
                    <td className="text-slate-300 whitespace-nowrap">
                      {p.presets?.model} · {p.presets?.language}
                    </td>
                    <td>{p.runs_count}</td>
                    <td className="text-right pr-2 whitespace-nowrap space-x-1">
                      {p.active ? (
                        <Badge tone="success">ACTIVE</Badge>
                      ) : (
                        <Button
                          size="xs"
                          variant="secondary"
                          onClick={async () => {
                            await selectProject(p.path);
                            await loadConfig();
                            await refreshRuns();
                            setManageOpen(false);
                          }}
                        >
                          Switch
                        </Button>
                      )}
                      <Button
                        size="xs"
                        variant="ghost"
                        className="text-slate-400 hover:text-rose-300"
                        onClick={() => {
                          setManageOpen(false);
                          setDeleteProjectModalPath(p.path);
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
      </Modal>

      <PathBrowserModal
        open={openBrowser}
        title="Open Existing FIT Project"
        subtitle="Select any folder containing fit.yaml on a local or external drive."
        mode="directory"
        initialPath={projectsRoot}
        selectLabel="Open Project"
        onClose={() => setOpenBrowser(false)}
        onSelect={async (picked) => {
          setOpenBrowser(false);
          try {
            await selectProject(picked);
            await loadConfig();
            await refreshRuns();
            showToast("success", `Opened project at ${picked}.`);
          } catch (err: any) {
            showToast(
              "error",
              err?.message || "Selected folder is not a valid FIT project (missing fit.yaml).",
            );
          }
        }}
      />

      <Modal
        open={Boolean(deleteProjectModalPath)}
        onClose={() => setDeleteProjectModalPath(null)}
        title="Delete Project"
        icon={<Trash2 className="h-4 w-4 text-rose-400" />}
        maxWidth="max-w-md"
        footer={
          <>
            <Button variant="ghost" onClick={() => setDeleteProjectModalPath(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={loading}
              onClick={async () => {
                if (!deleteProjectModalPath) return;
                const label =
                  deleteTarget?.name || deleteProjectModalPath.split(/[\\/]/).pop() || "project";
                try {
                  await deleteProject(deleteProjectModalPath);
                  await loadConfig();
                  await refreshRuns();
                  await refreshJobs();
                  setDeleteProjectModalPath(null);
                  showToast("info", `Deleted project "${label}".`);
                } catch (err: any) {
                  showToast("error", err?.message || "Failed to delete project");
                }
              }}
            >
              Delete Project
            </Button>
          </>
        }
      >
        <div className="space-y-2 text-xs text-slate-300 leading-relaxed">
          <p>
            This permanently deletes project{" "}
            <strong className="text-white font-mono">
              {deleteTarget?.name || deleteProjectModalPath?.split(/[\\/]/).pop()}
            </strong>{" "}
            and files inside its project folder.
          </p>
          <p className="font-mono text-[11px] text-slate-400 break-all bg-fit-canvas border border-fit-border rounded px-2.5 py-1.5">
            {deleteProjectModalPath}
          </p>
          <p className="text-[11px] text-amber-300">
            External source Parquet files linked in-place (no copy) are never deleted.
          </p>
        </div>
      </Modal>
    </>
  );
}
