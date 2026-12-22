import { useEffect, useState } from "react";
import {
  ArrowUp,
  ChevronRight,
  FileText,
  Folder,
  FolderOpen,
  HardDrive,
  Home,
  X
} from "lucide-react";
import { api } from "../api/client";

export interface PathBrowserModalProps {
  open: boolean;
  title: string;
  subtitle?: string;
  mode: "directory" | "file" | "any";
  extensions?: string[];
  initialPath?: string;
  selectLabel?: string;
  onSelect: (path: string) => void;
  onClose: () => void;
}

interface FsRoot {
  path: string;
  label: string;
  total_bytes: number;
  used_bytes: number;
  free_bytes: number;
}

interface FsEntry {
  name: string;
  path: string;
  is_dir: boolean;
  is_fit_project?: boolean;
  size_bytes?: number;
}

export function formatBytes(bytes?: number | null): string {
  if (bytes === undefined || bytes === null || Number.isNaN(bytes)) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let val = bytes / 1024;
  let u = 0;
  while (val >= 1024 && u < units.length - 1) {
    val /= 1024;
    u += 1;
  }
  return `${val >= 100 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[u]}`;
}

export function PathBrowserModal({
  open,
  title,
  subtitle,
  mode,
  extensions,
  initialPath,
  selectLabel,
  onSelect,
  onClose
}: PathBrowserModalProps) {
  const [rootsInfo, setRootsInfo] = useState<{
    roots: FsRoot[];
    home: string;
    cwd: string;
    projects_root: string;
    active_project: string | null;
  } | null>(null);
  const [browse, setBrowse] = useState<{
    current_path: string | null;
    parent_path: string | null;
    roots: FsRoot[];
    disk: { total_bytes: number; used_bytes: number; free_bytes: number } | null;
    parquet_count: number;
    has_fit_project: boolean;
    truncated: boolean;
    entries: FsEntry[];
  } | null>(null);
  const [pathInput, setPathInput] = useState("");
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const loadDir = async (targetPath: string | null) => {
    setLoading(true);
    setErrMsg(null);
    setSelectedFile(null);
    try {
      const res = await api.fsBrowse({
        path: targetPath || undefined,
        extensions,
        include_files: mode !== "directory",
        limit: 500
      });
      setBrowse(res);
      setPathInput(res.current_path || "");
    } catch (err: any) {
      setErrMsg(err?.message || "Failed to read path");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    setErrMsg(null);
    setSelectedFile(null);
    api
      .fsRoots()
      .then((r) => setRootsInfo(r))
      .catch(() => setRootsInfo(null));

    const start = initialPath?.trim();
    if (start && !/[*?[]/.test(start)) {
      api
        .fsBrowse({
          path: start,
          extensions,
          include_files: mode !== "directory",
          limit: 500
        })
        .then((res) => {
          setBrowse(res);
          setPathInput(res.current_path || "");
        })
        .catch(() => {
          loadDir(null);
        });
    } else {
      loadDir(null);
    }
  }, [open, initialPath, mode, extensions?.join(",")]);

  if (!open) return null;

  const roots = browse?.roots || rootsInfo?.roots || [];
  const currentPath = browse?.current_path || null;
  const folderActionLabel = selectLabel || "Use Current Folder";

  const handleConfirmFolder = () => {
    if (!currentPath) return;
    onSelect(currentPath);
    onClose();
  };

  const handleConfirmFile = (filePath?: string) => {
    const chosen = filePath || selectedFile;
    if (!chosen) return;
    onSelect(chosen);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl max-h-[85vh] flex flex-col rounded-lg border border-fit-border bg-fit-surface shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 px-4 py-3 border-b border-fit-border">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-cyan-300">
              <HardDrive className="h-4 w-4" />
              {title}
            </div>
            {subtitle && <p className="text-[11px] text-slate-400 mt-0.5">{subtitle}</p>}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-white"
            aria-label="Close path browser"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Navigation + Editable Path Bar */}
        <div className="p-3 border-b border-fit-border bg-fit-canvas space-y-2">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              loadDir(pathInput.trim() || null);
            }}
            className="flex items-center gap-1.5"
          >
            <button
              type="button"
              onClick={() => loadDir(null)}
              className="h-8 px-2.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-xs font-mono text-slate-200 flex items-center gap-1 shrink-0"
              title="Show all mounted drives"
            >
              <HardDrive className="h-3.5 w-3.5 text-cyan-400" />
              All Drives
            </button>
            <button
              type="button"
              disabled={!browse?.parent_path || loading}
              onClick={() => browse?.parent_path && loadDir(browse.parent_path)}
              className="h-8 px-2.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-xs font-mono text-slate-200 flex items-center gap-1 shrink-0 disabled:opacity-40"
              title="Parent directory"
            >
              <ArrowUp className="h-3.5 w-3.5" />
              Up
            </button>
            <input
              value={pathInput}
              onChange={(e) => setPathInput(e.target.value)}
              placeholder="Paste any drive or folder path (e.g. /data/datasets/thai_corpus)…"
              className="flex-1 min-w-0 h-8 px-2.5 rounded border border-fit-border bg-fit-surface text-xs font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={loading}
              className="h-8 px-3 rounded border border-cyan-500/40 bg-cyan-500/15 hover:bg-cyan-500/25 text-xs font-mono text-cyan-200 shrink-0"
            >
              Go
            </button>
          </form>

          {/* Quick Shortcuts */}
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
            <span className="text-slate-500">Quick:</span>
            {rootsInfo?.projects_root && (
              <button
                type="button"
                onClick={() => loadDir(rootsInfo.projects_root)}
                className="px-2 py-0.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-slate-300"
              >
                Projects Root
              </button>
            )}
            {rootsInfo?.active_project && (
              <button
                type="button"
                onClick={() => loadDir(rootsInfo.active_project)}
                className="px-2 py-0.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-cyan-300"
              >
                Active Project
              </button>
            )}
            {rootsInfo?.home && (
              <button
                type="button"
                onClick={() => loadDir(rootsInfo.home)}
                className="px-2 py-0.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-slate-300 flex items-center gap-1"
              >
                <Home className="h-3 w-3" /> Home
              </button>
            )}
            {currentPath &&
              roots.map((r) => (
                <button
                  key={r.path}
                  type="button"
                  onClick={() => loadDir(r.path)}
                  className="px-2 py-0.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-amber-200"
                >
                  {r.label} ({formatBytes(r.free_bytes)} free)
                </button>
              ))}
          </div>
        </div>

        {/* Status / Info Strip */}
        {currentPath && (
          <div className="px-4 py-2 border-b border-fit-border bg-fit-surface/70 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
            <div className="text-slate-300 truncate min-w-0">
              Folder: <b className="text-cyan-300">{currentPath}</b>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {browse?.has_fit_project && (
                <span className="px-1.5 py-0.5 rounded border border-cyan-500/40 bg-cyan-500/15 text-cyan-300">
                  FIT Project
                </span>
              )}
              {browse && browse.parquet_count > 0 && (
                <span className="px-1.5 py-0.5 rounded border border-emerald-500/40 bg-emerald-500/15 text-emerald-300">
                  {browse.parquet_count} .parquet file(s) here
                </span>
              )}
              {browse?.disk && (
                <span className="text-slate-400">
                  {formatBytes(browse.disk.free_bytes)} free / {formatBytes(browse.disk.total_bytes)}
                </span>
              )}
            </div>
          </div>
        )}

        {/* Body: Drives or Entries */}
        <div className="flex-1 min-h-[260px] overflow-y-auto fit-scroll p-3">
          {errMsg && (
            <div className="mb-3 rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs font-mono text-rose-200">
              {errMsg}
            </div>
          )}

          {loading ? (
            <div className="py-12 text-center text-xs font-mono text-slate-400">
              Reading local filesystem…
            </div>
          ) : !currentPath ? (
            <div className="space-y-2">
              <div className="text-xs font-mono text-slate-400">
                Select a drive or external disk to browse (0 bytes copied):
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {roots.map((r) => {
                  const pct =
                    r.total_bytes > 0
                      ? Math.min(100, Math.round((r.used_bytes / r.total_bytes) * 100))
                      : 0;
                  return (
                    <button
                      key={r.path}
                      type="button"
                      onClick={() => loadDir(r.path)}
                      className="text-left rounded-lg border border-fit-border bg-fit-canvas hover:border-cyan-400 p-3 space-y-2 transition-colors"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2 font-mono font-semibold text-sm text-cyan-300">
                          <HardDrive className="h-4 w-4 text-amber-300" />
                          {r.label}
                        </div>
                        <ChevronRight className="h-4 w-4 text-slate-500" />
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className={`h-full ${pct > 90 ? "bg-rose-500" : pct > 75 ? "bg-amber-400" : "bg-cyan-400"}`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 tabular-nums">
                        <span>{r.path}</span>
                        <span>
                          <b className="text-emerald-300">{formatBytes(r.free_bytes)} free</b> /{" "}
                          {formatBytes(r.total_bytes)}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : !browse?.entries?.length ? (
            <div className="py-12 text-center text-xs font-mono text-slate-500">
              No matching entries in this folder.
              {mode !== "file" && " You can still click Use Current Folder below if shards live in subfolders."}
            </div>
          ) : (
            <div className="space-y-1">
              {browse.truncated && (
                <div className="text-[11px] font-mono text-amber-300 pb-1">
                  Showing first 500 entries in this directory.
                </div>
              )}
              {browse.entries.map((entry) =>
                entry.is_dir ? (
                  <div
                    key={entry.path}
                    className="flex items-center justify-between gap-2 rounded border border-fit-border/70 bg-fit-canvas hover:border-cyan-500/50 px-2.5 py-1.5 text-xs font-mono"
                  >
                    <button
                      type="button"
                      onClick={() => loadDir(entry.path)}
                      className="flex items-center gap-2 min-w-0 flex-1 text-left text-slate-100 hover:text-cyan-300"
                    >
                      <Folder className="h-4 w-4 text-amber-300 shrink-0" />
                      <span className="truncate">{entry.name}</span>
                      {entry.is_fit_project && (
                        <span className="px-1.5 py-0.2 rounded border border-cyan-500/40 bg-cyan-500/15 text-[10px] text-cyan-300 shrink-0">
                          FIT
                        </span>
                      )}
                    </button>
                    {mode !== "file" && (
                      <button
                        type="button"
                        onClick={() => {
                          onSelect(entry.path);
                          onClose();
                        }}
                        className="px-2 py-0.5 rounded border border-fit-border bg-fit-surface hover:border-cyan-400 text-[11px] text-cyan-200 shrink-0"
                      >
                        Pick Folder
                      </button>
                    )}
                  </div>
                ) : (
                  <button
                    key={entry.path}
                    type="button"
                    onClick={() => setSelectedFile(entry.path)}
                    onDoubleClick={() => handleConfirmFile(entry.path)}
                    className={`w-full flex items-center justify-between gap-2 rounded border px-2.5 py-1.5 text-xs font-mono text-left ${
                      selectedFile === entry.path
                        ? "border-cyan-400 bg-cyan-500/15 text-cyan-200"
                        : "border-fit-border/50 bg-fit-canvas hover:border-slate-500 text-slate-300"
                    }`}
                  >
                    <span className="flex items-center gap-2 min-w-0 truncate">
                      <FileText className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                      <span className="truncate">{entry.name}</span>
                    </span>
                    <span className="text-[11px] text-slate-400 tabular-nums shrink-0">
                      {formatBytes(entry.size_bytes)}
                    </span>
                  </button>
                )
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-4 py-3 border-t border-fit-border bg-fit-surface flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="min-w-0 flex-1 font-mono text-[11px] text-slate-400 truncate">
            Target:{" "}
            <b className="text-slate-200">
              {selectedFile || currentPath || "Choose a drive or folder"}
            </b>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onClose}
              className="h-8 px-3 rounded border border-fit-border bg-fit-canvas text-slate-300 font-mono"
            >
              Cancel
            </button>
            {mode !== "file" && (
              <button
                type="button"
                disabled={!currentPath}
                onClick={handleConfirmFolder}
                className={`h-8 px-3.5 rounded font-semibold flex items-center gap-1.5 disabled:opacity-40 ${
                  selectedFile
                    ? "border border-cyan-500/40 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25"
                    : "bg-cyan-500 hover:bg-cyan-400 text-slate-950"
                }`}
              >
                <FolderOpen className="h-3.5 w-3.5" />
                {folderActionLabel}
              </button>
            )}
            {mode !== "directory" && selectedFile && (
              <button
                type="button"
                onClick={() => handleConfirmFile()}
                className="h-8 px-3.5 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold"
              >
                Select File
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
