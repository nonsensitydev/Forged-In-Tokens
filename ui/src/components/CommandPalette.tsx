import { useEffect, useMemo, useState } from "react";
import { Search } from "lucide-react";
import { WORKSPACES } from "./NavRail";
import { useUiStore } from "../stores/useUiStore";

export function CommandPalette() {
  const {
    commandPaletteOpen,
    setCommandPaletteOpen,
    setWorkspace,
    toggleLogDrawer,
    setCreateProjectModalOpen
  } = useUiStore();
  const [query, setQuery] = useState("");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandPaletteOpen(!commandPaletteOpen);
      } else if (e.key === "Escape" && commandPaletteOpen) {
        setCommandPaletteOpen(false);
      } else if (
        e.key.toLowerCase() === "l" &&
        !commandPaletteOpen &&
        document.activeElement?.tagName !== "INPUT" &&
        document.activeElement?.tagName !== "TEXTAREA" &&
        !document.activeElement?.closest(".monaco-editor")
      ) {
        toggleLogDrawer();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [commandPaletteOpen, setCommandPaletteOpen, toggleLogDrawer]);

  const commands = useMemo(() => {
    const ws = WORKSPACES.map((w) => ({
      id: w.id,
      title: `Go to ${w.label}`,
      subtitle: w.group,
      run: () => setWorkspace(w.id)
    }));
    const actions = [
      {
        id: "create_project",
        title: "Create New FIT Project",
        subtitle: "Workspace Action",
        run: () => setCreateProjectModalOpen(true)
      },
      {
        id: "toggle_logs",
        title: "Toggle Live Worker Log Drawer",
        subtitle: "Shortcut: L",
        run: () => toggleLogDrawer()
      }
    ];
    const all = [...ws, ...actions];
    const q = query.trim().toLowerCase();
    if (!q) return all;
    return all.filter(
      (c) => c.title.toLowerCase().includes(q) || c.subtitle.toLowerCase().includes(q)
    );
  }, [query, setWorkspace, toggleLogDrawer, setCreateProjectModalOpen]);

  if (!commandPaletteOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/60 flex items-start justify-center pt-24 px-4"
      onClick={() => setCommandPaletteOpen(false)}
    >
      <div
        className="w-full max-w-lg rounded-lg border border-fit-border bg-fit-surface shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 px-3 py-2.5 border-b border-fit-border">
          <Search className="h-4 w-4 text-cyan-400" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to workspace or action…"
            className="w-full bg-transparent text-sm text-slate-100 focus:outline-none"
          />
        </div>
        <div className="max-h-72 overflow-y-auto fit-scroll p-1.5">
          {commands.map((cmd) => (
            <button
              key={cmd.id}
              type="button"
              onClick={() => {
                cmd.run();
                setCommandPaletteOpen(false);
                setQuery("");
              }}
              className="w-full flex items-center justify-between px-3 py-2 rounded text-left text-xs hover:bg-fit-elevated"
            >
              <span className="text-slate-100">{cmd.title}</span>
              <span className="text-[11px] font-mono text-slate-400">{cmd.subtitle}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
