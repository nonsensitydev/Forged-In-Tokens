import { create } from "zustand";
import type { WorkspaceId } from "../types/fit";

export interface GuideSpotlightState {
  workspace: WorkspaceId;
  targetId: string;
  title: string;
  hint: string;
  sftTab?: string;
}

interface UiState {
  workspace: WorkspaceId;
  guideTopic?: string;
  guideTarget?: WorkspaceId;
  sftTab?: string;
  tuningTab?: "import" | "arch" | "prune" | "qat";
  guideSpotlight: GuideSpotlightState | null;
  navCollapsed: boolean;
  logDrawerOpen: boolean;
  commandPaletteOpen: boolean;
  createProjectModalOpen: boolean;
  deleteProjectModalPath: string | null;
  toast: { kind: "info" | "success" | "error"; message: string } | null;
  setWorkspace: (w: WorkspaceId) => void;
  setSftTab: (tab: string | undefined) => void;
  setTuningTab: (tab: "import" | "arch" | "prune" | "qat" | undefined) => void;
  startGuideSpotlight: (spot: GuideSpotlightState) => void;
  clearGuideSpotlight: () => void;
  toggleNav: () => void;
  toggleLogDrawer: () => void;
  setLogDrawerOpen: (open: boolean) => void;
  setCommandPaletteOpen: (open: boolean) => void;
  setCreateProjectModalOpen: (open: boolean) => void;
  setDeleteProjectModalPath: (path: string | null) => void;
  showToast: (kind: "info" | "success" | "error", message: string) => void;
  clearToast: () => void;
}

export const useUiStore = create<UiState>((set) => ({
  workspace: "overview",
  guideSpotlight: null,
  navCollapsed: false,
  logDrawerOpen: false,
  commandPaletteOpen: false,
  createProjectModalOpen: false,
  deleteProjectModalPath: null,
  toast: null,
  setWorkspace: (workspace) =>
    set((s) => ({
      workspace,
      guideTarget: undefined,
      guideTopic: workspace === "guide" ? s.guideTopic : undefined,
      guideSpotlight: s.guideSpotlight?.workspace === workspace ? s.guideSpotlight : null,
    })),
  setSftTab: (sftTab) => set({ sftTab }),
  setTuningTab: (tuningTab) => set({ tuningTab }),
  startGuideSpotlight: (spot) =>
    set({
      workspace: spot.workspace,
      sftTab: spot.sftTab,
      guideSpotlight: spot,
      guideTarget: undefined,
    }),
  clearGuideSpotlight: () => set({ guideSpotlight: null }),
  toggleNav: () => set((s) => ({ navCollapsed: !s.navCollapsed })),
  toggleLogDrawer: () => set((s) => ({ logDrawerOpen: !s.logDrawerOpen })),
  setLogDrawerOpen: (logDrawerOpen) => set({ logDrawerOpen }),
  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),
  setCreateProjectModalOpen: (createProjectModalOpen) => set({ createProjectModalOpen }),
  setDeleteProjectModalPath: (deleteProjectModalPath) => set({ deleteProjectModalPath }),
  showToast: (kind, message) => {
    set({ toast: { kind, message } });
    window.setTimeout(() => {
      set((cur) => (cur.toast?.message === message ? { toast: null } : cur));
    }, 5000);
  },
  clearToast: () => set({ toast: null }),
}));
