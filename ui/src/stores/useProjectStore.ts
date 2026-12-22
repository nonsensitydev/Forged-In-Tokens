import { create } from "zustand";
import { api } from "../api/client";
import type { HardwareProbe, PluginDescriptor, ProjectSummary } from "../types/fit";

interface ProjectState {
  projects: ProjectSummary[];
  activeProject: string | null;
  projectsRoot: string;
  artifacts: any[];
  hardware: HardwareProbe | null;
  environment: Record<string, any> | null;
  plugins: Record<string, PluginDescriptor[]>;
  loading: boolean;
  error: string | null;
  refreshProjects: () => Promise<void>;
  refreshArtifacts: () => Promise<void>;
  refreshHardware: (device?: string) => Promise<void>;
  refreshPlugins: () => Promise<void>;
  createProject: (body: {
    name: string;
    path?: string;
    parent_dir?: string;
    model_preset?: string;
    language_preset?: string;
    overrides?: any;
  }) => Promise<void>;
  selectProject: (path: string) => Promise<void>;
  deleteProject: (path: string) => Promise<void>;
  setLiveHardware: (hw: HardwareProbe) => void;
  clearError: () => void;
}

export const useProjectStore = create<ProjectState>((set, get) => ({
  projects: [],
  activeProject: null,
  projectsRoot: "",
  artifacts: [],
  hardware: null,
  environment: null,
  plugins: {},
  loading: false,
  error: null,
  clearError: () => set({ error: null }),
  setLiveHardware: (hw) => set({ hardware: hw }),

  refreshProjects: async () => {
    try {
      const res = await api.listProjects();
      set({
        projects: res.projects || [],
        activeProject: res.active_project || null,
        projectsRoot: res.projects_root || ""
      });
      if (res.active_project) {
        await get().refreshArtifacts();
      } else {
        set({ artifacts: [] });
      }
    } catch (err: any) {
      set({ error: err?.message || String(err) });
    }
  },

  refreshArtifacts: async () => {
    try {
      const res = await api.listArtifacts();
      set({ artifacts: res.artifacts || [] });
    } catch {
      set({ artifacts: [] });
    }
  },

  refreshHardware: async (device) => {
    try {
      const res = await api.getHardware(device);
      set({ hardware: res.hardware, environment: res.environment });
    } catch (err: any) {
      set({ error: err?.message || String(err) });
    }
  },

  refreshPlugins: async () => {
    try {
      const res = await api.getPlugins();
      set({ plugins: res.registries || {} });
    } catch (err: any) {
      set({ error: err?.message || String(err) });
    }
  },

  createProject: async (body) => {
    set({ loading: true, error: null });
    try {
      await api.createProject(body);
      await get().refreshProjects();
      await get().refreshHardware();
    } catch (err: any) {
      set({ error: err?.message || String(err) });
      throw err;
    } finally {
      set({ loading: false });
    }
  },

  selectProject: async (path) => {
    set({ loading: true, error: null });
    try {
      await api.selectProject(path);
      await get().refreshProjects();
      await get().refreshHardware();
    } catch (err: any) {
      set({ error: err?.message || String(err) });
      throw err;
    } finally {
      set({ loading: false });
    }
  },

  deleteProject: async (path) => {
    set({ loading: true, error: null });
    try {
      await api.deleteProject(path);
      await get().refreshProjects();
      await get().refreshHardware();
    } catch (err: any) {
      set({ error: err?.message || String(err) });
      throw err;
    } finally {
      set({ loading: false });
    }
  }
}));
