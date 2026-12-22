import { create } from "zustand";
import { api } from "../api/client";
import type { CalculatorAnalysis, PresetDriftInfo } from "../types/fit";

interface ValidationErr {
  loc: string;
  msg: string;
}

interface ConfigState {
  config: any | null;
  savedConfig: any | null;
  yamlText: string;
  savedYaml: string;
  calculator: CalculatorAnalysis | null;
  savedCalculator: CalculatorAnalysis | null;
  presetDrift: PresetDriftInfo | null;
  changedLines: number[];
  validationErrors: ValidationErr[];
  saving: boolean;
  dirty: boolean;
  loadConfig: () => Promise<void>;
  composePresets: (opts: {
    model: string;
    language: string;
    simple_llm?: boolean;
    overrides?: any;
  }) => Promise<void>;
  setYamlText: (yaml: string) => Promise<void>;
  patchConfigField: (path: string[], value: any) => Promise<void>;
  patchConfig: (mutator: (draft: any) => void) => Promise<void>;
  saveConfig: () => Promise<void>;
  resetConfig: () => void;
}

export const useConfigStore = create<ConfigState>((set, get) => ({
  config: null,
  savedConfig: null,
  yamlText: "",
  savedYaml: "",
  calculator: null,
  savedCalculator: null,
  presetDrift: null,
  changedLines: [],
  validationErrors: [],
  saving: false,
  dirty: false,

  loadConfig: async () => {
    try {
      const res = await api.getConfig();
      set({
        config: res.config,
        savedConfig: res.config,
        yamlText: res.yaml,
        savedYaml: res.yaml,
        calculator: res.calculator,
        savedCalculator: res.calculator,
        presetDrift: res.preset_drift || null,
        changedLines: [],
        validationErrors: [],
        dirty: false
      });
    } catch {
      set({
        config: null,
        savedConfig: null,
        yamlText: "",
        savedYaml: "",
        calculator: null,
        savedCalculator: null,
        presetDrift: null,
        dirty: false
      });
    }
  },

  composePresets: async (opts) => {
    const prev = get().yamlText;
    const res = await api.composeConfig({
      model: opts.model,
      language: opts.language,
      simple_llm: opts.simple_llm ?? false,
      overrides: opts.overrides,
      previous_yaml: prev
    });
    set({
      config: res.config,
      yamlText: res.yaml,
      calculator: res.calculator,
      changedLines: res.changed_lines || [],
      validationErrors: [],
      dirty: res.yaml !== get().savedYaml
    });
  },

  setYamlText: async (yaml) => {
    set({ yamlText: yaml, dirty: yaml !== get().savedYaml });
    const res = await api.validateConfig({ yaml_text: yaml });
    if (res.valid) {
      set({
        config: res.config,
        calculator: res.calculator,
        validationErrors: []
      });
    } else {
      set({ validationErrors: res.errors || [] });
    }
  },

  patchConfigField: async (path, value) => {
    await get().patchConfig((draft) => {
      let node: any = draft;
      for (let i = 0; i < path.length - 1; i++) {
        if (node[path[i]] === undefined || node[path[i]] === null) {
          node[path[i]] = {};
        }
        node = node[path[i]];
      }
      node[path[path.length - 1]] = value;
    });
  },

  patchConfig: async (mutator) => {
    const cur = get().config;
    if (!cur) return;
    const next = structuredClone(cur);
    mutator(next);
    set({ config: next, dirty: true });
    const res = await api.validateConfig({ config: next });
    if (res.valid) {
      set({
        config: res.config,
        yamlText: res.yaml,
        calculator: res.calculator,
        validationErrors: [],
        dirty: res.yaml !== get().savedYaml
      });
    } else {
      set({ validationErrors: res.errors || [] });
    }
  },

  saveConfig: async () => {
    set({ saving: true });
    try {
      const res = await api.saveConfig({ yaml_text: get().yamlText });
      set({
        config: res.config,
        savedConfig: res.config,
        yamlText: res.yaml,
        savedYaml: res.yaml,
        calculator: res.calculator,
        savedCalculator: res.calculator,
        presetDrift: res.preset_drift || null,
        changedLines: [],
        validationErrors: [],
        dirty: false
      });
    } finally {
      set({ saving: false });
    }
  },

  resetConfig: () => {
    set((s) => ({
      config: s.savedConfig,
      yamlText: s.savedYaml,
      calculator: s.savedCalculator,
      changedLines: [],
      validationErrors: [],
      dirty: false
    }));
  }
}));
