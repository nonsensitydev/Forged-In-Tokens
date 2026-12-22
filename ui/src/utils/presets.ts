export interface ModelPresetOption {
  value: string;
  label: string;
  shortLabel: string;
}

export const MODEL_PRESET_OPTIONS: ModelPresetOption[] = [
  { value: "5m_starter", label: "Starter Tiny (~5M · 128d · 4L)", shortLabel: "5m_starter (~5M)" },
  { value: "50m_micro", label: "50M Micro (512d · 10L)", shortLabel: "50m_micro (~50M)" },
  { value: "125m_nano", label: "125M Nano (768d · 14L)", shortLabel: "125m_nano (~115M)" },
  { value: "340m_deep_thin", label: "340M Deep-Thin (960d · 30L)", shortLabel: "340m_deep_thin (~340M)" },
  { value: "500m_dense", label: "500M Dense (1280d · 26L)", shortLabel: "500m_dense (~506M)" },
  { value: "800m_dense", label: "800M Dense (1536d · 30L)", shortLabel: "800m_dense (~794M)" },
  { value: "1b_dense", label: "1B Dense (2048d · 20L)", shortLabel: "1b_dense (~1.0B)" },
  { value: "1_5b_dense", label: "1.5B Dense (2048d · 28L)", shortLabel: "1_5b_dense (~1.4B)" },
  { value: "3b_dense", label: "3B Dense (3072d · 28L)", shortLabel: "3b_dense (~2.9B)" },
  { value: "7b_dense", label: "7B Dense (4096d · 32L)", shortLabel: "7b_dense (~7.1B)" },
  { value: "custom", label: "Custom Architecture", shortLabel: "custom" },
];
