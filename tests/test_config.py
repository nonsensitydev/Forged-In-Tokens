"""Comprehensive tests for FIT strict Pydantic v2 config schema and two-axis preset composer."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fit.config.composer import (
    LANGUAGE_PRESETS,
    MODEL_PRESETS,
    compose,
    compose_to_yaml,
    deep_merge,
    list_language_presets,
    list_model_presets,
    load_config,
)
from fit.config.schema import FitConfig

EXPECTED_MODEL_DIMS: dict[str, dict[str, int]] = {
    "5m_starter": {
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 2,
        "n_kv_heads": 2,
        "head_dim": 64,
        "mlp_hidden_dim": 384,
    },
    "50m_micro": {
        "d_model": 512,
        "n_layers": 10,
        "n_heads": 8,
        "n_kv_heads": 4,
        "head_dim": 64,
        "mlp_hidden_dim": 1408,
    },
    "125m_nano": {
        "d_model": 768,
        "n_layers": 14,
        "n_heads": 12,
        "n_kv_heads": 4,
        "head_dim": 64,
        "mlp_hidden_dim": 2048,
    },
    "340m_deep_thin": {
        "d_model": 960,
        "n_layers": 30,
        "n_heads": 15,
        "n_kv_heads": 5,
        "head_dim": 64,
        "mlp_hidden_dim": 2688,
    },
    "500m_dense": {
        "d_model": 1280,
        "n_layers": 26,
        "n_heads": 20,
        "n_kv_heads": 5,
        "head_dim": 64,
        "mlp_hidden_dim": 3584,
    },
    "800m_dense": {
        "d_model": 1536,
        "n_layers": 30,
        "n_heads": 24,
        "n_kv_heads": 6,
        "head_dim": 64,
        "mlp_hidden_dim": 4096,
    },
    "1b_dense": {
        "d_model": 2048,
        "n_layers": 20,
        "n_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 64,
        "mlp_hidden_dim": 5632,
    },
    "1_5b_dense": {
        "d_model": 2048,
        "n_layers": 28,
        "n_heads": 16,
        "n_kv_heads": 4,
        "head_dim": 128,
        "mlp_hidden_dim": 6144,
    },
    "3b_dense": {
        "d_model": 3072,
        "n_layers": 28,
        "n_heads": 24,
        "n_kv_heads": 8,
        "head_dim": 128,
        "mlp_hidden_dim": 8192,
    },
    "7b_dense": {
        "d_model": 4096,
        "n_layers": 32,
        "n_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "mlp_hidden_dim": 14336,
    },
}

EXPECTED_LANGUAGE_SETTINGS: dict[str, dict[str, Any]] = {
    "en": {
        "pre_tokenizer": "gpt4_en",
        "vocab_size": 32768,
        "val_splits": ["en"],
        "languages": ["en"],
        "has_curriculum": False,
        "lang_weights": None,
    },
    "th": {
        "pre_tokenizer": "thai_native",
        "vocab_size": 32768,
        "val_splits": ["th"],
        "languages": ["th"],
        "has_curriculum": False,
        "lang_weights": None,
    },
    "th_en": {
        "pre_tokenizer": "bilingual_script_isolated",
        "vocab_size": 49152,
        "val_splits": ["th", "en", "code_switch"],
        "languages": ["th", "en"],
        "has_curriculum": True,
        "lang_weights": {"th": 0.55, "en": 0.45},
    },
}


def test_available_presets_discovery() -> None:
    assert set(list_model_presets()) == set(MODEL_PRESETS)
    assert set(list_language_presets()) == set(LANGUAGE_PRESETS)


@pytest.mark.parametrize("model_name", MODEL_PRESETS)
@pytest.mark.parametrize("lang_name", LANGUAGE_PRESETS)
def test_compose_all_nine_combinations(model_name: str, lang_name: str) -> None:
    cfg = compose(model_name, lang_name)
    assert isinstance(cfg, FitConfig)

    # Preset identity
    assert cfg.presets.model == model_name
    assert cfg.presets.language == lang_name
    assert cfg.language_profile.id == lang_name

    # Exact validated model dimensions + 64/16 Tensor Core alignment
    dims = EXPECTED_MODEL_DIMS[model_name]
    assert cfg.model.d_model == dims["d_model"]
    assert cfg.model.n_layers == dims["n_layers"]
    assert cfg.model.n_heads == dims["n_heads"]
    assert cfg.model.n_kv_heads == dims["n_kv_heads"]
    assert cfg.model.head_dim == dims["head_dim"]
    assert cfg.model.mlp_hidden_dim == dims["mlp_hidden_dim"]
    assert cfg.model.n_heads * cfg.model.head_dim == cfg.model.d_model
    assert cfg.model.n_heads % cfg.model.n_kv_heads == 0
    for dim in (
        cfg.model.d_model,
        cfg.model.head_dim,
        cfg.model.mlp_hidden_dim,
        cfg.data.tokenizer.vocab_size,
    ):
        assert dim % 64 == 0
        assert dim % 16 == 0

    # Language-specific profile settings
    lang = EXPECTED_LANGUAGE_SETTINGS[lang_name]
    assert cfg.language_profile.languages == lang["languages"]
    assert cfg.data.tokenizer.pre_tokenizer == lang["pre_tokenizer"]
    assert cfg.data.tokenizer.vocab_size == lang["vocab_size"]
    assert cfg.data.tokenizer.language_sampling_weights == lang["lang_weights"]
    assert cfg.data.packing.val_splits == lang["val_splits"]
    assert cfg.telemetry_and_watchdog.eval_val_splits == lang["val_splits"]
    assert cfg.data.sources == []
    assert len(cfg.data.cleaners) >= 6
    assert len(cfg.telemetry_and_watchdog.probe_prompts) == 4
    assert bool(cfg.data.curriculum) is lang["has_curriculum"]

    # Deterministic JSON and UTF-8 YAML round-trip
    dumped = cfg.model_dump(mode="json")
    assert isinstance(dumped, dict)
    assert FitConfig.model_validate(dumped) == cfg

    yaml_text = compose_to_yaml(model_name, lang_name)
    reloaded = FitConfig.model_validate(yaml.safe_load(yaml_text))
    assert reloaded == cfg

    # Deterministic repeatability
    assert compose(model_name, lang_name).model_dump(mode="json") == dumped


def test_th_en_allows_empty_sources_and_custom_cli_sources() -> None:
    cfg_empty = compose("340m_deep_thin", "th_en")
    assert cfg_empty.data.sources == []
    assert len(cfg_empty.data.curriculum) == 2

    custom_overrides = {
        "data": {
            "sources": [
                {"name": "my_custom_corpus", "parquet_glob": "D:/corpora/*.parquet"},
                {
                    "name": "extra_notes",
                    "parquet_glob": "D:/notes/*.parquet",
                    "text_column": "body",
                },
            ]
        }
    }
    cfg_custom = compose("500m_dense", "th_en", overrides=custom_overrides)
    assert [s.name for s in cfg_custom.data.sources] == ["my_custom_corpus", "extra_notes"]
    assert cfg_custom.data.sources[0].text_column == "text"
    assert cfg_custom.data.sources[1].text_column == "body"
    # Curriculum from th_en preset remains intact even with unrelated custom source names.
    assert len(cfg_custom.data.curriculum) == 2


def test_cleaner_flat_params_preserved_and_accessible() -> None:
    cfg_en = compose("340m_deep_thin", "en")
    gopher = next(c for c in cfg_en.data.cleaners if c.name == "english_gopher_fineweb")
    assert gopher.enabled is True
    params = gopher.params()
    assert params["min_words"] == 50
    assert params["mean_word_len"] == [3.0, 10.0]
    assert params["strip_boilerplate"] is True

    cfg_bi = compose("340m_deep_thin", "th_en")
    lid = next(c for c in cfg_bi.data.cleaners if c.name == "lid_router")
    assert lid.params()["allow_mixed_th_en"] is True
    assert set(lid.params()["routes"].keys()) == {"th", "en", "mixed"}

    # Dumped JSON keeps flat params at sibling level of name/enabled
    dumped_cleaners = cfg_bi.model_dump(mode="json")["data"]["cleaners"]
    dumped_lid = next(c for c in dumped_cleaners if c["name"] == "lid_router")
    assert dumped_lid["min_confidence"] == 0.45


def test_spec_section_7b_reference_yaml_validates_verbatim(tmp_path: Path) -> None:
    spec_yaml = """
project:
  name: "fit_thai_340m"
  workspace_dir: "./projects/fit_thai_340m"

presets:
  model: "340m_deep_thin"
  language: "th"

experiment:
  run_name: "fit_340m_th_normuon_mxfp8_r01"
  seed: 1337
  mode: "scratch"
  parent_checkpoint: null
  device: "cuda:0"
  verbosity: 2

data:
  sources:
    - { name: "th_web", parquet_glob: "data/raw/web/*.parquet", text_column: "text" }
    - { name: "th_hq", parquet_glob: "data/raw/wiki/*.parquet", text_column: "text" }
  cleaners: []
  tokenizer:
    plugin: "byte_level_bpe"
    pre_tokenizer: "thai_native"
    vocab_size: 32768
    sample_gb: 2.0
    special_tokens: ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"]
    byte_fallback: true
  packing:
    plugin: "bos_best_fit"
    seq_len: 2048
    shard_tokens: 100_000_000
    dtype: "uint16"
    doc_boundary_mask: true
    val_holdout_mb: 16.0
    val_splits: ["th"]
  curriculum:
    - { until_tokens: 6_300_000_000, weights: { th_web: 0.80, th_hq: 0.20 } }
    - { until_tokens: 7_000_000_000, weights: { th_web: 0.30, th_hq: 0.70 } }

model:
  d_model: 960
  n_layers: 30
  n_heads: 15
  n_kv_heads: 5
  head_dim: 64
  mlp_type: "swiglu"
  mlp_hidden_dim: 2688
  norm_type: "rmsnorm"
  norm_eps: 1.0e-6
  norm_placement: "pre"
  qk_norm: true
  pos_emb: "rope"
  rope_theta: 500000.0
  tie_embeddings: true
  z_loss_weight: 1.0e-4
  init_scheme: "depth_scaled"

precision_and_kernels:
  compute_dtype: "bfloat16"
  fp8_backend: "torchao_mxfp8"
  fused_kernels:
    liger_rmsnorm: true
    liger_rope: true
    liger_swiglu: true
    fused_linear_ce: "liger_cute"
  force_eager_parity: false
  torch_compile: { enabled: true, mode: "default", dynamic: false }
  grad_checkpointing: "auto"

optimizer:
  width_auto_scale: true
  matrix_2d:
    plugin: "normuon"
    lr: 0.02
    momentum: 0.95
    ortho_method: "polar_express"
    ortho_steps: 5
    cautious_wd: true
    weight_decay: 0.01
    qk_clip: { enabled: true, tau: 100.0, alpha: 0.5 }
  other_params:
    plugin: "adamw_8bit"
    lr: 3.0e-4
    betas: [0.9, 0.95]
    weight_decay: 0.0
  schedule:
    plugin: "wsd"
    total_tokens: 7_000_000_000
    warmup_tokens: 100_000_000
    decay_fraction: 0.10
    min_lr_ratio: 0.01
  batch:
    target_tokens_per_step: 262144
    micro_batch_size: "auto"
    grad_clip_norm: 1.0

telemetry_and_watchdog:
  log_t0_every_steps: 1
  log_t1_every_steps: 25
  eager_probe_t2_every_steps: 250
  val_eval_every_steps: 500
  samples_every_steps: 500
  checkpoint_every_tokens: 250_000_000
  keep_rolling_checkpoints: 3
  flight_recorder_steps: 50
  spike_sigma_threshold: 3.0
  max_consecutive_nans: 3
  thermal_pause_c: 83
  thermal_resume_c: 72
  eval_val_splits: ["th"]
  probe_prompts: []
"""
    cfg_path = tmp_path / "fit.yaml"
    cfg_path.write_text(spec_yaml, encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.project.name == "fit_thai_340m"
    assert cfg.language_profile.id == "th"
    assert cfg.optimizer.other_params.betas == (0.9, 0.95)
    assert cfg.data.curriculum[1].until_tokens == 7_000_000_000


def test_deep_merge_is_pure_and_deterministic() -> None:
    base = {"a": {"x": 1, "y": [1, 2]}, "b": {"z": 3}}
    override = {"a": {"y": [9], "w": 4}}
    base_snapshot = copy.deepcopy(base)
    override_snapshot = copy.deepcopy(override)

    merged = deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": [9], "w": 4}, "b": {"z": 3}}
    assert base == base_snapshot
    assert override == override_snapshot

    # Mutating merged result must not affect inputs
    merged["a"]["y"].append(99)
    assert override["a"]["y"] == [9]


def test_overrides_apply_cleanly_including_custom_presets_and_axis_toggles() -> None:
    overrides = {
        "experiment": {
            "mode": "dus",
            "parent_checkpoint": "checkpoints/340m_step50000",
            "device": "cuda:1",
            "verbosity": 3,
        },
        "model": {
            "d_model": 128,
            "n_layers": 4,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 32,
            "mlp_type": "relu2",
            "mlp_hidden_dim": 256,
            "norm_type": "dynamic_tanh",
            "norm_placement": "olmo2_reordered",
            "pos_emb": "yarn_rope",
            "qk_norm": False,
        },
        "precision_and_kernels": {
            "compute_dtype": "float32",
            "fp8_backend": "none",
            "force_eager_parity": True,
        },
        "optimizer": {
            "batch": {
                "target_tokens_per_step": 16384,
                "micro_batch_size": 4,
            },
            "schedule": {
                "total_tokens": 1_000_000,
                "warmup_tokens": 50_000,
            },
        },
        "data": {
            "tokenizer": {
                "vocab_size": 65552,
                "language_sampling_weights": None,
            },
            "packing": {
                "dtype": "uint32",
                "seq_len": 1024,
                "shard_tokens": 100_000,
            },
        },
    }
    overrides_before = copy.deepcopy(overrides)
    cfg = compose("custom", "th_en", overrides=overrides)
    assert overrides == overrides_before
    assert cfg.presets.model == "custom"
    assert cfg.experiment.mode == "dus"
    assert cfg.model.mlp_type == "relu2"
    assert cfg.data.tokenizer.vocab_size == 65552
    assert cfg.data.packing.dtype == "uint32"
    assert cfg.optimizer.batch.micro_batch_size == 4


def test_unknown_presets_and_bad_override_type_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model preset"):
        compose("999m_nonexistent", "en")
    with pytest.raises(ValueError, match="Unknown language preset"):
        compose("340m_deep_thin", "fr")
    with pytest.raises(TypeError, match="overrides must be a mapping"):
        compose("340m_deep_thin", "en", overrides=["not", "a", "dict"])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "error_fragment"),
    [
        # Unknown extra key forbidden
        ({"unknown_root_key": 123}, "Extra inputs are not permitted"),
        ({"model": {"unknown_knob": True}}, "Extra inputs are not permitted"),
        ({"data": {"tokenizer": {"plugin": "invalid"}}}, "Unknown tokenizer"),
        ({"data": {"packing": {"params": {"bos_id": 4}}}}, "Cannot override"),
        ({"data": {"tokenizer": {"params": {"min_frequency": 0}}}}, "min_frequency"),
        ({"data": {"tokenizer": {"vocab_size": 256}}}, "vocab_size"),
        ({"data": {"packing": {"params": {"window_size": -1}}}}, "window_size"),
        ({"model": {"rope_theta": 9999}}, "rope_theta"),
        ({"model": {"rope_theta": 500001}}, "rope_theta"),
        ({"data": {"max_holdout_fraction": 1.1}}, "max_holdout_fraction"),
        # Vocab alignment & uint16 capacity
        ({"data": {"tokenizer": {"vocab_size": 32770}}}, "divisible by 16"),
        ({"data": {"tokenizer": {"vocab_size": 49150}}}, "divisible by 16"),
        ({"data": {"tokenizer": {"vocab_size": 65552}}}, "exceeds capacity"),
        # Model dimension math
        ({"model": {"d_model": 962}}, "divisible by 16"),
        ({"model": {"head_dim": 60, "n_heads": 16}}, "divisible by 16"),
        ({"model": {"mlp_hidden_dim": 2690}}, "divisible by 16"),
        ({"model": {"n_heads": 16}}, "must equal model.d_model"),
        ({"model": {"n_kv_heads": 4}}, "divisible by model.n_kv_heads"),
        # Precision consistency
        (
            {"precision_and_kernels": {"compute_dtype": "float32"}},
            "requires compute_dtype='bfloat16'",
        ),
        # Strict scalar types (no bool-as-int / int-as-bool / str coercion / NaN)
        ({"model": {"n_layers": True}}, "int_type"),
        ({"experiment": {"verbosity": True}}, "not bool"),
        ({"model": {"qk_norm": 1}}, "bool_type"),
        ({"model": {"d_model": "960"}}, "int_type"),
        ({"optimizer": {"matrix_2d": {"lr": math.nan}}}, "finite"),
        ({"optimizer": {"matrix_2d": {"lr": math.inf}}}, "finite"),
        ({"optimizer": {"matrix_2d": {"lr": True}}}, "not bool"),
        # Batch / seq_len / micro_batch_size consistency
        ({"optimizer": {"batch": {"target_tokens_per_step": 262145}}}, "exact multiple"),
        ({"optimizer": {"batch": {"micro_batch_size": 3}}}, "divisible by micro_batch_size"),
        ({"optimizer": {"batch": {"micro_batch_size": 0}}}, "> 0"),
        ({"optimizer": {"batch": {"micro_batch_size": True}}}, "micro_batch_size"),
        # Schedule consistency
        (
            {"optimizer": {"schedule": {"warmup_tokens": 7_000_000_000}}},
            "warmup_tokens",
        ),
        (
            {
                "optimizer": {
                    "schedule": {
                        "total_tokens": 1_000_000,
                        "warmup_tokens": 950_000,
                        "decay_fraction": 0.10,
                    }
                }
            },
            "exceeds total_tokens",
        ),
        (
            {
                "optimizer": {
                    "schedule": {"total_tokens": 100_000, "warmup_tokens": 10_000},
                    "batch": {"target_tokens_per_step": 262144},
                }
            },
            "target_tokens_per_step",
        ),
        # Optimizer parameter bounds
        ({"optimizer": {"other_params": {"betas": [0.95, 0.90]}}}, "beta1 <= beta2"),
        ({"optimizer": {"other_params": {"betas": [0.9, 1.0]}}}, "[0.0, 1.0)"),
        ({"optimizer": {"matrix_2d": {"qk_clip": {"alpha": 1.5}}}}, "less_than_equal"),
        # Experiment mode / device consistency
        ({"experiment": {"mode": "cpt"}}, "parent_checkpoint is required"),
        ({"experiment": {"mode": "dus"}}, "parent_checkpoint is required"),
        (
            {"experiment": {"mode": "scratch", "parent_checkpoint": "ckpt_01"}},
            "must be null",
        ),
        ({"experiment": {"device": "tpu:0"}}, "Invalid device"),
        ({"experiment": {"device": "cuda"}}, "Invalid device"),
        ({"experiment": {"device": "auto"}}, "Invalid device"),
        # Data / telemetry consistency
        (
            {"telemetry_and_watchdog": {"thermal_resume_c": 85, "thermal_pause_c": 83}},
            "thermal_resume_c",
        ),
        (
            {"telemetry_and_watchdog": {"eval_val_splits": ["th", "en"]}},
            "not in data.packing.val_splits",
        ),
        (
            {
                "data": {
                    "sources": [
                        {"name": "dup", "parquet_glob": "a/*.parquet"},
                        {"name": "dup", "parquet_glob": "b/*.parquet"},
                    ]
                }
            },
            "duplicate source name",
        ),
        (
            {
                "data": {
                    "curriculum": [
                        {"until_tokens": 5_000_000, "weights": {"a": 0.5, "b": 0.5}},
                        {"until_tokens": 5_000_000, "weights": {"a": 0.2, "b": 0.8}},
                    ]
                }
            },
            "strictly greater",
        ),
        (
            {
                "data": {
                    "curriculum": [
                        {"until_tokens": 5_000_000, "weights": {"a": 0.5, "b": 0.3}},
                    ]
                }
            },
            "must sum to 1.0",
        ),
        (
            {"data": {"tokenizer": {"language_sampling_weights": {"th": 0.7, "en": 0.5}}}},
            "must sum to 1.0",
        ),
        (
            {"data": {"packing": {"seq_len": 2048, "shard_tokens": 1024}}},
            "shard_tokens",
        ),
        (
            {"presets": {"language": "en"}},
            "does not match language_profile.id",
        ),
    ],
)
def test_negative_validation_cases(overrides: dict[str, Any], error_fragment: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        compose("340m_deep_thin", "th", overrides=overrides)
    assert error_fragment in str(exc_info.value)
