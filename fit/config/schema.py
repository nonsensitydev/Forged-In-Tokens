"""Strict Pydantic v2 configuration schema and mathematical validators for FIT."""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

_DEVICE_PATTERN = re.compile(r"^(cpu|cuda:[0-9]+)$")
_WEIGHT_SUM_ATOL = 1e-5


def _validate_finite_float(value: Any) -> float:
    """Accept int or float (rejecting bool and strings) and reject NaN/Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number (int or float), not bool or string")  # noqa: TRY004
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Value must be finite (not NaN or Inf)")
    return result


def _reject_bool_int(value: Any) -> Any:
    """Reject bool before Literal/int validation so True/False never coerce to 1/0."""
    if isinstance(value, bool):
        raise ValueError("Expected an integer, not bool")  # noqa: TRY004
    return value


def _validate_non_empty_stripped(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a string")  # noqa: TRY004
    stripped = value.strip()
    if not stripped:
        raise ValueError("String must be non-empty")
    return stripped


def _validate_unique_non_empty_list(values: list[str], field_name: str) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        stripped = _validate_non_empty_stripped(item)
        if stripped in seen:
            raise ValueError(f"{field_name} contains duplicate entry {stripped!r}")
        seen.add(stripped)
        cleaned.append(stripped)
    return cleaned


def _validate_probability_weights(weights: dict[str, float], field_name: str) -> dict[str, float]:
    if not weights:
        raise ValueError(f"{field_name} must not be empty")
    cleaned: dict[str, float] = {}
    total = 0.0
    for key, raw_weight in weights.items():
        clean_key = _validate_non_empty_stripped(key)
        weight = _validate_finite_float(raw_weight)
        if weight < 0.0:
            raise ValueError(f"{field_name}[{clean_key!r}] must be >= 0.0, got {weight}")
        cleaned[clean_key] = weight
        total += weight
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=_WEIGHT_SUM_ATOL):
        raise ValueError(f"{field_name} must sum to 1.0 (±{_WEIGHT_SUM_ATOL}), got {total:.8f}")
    return cleaned


FiniteFloat = Annotated[float, BeforeValidator(_validate_finite_float)]
NonEmptyStr = Annotated[str, BeforeValidator(_validate_non_empty_stripped)]
VerbosityLevel = Annotated[Literal[0, 1, 2, 3], BeforeValidator(_reject_bool_int)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


class ProjectStorageConfig(_StrictModel):
    artifacts_dir: str | None = None
    checkpoints_dir: str | None = None
    exports_dir: str | None = None
    scratch_dir: str | None = None

    @field_validator("artifacts_dir", "checkpoints_dir", "exports_dir", "scratch_dir")
    @classmethod
    def _clean_optional_path(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Expected string path or null")  # noqa: TRY004
        text = value.strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
            text = text[1:-1].strip()
        return text or None


class ProjectConfig(_StrictModel):
    name: NonEmptyStr = "fit_project"
    workspace_dir: NonEmptyStr = "./projects/fit_project"
    storage: ProjectStorageConfig = Field(default_factory=ProjectStorageConfig)


class PresetsConfig(_StrictModel):
    model: Literal[
        "5m_starter",
        "50m_micro",
        "125m_nano",
        "340m_deep_thin",
        "500m_dense",
        "800m_dense",
        "1b_dense",
        "1_5b_dense",
        "3b_dense",
        "7b_dense",
        "custom",
    ] = "340m_deep_thin"
    language: Literal["th", "en", "th_en", "custom"] = "th"


class LanguageProfileConfig(_StrictModel):
    id: NonEmptyStr = "th"
    display_name: NonEmptyStr = "Thai (Monolingual Thai-First)"
    languages: list[NonEmptyStr] = Field(default_factory=lambda: ["th"])

    @field_validator("languages")
    @classmethod
    def _validate_languages(cls, value: list[str]) -> list[str]:
        cleaned = _validate_unique_non_empty_list(value, "language_profile.languages")
        if not cleaned:
            raise ValueError("language_profile.languages must not be empty")
        return cleaned


class ExperimentConfig(_StrictModel):
    run_name: NonEmptyStr = "fit_340m_th_normuon_mxfp8_r01"
    seed: StrictInt = Field(default=1337, ge=0)
    mode: Literal["scratch", "cpt", "dus"] = "scratch"
    parent_checkpoint: str | None = None
    device: NonEmptyStr = "cuda:0"
    verbosity: VerbosityLevel = 2

    @field_validator("parent_checkpoint")
    @classmethod
    def _validate_parent_checkpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_non_empty_stripped(value)

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        if not _DEVICE_PATTERN.match(value):
            raise ValueError(
                f"Invalid device {value!r}. Select 'cpu' or an explicit 'cuda:<index>'"
            )
        return value

    @model_validator(mode="after")
    def _validate_mode_checkpoint_consistency(self) -> ExperimentConfig:
        if self.mode in ("cpt", "dus") and self.parent_checkpoint is None:
            raise ValueError(
                f"experiment.parent_checkpoint is required when experiment.mode == {self.mode!r}"
            )
        if self.mode == "scratch" and self.parent_checkpoint is not None:
            raise ValueError(
                "experiment.parent_checkpoint must be null when experiment.mode == 'scratch'"
            )
        return self


class DataSourceConfig(_StrictModel):
    name: NonEmptyStr
    parquet_glob: NonEmptyStr
    text_column: NonEmptyStr = "text"
    id_column: NonEmptyStr | None = None


class CleanerStepConfig(BaseModel):
    """Cleaner pipeline entry. Plugin-specific parameters are preserved as flat fields
    and validated against CLEANER_REGISTRY at pipeline execution time.
    """

    model_config = ConfigDict(
        extra="allow",
        validate_assignment=True,
        allow_inf_nan=False,
    )

    name: NonEmptyStr
    enabled: StrictBool = True

    def params(self) -> dict[str, Any]:
        """Return plugin-specific parameters excluding `name` and `enabled`."""
        return dict(self.model_extra or {})


class TokenizerConfig(_StrictModel):
    plugin: NonEmptyStr = "byte_level_bpe"
    params: dict[str, Any] = Field(default_factory=dict)
    pre_tokenizer: NonEmptyStr = "thai_native"
    pre_tokenizer_params: dict[str, Any] = Field(default_factory=dict)
    vocab_size: StrictInt = Field(default=32768, gt=0)
    sample_gb: FiniteFloat = Field(default=2.0, gt=0.0)
    special_tokens: list[NonEmptyStr] = Field(
        default_factory=lambda: ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"]
    )
    language_sampling_weights: dict[str, FiniteFloat] | None = None
    byte_fallback: StrictBool = True

    @field_validator("vocab_size")
    @classmethod
    def _validate_vocab_alignment(cls, value: int) -> int:
        if value % 16 != 0:
            raise ValueError(
                f"data.tokenizer.vocab_size must be divisible by 16 for Tensor Core / FP8 alignment, got {value}"
            )
        return value

    @field_validator("special_tokens")
    @classmethod
    def _validate_special_tokens(cls, value: list[str]) -> list[str]:
        return _validate_unique_non_empty_list(value, "data.tokenizer.special_tokens")

    @field_validator("language_sampling_weights")
    @classmethod
    def _validate_lang_weights(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is None:
            return None
        return _validate_probability_weights(value, "data.tokenizer.language_sampling_weights")

    @model_validator(mode="after")
    def _validate_special_tokens_fit_vocab(self) -> TokenizerConfig:
        from fit.core.registry import PRETOKENIZER_REGISTRY, TOKENIZER_REGISTRY, load_plugins

        load_plugins()
        PRETOKENIZER_REGISTRY.validate(self.pre_tokenizer, **self.pre_tokenizer_params)
        TOKENIZER_REGISTRY.validate_options(
            self.plugin,
            self.params,
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens,
            byte_fallback=self.byte_fallback,
        )
        if len(self.special_tokens) >= self.vocab_size:
            raise ValueError(
                f"data.tokenizer.vocab_size ({self.vocab_size}) must exceed "
                f"len(special_tokens) ({len(self.special_tokens)})"
            )
        return self


class PackingConfig(_StrictModel):
    plugin: NonEmptyStr = "bos_best_fit"
    params: dict[str, Any] = Field(default_factory=dict)
    seq_len: StrictInt = Field(default=2048, ge=4)
    shard_tokens: StrictInt = Field(default=100_000_000, gt=0)
    dtype: Literal["uint16", "uint32"] = "uint16"
    doc_boundary_mask: StrictBool = True
    val_holdout_mb: FiniteFloat = Field(default=16.0, ge=0.0)
    val_splits: list[NonEmptyStr] = Field(default_factory=lambda: ["th"])

    @field_validator("val_splits")
    @classmethod
    def _validate_val_splits(cls, value: list[str]) -> list[str]:
        return _validate_unique_non_empty_list(value, "data.packing.val_splits")

    @model_validator(mode="after")
    def _validate_packing_consistency(self) -> PackingConfig:
        from fit.core.registry import PACKER_REGISTRY, load_plugins

        load_plugins()
        PACKER_REGISTRY.validate_options(
            self.plugin,
            self.params,
            seq_len=self.seq_len,
            bos_id=0,
            eos_id=1,
            pad_id=2,
            max_token_id=None,
        )
        if self.shard_tokens < self.seq_len:
            raise ValueError(
                f"data.packing.shard_tokens ({self.shard_tokens}) must be >= seq_len ({self.seq_len})"
            )
        if self.val_splits and self.val_holdout_mb <= 0.0:
            raise ValueError(
                "data.packing.val_holdout_mb must be > 0.0 when data.packing.val_splits is non-empty"
            )
        return self


class CurriculumStageConfig(_StrictModel):
    until_tokens: StrictInt = Field(gt=0)
    weights: dict[str, FiniteFloat]

    @field_validator("weights")
    @classmethod
    def _validate_weights(cls, value: dict[str, float]) -> dict[str, float]:
        return _validate_probability_weights(value, "data.curriculum[].weights")


class DataConfig(_StrictModel):
    sources: list[DataSourceConfig] = Field(default_factory=list)
    max_holdout_fraction: FiniteFloat = Field(default=0.10, gt=0, le=1)
    cleaners: list[CleanerStepConfig] = Field(default_factory=list)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    packing: PackingConfig = Field(default_factory=PackingConfig)
    curriculum: list[CurriculumStageConfig] = Field(default_factory=list)

    @field_validator("sources")
    @classmethod
    def _validate_unique_source_names(cls, value: list[DataSourceConfig]) -> list[DataSourceConfig]:
        seen: set[str] = set()
        for src in value:
            if src.name in seen:
                raise ValueError(f"data.sources contains duplicate source name {src.name!r}")
            seen.add(src.name)
        return value

    @field_validator("curriculum")
    @classmethod
    def _validate_strictly_increasing_curriculum(
        cls, value: list[CurriculumStageConfig]
    ) -> list[CurriculumStageConfig]:
        prev_tokens = 0
        for idx, stage in enumerate(value):
            if stage.until_tokens <= prev_tokens:
                raise ValueError(
                    f"data.curriculum[{idx}].until_tokens ({stage.until_tokens}) must be "
                    f"strictly greater than previous stage ({prev_tokens})"
                )
            prev_tokens = stage.until_tokens
        return value

    @model_validator(mode="after")
    def _validate_tokenizer_packing_consistency(self) -> DataConfig:
        max_vocab = 65536 if self.packing.dtype == "uint16" else 2**32
        if self.tokenizer.vocab_size > max_vocab:
            raise ValueError(
                f"data.tokenizer.vocab_size ({self.tokenizer.vocab_size}) exceeds capacity of "
                f"data.packing.dtype={self.packing.dtype!r} (max {max_vocab})"
            )
        if self.packing.plugin == "bos_best_fit" and not self.tokenizer.special_tokens:
            raise ValueError(
                "data.tokenizer.special_tokens must be non-empty when packing.plugin == 'bos_best_fit'"
            )
        return self


class ModelConfig(_StrictModel):
    d_model: StrictInt = Field(default=960, gt=0)
    n_layers: StrictInt = Field(default=30, gt=0)
    n_heads: StrictInt = Field(default=15, gt=0)
    n_kv_heads: StrictInt = Field(default=5, gt=0)
    head_dim: StrictInt = Field(default=64, gt=0)
    mlp_type: Literal["swiglu", "geglu", "relu2"] = "swiglu"
    mlp_hidden_dim: StrictInt = Field(default=2688, gt=0)
    norm_type: Literal["rmsnorm", "layernorm", "dynamic_tanh"] = "rmsnorm"
    norm_eps: FiniteFloat = Field(default=1.0e-6, gt=0.0, lt=1.0)
    norm_placement: Literal["pre", "olmo2_reordered"] = "pre"
    qk_norm: StrictBool = True
    pos_emb: Literal["rope", "yarn_rope"] = "rope"
    rope_theta: FiniteFloat = Field(default=500000.0, ge=10000.0, le=500000.0)
    tie_embeddings: StrictBool = True
    z_loss_weight: FiniteFloat = Field(default=1.0e-4, ge=0.0)
    init_scheme: Literal["gpt2", "depth_scaled", "mup"] = "depth_scaled"
    # Looped Transformer (recurrent depth) settings
    loop_count: StrictInt = Field(default=1, ge=1, le=32)
    loop_start_layer: StrictInt | None = Field(default=None, ge=0)
    loop_end_layer: StrictInt | None = Field(default=None, ge=1)
    loop_gate: StrictBool = False
    loop_step_embedding: StrictBool = True
    # Multi-Token Prediction (DeepSeek-V3 style sequential MTP heads)
    mtp_num_predict: StrictInt = Field(default=1, ge=1, le=8)
    mtp_loss_weight: FiniteFloat = Field(default=0.3, ge=0.0, le=5.0)

    def resolved_loop_span(self) -> tuple[int, int]:
        """Return validated `(start, end)` exclusive layer slice for looped core execution."""
        if self.loop_count <= 1:
            return (0, 0)
        default_start = 1 if self.n_layers >= 3 else 0
        default_end = self.n_layers - 1 if self.n_layers >= 3 else self.n_layers
        start = default_start if self.loop_start_layer is None else int(self.loop_start_layer)
        end = default_end if self.loop_end_layer is None else int(self.loop_end_layer)
        return (start, end)

    @model_validator(mode="after")
    def _validate_architecture_math(self) -> ModelConfig:
        if self.d_model % 16 != 0:
            raise ValueError(
                f"model.d_model must be divisible by 16 for Tensor Core / FP8 alignment, got {self.d_model}"
            )
        if self.head_dim % 16 != 0:
            raise ValueError(
                f"model.head_dim must be divisible by 16 for Tensor Core / FP8 alignment, got {self.head_dim}"
            )
        if self.mlp_hidden_dim % 16 != 0:
            raise ValueError(
                f"model.mlp_hidden_dim must be divisible by 16 for Tensor Core / FP8 alignment, got {self.mlp_hidden_dim}"
            )
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"model.n_heads * model.head_dim ({self.n_heads} * {self.head_dim} = "
                f"{self.n_heads * self.head_dim}) must equal model.d_model ({self.d_model})"
            )
        if self.n_kv_heads > self.n_heads or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"model.n_heads ({self.n_heads}) must be divisible by model.n_kv_heads ({self.n_kv_heads})"
            )
        if (self.n_kv_heads * self.head_dim) % 16 != 0:
            raise ValueError(
                f"model.n_kv_heads * model.head_dim ({self.n_kv_heads * self.head_dim}) "
                "must be divisible by 16"
            )
        if self.loop_start_layer is not None and self.loop_start_layer >= self.n_layers:
            raise ValueError(
                f"model.loop_start_layer ({self.loop_start_layer}) must be < model.n_layers ({self.n_layers})"
            )
        if self.loop_end_layer is not None and self.loop_end_layer > self.n_layers:
            raise ValueError(
                f"model.loop_end_layer ({self.loop_end_layer}) must be <= model.n_layers ({self.n_layers})"
            )
        if (
            self.loop_start_layer is not None
            and self.loop_end_layer is not None
            and self.loop_start_layer >= self.loop_end_layer
        ):
            raise ValueError(
                f"model.loop_start_layer ({self.loop_start_layer}) must be < model.loop_end_layer ({self.loop_end_layer})"
            )
        if self.loop_count > 1:
            start, end = self.resolved_loop_span()
            if not (0 <= start < end <= self.n_layers):
                raise ValueError(
                    f"Resolved loop span [{start}, {end}) is invalid for n_layers={self.n_layers}"
                )
        return self


class FusedKernelsConfig(_StrictModel):
    liger_rmsnorm: StrictBool = True
    liger_rope: StrictBool = True
    liger_swiglu: StrictBool = True
    fused_linear_ce: Literal["liger_cute", "liger_cutile", "chunked_torch", "eager"] = "liger_cute"


class TorchCompileConfig(_StrictModel):
    enabled: StrictBool = True
    mode: Literal[
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    ] = "default"
    dynamic: StrictBool = False


class PrecisionAndKernelsConfig(_StrictModel):
    compute_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    fp8_backend: Literal["none", "torchao_float8", "torchao_mxfp8"] = "torchao_mxfp8"
    fused_kernels: FusedKernelsConfig = Field(default_factory=FusedKernelsConfig)
    force_eager_parity: StrictBool = False
    torch_compile: TorchCompileConfig = Field(default_factory=TorchCompileConfig)
    grad_checkpointing: Literal["auto", "none", "selective", "full"] = "auto"

    @model_validator(mode="after")
    def _validate_precision_consistency(self) -> PrecisionAndKernelsConfig:
        if self.compute_dtype == "float32" and self.fp8_backend != "none":
            raise ValueError(
                f"precision_and_kernels.fp8_backend={self.fp8_backend!r} requires "
                "compute_dtype='bfloat16' (set fp8_backend='none' for float32 compute)"
            )
        return self


class QKClipConfig(_StrictModel):
    enabled: StrictBool = True
    tau: FiniteFloat = Field(default=100.0, gt=0.0)
    alpha: FiniteFloat = Field(default=0.5, ge=0.0, le=1.0)


class Matrix2DOptimizerConfig(_StrictModel):
    plugin: Literal["normuon", "muon", "adamw", "adamw_8bit", "lion"] = "normuon"
    lr: FiniteFloat = Field(default=0.02, gt=0.0)
    momentum: FiniteFloat = Field(default=0.95, ge=0.0, lt=1.0)
    ortho_method: Literal["polar_express", "newton_schulz"] = "polar_express"
    ortho_steps: StrictInt = Field(default=5, ge=1, le=20)
    cautious_wd: StrictBool = True
    weight_decay: FiniteFloat = Field(default=0.01, ge=0.0)
    qk_clip: QKClipConfig = Field(default_factory=QKClipConfig)


class OtherParamsOptimizerConfig(_StrictModel):
    plugin: Literal["adamw", "adamw_8bit", "lion"] = "adamw_8bit"
    lr: FiniteFloat = Field(default=3.0e-4, gt=0.0)
    betas: tuple[FiniteFloat, FiniteFloat] = (0.9, 0.95)
    weight_decay: FiniteFloat = Field(default=0.0, ge=0.0)

    @field_validator("betas")
    @classmethod
    def _validate_betas(cls, value: tuple[float, float]) -> tuple[float, float]:
        b1, b2 = value
        if not (0.0 <= b1 < 1.0) or not (0.0 <= b2 < 1.0):
            raise ValueError(
                f"optimizer.other_params.betas values must be in [0.0, 1.0), got {value}"
            )
        if b1 > b2:
            raise ValueError(
                f"optimizer.other_params.betas must satisfy beta1 <= beta2, got {value}"
            )
        return (b1, b2)


class ScheduleConfig(_StrictModel):
    plugin: Literal["wsd", "cosine", "linear", "constant"] = "wsd"
    total_tokens: StrictInt = Field(default=7_000_000_000, gt=0)
    warmup_tokens: StrictInt = Field(default=100_000_000, ge=0)
    decay_fraction: FiniteFloat = Field(default=0.10, ge=0.0, lt=1.0)
    min_lr_ratio: FiniteFloat = Field(default=0.01, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_schedule_bounds(self) -> ScheduleConfig:
        if self.warmup_tokens >= self.total_tokens:
            raise ValueError(
                f"optimizer.schedule.warmup_tokens ({self.warmup_tokens}) must be < "
                f"total_tokens ({self.total_tokens})"
            )
        if self.plugin == "wsd":
            decay_tokens = math.ceil(self.total_tokens * self.decay_fraction)
            if self.warmup_tokens + decay_tokens > self.total_tokens:
                raise ValueError(
                    f"WSD warmup_tokens ({self.warmup_tokens}) + decay_tokens ({decay_tokens}) "
                    f"exceeds total_tokens ({self.total_tokens})"
                )
        return self


class BatchConfig(_StrictModel):
    target_tokens_per_step: StrictInt = Field(default=262144, gt=0)
    micro_batch_size: Literal["auto"] | StrictInt = "auto"
    grad_clip_norm: FiniteFloat = Field(default=1.0, ge=0.0)

    @field_validator("micro_batch_size")
    @classmethod
    def _validate_micro_batch_size(cls, value: Literal["auto"] | int) -> Literal["auto"] | int:
        if isinstance(value, int) and value <= 0:
            raise ValueError(f"optimizer.batch.micro_batch_size must be 'auto' or > 0, got {value}")
        return value


class OptimizerConfig(_StrictModel):
    width_auto_scale: StrictBool = True
    matrix_2d: Matrix2DOptimizerConfig = Field(default_factory=Matrix2DOptimizerConfig)
    other_params: OtherParamsOptimizerConfig = Field(default_factory=OtherParamsOptimizerConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    batch: BatchConfig = Field(default_factory=BatchConfig)

    @model_validator(mode="after")
    def _validate_optimizer_consistency(self) -> OptimizerConfig:
        if self.schedule.total_tokens < self.batch.target_tokens_per_step:
            raise ValueError(
                f"optimizer.schedule.total_tokens ({self.schedule.total_tokens}) must be >= "
                f"optimizer.batch.target_tokens_per_step ({self.batch.target_tokens_per_step})"
            )
        return self


class ProbePromptConfig(_StrictModel):
    id: NonEmptyStr
    lang: Literal["th", "en", "mixed", "other"]
    text: str

    @field_validator("text")
    @classmethod
    def _validate_prompt_text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("probe_prompts[].text must be a non-empty string")
        return value


class TelemetryAndWatchdogConfig(_StrictModel):
    log_t0_every_steps: StrictInt = Field(default=1, ge=1)
    log_t1_every_steps: StrictInt = Field(default=25, ge=1)
    eager_probe_t2_every_steps: StrictInt = Field(default=250, ge=1)
    val_eval_every_steps: StrictInt = Field(default=500, ge=1)
    samples_every_steps: StrictInt = Field(default=500, ge=1)
    checkpoint_every_tokens: StrictInt = Field(default=250_000_000, ge=1)
    keep_rolling_checkpoints: StrictInt = Field(default=3, ge=1)
    flight_recorder_steps: StrictInt = Field(default=50, ge=1)
    spike_sigma_threshold: FiniteFloat = Field(default=3.0, gt=0.0)
    max_consecutive_nans: StrictInt = Field(default=3, ge=1)
    thermal_pause_c: StrictInt = Field(default=83, ge=30, le=105)
    thermal_resume_c: StrictInt = Field(default=72, ge=20, le=100)
    eval_val_splits: list[NonEmptyStr] = Field(default_factory=lambda: ["th"])
    probe_prompts: list[ProbePromptConfig] = Field(default_factory=list)

    @field_validator("eval_val_splits")
    @classmethod
    def _validate_eval_val_splits(cls, value: list[str]) -> list[str]:
        return _validate_unique_non_empty_list(value, "telemetry_and_watchdog.eval_val_splits")

    @field_validator("probe_prompts")
    @classmethod
    def _validate_unique_prompt_ids(cls, value: list[ProbePromptConfig]) -> list[ProbePromptConfig]:
        seen: set[str] = set()
        for prompt in value:
            if prompt.id in seen:
                raise ValueError(
                    f"telemetry_and_watchdog.probe_prompts contains duplicate id {prompt.id!r}"
                )
            seen.add(prompt.id)
        return value

    @model_validator(mode="after")
    def _validate_thermal_hysteresis(self) -> TelemetryAndWatchdogConfig:
        if self.thermal_resume_c >= self.thermal_pause_c:
            raise ValueError(
                f"telemetry_and_watchdog.thermal_resume_c ({self.thermal_resume_c}) must be < "
                f"thermal_pause_c ({self.thermal_pause_c})"
            )
        return self


_DEFAULT_LANGUAGE_PROFILES: dict[str, dict[str, Any]] = {
    "en": {
        "id": "en",
        "display_name": "English (FineWeb / Gopher)",
        "languages": ["en"],
    },
    "th": {
        "id": "th",
        "display_name": "Thai (Monolingual Thai-First)",
        "languages": ["th"],
    },
    "th_en": {
        "id": "th_en",
        "display_name": "Bilingual Thai + English (Code-Switch Ready)",
        "languages": ["th", "en"],
    },
    "custom": {
        "id": "custom",
        "display_name": "Custom Language Profile",
        "languages": ["en"],
    },
}


class FitConfig(_StrictModel):
    """Complete validated FIT configuration across all pipeline and runtime stages."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    presets: PresetsConfig = Field(default_factory=PresetsConfig)
    language_profile: LanguageProfileConfig = Field(default_factory=LanguageProfileConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    precision_and_kernels: PrecisionAndKernelsConfig = Field(
        default_factory=PrecisionAndKernelsConfig
    )
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    telemetry_and_watchdog: TelemetryAndWatchdogConfig = Field(
        default_factory=TelemetryAndWatchdogConfig
    )

    @model_validator(mode="before")
    @classmethod
    def _fill_language_profile_when_omitted(cls, raw: Any) -> Any:
        if isinstance(raw, dict) and "language_profile" not in raw:
            presets = raw.get("presets")
            lang_key = presets.get("language") if isinstance(presets, dict) else "th"
            default_profile = _DEFAULT_LANGUAGE_PROFILES.get(
                lang_key, _DEFAULT_LANGUAGE_PROFILES["custom"]
            )
            return {**raw, "language_profile": dict(default_profile)}
        return raw

    @model_validator(mode="after")
    def _validate_cross_section_invariants(self) -> FitConfig:
        # 1. Preset vs language profile identity consistency
        if self.presets.language != "custom" and self.language_profile.id != self.presets.language:
            raise ValueError(
                f"presets.language ({self.presets.language!r}) does not match "
                f"language_profile.id ({self.language_profile.id!r}); set presets.language='custom' "
                "for custom language profiles"
            )

        # 2. Batch size vs sequence length exact integer divisibility
        seq_len = self.data.packing.seq_len
        target_tokens = self.optimizer.batch.target_tokens_per_step
        if target_tokens % seq_len != 0:
            raise ValueError(
                f"optimizer.batch.target_tokens_per_step ({target_tokens}) must be an exact "
                f"multiple of data.packing.seq_len ({seq_len})"
            )
        micro_bs = self.optimizer.batch.micro_batch_size
        if isinstance(micro_bs, int):
            micro_tokens = micro_bs * seq_len
            if target_tokens % micro_tokens != 0:
                raise ValueError(
                    f"optimizer.batch.target_tokens_per_step ({target_tokens}) must be divisible by "
                    f"micro_batch_size * seq_len ({micro_bs} * {seq_len} = {micro_tokens})"
                )

        # 3. Evaluation validation splits must exist in packed validation splits
        packed_splits = set(self.data.packing.val_splits)
        missing_splits = [
            split
            for split in self.telemetry_and_watchdog.eval_val_splits
            if split not in packed_splits
        ]
        if missing_splits:
            raise ValueError(
                f"telemetry_and_watchdog.eval_val_splits references splits not in "
                f"data.packing.val_splits: {missing_splits}"
            )

        # 4. Explicit FP8 alignment cross-check (defensive double check with clear message)
        if self.precision_and_kernels.fp8_backend != "none":
            for label, dim in (
                ("data.tokenizer.vocab_size", self.data.tokenizer.vocab_size),
                ("model.d_model", self.model.d_model),
                ("model.head_dim", self.model.head_dim),
                ("model.mlp_hidden_dim", self.model.mlp_hidden_dim),
            ):
                if dim % 16 != 0:
                    raise ValueError(
                        f"{label} ({dim}) must be divisible by 16 when "
                        f"fp8_backend={self.precision_and_kernels.fp8_backend!r}"
                    )

        return self
