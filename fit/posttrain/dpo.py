"""Direct Preference Optimization (DPO) trainer with frozen reference model and checkpoint branching."""

from __future__ import annotations

import copy
import math
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from fit.config.schema import FitConfig
from fit.core.progress import ProgressCallback, ProgressTracker, _finite_float
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.checkpoints import (
    CheckpointInfo,
    load_model_for_posttrain,
    register_posttrain_run,
    save_branched_checkpoint,
)
from fit.posttrain.data import (
    DPOExample,
    assert_train_val_separation,
    load_dpo_jsonl,
)
from fit.posttrain.qlora import DEFAULT_LORA_TARGETS
from fit.posttrain.sft import (
    _build_adamw,
    _cosine_lr_multiplier,
    _poll_cancel_requested,
)
from fit.posttrain.template import (
    ChatTemplateConfig,
    normalize_template,
    render_dpo_pair,
)

LogFn = Callable[[str, str, dict[str, Any] | None], None]


class DPOConfig(BaseModel):
    """Hyperparameters and paths for preference DPO with a frozen reference model."""

    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    reference_checkpoint_id: str | None = None
    reference_checkpoint_path: str | None = None
    dataset_path: str
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    run_id: str | None = None
    run_name: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    max_seq_len: int | None = None
    beta: float = Field(default=0.1, gt=0.0, le=10.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    average_log_prob: bool = False
    precompute_ref_logprobs: bool = False
    nll_loss_weight: float = Field(default=0.0, ge=0.0, le=2.0)
    sequential_pairs: bool = False
    gradient_checkpointing: Literal["full", "selective", "none"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    batch_size: int = Field(default=2, ge=1, le=128)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    epochs: int = Field(default=1, ge=1, le=100)
    max_steps: int | None = Field(default=None, ge=1)
    learning_rate: float = Field(default=5e-6, gt=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    eval_every_steps: int = Field(default=10, ge=1)
    save_every_steps: int = Field(default=50, ge=1)
    seed: int = 1337
    tuning_method: Literal["full", "lora", "qlora"] = "full"
    lora_rank: int = Field(default=16, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    lora_targets: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    nf4_blocksize: int = Field(default=64, ge=16, le=256)
    merge_on_save: bool = False


@dataclass(slots=True)
class RenderedDPOPair:
    chosen_input_ids: list[int]
    chosen_targets: list[int]
    rejected_input_ids: list[int]
    rejected_targets: list[int]
    pad_id: int
    ref_chosen_logp: float | None = None
    ref_rejected_logp: float | None = None


def _build_shifted(token_ids: list[int], mask: list[int]) -> tuple[list[int], list[int]]:
    in_ids = token_ids[:-1]
    targets = [token_ids[i] if mask[i] == 1 else -100 for i in range(1, len(token_ids))]
    return in_ids, targets


def _tokenize_dpo_examples(
    examples: list[DPOExample],
    *,
    tokenizer: Any,
    template: ChatTemplateConfig,
    special_tokens: list[str],
    max_seq_len: int,
) -> tuple[list[RenderedDPOPair], int]:
    rendered: list[RenderedDPOPair] = []
    skipped = 0
    for ex in examples:
        pair = render_dpo_pair(
            ex.messages,
            ex.chosen,
            ex.rejected,
            tokenizer,
            template,
            special_tokens=special_tokens,
            max_seq_len=max_seq_len,
        )
        c_in, c_tgt = _build_shifted(pair["chosen_ids"], pair["chosen_mask"])
        r_in, r_tgt = _build_shifted(pair["rejected_ids"], pair["rejected_mask"])
        if not any(t != -100 for t in c_tgt) or not any(t != -100 for t in r_tgt):
            skipped += 1
            continue
        rendered.append(
            RenderedDPOPair(
                chosen_input_ids=c_in,
                chosen_targets=c_tgt,
                rejected_input_ids=r_in,
                rejected_targets=r_tgt,
                pad_id=pair["special_ids"].pad_id,
            )
        )
    return rendered, skipped


def _collate_sequences(
    seqs: list[tuple[list[int], list[int]]],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(s[0]) for s in seqs)
    bsz = len(seqs)
    in_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    tgts = torch.full((bsz, max_len), -100, dtype=torch.long)
    d_ids = torch.full((bsz, max_len), -1, dtype=torch.long)
    for row_idx, (inp, tgt) in enumerate(seqs):
        n = len(inp)
        in_ids[row_idx, :n] = torch.tensor(inp, dtype=torch.long)
        tgts[row_idx, :n] = torch.tensor(tgt, dtype=torch.long)
        d_ids[row_idx, :n] = 0
    return in_ids.to(device=device), tgts.to(device=device), d_ids.to(device=device)


def compute_sequence_logps(
    model: DecoderOnlyLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    doc_ids: torch.Tensor,
    *,
    average_log_prob: bool = False,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-sequence response log-probabilities using memory-efficient chunked CE."""
    out = model(input_ids, doc_ids=doc_ids, compute_loss=False, return_logits=True)
    assert out.logits is not None
    logits = out.logits
    bsz, seq_len, vocab = logits.shape
    seq_logps = torch.zeros(bsz, device=logits.device, dtype=torch.float32)
    counts = (targets != -100).sum(dim=-1).clamp_min(1)
    step = max(1, int(chunk_size))
    for start in range(0, seq_len, step):
        end = min(seq_len, start + step)
        tgt_chunk = targets[:, start:end]
        if not bool((tgt_chunk != -100).any()):
            continue
        logits_chunk = logits[:, start:end, :].float()
        nll = F.cross_entropy(
            logits_chunk.reshape(-1, vocab),
            tgt_chunk.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(bsz, end - start)
        seq_logps = seq_logps - nll.sum(dim=-1)
    if average_log_prob:
        seq_logps = seq_logps / counts.float()
    return seq_logps, counts


def dpo_loss_fn(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute DPO objective, implicit chosen/rejected rewards, and preference accuracy."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = float(beta) * (pi_logratios - ref_logratios)

    ls = float(label_smoothing)
    if ls > 0.0:
        losses = -(1.0 - ls) * F.logsigmoid(logits) - ls * F.logsigmoid(-logits)
    else:
        losses = -F.logsigmoid(logits)

    chosen_rewards = float(beta) * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = float(beta) * (policy_rejected_logps - ref_rejected_logps).detach()
    accuracy = (chosen_rewards > rejected_rewards).float().mean()
    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean(), accuracy


def _concat_and_compute_logps(
    model: DecoderOnlyLM,
    batch: list[RenderedDPOPair],
    *,
    pad_id: int,
    device: torch.device,
    average_log_prob: bool,
    sequential: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if sequential:
        c_in, c_tgt, c_doc = _collate_sequences(
            [(p.chosen_input_ids, p.chosen_targets) for p in batch],
            pad_id=pad_id,
            device=device,
        )
        c_lp, c_cnt = compute_sequence_logps(
            model, c_in, c_tgt, c_doc, average_log_prob=average_log_prob
        )
        r_in, r_tgt, r_doc = _collate_sequences(
            [(p.rejected_input_ids, p.rejected_targets) for p in batch],
            pad_id=pad_id,
            device=device,
        )
        r_lp, r_cnt = compute_sequence_logps(
            model, r_in, r_tgt, r_doc, average_log_prob=average_log_prob
        )
        return c_lp, r_lp, int((c_cnt.sum() + r_cnt.sum()).item())
    seqs = [(p.chosen_input_ids, p.chosen_targets) for p in batch] + [
        (p.rejected_input_ids, p.rejected_targets) for p in batch
    ]
    in_ids, tgts, d_ids = _collate_sequences(seqs, pad_id=pad_id, device=device)
    logps, counts = compute_sequence_logps(
        model, in_ids, tgts, d_ids, average_log_prob=average_log_prob
    )
    bsz = len(batch)
    return logps[:bsz], logps[bsz:], int(counts.sum().item())


def _pair_logps_with_chosen_nll(
    model: DecoderOnlyLM,
    batch: list[RenderedDPOPair],
    *,
    pad_id: int,
    device: torch.device,
    average_log_prob: bool,
    sequential: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    if sequential:
        c_in, c_tgt, c_doc = _collate_sequences(
            [(p.chosen_input_ids, p.chosen_targets) for p in batch],
            pad_id=pad_id,
            device=device,
        )
        c_sum, c_cnt = compute_sequence_logps(model, c_in, c_tgt, c_doc, average_log_prob=False)
        r_in, r_tgt, r_doc = _collate_sequences(
            [(p.rejected_input_ids, p.rejected_targets) for p in batch],
            pad_id=pad_id,
            device=device,
        )
        r_sum, r_cnt = compute_sequence_logps(model, r_in, r_tgt, r_doc, average_log_prob=False)
        c_nll = -(c_sum / c_cnt.float()).mean()
        c_lp = c_sum / c_cnt.float() if average_log_prob else c_sum
        r_lp = r_sum / r_cnt.float() if average_log_prob else r_sum
        return c_lp, r_lp, int((c_cnt.sum() + r_cnt.sum()).item()), c_nll
    seqs = [(p.chosen_input_ids, p.chosen_targets) for p in batch] + [
        (p.rejected_input_ids, p.rejected_targets) for p in batch
    ]
    in_ids, tgts, d_ids = _collate_sequences(seqs, pad_id=pad_id, device=device)
    logps_sum, counts = compute_sequence_logps(model, in_ids, tgts, d_ids, average_log_prob=False)
    bsz = len(batch)
    c_sum, r_sum = logps_sum[:bsz], logps_sum[bsz:]
    c_cnt, r_cnt = counts[:bsz], counts[bsz:]
    c_nll = -(c_sum / c_cnt.float()).mean()
    c_lp = c_sum / c_cnt.float() if average_log_prob else c_sum
    r_lp = r_sum / r_cnt.float() if average_log_prob else r_sum
    return c_lp, r_lp, int(counts.sum().item()), c_nll


@torch.no_grad()
def _precompute_reference_scores(
    ref_model: DecoderOnlyLM,
    pairs: list[RenderedDPOPair],
    *,
    batch_size: int,
    pad_id: int,
    device: torch.device,
    average_log_prob: bool,
    sequential: bool = False,
    progress_cb: Callable[[int, int], None] | None = None,
) -> None:
    was_training = ref_model.training
    ref_model.eval()
    total = len(pairs)
    step_bsz = max(1, batch_size)
    last_emit = time.monotonic()
    try:
        for start in range(0, total, step_bsz):
            chunk = pairs[start : start + step_bsz]
            c_lp, r_lp, _ = _concat_and_compute_logps(
                ref_model,
                chunk,
                pad_id=pad_id,
                device=device,
                average_log_prob=average_log_prob,
                sequential=sequential,
            )
            for idx, item in enumerate(chunk):
                item.ref_chosen_logp = float(c_lp[idx].item())
                item.ref_rejected_logp = float(r_lp[idx].item())
            if progress_cb is not None:
                done = min(total, start + len(chunk))
                now = time.monotonic()
                if done == total or now - last_emit >= 5.0:
                    progress_cb(done, total)
                    last_emit = now
    finally:
        if was_training:
            ref_model.train()


@torch.no_grad()
def evaluate_dpo_validation(
    policy_model: DecoderOnlyLM,
    ref_model: DecoderOnlyLM | None,
    val_pairs: list[RenderedDPOPair],
    *,
    batch_size: int,
    pad_id: int,
    device: torch.device,
    beta: float,
    label_smoothing: float,
    average_log_prob: bool,
    control_file: Path | None = None,
    sequential: bool = False,
) -> dict[str, float]:
    """Evaluate DPO loss, reward margin, and preference accuracy on validation pairs."""
    if not val_pairs:
        return {}
    was_training = policy_model.training
    policy_model.eval()
    loss_sum = 0.0
    margin_sum = 0.0
    acc_sum = 0.0
    count = 0
    try:
        for start in range(0, len(val_pairs), max(1, batch_size)):
            if _poll_cancel_requested(control_file):
                break
            chunk = val_pairs[start : start + batch_size]
            pi_c, pi_r, _ = _concat_and_compute_logps(
                policy_model,
                chunk,
                pad_id=pad_id,
                device=device,
                average_log_prob=average_log_prob,
                sequential=sequential,
            )
            if chunk[0].ref_chosen_logp is not None and chunk[0].ref_rejected_logp is not None:
                ref_c = torch.tensor(
                    [float(p.ref_chosen_logp) for p in chunk], device=device, dtype=torch.float32
                )
                ref_r = torch.tensor(
                    [float(p.ref_rejected_logp) for p in chunk], device=device, dtype=torch.float32
                )
            else:
                assert ref_model is not None
                ref_c, ref_r, _ = _concat_and_compute_logps(
                    ref_model,
                    chunk,
                    pad_id=pad_id,
                    device=device,
                    average_log_prob=average_log_prob,
                    sequential=sequential,
                )
            loss, c_rew, r_rew, acc = dpo_loss_fn(
                pi_c, pi_r, ref_c, ref_r, beta=beta, label_smoothing=label_smoothing
            )
            n = len(chunk)
            loss_sum += float(loss.item()) * n
            margin_sum += float((c_rew - r_rew).item()) * n
            acc_sum += float(acc.item()) * n
            count += n
    finally:
        if was_training:
            policy_model.train()

    if count == 0:
        return {}
    return {
        "val_dpo_loss": round(loss_sum / count, 6),
        "val_reward_margin": round(margin_sum / count, 6),
        "val_reward_accuracy": round(acc_sum / count, 4),
    }


def run_dpo(
    project_dir: Path | str,
    config: DPOConfig | dict[str, Any],
    *,
    progress_cb: ProgressCallback | None = None,
    control_file: Path | None = None,
    log_fn: LogFn | None = None,
    project_config: FitConfig | None = None,
) -> dict[str, Any]:
    """Execute preference DPO with a frozen reference model into a new branched checkpoint."""
    proj = Path(project_dir).resolve()
    dpo_cfg = config if isinstance(config, DPOConfig) else DPOConfig.model_validate(dict(config))
    template = normalize_template(dpo_cfg.template)

    def _log(level: str, msg: str, extra: dict[str, Any] | None = None) -> None:
        if log_fn is not None:
            log_fn(level, msg, extra)

    tracker = ProgressTracker(step_total=3, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "prepare",
            "Loading Preference Data, Policy & Frozen Reference",
            step_index=1,
            indeterminate=True,
            message="Validating DPO JSONL and enforcing validation separation…",
        )
    )

    train_path = Path(dpo_cfg.dataset_path)
    if not train_path.is_absolute():
        train_path = (proj / train_path).resolve()
    val_path = None
    if dpo_cfg.validation_path and str(dpo_cfg.validation_path).strip():
        vp = Path(dpo_cfg.validation_path)
        val_path = vp.resolve() if vp.is_absolute() else (proj / vp).resolve()

    train_examples = load_dpo_jsonl(train_path)
    val_examples = load_dpo_jsonl(val_path) if val_path is not None else []
    separation_report = (
        assert_train_val_separation(
            train_examples, val_examples, train_path=train_path, val_path=val_path
        )
        if val_path is not None
        else {"checked": False, "separated": True}
    )

    random.seed(int(dpo_cfg.seed))
    np.random.seed(int(dpo_cfg.seed))
    torch.manual_seed(int(dpo_cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(dpo_cfg.seed))

    use_adapter = dpo_cfg.tuning_method in ("lora", "qlora")
    policy_loaded = load_model_for_posttrain(
        proj,
        project_config=project_config,
        checkpoint_id=dpo_cfg.parent_checkpoint_id,
        checkpoint_path=dpo_cfg.parent_checkpoint_path,
        tokenizer_path=dpo_cfg.tokenizer_path,
        device=dpo_cfg.device,
        dtype=dpo_cfg.dtype,
        master_weights=False,
        quantize_4bit=(dpo_cfg.tuning_method == "qlora"),
        nf4_blocksize=int(dpo_cfg.nf4_blocksize),
    )
    policy_model = policy_loaded.model
    adapter_stats: dict[str, Any] | None = None
    lora_cfg_dict: dict[str, Any] | None = None
    if use_adapter:
        from fit.posttrain.qlora import LoRAConfig, apply_lora

        lora_cfg = LoRAConfig(
            method=dpo_cfg.tuning_method,
            rank=int(dpo_cfg.lora_rank),
            alpha=float(dpo_cfg.lora_alpha),
            dropout=float(dpo_cfg.lora_dropout),
            target_modules=list(dpo_cfg.lora_targets),
            nf4_blocksize=int(dpo_cfg.nf4_blocksize),
            merge_on_save=bool(dpo_cfg.merge_on_save),
        )
        adapter_stats = apply_lora(policy_model, lora_cfg)
        lora_cfg_dict = lora_cfg.model_dump(mode="json")
        if dpo_cfg.tuning_method == "qlora" and policy_loaded.device.type == "cuda":
            policy_model.grad_checkpointing = "full"
    if dpo_cfg.gradient_checkpointing is not None:
        policy_model.grad_checkpointing = dpo_cfg.gradient_checkpointing
    elif project_config is not None and dpo_cfg.tuning_method != "qlora":
        checkpointing = project_config.precision_and_kernels.grad_checkpointing
        if checkpointing != "auto":
            policy_model.grad_checkpointing = checkpointing

    # Load frozen reference model (distinct checkpoint, adapter-disabled self-ref, or clone)
    explicit_ref = bool(dpo_cfg.reference_checkpoint_id or dpo_cfg.reference_checkpoint_path)
    implicit_adapter_ref = use_adapter and not explicit_ref
    if explicit_ref:
        ref_loaded = load_model_for_posttrain(
            proj,
            checkpoint_id=dpo_cfg.reference_checkpoint_id,
            checkpoint_path=dpo_cfg.reference_checkpoint_path,
            tokenizer_path=dpo_cfg.tokenizer_path,
            device=str(policy_loaded.device),
            dtype=dpo_cfg.dtype,
        )
        if ref_loaded.tokenizer.to_str() != policy_loaded.tokenizer.to_str():
            raise ValueError("DPO requires the policy and reference to use the same tokenizer.")
        ref_model: DecoderOnlyLM | None = ref_loaded.model
        ref_ckpt_id = ref_loaded.checkpoint_id
        ref_ckpt_dir = ref_loaded.checkpoint_dir
    elif implicit_adapter_ref:
        # Zero-extra-VRAM reference: temporarily disable LoRA adapters on policy_model
        ref_model = None
        ref_ckpt_id = policy_loaded.checkpoint_id
        ref_ckpt_dir = policy_loaded.checkpoint_dir
    else:
        ref_model = copy.deepcopy(policy_model)
        ref_ckpt_id = policy_loaded.checkpoint_id
        ref_ckpt_dir = policy_loaded.checkpoint_dir

    if ref_model is not None:
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_checksum_before = float(
            sum(float(p.detach().float().abs().sum().item()) for p in ref_model.parameters())
        )
    else:
        ref_checksum_before = 0.0

    model_seq_len = int(policy_loaded.config.data.packing.seq_len)
    eff_max_seq_len = (
        min(int(dpo_cfg.max_seq_len), model_seq_len)
        if dpo_cfg.max_seq_len is not None
        else model_seq_len
    )
    special_tokens = list(policy_loaded.config.data.tokenizer.special_tokens)

    train_pairs, skipped_train = _tokenize_dpo_examples(
        train_examples,
        tokenizer=policy_loaded.tokenizer,
        template=template,
        special_tokens=special_tokens,
        max_seq_len=eff_max_seq_len,
    )
    if not train_pairs:
        raise ValueError("Zero DPO training pairs remain after rendering and truncation.")
    val_pairs, skipped_val = _tokenize_dpo_examples(
        val_examples,
        tokenizer=policy_loaded.tokenizer,
        template=template,
        special_tokens=special_tokens,
        max_seq_len=eff_max_seq_len,
    )
    pad_id = train_pairs[0].pad_id

    if dpo_cfg.precompute_ref_logprobs:
        def _ref_progress(done: int, total: int) -> None:
            _emit(
                tracker.update(
                    float(done),
                    total=float(total),
                    unit="pairs",
                    message=f"Precomputing frozen reference logprobs ({done}/{total} pairs)…",
                )
            )

        if implicit_adapter_ref:
            from fit.posttrain.qlora import set_adapters_enabled

            set_adapters_enabled(policy_model, False)
            try:
                _precompute_reference_scores(
                    policy_model,
                    train_pairs,
                    batch_size=int(dpo_cfg.batch_size),
                    pad_id=pad_id,
                    device=policy_loaded.device,
                    average_log_prob=bool(dpo_cfg.average_log_prob),
                    sequential=bool(dpo_cfg.sequential_pairs),
                    progress_cb=_ref_progress,
                )
                if val_pairs:
                    _precompute_reference_scores(
                        policy_model,
                        val_pairs,
                        batch_size=int(dpo_cfg.batch_size),
                        pad_id=pad_id,
                        device=policy_loaded.device,
                        average_log_prob=bool(dpo_cfg.average_log_prob),
                        sequential=bool(dpo_cfg.sequential_pairs),
                    )
            finally:
                set_adapters_enabled(policy_model, True)
        elif ref_model is not None:
            _precompute_reference_scores(
                ref_model,
                train_pairs,
                batch_size=int(dpo_cfg.batch_size),
                pad_id=pad_id,
                device=policy_loaded.device,
                average_log_prob=bool(dpo_cfg.average_log_prob),
                sequential=bool(dpo_cfg.sequential_pairs),
                progress_cb=_ref_progress,
            )
            if val_pairs:
                _precompute_reference_scores(
                    ref_model,
                    val_pairs,
                    batch_size=int(dpo_cfg.batch_size),
                    pad_id=pad_id,
                    device=policy_loaded.device,
                    average_log_prob=bool(dpo_cfg.average_log_prob),
                    sequential=bool(dpo_cfg.sequential_pairs),
                )
        ref_model = None

    run_id = dpo_cfg.run_id or f"dpo_{uuid.uuid4().hex[:10]}"
    run_name = dpo_cfg.run_name or run_id

    eff_batch = int(dpo_cfg.batch_size) * int(dpo_cfg.grad_accum_steps)
    steps_per_epoch = max(1, math.ceil(len(train_pairs) / eff_batch))
    total_steps = (
        int(dpo_cfg.max_steps)
        if dpo_cfg.max_steps is not None
        else max(1, int(dpo_cfg.epochs) * steps_per_epoch)
    )
    warmup_steps = round(total_steps * float(dpo_cfg.warmup_ratio))
    if float(dpo_cfg.warmup_ratio) > 0.0 and total_steps > 1:
        warmup_steps = max(1, min(warmup_steps, total_steps - 1))

    tele_ctx = register_posttrain_run(
        proj,
        run_id=run_id,
        run_name=run_name,
        stage="dpo",
        cfg=policy_loaded.config,
        parent_checkpoint_id=policy_loaded.checkpoint_id,
        device=str(policy_loaded.device),
        env_meta={
            "posttrain_stage": "dpo",
            "parent_checkpoint_id": policy_loaded.checkpoint_id,
            "parent_checkpoint_path": str(policy_loaded.checkpoint_dir),
            "reference_checkpoint_id": ref_ckpt_id,
            "reference_checkpoint_path": str(ref_ckpt_dir),
            "beta": float(dpo_cfg.beta),
            "dataset_path": str(train_path),
            "validation_path": str(val_path) if val_path else None,
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "vocab_resized": False,
        },
    )

    optimizer = _build_adamw(
        policy_model, lr=float(dpo_cfg.learning_rate), weight_decay=float(dpo_cfg.weight_decay)
    )

    _log(
        "INFO",
        f"Starting preference DPO run {run_id} (policy={policy_loaded.checkpoint_id}, "
        f"ref={ref_ckpt_id}, beta={dpo_cfg.beta}, {len(train_pairs)} train pairs, {total_steps} steps)",
        {"run_id": run_id, "parent_checkpoint_id": policy_loaded.checkpoint_id},
    )

    _emit(
        tracker.start_phase(
            "train",
            "Preference DPO",
            step_index=2,
            total=float(total_steps),
            unit="steps",
            message=f"Step 0 / {total_steps} (beta={dpo_cfg.beta}, lr={dpo_cfg.learning_rate:.2e})",
            details={"run_id": run_id, "stage": "dpo", "beta": float(dpo_cfg.beta)},
        )
    )

    start_mono = time.perf_counter()
    step = 0
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    last_val_metrics: dict[str, float] = {}
    last_checkpoint: CheckpointInfo | None = None
    final_status = "completed"

    try:
        policy_model.train()
        order = list(range(len(train_pairs)))
        cursor = 0
        rng = random.Random(int(dpo_cfg.seed))
        rng.shuffle(order)

        def _next_micro_batch() -> list[RenderedDPOPair]:
            nonlocal cursor
            items: list[RenderedDPOPair] = []
            for _ in range(int(dpo_cfg.batch_size)):
                if cursor >= len(order):
                    cursor = 0
                    rng.shuffle(order)
                items.append(train_pairs[order[cursor]])
                cursor += 1
            return items

        while step < total_steps:
            if _poll_cancel_requested(control_file):
                final_status = "cancelled"
                _log("WARN", f"Cancellation requested before DPO step {step + 1}", {"step": step})
                break

            lr_mult = _cosine_lr_multiplier(
                step, total_steps, warmup_steps, float(dpo_cfg.min_lr_ratio)
            )
            cur_lr = float(dpo_cfg.learning_rate) * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            c_rew_acc = 0.0
            r_rew_acc = 0.0
            acc_acc = 0.0
            step_tokens = 0

            for _ in range(int(dpo_cfg.grad_accum_steps)):
                mb = _next_micro_batch()
                if mb[0].ref_chosen_logp is not None and mb[0].ref_rejected_logp is not None:
                    ref_c = torch.tensor(
                        [float(p.ref_chosen_logp) for p in mb],
                        device=policy_loaded.device,
                        dtype=torch.float32,
                    )
                    ref_r = torch.tensor(
                        [float(p.ref_rejected_logp) for p in mb],
                        device=policy_loaded.device,
                        dtype=torch.float32,
                    )
                else:
                    if implicit_adapter_ref and ref_model is None:
                        from fit.posttrain.qlora import set_adapters_enabled

                        set_adapters_enabled(policy_model, False)
                        try:
                            with torch.no_grad():
                                ref_c, ref_r, _ = _concat_and_compute_logps(
                                    policy_model,
                                    mb,
                                    pad_id=pad_id,
                                    device=policy_loaded.device,
                                    average_log_prob=bool(dpo_cfg.average_log_prob),
                                    sequential=bool(dpo_cfg.sequential_pairs),
                                )
                        finally:
                            set_adapters_enabled(policy_model, True)
                    else:
                        assert ref_model is not None
                        with torch.no_grad():
                            ref_c, ref_r, _ = _concat_and_compute_logps(
                                ref_model,
                                mb,
                                pad_id=pad_id,
                                device=policy_loaded.device,
                                average_log_prob=bool(dpo_cfg.average_log_prob),
                                sequential=bool(dpo_cfg.sequential_pairs),
                            )

                if bool(dpo_cfg.sequential_pairs):
                    # Exact memory-saving sequential backward: never hold chosen and rejected
                    # activation graphs simultaneously in VRAM.
                    with torch.no_grad():
                        c_in, c_tgt, c_doc = _collate_sequences(
                            [(p.chosen_input_ids, p.chosen_targets) for p in mb],
                            pad_id=pad_id,
                            device=policy_loaded.device,
                        )
                        c_sum_val, c_cnt = compute_sequence_logps(
                            policy_model, c_in, c_tgt, c_doc, average_log_prob=False
                        )
                        r_in, r_tgt, r_doc = _collate_sequences(
                            [(p.rejected_input_ids, p.rejected_targets) for p in mb],
                            pad_id=pad_id,
                            device=policy_loaded.device,
                        )
                        r_sum_val, r_cnt = compute_sequence_logps(
                            policy_model, r_in, r_tgt, r_doc, average_log_prob=False
                        )
                        tok_cnt = int((c_cnt.sum() + r_cnt.sum()).item())
                    c_leaf = (
                        (c_sum_val / c_cnt.float()) if dpo_cfg.average_log_prob else c_sum_val
                    ).detach().requires_grad_(True)
                    r_leaf = (
                        (r_sum_val / r_cnt.float()) if dpo_cfg.average_log_prob else r_sum_val
                    ).detach().requires_grad_(True)
                    loss, c_rew, r_rew, acc = dpo_loss_fn(
                        c_leaf,
                        r_leaf,
                        ref_c,
                        ref_r,
                        beta=float(dpo_cfg.beta),
                        label_smoothing=float(dpo_cfg.label_smoothing),
                    )
                    scaled_dpo = loss / float(dpo_cfg.grad_accum_steps)
                    grad_c, grad_r = torch.autograd.grad(scaled_dpo, (c_leaf, r_leaf))
                    chosen_nll_val = float((-(c_sum_val / c_cnt.float()).mean()).item())
                    total_loss_val = float(loss.item()) + float(dpo_cfg.nll_loss_weight) * chosen_nll_val

                    # Pass A: chosen forward + backward, then release graph immediately
                    c_sum, c_cnt2 = compute_sequence_logps(
                        policy_model, c_in, c_tgt, c_doc, average_log_prob=False
                    )
                    c_lp = (c_sum / c_cnt2.float()) if dpo_cfg.average_log_prob else c_sum
                    c_obj = (c_lp * grad_c.detach()).sum()
                    if float(dpo_cfg.nll_loss_weight) > 0.0:
                        c_nll = -(c_sum / c_cnt2.float()).mean()
                        c_obj = c_obj + (
                            float(dpo_cfg.nll_loss_weight) / float(dpo_cfg.grad_accum_steps)
                        ) * c_nll
                    c_obj.backward()
                    del c_sum, c_lp, c_obj

                    # Pass B: rejected forward + backward, then release graph immediately
                    r_sum, r_cnt2 = compute_sequence_logps(
                        policy_model, r_in, r_tgt, r_doc, average_log_prob=False
                    )
                    r_lp = (r_sum / r_cnt2.float()) if dpo_cfg.average_log_prob else r_sum
                    ((r_lp * grad_r.detach()).sum()).backward()
                    del r_sum, r_lp

                    loss_acc += total_loss_val / float(dpo_cfg.grad_accum_steps)
                else:
                    if float(dpo_cfg.nll_loss_weight) > 0.0:
                        pi_c, pi_r, tok_cnt, chosen_nll = _pair_logps_with_chosen_nll(
                            policy_model,
                            mb,
                            pad_id=pad_id,
                            device=policy_loaded.device,
                            average_log_prob=bool(dpo_cfg.average_log_prob),
                            sequential=False,
                        )
                    else:
                        pi_c, pi_r, tok_cnt = _concat_and_compute_logps(
                            policy_model,
                            mb,
                            pad_id=pad_id,
                            device=policy_loaded.device,
                            average_log_prob=bool(dpo_cfg.average_log_prob),
                            sequential=False,
                        )
                        chosen_nll = None
                    loss, c_rew, r_rew, acc = dpo_loss_fn(
                        pi_c,
                        pi_r,
                        ref_c,
                        ref_r,
                        beta=float(dpo_cfg.beta),
                        label_smoothing=float(dpo_cfg.label_smoothing),
                    )
                    total_loss = (
                        loss + float(dpo_cfg.nll_loss_weight) * chosen_nll
                        if chosen_nll is not None
                        else loss
                    )
                    (total_loss / float(dpo_cfg.grad_accum_steps)).backward()
                    loss_acc += float(total_loss.item()) / float(dpo_cfg.grad_accum_steps)
                c_rew_acc += float(c_rew.item()) / float(dpo_cfg.grad_accum_steps)
                r_rew_acc += float(r_rew.item()) / float(dpo_cfg.grad_accum_steps)
                acc_acc += float(acc.item()) / float(dpo_cfg.grad_accum_steps)
                step_tokens += tok_cnt

            if float(dpo_cfg.grad_clip_norm) > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in policy_model.parameters() if p.requires_grad],
                        float(dpo_cfg.grad_clip_norm),
                    ).item()
                )
            else:
                grad_norm = 0.0

            optimizer.step()
            step += 1
            tokens_seen += step_tokens
            wall_s = time.perf_counter() - start_mono
            margin = c_rew_acc - r_rew_acc

            scalars: dict[str, float] = {
                "train_loss": loss_acc,
                "dpo_loss": loss_acc,
                "chosen_reward": c_rew_acc,
                "rejected_reward": r_rew_acc,
                "reward_margin": margin,
                "reward_accuracy": acc_acc,
                "lr": cur_lr,
                "grad_norm": grad_norm,
            }

            if val_pairs and (step % int(dpo_cfg.eval_every_steps) == 0 or step == total_steps):
                if implicit_adapter_ref and ref_model is None and any(
                    p.ref_chosen_logp is None or p.ref_rejected_logp is None for p in val_pairs
                ):
                    from fit.posttrain.qlora import set_adapters_enabled

                    set_adapters_enabled(policy_model, False)
                    try:
                        _precompute_reference_scores(
                            policy_model,
                            val_pairs,
                            batch_size=int(dpo_cfg.batch_size),
                            pad_id=pad_id,
                            device=policy_loaded.device,
                            average_log_prob=bool(dpo_cfg.average_log_prob),
                            sequential=bool(dpo_cfg.sequential_pairs),
                        )
                    finally:
                        set_adapters_enabled(policy_model, True)
                last_val_metrics = evaluate_dpo_validation(
                    policy_model,
                    ref_model,
                    val_pairs,
                    batch_size=int(dpo_cfg.batch_size),
                    pad_id=pad_id,
                    device=policy_loaded.device,
                    beta=float(dpo_cfg.beta),
                    label_smoothing=float(dpo_cfg.label_smoothing),
                    average_log_prob=bool(dpo_cfg.average_log_prob),
                    control_file=control_file,
                    sequential=bool(dpo_cfg.sequential_pairs),
                )
                policy_model.train()
                for k, v in last_val_metrics.items():
                    scalars[k] = float(v)

            tele_ctx.storage.log_scalars_batch(
                run_id=run_id,
                step=step,
                tokens_seen=tokens_seen,
                wall_time_s=wall_s,
                metrics=scalars,
            )

            entry = {
                "step": step,
                "dpo_loss": round(loss_acc, 6),
                "chosen_reward": round(c_rew_acc, 6),
                "rejected_reward": round(r_rew_acc, 6),
                "reward_margin": round(margin, 6),
                "reward_accuracy": round(acc_acc, 4),
                "val_dpo_loss": last_val_metrics.get("val_dpo_loss"),
                "val_reward_margin": last_val_metrics.get("val_reward_margin"),
                "val_reward_accuracy": last_val_metrics.get("val_reward_accuracy"),
                "lr": cur_lr,
                "grad_norm": round(grad_norm, 5),
                "tokens_seen": tokens_seen,
                "wall_time_s": round(wall_s, 3),
            }
            history.append(entry)

            _emit(
                tracker.update(
                    float(step),
                    total=float(total_steps),
                    message=(
                        f"DPO step {step}/{total_steps} | loss {loss_acc:.4f} | "
                        f"margin {margin:+.4f} | acc {acc_acc * 100:.1f}%"
                    ),
                    details={
                        "run_id": run_id,
                        "stage": "dpo",
                        "step": step,
                        "total_steps": total_steps,
                        "loss": _finite_float(loss_acc, digits=5),
                        "dpo_loss": _finite_float(loss_acc, digits=5),
                        "reward_margin": _finite_float(margin, digits=5),
                        "reward_accuracy": _finite_float(acc_acc, digits=4),
                        "val_dpo_loss": _finite_float(
                            last_val_metrics.get("val_dpo_loss"), digits=5
                        ),
                        "tok_per_s": _finite_float(tokens_seen / max(wall_s, 1e-6), digits=1),
                        "lr": _finite_float(cur_lr, digits=8),
                    },
                    force=(step == 1 or step == total_steps),
                )
            )

            if step < total_steps and step % int(dpo_cfg.save_every_steps) == 0:
                last_checkpoint = save_branched_checkpoint(
                    project_dir=proj,
                    model=policy_model,
                    cfg=policy_loaded.config,
                    run_id=run_id,
                    stage="dpo",
                    step=step,
                    tokens_seen=tokens_seen,
                    parent_checkpoint_id=policy_loaded.checkpoint_id,
                    parent_checkpoint_dir=policy_loaded.checkpoint_dir,
                    tokenizer_path=policy_loaded.tokenizer_path,
                    reference_checkpoint_id=ref_ckpt_id,
                    reference_checkpoint_path=str(ref_ckpt_dir),
                    template=template,
                    hyperparams=dpo_cfg.model_dump(mode="json"),
                    metrics={
                        "dpo_loss": loss_acc,
                        "reward_margin": margin,
                        "reward_accuracy": acc_acc,
                        **last_val_metrics,
                    },
                    dataset_path=str(train_path),
                    validation_path=str(val_path) if val_path else None,
                    store=tele_ctx.storage,
                    is_milestone=False,
                    wall_time_s=wall_s,
                    adapter_only=use_adapter,
                    adapter_config=lora_cfg_dict,
                    hf_arch=policy_model.hf_overrides or None,
                    extra_meta={"adapter_stats": adapter_stats} if adapter_stats else None,
                )

        ref_frozen_verified = True
        if ref_model is not None:
            ref_checksum_after = float(
                sum(float(p.detach().float().abs().sum().item()) for p in ref_model.parameters())
            )
            ref_frozen_verified = math.isclose(
                ref_checksum_before, ref_checksum_after, rel_tol=0.0, abs_tol=1e-6
            )

        if step > 0:
            _emit(
                tracker.start_phase(
                    "checkpoint",
                    "Saving Branched DPO Checkpoint",
                    step_index=3,
                    indeterminate=True,
                    message=f"Writing branched DPO checkpoint at step {step}…",
                )
            )
            save_adapter_only = use_adapter and not bool(dpo_cfg.merge_on_save)
            if use_adapter and bool(dpo_cfg.merge_on_save):
                from fit.posttrain.qlora import merge_lora_weights

                merge_lora_weights(policy_model)
            wall_s = time.perf_counter() - start_mono
            final_metrics = {
                "dpo_loss": history[-1]["dpo_loss"] if history else 0.0,
                "reward_margin": history[-1]["reward_margin"] if history else 0.0,
                "reward_accuracy": history[-1]["reward_accuracy"] if history else 0.0,
                **last_val_metrics,
            }
            last_checkpoint = save_branched_checkpoint(
                project_dir=proj,
                model=policy_model,
                cfg=policy_loaded.config,
                run_id=run_id,
                stage="dpo",
                step=step,
                tokens_seen=tokens_seen,
                parent_checkpoint_id=policy_loaded.checkpoint_id,
                parent_checkpoint_dir=policy_loaded.checkpoint_dir,
                tokenizer_path=policy_loaded.tokenizer_path,
                reference_checkpoint_id=ref_ckpt_id,
                reference_checkpoint_path=str(ref_ckpt_dir),
                template=template,
                hyperparams=dpo_cfg.model_dump(mode="json"),
                metrics=final_metrics,
                dataset_path=str(train_path),
                validation_path=str(val_path) if val_path else None,
                store=tele_ctx.storage,
                is_milestone=(final_status == "completed"),
                wall_time_s=wall_s,
                adapter_only=save_adapter_only,
                adapter_config=lora_cfg_dict if save_adapter_only else None,
                hf_arch=policy_model.hf_overrides or None,
                extra_meta={"adapter_stats": adapter_stats} if adapter_stats else None,
            )

        finished_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tele_ctx.storage.update_run_status(run_id, final_status, pid=None, finished_at=finished_iso)

        if final_status == "completed":
            _emit(
                tracker.complete(
                    f"Completed DPO ({step} steps, final loss {history[-1]['dpo_loss']:.4f}, "
                    f"margin {history[-1]['reward_margin']:+.4f})",
                    details={
                        "run_id": run_id,
                        "checkpoint_id": last_checkpoint.id if last_checkpoint else None,
                    },
                )
            )

        return {
            "status": final_status,
            "stage": "dpo",
            "run_id": run_id,
            "run_name": run_name,
            "device": str(policy_loaded.device),
            "dtype": str(policy_loaded.compute_dtype),
            "parent_checkpoint_id": policy_loaded.checkpoint_id,
            "parent_checkpoint_path": str(policy_loaded.checkpoint_dir),
            "reference_checkpoint_id": ref_ckpt_id,
            "reference_checkpoint_path": str(ref_ckpt_dir),
            "reference_frozen_verified": ref_frozen_verified,
            "checkpoint": last_checkpoint.to_dict() if last_checkpoint else None,
            "steps_completed": step,
            "total_steps": total_steps,
            "tokens_seen": tokens_seen,
            "train_pairs": len(train_pairs),
            "skipped_train_pairs": skipped_train,
            "val_pairs": len(val_pairs),
            "skipped_val_pairs": skipped_val,
            "separation": separation_report,
            "initial_loss": history[0]["dpo_loss"] if history else None,
            "final_loss": history[-1]["dpo_loss"] if history else None,
            "final_reward_margin": history[-1]["reward_margin"] if history else None,
            "final_reward_accuracy": history[-1]["reward_accuracy"] if history else None,
            "val_metrics": last_val_metrics,
            "history": history,
            "vocab_resized": False,
        }
    except Exception:
        tele_ctx.storage.update_run_status(
            run_id,
            "failed",
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        raise
    finally:
        tele_ctx.storage.close()


__all__ = [
    "DPOConfig",
    "compute_sequence_logps",
    "dpo_loss_fn",
    "evaluate_dpo_validation",
    "run_dpo",
]
