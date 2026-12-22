"""Multi-split validation BPB, per-position loss, qualitative probes, and JSONL MC evals."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from fit.config.schema import FitConfig
from fit.core.progress import ProgressCallback, ProgressTracker
from fit.data.packer import (
    compute_document_ids,
    compute_document_ids_from_index,
    open_shard_memmap,
    read_shard_index,
)
from fit.telemetry.storage import TelemetryStorage


def _build_token_byte_lengths(tokenizer: Tokenizer, pad_id: int, bos_id: int) -> np.ndarray:
    vocab_size = int(tokenizer.get_vocab_size())
    lengths = np.zeros(vocab_size, dtype=np.int64)
    for tid in range(vocab_size):
        if tid in (pad_id, bos_id):
            lengths[tid] = 0
            continue
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        n_bytes = len(piece.encode("utf-8"))
        lengths[tid] = max(1, n_bytes)
    return lengths


def _resolve_special_ids(tokenizer: Tokenizer, config: FitConfig) -> tuple[int, int, int]:
    specials = config.data.tokenizer.special_tokens
    bos_id = tokenizer.token_to_id(specials[0]) if len(specials) > 0 else 0
    eos_id = tokenizer.token_to_id(specials[1]) if len(specials) > 1 else 1
    pad_id = tokenizer.token_to_id(specials[2]) if len(specials) > 2 else 2
    return (
        int(0 if bos_id is None else bos_id),
        int(1 if eos_id is None else eos_id),
        int(2 if pad_id is None else pad_id),
    )


def _load_val_sequences_and_doc_ids(
    val_bin: Path,
    seq_len: int,
    dtype_name: str,
    bos_id: int,
    eos_id: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(open_shard_memmap(val_bin, seq_len=seq_len, dtype=dtype_name))
    idx_path = val_bin.with_suffix(".idx")
    if idx_path.exists():
        _, seq_records, _ = read_shard_index(idx_path)
        doc_ids = np.stack(
            [
                np.asarray(compute_document_ids_from_index(rec, seq_len), dtype=np.int64)
                for rec in seq_records
            ],
            axis=0,
        )
    else:
        doc_ids = np.stack(
            [
                np.asarray(
                    compute_document_ids(row, bos_id=bos_id, pad_id=pad_id, eos_id=eos_id),
                    dtype=np.int64,
                )
                for row in arr
            ],
            axis=0,
        )
    return arr, doc_ids


@torch.no_grad()
def evaluate_val_splits(
    model: nn.Module,
    pack_dir: Path,
    tokenizer: Tokenizer,
    config: FitConfig,
    device: torch.device,
    *,
    step: int = 0,
    tokens_seen: int = 0,
    wall_time_s: float = 0.0,
    storage: TelemetryStorage | None = None,
    run_id: str | None = None,
    max_batches_per_split: int | None = None,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Evaluate per-split UTF-8 bits-per-byte (`val_bpb/*`) and per-position loss curves."""
    seq_len = int(config.data.packing.seq_len)
    dtype_name = str(config.data.packing.dtype)
    bos_id, eos_id, pad_id = _resolve_special_ids(tokenizer, config)
    token_bytes_lut = _build_token_byte_lengths(tokenizer, pad_id=pad_id, bos_id=bos_id)
    splits = list(config.telemetry_and_watchdog.eval_val_splits)

    was_training = model.training
    model.eval()
    split_results: dict[str, dict[str, Any]] = {}
    overall_nats = 0.0
    overall_bytes = 0
    overall_pos_sum = np.zeros(max(seq_len - 1, 1), dtype=np.float64)
    overall_pos_cnt = np.zeros(max(seq_len - 1, 1), dtype=np.int64)

    try:
        for split in splits:
            val_bin = pack_dir / f"val_{split}.bin"
            if not val_bin.exists():
                continue
            arr, doc_ids_arr = _load_val_sequences_and_doc_ids(
                val_bin,
                seq_len=seq_len,
                dtype_name=dtype_name,
                bos_id=bos_id,
                eos_id=eos_id,
                pad_id=pad_id,
            )
            num_seqs = int(arr.shape[0])
            split_nats = 0.0
            split_bytes = 0
            pos_sum = np.zeros(max(seq_len - 1, 1), dtype=np.float64)
            pos_cnt = np.zeros(max(seq_len - 1, 1), dtype=np.int64)

            for batch_idx, start in enumerate(range(0, num_seqs, max(1, batch_size))):
                if max_batches_per_split is not None and batch_idx >= max_batches_per_split:
                    break
                end = min(num_seqs, start + max(1, batch_size))
                batch_np = arr[start:end].astype(np.int64, copy=False)
                doc_np = doc_ids_arr[start:end]

                input_ids = torch.from_numpy(batch_np[:, :-1]).to(device=device, dtype=torch.long)
                targets = torch.from_numpy(batch_np[:, 1:]).to(device=device, dtype=torch.long)
                in_docs = torch.from_numpy(doc_np[:, :-1]).to(device=device, dtype=torch.long)
                tgt_docs = torch.from_numpy(doc_np[:, 1:]).to(device=device, dtype=torch.long)

                valid_mask = (tgt_docs >= 0) & (in_docs == tgt_docs) & (targets != pad_id)
                masked_targets = torch.where(valid_mask, targets, torch.full_like(targets, -100))

                out = model(
                    input_ids,
                    targets=masked_targets,
                    doc_ids=in_docs,
                    compute_loss=True,
                    return_per_token_loss=True,
                )
                assert out.per_token_loss is not None
                pt_loss = out.per_token_loss.detach().cpu().numpy()  # [B, S-1]
                valid_np = valid_mask.detach().cpu().numpy()
                tgt_np = batch_np[:, 1:]

                valid_losses = np.where(valid_np, pt_loss, 0.0)
                split_nats += float(valid_losses.sum())
                tok_bytes = np.where(valid_np, token_bytes_lut[tgt_np], 0)
                split_bytes += int(tok_bytes.sum())

                pos_sum += valid_losses.sum(axis=0)
                pos_cnt += valid_np.sum(axis=0)

            bpb = (split_nats / math.log(2.0)) / max(split_bytes, 1)
            pos_curve = np.divide(
                pos_sum,
                np.maximum(pos_cnt, 1),
                out=np.zeros_like(pos_sum),
                where=pos_cnt > 0,
            ).astype(np.float32)

            split_results[split] = {
                "val_bpb": float(bpb),
                "total_nats": float(split_nats),
                "total_bytes": int(split_bytes),
                "num_sequences": num_seqs,
                "pos_loss_curve": pos_curve,
            }
            overall_nats += split_nats
            overall_bytes += split_bytes
            overall_pos_sum += pos_sum
            overall_pos_cnt += pos_cnt
    finally:
        if was_training:
            model.train()

    overall_bpb = (overall_nats / math.log(2.0)) / max(overall_bytes, 1)
    overall_pos_curve = np.divide(
        overall_pos_sum,
        np.maximum(overall_pos_cnt, 1),
        out=np.zeros_like(overall_pos_sum),
        where=overall_pos_cnt > 0,
    ).astype(np.float32)

    scalars: dict[str, float] = {"val_bpb/overall": float(overall_bpb)}
    for split, info in split_results.items():
        scalars[f"val_bpb/{split}"] = float(info["val_bpb"])

    if storage is not None and run_id is not None and split_results:
        storage.log_scalars_batch(
            run_id=run_id,
            step=int(step),
            tokens_seen=int(tokens_seen),
            wall_time_s=float(wall_time_s),
            metrics=scalars,
        )
        storage.log_matrix_metric(
            run_id=run_id,
            step=int(step),
            key="pos_loss_curve",
            matrix=overall_pos_curve.reshape(1, -1),
        )
        for split, info in split_results.items():
            storage.log_matrix_metric(
                run_id=run_id,
                step=int(step),
                key=f"pos_loss_curve/{split}",
                matrix=info["pos_loss_curve"].reshape(1, -1),
            )

    return {
        "overall_bpb": float(overall_bpb),
        "scalars": scalars,
        "splits": {
            s: {k: v for k, v in info.items() if k != "pos_loss_curve"}
            for s, info in split_results.items()
        },
        "pos_loss_curve_len": int(overall_pos_curve.shape[0]),
    }


@torch.no_grad()
def evaluate_probe_prompts(
    model: nn.Module,
    tokenizer: Tokenizer,
    prompts: list[dict[str, Any]],
    *,
    step: int,
    device: torch.device,
    storage: TelemetryStorage | None = None,
    run_id: str | None = None,
    max_new_tokens: int = 48,
    seed: int = 1337,
    bos_id: int | None = None,
    eos_id: int | None = None,
) -> list[dict[str, Any]]:
    """Run greedy + temperature=0.7 generations for qualitative probe prompts with token logprobs."""
    if not prompts:
        return []
    was_training = model.training
    model.eval()
    results: list[dict[str, Any]] = []

    try:
        for prompt in prompts:
            pid = str(prompt["id"])
            lang = str(prompt.get("lang", "other"))
            text = str(prompt["text"])
            enc = tokenizer.encode(text, add_special_tokens=False)
            prompt_ids = list(enc.ids)
            if bos_id is not None and (not prompt_ids or prompt_ids[0] != bos_id):
                prompt_ids = [bos_id, *prompt_ids]
            if not prompt_ids:
                prompt_ids = [0]

            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            greedy_seq, greedy_stats = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_token_id=eos_id,
                return_token_probs=True,
                top_logprobs=5,
            )
            sampled_seq, sampled_stats = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.95,
                eos_token_id=eos_id,
                seed=seed,
                return_token_probs=True,
                top_logprobs=5,
            )
            n_in = len(prompt_ids)
            greedy_gen = greedy_seq[0, n_in:].tolist()
            sampled_gen = sampled_seq[0, n_in:].tolist()
            greedy_text = tokenizer.decode(greedy_gen, skip_special_tokens=True)
            sampled_text = tokenizer.decode(sampled_gen, skip_special_tokens=True)

            # Enrich token_logprobs with decoded token text
            for bucket in (greedy_stats, sampled_stats):
                for tok_entry in bucket:
                    tok_entry["token_text"] = tokenizer.decode(
                        [tok_entry["token_id"]], skip_special_tokens=False
                    )
                    for top_item in tok_entry["top_k"]:
                        top_item["token_text"] = tokenizer.decode(
                            [top_item["token_id"]], skip_special_tokens=False
                        )

            token_logprobs = {"greedy": greedy_stats, "sampled": sampled_stats}
            if storage is not None and run_id is not None:
                storage.log_eval_sample(
                    run_id=run_id,
                    step=int(step),
                    prompt_id=pid,
                    lang=lang,
                    prompt_text=text,
                    greedy_output=greedy_text,
                    sampled_output=sampled_text,
                    token_logprobs=token_logprobs,
                )

            results.append(
                {
                    "prompt_id": pid,
                    "lang": lang,
                    "prompt_text": text,
                    "greedy_output": greedy_text,
                    "sampled_output": sampled_text,
                    "token_logprobs": token_logprobs,
                }
            )
    finally:
        if was_training:
            model.train()

    return results


@torch.no_grad()
def evaluate_jsonl_mc_benchmark(
    model: nn.Module,
    tokenizer: Tokenizer,
    jsonl_path: Path,
    *,
    benchmark_name: str,
    step: int = 0,
    device: torch.device | None = None,
    storage: TelemetryStorage | None = None,
    run_id: str | None = None,
    bos_id: int | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Score JSONL multiple-choice log-likelihood accuracy across English/Thai/mixed items."""
    if device is None:
        device = torch.device("cpu")
    items: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    if not items:
        raise ValueError(f"Benchmark JSONL file {jsonl_path} contains no items")

    tracker = ProgressTracker(step_total=1, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "eval",
            f"Evaluating {benchmark_name}",
            step_index=1,
            total=len(items),
            unit="items",
            message=f"Scoring {benchmark_name}: 0 / {len(items)} items…",
        )
    )

    was_training = model.training
    model.eval()
    by_lang: dict[str, dict[str, int]] = {}
    item_details: list[dict[str, Any]] = []
    max_ctx = int(model.cfg.data.packing.seq_len)

    try:
        for idx, raw_item in enumerate(items):
            prompt = str(
                raw_item.get("prompt") or raw_item.get("question") or raw_item.get("context") or ""
            )
            choices = [str(c) for c in raw_item["choices"]]
            answer_idx = int(
                raw_item["answer_idx"]
                if "answer_idx" in raw_item
                else raw_item.get("label", raw_item.get("answer", 0))
            )
            lang = str(raw_item.get("lang", "other"))
            if not (0 <= answer_idx < len(choices)):
                raise ValueError(
                    f"Benchmark item {idx} answer_idx={answer_idx} out of range [0, {len(choices)})"
                )

            p_ids = list(tokenizer.encode(prompt, add_special_tokens=False).ids)
            if bos_id is not None and (not p_ids or p_ids[0] != bos_id):
                p_ids = [bos_id, *p_ids]

            raw_scores: list[float] = []
            norm_scores: list[float] = []

            for choice in choices:
                c_text = (
                    choice
                    if (not prompt or prompt.endswith((" ", "\n")) or choice.startswith(" "))
                    else f" {choice}"
                )
                c_ids = list(tokenizer.encode(c_text, add_special_tokens=False).ids)
                if not c_ids:
                    raw_scores.append(float("-inf"))
                    norm_scores.append(float("-inf"))
                    continue
                full_ids = (p_ids + c_ids)[-max_ctx:]
                choice_len = min(len(c_ids), len(full_ids) - 1)
                inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
                tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
                out = model(inp, compute_loss=False, return_logits=True)
                assert out.logits is not None
                log_probs = F.log_softmax(out.logits.float(), dim=-1)
                tok_lp = torch.gather(log_probs, -1, tgt.unsqueeze(-1)).squeeze(-1)[0]
                choice_lp = float(tok_lp[-choice_len:].sum().item())
                byte_len = max(1, len(c_text.encode("utf-8")))
                raw_scores.append(choice_lp)
                norm_scores.append(choice_lp / byte_len)

            pred_raw = int(np.argmax(raw_scores))
            pred_norm = int(np.argmax(norm_scores))

            bucket = by_lang.setdefault(lang, {"total": 0, "correct_raw": 0, "correct_norm": 0})
            bucket["total"] += 1
            bucket["correct_raw"] += int(pred_raw == answer_idx)
            bucket["correct_norm"] += int(pred_norm == answer_idx)
            item_details.append(
                {
                    "id": str(raw_item.get("id", idx)),
                    "lang": lang,
                    "answer_idx": answer_idx,
                    "pred_raw": pred_raw,
                    "pred_norm": pred_norm,
                    "raw_scores": raw_scores,
                    "norm_scores": norm_scores,
                }
            )
            _emit(
                tracker.update(
                    idx + 1,
                    len(items),
                    unit="items",
                    message=f"Scoring {benchmark_name}: item {idx + 1}/{len(items)} ({lang})",
                    details={"lang": lang, "item_index": idx + 1, "total_items": len(items)},
                    force=(idx == 0 or idx + 1 == len(items)),
                )
            )
    finally:
        if was_training:
            model.train()

    total_n = sum(b["total"] for b in by_lang.values())
    acc_raw = sum(b["correct_raw"] for b in by_lang.values()) / max(total_n, 1)
    acc_norm = sum(b["correct_norm"] for b in by_lang.values()) / max(total_n, 1)

    lang_summary: dict[str, dict[str, float]] = {}
    for lang, b in sorted(by_lang.items()):
        lang_summary[lang] = {
            "total": b["total"],
            "acc_raw": b["correct_raw"] / max(b["total"], 1),
            "acc_norm": b["correct_norm"] / max(b["total"], 1),
        }

    if storage is not None and run_id is not None:
        storage.log_eval_benchmark(
            run_id=run_id,
            step=int(step),
            benchmark_name=benchmark_name,
            lang="overall",
            metric_name="acc_raw",
            value=acc_raw,
            details={"total": total_n, "by_lang": lang_summary},
        )
        storage.log_eval_benchmark(
            run_id=run_id,
            step=int(step),
            benchmark_name=benchmark_name,
            lang="overall",
            metric_name="acc_norm",
            value=acc_norm,
            details={"total": total_n, "by_lang": lang_summary},
        )
        for lang, ls in lang_summary.items():
            storage.log_eval_benchmark(
                run_id=run_id,
                step=int(step),
                benchmark_name=benchmark_name,
                lang=lang,
                metric_name="acc_norm",
                value=ls["acc_norm"],
                details=ls,
            )

    _emit(tracker.complete(f"Evaluated {total_n} items for {benchmark_name}"))
    return {
        "benchmark_name": benchmark_name,
        "step": int(step),
        "total_items": total_n,
        "acc_raw": acc_raw,
        "acc_norm": acc_norm,
        "by_lang": lang_summary,
        "items": item_details,
    }


__all__ = [
    "evaluate_jsonl_mc_benchmark",
    "evaluate_probe_prompts",
    "evaluate_val_splits",
]
