"""Tier 3 Flight Recorder ring buffer, spike/NaN forensics, and eager step replay."""

from __future__ import annotations

import json
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from fit.data.packer import (
    compute_document_ids,
    compute_document_ids_from_index,
    open_shard_memmap,
    read_shard_index,
)
from fit.telemetry.storage import TelemetryStorage


@dataclass(slots=True)
class RecordedBatchStep:
    step: int
    tokens_seen: int
    loss: float
    batch_manifest: list[dict[str, Any]]
    layer_grad_norms: list[float]


def _append_incident_event(events_path: Path | None, run_id: str, payload: dict[str, Any]) -> None:
    if events_path is None:
        return
    events_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "channel": "incidents",
        "run_id": run_id,
        "ts": time.time(),
        "payload": payload,
    }
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        )


class FlightRecorder:
    """In-memory ring buffer tracking batch coordinates, RNG state, and spike/NaN triggers."""

    def __init__(
        self,
        *,
        max_steps: int = 50,
        spike_sigma_threshold: float = 3.0,
        max_consecutive_nans: int = 3,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.spike_sigma_threshold = float(spike_sigma_threshold)
        self.max_consecutive_nans = max(1, int(max_consecutive_nans))
        self.buffer: deque[RecordedBatchStep] = deque(maxlen=self.max_steps)

        self._ema_alpha = 0.10
        self._ema_loss: float | None = None
        self._ema_var: float = 0.0
        self._finite_count: int = 0
        self.consecutive_nans: int = 0
        self._layer_norm_ema: list[float] | None = None

    def check_and_update(
        self,
        loss: float,
        layer_grad_norms: list[float] | None = None,
    ) -> tuple[str | None, float | None, float | None]:
        """Return `(kind, ema_loss, z_score)` if anomaly detected, else `(None, ema, z)`."""
        if not math.isfinite(loss):
            self.consecutive_nans += 1
            return "nan_or_inf", self._ema_loss, None

        self.consecutive_nans = 0
        if self._ema_loss is None:
            self._ema_loss = loss
            self._ema_var = 0.0
            self._finite_count = 1
            if layer_grad_norms:
                self._layer_norm_ema = [float(v) for v in layer_grad_norms]
            return None, self._ema_loss, 0.0

        diff = loss - self._ema_loss
        std = math.sqrt(max(self._ema_var, 1e-8))
        z_score = diff / std if self._finite_count >= 8 else 0.0

        if self._finite_count >= 8 and z_score > self.spike_sigma_threshold:
            # Do not pollute EMA statistics with extreme spike values
            return "loss_spike", self._ema_loss, z_score

        self._finite_count += 1
        self._ema_loss = self._ema_loss + self._ema_alpha * diff
        self._ema_var = (1.0 - self._ema_alpha) * (self._ema_var + self._ema_alpha * diff * diff)
        if layer_grad_norms:
            if self._layer_norm_ema is None or len(self._layer_norm_ema) != len(layer_grad_norms):
                self._layer_norm_ema = [float(v) for v in layer_grad_norms]
            else:
                self._layer_norm_ema = [
                    0.9 * prev + 0.1 * float(cur)
                    for prev, cur in zip(self._layer_norm_ema, layer_grad_norms, strict=True)
                ]
        return None, self._ema_loss, z_score

    def record_step(
        self,
        *,
        step: int,
        tokens_seen: int,
        loss: float,
        batch_manifest: list[dict[str, Any]],
        layer_grad_norms: list[float] | None = None,
    ) -> None:
        self.buffer.append(
            RecordedBatchStep(
                step=int(step),
                tokens_seen=int(tokens_seen),
                loss=float(loss) if math.isfinite(loss) else float("nan"),
                batch_manifest=list(batch_manifest),
                layer_grad_norms=list(layer_grad_norms or []),
            )
        )

    def compute_layer_anomalies(self, layer_grad_norms: list[float]) -> dict[str, Any]:
        baseline = self._layer_norm_ema or [0.0] * len(layer_grad_norms)
        per_layer: list[dict[str, float]] = []
        for idx, cur in enumerate(layer_grad_norms):
            base = baseline[idx] if idx < len(baseline) else 0.0
            ratio = float(cur) / max(float(base), 1e-12) if math.isfinite(cur) else float("inf")
            per_layer.append(
                {
                    "layer_idx": idx,
                    "grad_norm": float(cur) if math.isfinite(cur) else -1.0,
                    "baseline_grad_norm": float(base),
                    "ratio": float(ratio) if math.isfinite(ratio) else 999.0,
                }
            )
        return {"layers": per_layer}

    @torch.no_grad()
    def capture_incident(
        self,
        *,
        storage: TelemetryStorage,
        run_id: str,
        step: int,
        tokens_seen: int,
        kind: str,
        severity: str,
        loss_value: float,
        ema_loss: float | None,
        z_score: float | None,
        model: nn.Module,
        tokenizer: Tokenizer,
        micro_batches: list[dict[str, Any]],
        layer_grad_norms: list[float],
        action_taken: str,
        events_path: Path | None = None,
        profiler_trace_path: str | None = None,
    ) -> dict[str, Any]:
        """Decode offending micro-batch docs with per-token loss scores and persist to SQLite."""
        was_training = model.training
        model.eval()
        decoded_docs: list[dict[str, Any]] = []
        batch_manifest: list[dict[str, Any]] = []

        try:
            for mb in micro_batches:
                input_ids: torch.Tensor = mb["input_ids"]
                targets: torch.Tensor = mb["targets"]
                doc_ids: torch.Tensor | None = mb.get("doc_ids")
                coords: list[dict[str, Any]] = mb.get("coords", [])
                batch_manifest.extend(coords)

                out = model(
                    input_ids,
                    targets=targets,
                    doc_ids=doc_ids,
                    compute_loss=True,
                    return_per_token_loss=True,
                    force_eager=True,
                )
                pt_losses = (
                    out.per_token_loss.detach().cpu().float().numpy()
                    if out.per_token_loss is not None
                    else np.zeros(targets.shape, dtype=np.float32)
                )
                tgt_np = targets.detach().cpu().numpy()

                for row_idx in range(tgt_np.shape[0]):
                    coord = coords[row_idx] if row_idx < len(coords) else {}
                    row_tgts = tgt_np[row_idx]
                    row_losses = pt_losses[row_idx]
                    docs_meta = coord.get("docs") or []

                    if docs_meta:
                        for span in docs_meta:
                            start = max(0, int(span["start"]))
                            length = max(0, int(span["length"]))
                            # Shift by 1 because targets align with positions 1..seq_len-1
                            t_start = max(0, start - 1)
                            t_end = min(len(row_tgts), start + length - 1)
                            span_ids = [
                                int(tid) for tid in row_tgts[t_start:t_end] if int(tid) >= 0
                            ]
                            span_losses = [
                                float(lv) if math.isfinite(float(lv)) else 999.0
                                for tid, lv in zip(
                                    row_tgts[t_start:t_end], row_losses[t_start:t_end], strict=True
                                )
                                if int(tid) >= 0
                            ]
                            tok_pieces = [
                                {
                                    "token_id": tid,
                                    "text": tokenizer.decode([tid], skip_special_tokens=False),
                                    "loss": round(lv, 5),
                                }
                                for tid, lv in zip(span_ids[:256], span_losses[:256], strict=True)
                            ]
                            decoded_docs.append(
                                {
                                    "shard": coord.get("shard"),
                                    "seq_idx": coord.get("seq_idx"),
                                    "doc_id": span.get("doc_id"),
                                    "source": span.get("source"),
                                    "lang": span.get("lang"),
                                    "start": start,
                                    "length": length,
                                    "doc_token_offset": span.get("doc_token_offset", 0),
                                    "mean_loss": round(
                                        float(np.mean(span_losses)) if span_losses else 0.0, 5
                                    ),
                                    "max_loss": round(
                                        float(np.max(span_losses)) if span_losses else 0.0, 5
                                    ),
                                    "decoded_text": tokenizer.decode(
                                        span_ids[:512], skip_special_tokens=False
                                    ),
                                    "tokens": tok_pieces,
                                }
                            )
                    else:
                        valid_pairs = [
                            (int(tid), float(lv) if math.isfinite(float(lv)) else 999.0)
                            for tid, lv in zip(row_tgts, row_losses, strict=True)
                            if int(tid) >= 0
                        ]
                        span_ids = [p[0] for p in valid_pairs]
                        span_losses = [p[1] for p in valid_pairs]
                        tok_pieces = [
                            {
                                "token_id": tid,
                                "text": tokenizer.decode([tid], skip_special_tokens=False),
                                "loss": round(lv, 5),
                            }
                            for tid, lv in zip(span_ids[:256], span_losses[:256], strict=True)
                        ]
                        decoded_docs.append(
                            {
                                "shard": coord.get("shard"),
                                "seq_idx": coord.get("seq_idx"),
                                "doc_id": f"seq_{coord.get('seq_idx', row_idx)}",
                                "source": "packed",
                                "lang": "unknown",
                                "mean_loss": round(
                                    float(np.mean(span_losses)) if span_losses else 0.0, 5
                                ),
                                "max_loss": round(
                                    float(np.max(span_losses)) if span_losses else 0.0, 5
                                ),
                                "decoded_text": tokenizer.decode(
                                    span_ids[:512], skip_special_tokens=False
                                ),
                                "tokens": tok_pieces,
                            }
                        )
        finally:
            if was_training:
                model.train()

        incident_id = f"inc_{step}_{uuid.uuid4().hex[:8]}"
        layer_anomalies = self.compute_layer_anomalies(layer_grad_norms)
        manifest_obj = {"batches": batch_manifest, "recent_steps": [r.step for r in self.buffer]}

        storage.record_incident(
            incident_id=incident_id,
            run_id=run_id,
            step=int(step),
            tokens_seen=int(tokens_seen),
            kind=kind,
            severity=severity,
            loss_value=loss_value if math.isfinite(loss_value) else None,
            ema_loss=ema_loss,
            z_score=z_score,
            batch_manifest=manifest_obj,
            decoded_docs=decoded_docs,
            layer_anomalies=layer_anomalies,
            profiler_trace_path=profiler_trace_path,
            action_taken=action_taken,
        )
        payload = {
            "id": incident_id,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "kind": kind,
            "severity": severity,
            "loss_value": loss_value if math.isfinite(loss_value) else None,
            "ema_loss": ema_loss,
            "z_score": z_score,
            "action_taken": action_taken,
            "num_decoded_docs": len(decoded_docs),
        }
        _append_incident_event(events_path, run_id, payload)
        return {**payload, "decoded_docs": decoded_docs, "layer_anomalies": layer_anomalies}


def replay_incident_eager(
    incident: dict[str, Any],
    model: nn.Module,
    pack_dir: Path,
    device: torch.device,
    *,
    bos_id: int = 0,
    eos_id: int = 1,
    pad_id: int = 2,
) -> dict[str, Any]:
    """Replay the offending batch from an incident in pure eager mode vs active dispatch."""
    manifest_raw = incident.get("batch_manifest_json")
    manifest = json.loads(manifest_raw) if isinstance(manifest_raw, str) else (manifest_raw or {})
    batches = manifest.get("batches", [])
    if not batches:
        raise ValueError("Incident contains no batch coordinates to replay")

    coord = batches[0]
    shard_name = coord.get("shard", "shard_0000.bin")
    seq_idx = int(coord.get("seq_idx", 0))
    seq_len = int(model.cfg.data.packing.seq_len)
    dtype_name = str(model.cfg.data.packing.dtype)

    shard_path = pack_dir / shard_name
    arr = np.asarray(open_shard_memmap(shard_path, seq_len=seq_len, dtype=dtype_name))
    if seq_idx >= arr.shape[0]:
        raise IndexError(f"Sequence index {seq_idx} out of range for {shard_name} ({arr.shape[0]})")

    row = arr[seq_idx].astype(np.int64)
    idx_path = shard_path.with_suffix(".idx")
    if idx_path.exists():
        _, recs, _ = read_shard_index(idx_path)
        doc_row = np.asarray(
            compute_document_ids_from_index(recs[seq_idx], seq_len), dtype=np.int64
        )
    else:
        doc_row = np.asarray(
            compute_document_ids(row, bos_id=bos_id, pad_id=pad_id, eos_id=eos_id),
            dtype=np.int64,
        )

    input_ids = torch.from_numpy(row[:-1]).unsqueeze(0).to(device=device, dtype=torch.long)
    targets = torch.from_numpy(row[1:]).unsqueeze(0).to(device=device, dtype=torch.long)
    in_docs = torch.from_numpy(doc_row[:-1]).unsqueeze(0).to(device=device, dtype=torch.long)
    tgt_docs = torch.from_numpy(doc_row[1:]).unsqueeze(0).to(device=device, dtype=torch.long)
    valid = (tgt_docs >= 0) & (in_docs == tgt_docs) & (targets != pad_id)
    masked_targets = torch.where(valid, targets, torch.full_like(targets, -100))

    was_training = model.training
    model.eval()
    try:
        model.zero_grad(set_to_none=True)
        out_eager = model(
            input_ids,
            targets=masked_targets,
            doc_ids=in_docs,
            compute_loss=True,
            return_per_token_loss=True,
            force_eager=True,
        )
        assert out_eager.loss is not None
        out_eager.loss.backward()
        g_eager = torch.cat(
            [p.grad.detach().float().reshape(-1) for p in model.parameters() if p.grad is not None]
        )

        model.zero_grad(set_to_none=True)
        out_disp = model(
            input_ids,
            targets=masked_targets,
            doc_ids=in_docs,
            compute_loss=True,
            force_eager=False,
        )
        assert out_disp.loss is not None
        out_disp.loss.backward()
        g_disp = torch.cat(
            [p.grad.detach().float().reshape(-1) for p in model.parameters() if p.grad is not None]
        )
        model.zero_grad(set_to_none=True)
    finally:
        if was_training:
            model.train()

    cos = (
        float(F.cosine_similarity(g_eager.unsqueeze(0), g_disp.unsqueeze(0)).item())
        if g_eager.numel() > 0 and g_eager.norm().item() > 1e-12 and g_disp.norm().item() > 1e-12
        else 1.0
    )
    eager_loss = float(out_eager.loss.item())
    disp_loss = float(out_disp.loss.item())
    return {
        "incident_id": incident.get("id"),
        "shard": shard_name,
        "seq_idx": seq_idx,
        "eager_loss": eager_loss if math.isfinite(eager_loss) else None,
        "dispatch_loss": disp_loss if math.isfinite(disp_loss) else None,
        "loss_delta": (
            abs(eager_loss - disp_loss)
            if math.isfinite(eager_loss) and math.isfinite(disp_loss)
            else None
        ),
        "grad_cosine_sim": cos if math.isfinite(cos) else None,
        "finite": math.isfinite(eager_loss) and math.isfinite(disp_loss),
    }


__all__ = ["FlightRecorder", "RecordedBatchStep", "replay_incident_eager"]
