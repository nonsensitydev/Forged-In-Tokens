"""30-second Pre-Flight Hardware Prober: parity verification, VRAM Pareto sweep, and MFU/ETA."""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from fit.config.schema import FitConfig
from fit.core import hardware
from fit.core.progress import ProgressCallback, ProgressTracker
from fit.modeling.calculator import estimate_flops_per_token, estimate_vram
from fit.modeling.kernels import KernelDispatch, check_kernel_parity
from fit.modeling.transformer import DecoderOnlyLM


def _peak_tflops_reference(device: torch.device, compute_dtype: str) -> float:
    if device.type == "cpu":
        return 0.5
    probe = hardware.probe(str(device), live=False)
    name = str(probe.get("name", ""))
    # Nominal dense tensor-core BF16 / FP32 peak TFLOPS for supported targets
    if "5060 Ti" in name:
        return 189.6 if compute_dtype == "bfloat16" else 23.7
    if "5060" in name:
        return 153.6 if compute_dtype == "bfloat16" else 19.2
    roofline = probe.get("roofline")
    if isinstance(roofline, dict) and roofline.get("fp32_tflops"):
        fp32 = float(roofline["fp32_tflops"])
        return fp32 * (8.0 if compute_dtype == "bfloat16" else 1.0)
    return 100.0 if compute_dtype == "bfloat16" else 20.0


def _candidate_micro_batches(config: FitConfig, explicit: list[int] | None) -> list[int]:
    seq_len = int(config.data.packing.seq_len)
    target_seqs = max(1, int(config.optimizer.batch.target_tokens_per_step) // seq_len)
    if explicit:
        return sorted(
            {max(1, int(m)) for m in explicit if target_seqs % max(1, int(m)) == 0 or int(m) == 1}
        )
    candidates = [m for m in (1, 2, 4, 8) if m <= target_seqs and target_seqs % m == 0]
    if 1 not in candidates:
        candidates.insert(0, 1)
    return candidates


def run_preflight_probe(
    config: FitConfig | Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    candidate_micro_batches: list[int] | None = None,
    grad_ckpt_modes: list[str] | None = None,
    gpu_vram_gb: float | None = None,
    steps_per_point: int = 2,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run kernel-vs-eager parity and sweep `(micro_batch_size x grad_checkpointing)` for Pareto frontier."""
    cfg = config if isinstance(config, FitConfig) else FitConfig.model_validate(dict(config))
    device = torch.device(cfg.experiment.device)

    tracker = ProgressTracker(
        step_total=2,
        stage_weights={"parity": (0.0, 20.0), "sweep": (20.0, 100.0)},
        eta_scope="job",
    )

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "parity",
            "Stage 1: Kernel Numerical Parity",
            step_index=1,
            total=1,
            unit="checks",
            message=f"Probing {cfg.experiment.device} and verifying Kernel-vs-Eager parity…",
            indeterminate=True,
        )
    )

    hw_info = hardware.probe(cfg.experiment.device, live=True)
    if device.type == "cuda" and not hw_info.get("available"):
        raise RuntimeError(
            f"Configured device {cfg.experiment.device!r} is unavailable: {hw_info.get('error', 'unknown')}"
        )

    if gpu_vram_gb is None:
        total_bytes = hw_info.get("total_bytes")
        gpu_vram_gb = float(total_bytes) / (1024**3) if total_bytes else 16.0
    safety_limit_gb = round(gpu_vram_gb * 0.88, 3)

    parity = check_kernel_parity(cfg, device)

    seq_len = int(cfg.data.packing.seq_len)
    vocab_size = int(cfg.data.tokenizer.vocab_size)
    total_tokens = int(cfg.optimizer.schedule.total_tokens)
    flops_info = estimate_flops_per_token(cfg)
    exact_flops_per_tok = float(flops_info["exact_flops_per_tok"])
    peak_tflops = _peak_tflops_reference(device, cfg.precision_and_kernels.compute_dtype)

    mbs_list = _candidate_micro_batches(cfg, candidate_micro_batches)
    ckpt_list = list(grad_ckpt_modes or ["none", "selective", "full"])
    total_pts = max(1, len(ckpt_list) * len(mbs_list))

    _emit(
        tracker.start_phase(
            "sweep",
            "Stage 2: VRAM & Throughput Pareto Sweep",
            step_index=2,
            total=total_pts,
            unit="configs",
            message=f"Sweeping {total_pts} (micro_batch x grad_checkpointing) configuration(s)…",
        )
    )

    sweep: list[dict[str, Any]] = []
    pt_idx = 0
    # Measure memory & throughput for each candidate point
    for ckpt_mode in ckpt_list:
        for mbs in mbs_list:
            pt_idx += 1
            _emit(
                tracker.update(
                    pt_idx - 1,
                    total_pts,
                    unit="configs",
                    message=(
                        f"Benchmarking point {pt_idx}/{total_pts}: "
                        f"micro_batch={mbs}, grad_checkpointing={ckpt_mode}…"
                    ),
                    details={"micro_batch_size": mbs, "grad_checkpointing": ckpt_mode},
                    force=True,
                )
            )
            cand_dict = cfg.model_dump(mode="python")
            cand_dict["precision_and_kernels"]["grad_checkpointing"] = ckpt_mode
            cand_dict["optimizer"]["batch"]["micro_batch_size"] = mbs
            cand_cfg = FitConfig.model_validate(cand_dict)

            est_vram = estimate_vram(cand_cfg, micro_batch_size=mbs, gpu_vram_gb=gpu_vram_gb)

            # Skip allocating huge models in physical RAM if theoretical weights+grads+opt alone > physical ceiling
            if device.type == "cuda" and est_vram["total_gb"] > gpu_vram_gb * 1.35:
                sweep.append(
                    {
                        "micro_batch_size": mbs,
                        "grad_checkpointing": ckpt_mode,
                        "oom": True,
                        "peak_vram_gb": est_vram["total_gb"],
                        "estimated_vram_gb": est_vram["total_gb"],
                        "tok_per_s": 0.0,
                        "mfu_pct": 0.0,
                        "step_time_ms": 0.0,
                        "eta_hours": None,
                        "fits_safety": False,
                        "reason": "Skipped: estimated memory exceeds physical GPU VRAM",
                    }
                )
                _emit(
                    tracker.update(
                        pt_idx,
                        total_pts,
                        unit="configs",
                        message=f"Point {pt_idx}/{total_pts}: mbs={mbs}, ckpt={ckpt_mode} → Skipped (exceeds VRAM)",
                        details={
                            "micro_batch_size": mbs,
                            "grad_checkpointing": ckpt_mode,
                            "oom": True,
                        },
                        force=True,
                    )
                )
                continue

            model: DecoderOnlyLM | None = None
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

                dispatch = KernelDispatch.from_config(cand_cfg, device)
                model = DecoderOnlyLM(cand_cfg, kernel_dispatch=dispatch)
                dispatch.apply_to_model(model)
                model.train()

                x = torch.randint(0, vocab_size, (mbs, seq_len), device=device, dtype=torch.long)
                y = torch.randint(0, vocab_size, (mbs, seq_len), device=device, dtype=torch.long)

                # Warmup 1 step
                model.zero_grad(set_to_none=True)
                out_w = model(x, targets=y)
                assert out_w.loss is not None
                out_w.loss.backward()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)

                # Timed steps
                t0 = time.perf_counter()
                for _ in range(max(1, steps_per_point)):
                    model.zero_grad(set_to_none=True)
                    out = model(x, targets=y)
                    assert out.loss is not None
                    out.loss.backward()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = max(time.perf_counter() - t0, 1e-6)

                tokens_processed = mbs * seq_len * max(1, steps_per_point)
                tok_per_s = tokens_processed / elapsed
                step_time_ms = (elapsed / max(1, steps_per_point)) * 1000.0
                achieved_tflops = (tok_per_s * exact_flops_per_tok) / 1e12
                mfu_pct = min(100.0, (achieved_tflops / max(peak_tflops, 1e-6)) * 100.0)
                eta_hours = (total_tokens / max(tok_per_s, 1e-3)) / 3600.0

                if device.type == "cuda":
                    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                else:
                    peak_vram_gb = float(est_vram["total_gb"])

                sweep.append(
                    {
                        "micro_batch_size": mbs,
                        "grad_checkpointing": ckpt_mode,
                        "oom": False,
                        "peak_vram_gb": round(peak_vram_gb, 4),
                        "estimated_vram_gb": est_vram["total_gb"],
                        "tok_per_s": round(tok_per_s, 2),
                        "mfu_pct": round(mfu_pct, 3),
                        "step_time_ms": round(step_time_ms, 2),
                        "eta_hours": round(eta_hours, 4),
                        "fits_safety": peak_vram_gb <= safety_limit_gb,
                        "reason": "ok",
                    }
                )
                _emit(
                    tracker.update(
                        pt_idx,
                        total_pts,
                        unit="configs",
                        message=(
                            f"Point {pt_idx}/{total_pts}: mbs={mbs}, ckpt={ckpt_mode} → "
                            f"{tok_per_s:,.1f} tok/s, {peak_vram_gb:.2f} GB VRAM"
                        ),
                        details={
                            "micro_batch_size": mbs,
                            "grad_checkpointing": ckpt_mode,
                            "tok_per_s": round(tok_per_s, 2),
                            "peak_vram_gb": round(peak_vram_gb, 4),
                        },
                        force=True,
                    )
                )
            except torch.cuda.OutOfMemoryError:
                sweep.append(
                    {
                        "micro_batch_size": mbs,
                        "grad_checkpointing": ckpt_mode,
                        "oom": True,
                        "peak_vram_gb": gpu_vram_gb,
                        "estimated_vram_gb": est_vram["total_gb"],
                        "tok_per_s": 0.0,
                        "mfu_pct": 0.0,
                        "step_time_ms": 0.0,
                        "eta_hours": None,
                        "fits_safety": False,
                        "reason": "CUDA OutOfMemoryError",
                    }
                )
                _emit(
                    tracker.update(
                        pt_idx,
                        total_pts,
                        unit="configs",
                        message=f"Point {pt_idx}/{total_pts}: mbs={mbs}, ckpt={ckpt_mode} → CUDA OOM",
                        details={
                            "micro_batch_size": mbs,
                            "grad_checkpointing": ckpt_mode,
                            "oom": True,
                        },
                        force=True,
                    )
                )
            finally:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    safe_ok = [row for row in sweep if not row["oom"] and row["fits_safety"]]
    any_ok = [row for row in sweep if not row["oom"]]
    recommended: dict[str, Any] | None = None
    if safe_ok:
        recommended = max(safe_ok, key=lambda r: (r["tok_per_s"], -r["peak_vram_gb"]))
    elif any_ok:
        recommended = min(any_ok, key=lambda r: r["peak_vram_gb"])

    result = {
        "device": str(device),
        "pid": os.getpid(),
        "hardware": hw_info,
        "gpu_vram_gb": round(gpu_vram_gb, 3),
        "safety_limit_gb": safety_limit_gb,
        "peak_tflops_ref": peak_tflops,
        "exact_flops_per_tok": exact_flops_per_tok,
        "parity": parity,
        "sweep": sweep,
        "recommended": copy.deepcopy(recommended),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "preflight_probe.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    _emit(tracker.complete("Pre-Flight Hardware Probe completed"))
    return result


__all__ = ["run_preflight_probe"]
