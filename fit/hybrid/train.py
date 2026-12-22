"""Single-device, fixed-shape Thai pretraining and local WSD decay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from fit.config.composer import compose, dump_yaml
from fit.core.lineage import sha256
from fit.hybrid.prepare import atomic
from fit.hybrid.stream import Stream, lr_at
from fit.modeling.transformer import DecoderOnlyLM


def recipe_path():
    packaged = Path(__file__).with_name("thai470.yaml")
    return (
        packaged
        if packaged.is_file()
        else Path(__file__).resolve().parents[2] / "configs/thai470.yaml"
    )


def configuration(path):
    return compose("500m_dense", "th", yaml.safe_load(Path(path).read_text("utf8")))


def state_digest(model, optimizer):
    digest = hashlib.sha256()
    for p in model.parameters():
        for t in [p, *optimizer.state[p].values()]:
            digest.update(t.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def save(folder, model, opt, stream, step, signature, replayed, device):
    dst = folder / f"state-{step:08d}.pt"
    tmp = dst.with_suffix(".partial")
    data = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "cursor": stream.cursor(),
        "step": step,
        "signature": signature,
        "replayed": replayed,
        "rng": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if device.type == "xla":
        import torch_xla.core.xla_model as xm

        xm.save(data, str(tmp))
    else:
        torch.save(data, tmp)
    tmp.replace(dst)
    ref = {
        "file": dst.name,
        "sha256": sha256(dst),
        "step": step,
        "signature": signature,
        "cursor": stream.cursor(),
    }
    atomic(folder / "latest.json", ref)
    for old in sorted(folder.glob("state-????????.pt"))[:-2]:
        if old != dst:
            old.unlink()
    return ref


def restore(folder, model, opt, stream, signature, device):
    ref = json.loads((folder / "latest.json").read_text())
    file = folder / ref["file"]
    if ref["signature"] != signature or sha256(file) != ref["sha256"]:
        raise ValueError("Checkpoint checksum or experiment mismatch")
    data = torch.load(file, weights_only=True, mmap=True, map_location="cpu")
    if (
        data["signature"] != signature
        or data["step"] != ref["step"]
        or data["cursor"] != ref["cursor"]
    ):
        raise ValueError("Inconsistent checkpoint pointer")
    stream.restore(data["cursor"])
    model.load_state_dict(data["model"])
    opt.state.clear()
    opt.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["rng"].clone())
    if device.type == "cuda" and data["cuda"] is not None:
        torch.cuda.set_rng_state(data["cuda"].clone(), device)
    return data["step"], data["replayed"]


@torch.no_grad()
def xla_adamw(opt, n, rate, device):
    # Dynamic host inputs keep step and learning rate out of the compiled constants.
    r, c1, c2 = (
        torch.tensor([rate, 1.0 - 0.9**n, 1.0 - 0.95**n], dtype=torch.float32).to(device).unbind()
    )
    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state[p]
            if not state:
                state.update(
                    step=torch.zeros((), device=device),
                    exp_avg=torch.zeros_like(p),
                    exp_avg_sq=torch.zeros_like(p),
                )
            state["step"].add_(1)
            m = state["exp_avg"].mul_(0.9).add_(p.grad, alpha=0.1)
            v = state["exp_avg_sq"].mul_(0.95).addcmul_(p.grad, p.grad, value=0.05)
            p.sub_(r * ((m / c1) / ((v / c2).sqrt() + 1e-8) + group["weight_decay"] * p))


def run(args, *, control_path: Path | None = None, progress_cb=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    folder = args.run.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "latest.json").exists() and not args.resume:
        raise ValueError("Existing run. Use --resume or a fresh run folder.")
    cfg = configuration(args.config)
    smoke = args.phase == "smoke"
    decay = args.phase == "cooldown"
    remote = None
    if args.save_minutes <= 0 or (args.hours is not None and args.hours <= 0):
        raise ValueError("Session durations must be positive")
    if args.phase != "bulk" and (args.storage or args.device in ("xla", "jax")):
        raise ValueError("Smoke and cooldown run locally")
    if args.storage:
        from fit.hybrid.storage import Store

        remote = Store(args.storage)
        remote.bootstrap(args.data, folder, args.resume)
    stream = Stream(args.data, "cooldown" if decay else "train", remote.fetch if remote else None)
    manifest = json.loads((args.data / "manifest.json").read_bytes())
    if sha256(args.data / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer checksum mismatch")
    if stream.width != cfg.data.packing.seq_len:
        raise ValueError("Repack to match context")
    micro = args.micro
    batch = args.batch or (8 if smoke else 64)
    if min(batch, micro) < 1 or batch % micro:
        raise ValueError("Fixed batch must be a positive multiple of micro batch")
    scale = batch * stream.width
    goal = args.tokens or (50_331_648 if smoke else stream.size)
    if goal > stream.size or goal < scale:
        raise ValueError("Need more unique tokens to meet this target")
    steps = goal // scale
    warmup = (
        scale * min(100, max(1, steps // 10)) if smoke else cfg.optimizer.schedule.warmup_tokens
    )
    if decay and not args.base:
        raise ValueError("Cooldown requires --base pointing to the exported base folder")
    if decay and sha256(args.base / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("Cooldown must use the pretrained tokenizer")
    if decay:
        from fit.config.composer import load_config

        parent = load_config(args.base / "config.resolved.yaml")
        if args.config == recipe_path():
            from fit.hybrid.cloud import ARCH_FIELDS

            cfg.model = cfg.model.model_copy(
                update={k: getattr(parent.model, k) for k in ARCH_FIELDS}
            )
        if parent.model != cfg.model or parent.data.packing.seq_len != stream.width:
            raise ValueError("Cooldown architecture differs from the exported model")
    peak = args.lr
    spec = {
        "phase": args.phase,
        "config": sha256(args.config),
        "data": stream.digest,
        "batch": batch,
        "micro": micro,
        "peak": peak,
        "warmup": warmup,
        "steps": steps,
        "seed": args.seed,
        "parent": sha256(args.base / "model.safetensors") if decay else None,
    }
    if args.phase == "bulk":
        spec["stack"] = args.device
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    torch.manual_seed(args.seed)
    if args.device == "xla":
        import torch_xla

        device = torch_xla.device()
        import torch_xla.runtime as xr

        if device.type != "xla" or xr.device_type() != "TPU":
            raise RuntimeError("TPU unavailable")
    else:
        device = torch.device("cpu" if args.device == "jax" else args.device)
    cuda = device.type == "cuda"
    if cuda and (not torch.cuda.is_bf16_supported() or device.index not in (None, 0)):
        raise RuntimeError("Use BF16-capable CUDA device 0")
    if smoke:
        torch.use_deterministic_algorithms(True)
    model = DecoderOnlyLM(cfg)
    model.static_dense_loss = True
    if decay:
        model.load_state_dict(load_file(args.base / "model.safetensors"), strict=True)
    if device.type == "cpu":
        model.compute_dtype = torch.float32
    model.to(device)
    model.grad_checkpointing = args.checkpointing
    if device.type == "xla":
        model.grad_checkpointing = "none"
    if not model.tie_embeddings or not cfg.model.tie_embeddings:
        raise ValueError("Tied embeddings required")
    print(
        "parameters",
        sum(p.numel() for p in model.parameters()),
        device,
        scale,
        "tokens per step",
        steps,
        flush=True,
    )
    groups = [
        {
            "params": [p for p in model.parameters() if (p.ndim > 1) == dec],
            "weight_decay": 0.1 if dec else 0.0,
        }
        for dec in (True, False)
    ]
    opt = torch.optim.AdamW(groups, lr=peak, betas=(0.9, 0.95), eps=1e-8, fused=cuda, foreach=False)
    step = 0
    replayed = False
    if args.resume and (folder / "latest.json").exists():
        step, replayed = restore(folder, model, opt, stream, signature, device)
        if stream.pos != step * scale:
            raise ValueError("Wrong offset")
    if args.export_only:
        if not step or args.phase != "bulk":
            raise ValueError("Use --resume with a saved bulk checkpoint to export")
        export(folder, model, cfg, args.data, step, stream.pos)
        if remote:
            remote.export(folder / "export")
        stream.close()
        return
    engine = None
    if args.device == "jax":
        from fit.hybrid.jax_engine import Engine

        engine = Engine(cfg, model, opt)
    atomic(folder / "plan.json", spec)
    report = folder / "metrics.jsonl"
    if report.exists():
        previous = [json.loads(line) for line in report.read_bytes().split(b"\n")[:-1] if line]
        report.write_text(
            "".join(json.dumps(d) + "\n" for d in previous if d["step"] <= step), "utf8"
        )
    elif step:
        print("Resumed on a fresh machine at", step)

    def update(n):
        rate = lr_at(
            n * scale,
            0 if decay else warmup,
            peak,
            decay_start=0 if decay else None,
            decay_length=steps * scale,
            end_ratio=0.1,
        )
        if engine:
            metrics = engine.update(stream.next(batch).reshape(batch // micro, micro, -1), rate, n)
            if not all(map(math.isfinite, metrics)):
                raise FloatingPointError("Nonfinite training metrics")
            return metrics
        for group in opt.param_groups:
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(batch // micro):
            block = torch.from_numpy(stream.next(micro)).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type != "cpu",
                cache_enabled=False,
            ):
                output = model(block[:, :-1], targets=block[:, 1:])
                loss = output.loss * (micro / batch)
            total += loss.detach()
            loss.backward()
            del output, loss, block
            if device.type == "xla":
                torch_xla.sync()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=cuda)
        if device.type == "xla":
            xla_adamw(opt, n, rate, device)
            torch_xla.sync()
        else:
            opt.step()
        result = float(total.item()), float(norm.item()), rate
        if not all(map(math.isfinite, result)):
            raise FloatingPointError("Nonfinite training metrics")
        return result

    since = start = time.monotonic()
    first_step = step
    with report.open("a", encoding="utf8") as log:
        while step < steps:
            tick = time.monotonic()
            metrics = update(step + 1)
            if smoke and step == 1 and not replayed:
                expected = (state_digest(model, opt), metrics, stream.cursor())
                restore(folder, model, opt, stream, signature, device)
                metrics = update(step + 1)
                observed = (state_digest(model, opt), metrics, stream.cursor())
                if expected != observed:
                    raise RuntimeError("Exact replay failed")
                replayed = True
                atomic(
                    folder / "replay.json",
                    {"matched": True, "step": 2, "sha256": expected[0], "cursor": expected[2]},
                )
            step += 1
            elapsed = time.monotonic() - start
            row = {
                "step": step,
                "tokens": stream.pos,
                "loss": metrics[0],
                "grad_norm": metrics[1],
                "lr": metrics[2],
                "tokens_s": round(scale / (time.monotonic() - tick)),
                "mean_tps": round((step - first_step) * scale / elapsed),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0,
            }
            print(json.dumps(row), file=log, flush=True)
            if step <= 5 or step % 10 == 0:
                print(row, flush=True)
            from fit.hybrid.paths import poll_hybrid_cancel

            stop = bool(poll_hybrid_cancel(control_path, folder)) or (
                args.hours and elapsed >= args.hours * 3600
            )
            if progress_cb and (step <= 5 or step % 5 == 0 or stop):
                pct = round(min(100.0, (stream.pos / max(1, goal)) * 100.0), 1)
                progress_cb(
                    {
                        "phase": "hybrid_train",
                        "phase_label": f"Hybrid {args.phase.title()}",
                        "message": f"Step {step}/{steps} · loss {metrics[0]:.3f}",
                        "current": stream.pos,
                        "total": goal,
                        "overall_pct": pct,
                        "phase_pct": pct,
                        "indeterminate": False,
                    }
                )
            if (
                step == steps
                or stop
                or (smoke and step in (1, 2))
                or time.monotonic() - since >= args.save_minutes * 60
            ):
                opt.zero_grad(set_to_none=True)
                if engine:
                    engine.materialize(step)
                ref = save(folder, model, opt, stream, step, signature, replayed, device)
                if engine:
                    opt.state.clear()
                if remote:
                    remote.publish(folder, ref)
                since = time.monotonic()
                if stop and step < steps:
                    print("Paused at", step)
                    stream.close()
                    return
    stream.close()
    if smoke:
        rows = [json.loads(line) for line in report.read_text().splitlines()]
        span = min(50, len(rows) // 3)
        start_loss = sum(d["loss"] for d in rows[:span]) / max(1, span)
        end_loss = sum(d["loss"] for d in rows[-span:]) / max(1, span)
        passed = bool(
            cuda
            and replayed
            and stream.pos >= 50_000_000
            and span
            and end_loss < start_loss
            and all(0 < d["grad_norm"] < 1e4 for d in rows)
        )
        atomic(
            folder / "gate.json",
            {
                "passed": passed,
                "start_loss": start_loss,
                "end_loss": end_loss,
                "tokens": stream.pos,
                "replay": replayed,
                "max_grad": max(d["grad_norm"] for d in rows),
            },
        )
        if not passed:
            raise RuntimeError("Smoke gate not met")
    export(folder, model, cfg, args.data, step, stream.pos)
    if remote:
        remote.export(folder / "export")


def export(folder, model, cfg, data, step, tokens):
    dest = folder / "export"
    dest.mkdir(exist_ok=True)
    save_file(
        {
            k: v.detach().cpu().to(torch.bfloat16).contiguous()
            for k, v in model.state_dict().items()
        },
        str(dest / "model.safetensors"),
    )
    (dest / "tokenizer.json").write_bytes((data / "tokenizer.json").read_bytes())
    (dest / "config.resolved.yaml").write_text(dump_yaml(cfg), "utf8")
    atomic(
        dest / "trainer_state.json",
        {"step": step, "tokens_seen": tokens, "phase": "pretrain", "run_id": folder.name},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--config", type=Path, default=recipe_path())
    p.add_argument("--phase", choices=["smoke", "bulk", "cooldown"], required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--micro", type=int, default=1)
    p.add_argument("--batch", type=int)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tokens", type=int)
    p.add_argument("--seed", type=int, default=470)
    p.add_argument("--base", type=Path)
    p.add_argument("--hours", type=float)
    p.add_argument("--storage")
    p.add_argument("--save-minutes", type=float, default=40)
    p.add_argument("--checkpointing", choices=["full", "selective", "none"], default="selective")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--export-only", action="store_true")
    from fit.hybrid.activity import track

    args = p.parse_args()
    with track(args.run, "export" if args.export_only else args.phase, args.device):
        run(args)


if __name__ == "__main__":
    main()
