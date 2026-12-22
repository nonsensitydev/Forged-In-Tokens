"""Auto-generated Markdown Research Model Card from SQLite WAL lineage and metrics."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

from fit.config.composer import load_config
from fit.core import lineage
from fit.modeling.calculator import analyze_config
from fit.telemetry.storage import TelemetryStorage


def generate_model_card(
    project_dir: Path,
    checkpoint_dir: Path,
    *,
    output_path: Path | None = None,
) -> str:
    """Render a comprehensive Markdown Research Model Card from checkpoint + fit.db."""
    proj = Path(project_dir).resolve()
    ckpt = Path(checkpoint_dir).resolve()
    cfg = load_config(ckpt / "config.resolved.yaml")
    analysis = analyze_config(cfg)
    params = analysis["parameters"]
    flops = analysis["flops"]

    state: dict[str, Any] = {}
    if (ckpt / "trainer_state.json").exists():
        state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))

    run_id = state.get("run_id")
    step = int(state.get("step", 0))
    tokens_seen = int(state.get("tokens_seen", 0))
    model_sha = lineage.sha256(ckpt / "model.pt") if (ckpt / "model.pt").is_file() else "n/a"

    artifacts: list[dict[str, Any]] = []
    run_row: dict[str, Any] | None = None
    val_bpb_metrics: dict[str, float] = dict(state.get("val_bpb") or {})
    benchmarks: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []

    db_path = proj / "fit.db"
    if db_path.is_file():
        with closing(TelemetryStorage(db_path)) as store:
            pid = lineage.register_project(store.conn, proj, cfg.model_dump(mode="python"))
            artifacts = store.list_artifacts(pid)
            if run_id:
                run_row = store.get_run(run_id)
                for key in store.list_scalar_keys(run_id):
                    if key.startswith("val_bpb/"):
                        pts = store.query_scalar_metrics(run_id, key, max_points=10)
                        if pts:
                            val_bpb_metrics[key] = pts[-1].value
                b_rows = store.conn.execute(
                    "SELECT benchmark_name, lang, metric_name, value, step FROM eval_benchmarks WHERE run_id = ? ORDER BY step DESC, benchmark_name, lang",
                    (run_id,),
                ).fetchall()
                benchmarks = [dict(r) for r in b_rows]
                s_rows = store.conn.execute(
                    "SELECT step, prompt_id, lang, prompt_text, greedy_output, sampled_output FROM eval_samples WHERE run_id = ? ORDER BY step DESC, prompt_id LIMIT 12",
                    (run_id,),
                ).fetchall()
                samples = [dict(r) for r in s_rows]

    env_info = json.loads(run_row["env_json"]) if run_row and run_row.get("env_json") else {}
    active_kernels = env_info.get("active_kernels", [])

    lines: list[str] = [
        f"# Model Card — {cfg.project.name} ({cfg.experiment.run_name})",
        "",
        "## 1. Identity & Preset Composition",
        f"- **Model Preset:** `{cfg.presets.model}`",
        f"- **Language Profile:** `{cfg.presets.language}` ({cfg.language_profile.display_name})",
        f"- **Experiment Mode:** `{cfg.experiment.mode}`",
        f"- **Run ID:** `{run_id or 'n/a'}`",
        f"- **Step / Tokens Seen:** `{step:,}` steps / `{tokens_seen:,}` tokens",
        f"- **Checkpoint `model.pt` SHA-256:** `{model_sha}`",
        "",
        "## 2. Architecture & Resource Footprint",
        f"- **Total Parameters:** `{params['total']:,}` (Non-Embedding: `{params['non_embedding']:,}`)",
        f"- **Dimensions:** `d_model={cfg.model.d_model}`, `n_layers={cfg.model.n_layers}`, `n_heads={cfg.model.n_heads}`, `n_kv_heads={cfg.model.n_kv_heads}`, `head_dim={cfg.model.head_dim}`, `mlp_hidden_dim={cfg.model.mlp_hidden_dim}`",
        f"- **Components:** `mlp={cfg.model.mlp_type}`, `norm={cfg.model.norm_type}` (`{cfg.model.norm_placement}`), `qk_norm={cfg.model.qk_norm}`, `pos_emb={cfg.model.pos_emb}` (`theta={cfg.model.rope_theta}`), `tie_embeddings={cfg.model.tie_embeddings}`",
        f"- **Vocabulary:** `{cfg.data.tokenizer.vocab_size}` tokens (`pre_tokenizer={cfg.data.tokenizer.pre_tokenizer}`)",
        f"- **Compute / Precision:** `compute_dtype={cfg.precision_and_kernels.compute_dtype}`, `fp8_backend={cfg.precision_and_kernels.fp8_backend}`",
        f"- **Exact FLOPs/token:** `{flops['exact_flops_per_tok']:,}` (`6N={flops['approx_6n_total']:,}`)",
        f"- **Active Kernels:** `{', '.join(active_kernels) if active_kernels else 'eager/default'}`",
        "",
        "## 3. Optimizer & Schedule",
        f"- **2D Matrices:** `{cfg.optimizer.matrix_2d.plugin}` (lr=`{cfg.optimizer.matrix_2d.lr}`, ortho=`{cfg.optimizer.matrix_2d.ortho_method}`, cautious_wd=`{cfg.optimizer.matrix_2d.cautious_wd}`, qk_clip=`{cfg.optimizer.matrix_2d.qk_clip.enabled}`)",
        f"- **Other Params:** `{cfg.optimizer.other_params.plugin}` (lr=`{cfg.optimizer.other_params.lr}`)",
        f"- **LR Schedule:** `{cfg.optimizer.schedule.plugin}` (total_tokens=`{cfg.optimizer.schedule.total_tokens:,}`)",
        "",
        "## 4. Multi-Split Validation BPB",
    ]
    if val_bpb_metrics:
        lines.append("| Split | Validation BPB |")
        lines.append("| --- | --- |")
        for k, v in sorted(val_bpb_metrics.items()):
            lines.append(f"| `{k}` | `{v:.5f}` |")
    else:
        lines.append("_No validation BPB metrics recorded yet._")

    lines.extend(["", "## 5. Multiple-Choice Benchmarks"])
    if benchmarks:
        lines.append("| Step | Benchmark | Lang | Metric | Value |")
        lines.append("| --- | --- | --- | --- | --- |")
        for b in benchmarks:
            lines.append(
                f"| {b['step']} | `{b['benchmark_name']}` | `{b['lang']}` | `{b['metric_name']}` | `{b['value']:.4f}` |"
            )
    else:
        lines.append("_No JSONL benchmark evaluations recorded yet._")

    lines.extend(["", "## 6. Qualitative Probe Generations"])
    if samples:
        for s in samples[:6]:
            lines.extend(
                [
                    f"### `{s['prompt_id']}` (`{s['lang']}` @ step {s['step']})",
                    f"- **Prompt:** {s['prompt_text']}",
                    f"- **Greedy:** {s['greedy_output']}",
                    f"- **Sampled (T=0.7):** {s['sampled_output']}",
                    "",
                ]
            )
    else:
        lines.append("_No qualitative probe generations recorded yet._")

    lines.extend(["", "## 7. Immutable Artifact Lineage (SHA-256)"])
    if artifacts:
        lines.append("| Kind | Name | SHA-256 |")
        lines.append("| --- | --- | --- |")
        for art in artifacts:
            lines.append(f"| `{art['kind']}` | `{art['name']}` | `{art['sha256']}` |")
    else:
        lines.append("_No upstream data/tokenizer artifacts registered in SQLite._")

    card = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(card, encoding="utf-8")
    return card


__all__ = ["generate_model_card"]
