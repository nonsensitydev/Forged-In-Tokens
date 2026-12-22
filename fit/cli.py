"""Local FIT commands. Pass paths to the project explicitly when working outside it."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from fit.core import hardware, lineage, registry

app = typer.Typer(
    name="fit",
    help="Forged In Tokens · local pretraining workbench",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
Project = Annotated[
    Path, typer.Option("--project", "-p", help="Project folder with fit.yaml and fit.db.")
]
Settings = Annotated[
    list[str] | None, typer.Option("--set", help="Repeat path.to.field=YAML to override.")
]
Model = Annotated[str, typer.Option("--model", "-m")]
Language = Annotated[str, typer.Option("--lang", "-l")]


class Stage(str, Enum):
    clean = "clean"
    tokenizer = "tokenizer"
    tokenizer_streaming = "tokenizer_streaming"
    pack = "pack"


def emit(value: Any) -> None:
    typer.echo(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=not sys.stdout.encoding.lower().startswith("utf"),
            allow_nan=False,
        )
    )


def _read(path: Path | None, settings: list[str] | None) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    if not isinstance(raw, dict):
        raise TypeError("Expected a YAML mapping at the top level")
    for section in ("project", "data", "presets"):
        if section in raw and not isinstance(raw[section], dict):
            raise TypeError(f"Expected a YAML mapping for {section}")
    for item in settings or []:
        key, eq, value = item.partition("=")
        parts = key.split(".")
        if not eq or not all(parts) or parts[0] == "presets":
            raise ValueError(f"Invalid --set {item!r}. Choose presets with --model and --lang.")
        node = raw
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise TypeError(f"Cannot assign nested value at {part} in {key}")
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def _compose(model: str, lang: str, raw: dict) -> dict:
    from fit.config.composer import compose

    choices = raw.get("presets", {})
    if (
        not isinstance(choices, dict)
        or choices.get("model", model) != model
        or choices.get("language", lang) != lang
    ):
        raise ValueError("The selected presets conflict with those in the YAML file")
    config = compose(model, lang, raw).model_dump(mode="json")
    registry.load_plugins()
    config["data"]["cleaners"] = [_resolve_rule(rule) for rule in config["data"]["cleaners"]]
    return config


def _resolve_rule(rule: dict | str, *, routed: bool = False) -> dict:
    """Expose plugin defaults in resolved YAML, including the LID route sub-pipelines."""
    from fit.config.schema import CleanerStepConfig

    step = CleanerStepConfig.model_validate({"name": rule} if isinstance(rule, str) else rule)
    params = registry.CLEANER_REGISTRY.validate(step.name, **step.params())
    if step.name == "lid_router":
        if routed:
            raise ValueError("lid_router cannot route to itself")
        params["routes"] = {
            label: [_resolve_rule(sub, routed=True) for sub in steps]
            for label, steps in params["routes"].items()
        }
    return {"name": step.name, "enabled": step.enabled, **params}


def _load(root: Path, settings: list[str] | None, parquet: str | None) -> dict:
    raw = _read(root / "fit.yaml", settings)
    if not {"model", "language"} <= raw.get("presets", {}).keys():
        raise ValueError("Project fit.yaml must specify presets.model and presets.language")
    if parquet:
        data = raw.setdefault("data", {})
        data["sources"] = [
            {
                "name": "default",
                "parquet_glob": str(Path(parquet).absolute()),
                "text_column": "text",
            }
        ]
        if data.get("curriculum"):
            typer.echo(
                "--parquet selects one source. Disabling source curriculum for this invocation.",
                err=True,
            )
            data["curriculum"] = []
    return _compose(raw["presets"]["model"], raw["presets"]["language"], raw)


@app.command()
def init(
    project: Project = Path("."),
    model: Model = "340m_deep_thin",
    lang: Language = "th",
    config: Path | None = None,
    settings: Settings = None,
):
    """Create a resolved YAML config and an empty WAL-backed project database."""
    from fit.telemetry import storage

    target = project / "fit.yaml"
    if target.exists() or (project / "fit.db").exists():
        raise ValueError(f"Project already exists at {project.resolve()}")
    raw = _read(config, settings)
    raw.setdefault("project", {}).setdefault("name", project.resolve().name)
    raw["project"].setdefault("workspace_dir", ".")
    resolved = _compose(model, lang, raw)
    project.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as file:
        yaml.safe_dump(resolved, file, allow_unicode=True, sort_keys=False, width=120)
    with closing(storage.connect(project / "fit.db")) as db:
        lineage.register_project(db, project, resolved)
    emit({"config": str(target.resolve()), "presets": resolved["presets"]})


@app.command("compose")
def show_config(
    model: Model = "340m_deep_thin",
    lang: Language = "th",
    config: Path | None = None,
    settings: Settings = None,
):
    """Resolve and validate the two preset axes with optional YAML and CLI overrides."""
    typer.echo(
        yaml.safe_dump(
            _compose(model, lang, _read(config, settings)),
            allow_unicode=True,
            sort_keys=False,
            width=120,
        )
    )


@app.command()
def plugins():
    """Describe registered implementations and Pydantic parameter schemas."""
    emit(registry.catalog())


@app.command("hardware")
def show_hardware(device: str = "cuda:0"):
    """Read the selected CUDA device and report live sensors and installed packages."""
    report = hardware.environment(device)
    report["hardware"] = hardware.probe(device, live=True)
    emit(report)


@app.command("inspect")
def inspect_sources(
    project: Project = Path("."), parquet: str | None = None, settings: Settings = None
):
    """Inspect configured Parquet files or a single path/glob with a text column."""
    from fit.data.parquet_stream import inspect_sources as inspect
    from fit.data.pipeline import resolve_sources

    emit(inspect(resolve_sources(_load(project, settings, parquet)["data"]["sources"], project)))


@app.command()
def prepare(
    project: Project = Path("."),
    parquet: str | None = None,
    settings: Settings = None,
    until: Stage = Stage.pack,
    workers: int = typer.Option(1, min=1),
):
    """Clean, partition, train and pack. Use --until clean or --until tokenizer to stop earlier."""
    from fit.data.pipeline import prepare as run_pipeline

    results = run_pipeline(project, _load(project, settings, parquet), until.value, workers)
    emit(
        {stage: {"id": a.id, "path": str(a.path), "stats": a.stats} for stage, a in results.items()}
    )


@app.command()
def audit(tokenizer: Path, pairs: Path):
    """Measure Thai/English token costs on JSONL sentence pairs with th and en keys."""
    from tokenizers import Tokenizer

    from fit.data.parallel_audit import paired_tax

    report = paired_tax(Tokenizer.from_file(str(tokenizer)), pairs)
    emit(
        {
            **report,
            "tokenizer_sha256": lineage.sha256(tokenizer),
            "pairs_sha256": lineage.sha256(pairs),
        }
    )


@app.command()
def verify(project: Project = Path(".")):
    """Rehash all registered artifacts, their parents and raw source inputs."""
    from fit.telemetry import storage

    if not (project / "fit.db").is_file():
        raise FileNotFoundError(f"No fit.db found at {project}")
    count = 0
    with closing(storage.connect(project / "fit.db")) as db:
        for kind, path, digest in db.execute(
            "SELECT kind,path,sha256 FROM artifacts ORDER BY rowid"
        ):
            raw_p = Path(path)
            file = raw_p if raw_p.is_absolute() else (project / raw_p)
            if kind == "validation":
                if lineage.sha256(file) != digest:
                    raise ValueError(f"Validation shard changed: {file}")
            else:
                lineage.verify(file.resolve(), digest)
            count += 1
    emit({"artifacts_verified": count})


@app.command()
def probe(
    project: Project = Path("."),
    settings: Settings = None,
):
    """Run the 30s Pre-Flight Hardware Prober (parity check + VRAM sweep + ETA)."""
    from fit.config.schema import FitConfig
    from fit.runtime.prober import run_preflight_probe

    cfg = FitConfig.model_validate(_load(project, settings, None))
    emit(run_preflight_probe(cfg, output_dir=project / "probes"))


@app.command()
def train(
    project: Project = Path("."),
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    resume: Annotated[Path | None, typer.Option("--resume")] = None,
    max_steps: Annotated[int | None, typer.Option("--max-steps", min=1)] = None,
    settings: Settings = None,
):
    """Run pretraining locally using the configured project shards and fit.yaml."""
    from fit.config.schema import FitConfig
    from fit.runtime.trainer import Trainer, _find_latest_pack_and_tokenizer

    cfg = FitConfig.model_validate(_load(project, settings, None))
    pack_dir, tok_path = _find_latest_pack_and_tokenizer(project)
    trainer = Trainer(
        project,
        cfg,
        pack_dir=pack_dir,
        tokenizer_path=tok_path,
        run_id=run_id,
        resume_checkpoint=resume,
        max_steps=max_steps,
    )
    emit(trainer.train())


@app.command()
def surgery(
    action: Annotated[str, typer.Argument(help="dus | vocab-resize | cpt")],
    source: Annotated[Path, typer.Option("--source", "-s")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    project: Project = Path("."),
    target_layers: Annotated[int | None, typer.Option("--target-layers")] = None,
    vocab_size: Annotated[int | None, typer.Option("--vocab-size")] = None,
):
    """Run Model Surgery (DUS, vocab resize, or CPT load)."""
    from fit.modeling.surgery import cpt_load, depth_upscale, vocab_resize
    from fit.telemetry import storage

    db_path = project / "fit.db"
    store = storage.TelemetryStorage(db_path) if db_path.is_file() else None
    try:
        if action == "dus":
            if target_layers is None:
                raise ValueError("--target-layers is required for dus")
            emit(
                depth_upscale(
                    source,
                    output,
                    target_n_layers=target_layers,
                    storage=store,
                    project_dir=project,
                )
            )
        elif action == "vocab-resize":
            if vocab_size is None:
                raise ValueError("--vocab-size is required for vocab-resize")
            emit(
                vocab_resize(
                    source, output, new_vocab_size=vocab_size, storage=store, project_dir=project
                )
            )
        elif action == "cpt":
            emit(cpt_load(source, output, storage=store, project_dir=project))
        else:
            raise ValueError(f"Unknown surgery action {action!r}; choose dus, vocab-resize, or cpt")
    finally:
        if store is not None:
            store.close()


@app.command()
def export(
    kind: Annotated[str, typer.Argument(help="hf | gguf | model-card")],
    checkpoint: Annotated[Path, typer.Option("--checkpoint", "-c")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    project: Project = Path("."),
    tokenizer: Annotated[Path | None, typer.Option("--tokenizer", "-t")] = None,
    arch: Annotated[str, typer.Option("--arch")] = "llama",
):
    """Export a checkpoint to HF safetensors, GGUF, or Markdown Model Card."""
    from fit.export.gguf_export import export_gguf
    from fit.export.hf_export import export_hf
    from fit.export.model_card import generate_model_card
    from fit.runtime.trainer import _find_latest_tokenizer

    if kind == "model-card":
        md = generate_model_card(project, checkpoint, output_path=output)
        emit({"output": str(output), "bytes": len(md.encode("utf-8"))})
        return
    tok_path = tokenizer or _find_latest_tokenizer(project)[0]
    if kind == "hf":
        emit(export_hf(checkpoint, tok_path, output, architecture=arch))  # type: ignore[arg-type]
    elif kind == "gguf":
        emit(export_gguf(checkpoint, tok_path, output))
    else:
        raise ValueError(f"Unknown export kind {kind!r}; choose hf, gguf, or model-card")


@app.command()
def worker(
    job_file: Annotated[Path, typer.Option("--job-file", help="Path to detached worker job JSON.")],
):
    """Execute a detached FIT worker job specification."""
    from fit.workers.runner import run_job_file

    emit(run_job_file(job_file))


@app.command()
def conversations(
    source: Path,
    project: Project = Path("."),
    layout: str = "auto",
    max_rows: int = 50000,
    validation_percent: int = 5,
    prompt_column: str = "",
    response_column: str = "",
    messages_column: str = "",
):
    """Convert JSONL or Parquet to separated chat or preference files."""
    from fit.data.conversations import ImportSpec, publish

    emit(
        publish(
            project,
            ImportSpec(
                path=str(source.resolve()),
                layout=layout,
                max_rows=max_rows,
                validation_percent=validation_percent,
                prompt_column=prompt_column,
                response_column=response_column,
                messages_column=messages_column,
            ),
        )
    )


@app.command()
def finetune(
    dataset: Path,
    project: Project = Path("."),
    validation: Path | None = None,
    parent: Path | None = None,
    stage: str = "sft",
    template: str = "thai_chat",
    device: str = "auto",
    max_steps: Annotated[int | None, typer.Option(min=1)] = None,
    epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float | None = None,
    detach: bool = False,
):
    """Branch from a FIT checkpoint for assistant-only SFT or preference DPO."""
    from fit.posttrain import DPOConfig, SFTConfig, run_dpo, run_sft
    from fit.posttrain.checkpoints import resolve_checkpoint
    from fit.posttrain.data import validate_dataset_files
    from fit.posttrain.template import get_template_preset
    from fit.server.supervisor import WorkerSupervisor

    if stage not in {"sft", "dpo"}:
        raise ValueError("Choose sft or dpo.")
    checkpoint = resolve_checkpoint(project, checkpoint_path=parent.resolve() if parent else None)
    validate_dataset_files(stage, dataset, validation, enforce_separation=True)
    schema, train = (SFTConfig, run_sft) if stage == "sft" else (DPOConfig, run_dpo)
    cfg = schema(
        dataset_path=str(dataset.resolve()),
        validation_path=str(validation.resolve()) if validation else None,
        parent_checkpoint_path=str(checkpoint.path),
        parent_checkpoint_id=checkpoint.id,
        template=get_template_preset(template),
        device=device,
        max_steps=max_steps,
        epochs=epochs,
        batch_size=batch_size,
        eval_every_steps=500,
        save_every_steps=1000,
        **({"learning_rate": learning_rate} if learning_rate is not None else {}),
    )
    if detach:
        emit(
            WorkerSupervisor().launch_job(
                project.resolve(), f"posttrain_{stage}", cfg.model_dump(mode="json")
            )
        )
    else:
        emit(train(project.resolve(), cfg))


@app.command()
def chat(
    question: str,
    project: Project = Path("."),
    checkpoint: Path | None = None,
    device: str = "auto",
    max_new_tokens: int = 128,
):
    """Answer one prompt with a conversational checkpoint and its saved template."""
    from fit.posttrain import GenerationConfig, generate_chat_reply

    result = generate_chat_reply(
        project.resolve(),
        [{"role": "user", "content": question}],
        checkpoint_path=checkpoint.resolve() if checkpoint else None,
        generation=GenerationConfig(device=device, max_new_tokens=max_new_tokens),
    )
    typer.echo(result["reply"])


@app.command()
def studio(
    project: Annotated[
        Path | None, typer.Option("--project", "-p", help="Active FIT project directory.")
    ] = None,
    projects_root: Annotated[
        Path | None, typer.Option("--projects-root", help="Root folder containing FIT projects.")
    ] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int | None, typer.Option("--port", min=1, max=65535)] = None,
    desktop: Annotated[
        bool, typer.Option("--desktop", help="Launch inside native desktop pywebview window.")
    ] = False,
    no_open: Annotated[
        bool, typer.Option("--no-open", help="Do not automatically open a browser tab.")
    ] = False,
):
    """Launch the Forged In Tokens (FIT) Scientific Workstation GUI and Control Plane."""
    import threading
    import webbrowser

    import uvicorn

    from fit.server.app import create_app
    from fit.server.security import is_loopback_host

    if not is_loopback_host(host):
        raise ValueError("Studio binds to loopback only. Use fit-server for remote access.")
    if port is None:
        # A previous Studio may still be running. Never open a browser on its listener.
        import socket

        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as probe:
            try:
                probe.bind((host, 8420))
            except OSError:
                probe.bind((host, 0))
            port = probe.getsockname()[1]
    resolved_proj = project.resolve() if project is not None else None
    resolved_root = (
        projects_root.resolve()
        if projects_root is not None
        else (
            resolved_proj.parent
            if resolved_proj is not None
            else (Path.cwd() / "projects").resolve()
        )
    )
    app_instance = create_app(project_dir=resolved_proj, projects_root=resolved_root)
    url = f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"

    if desktop:
        try:
            import webview  # type: ignore[import-not-found]
        except ImportError as exc:
            typer.echo(
                f"pywebview is not installed ({exc}); falling back to FastAPI web server at {url}. "
                "Install desktop extras (`uv sync --extra desktop`) for native window mode.",
                err=True,
            )
            desktop = False

    if desktop:
        import webview  # type: ignore[import-not-found]

        config = uvicorn.Config(app_instance, host=host, port=port, log_level="info")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            webview.create_window("Forged In Tokens (FIT) Studio", url, width=1480, height=920)
            webview.start()
        finally:
            server.should_exit = True
        return

    if not no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app_instance, host=host, port=port, log_level="info")


def main():
    """The optional 'cli' prefix selects the same commands and options."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    try:
        app(args=args[1:] if args[:1] == ["cli"] else args, prog_name="fit")
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError, sqlite3.Error) as exc:
        typer.echo(json.dumps({"error": type(exc).__name__, "details": str(exc)}), err=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
