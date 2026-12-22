"""FastAPI router for conversational post-training (SFT, DPO, templates, chat, compare, jobs)."""

from __future__ import annotations

import json
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from fit.config.composer import load_config
from fit.posttrain.chat import (
    GenerationConfig,
    compare_checkpoints,
    generate_chat_reply,
    list_comparisons,
)
from fit.posttrain.checkpoints import (
    list_project_checkpoints,
    resolve_checkpoint,
    resolve_project_tokenizer,
)
from fit.posttrain.data import (
    DataLeakageError,
    validate_dataset_files,
)
from fit.posttrain.dpo import DPOConfig, run_dpo
from fit.posttrain.language import SCRIPTS
from fit.posttrain.qlora import DEFAULT_LORA_TARGETS
from fit.posttrain.sft import SFTConfig, run_sft
from fit.posttrain.template import (
    TEMPLATE_PRESETS,
    ChatTemplateConfig,
    build_mask_preview,
    resolve_special_token_ids,
)
from fit.telemetry import storage

router = APIRouter(prefix="/api/posttrain", tags=["posttrain"])

_POSTTRAIN_JOB_KINDS = (
    "posttrain_sft",
    "posttrain_dpo",
    "posttrain_compare",
    "posttrain_import_hf",
    "posttrain_qat",
    "posttrain_prune",
    "posttrain_arch_adapt",
)


def _resolve_project_dir(request: Request, project_dir: str | None = None) -> Path:
    if project_dir and project_dir.strip():
        clean = project_dir.strip()
        if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ("'", '"'):
            clean = clean[1:-1].strip()
        cand = Path(clean).expanduser().resolve()
        if not cand.is_dir():
            raise HTTPException(status_code=404, detail=f"Project directory not found: {cand}")
        if not (cand / "fit.yaml").is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Directory {cand} is not a FIT project (missing fit.yaml).",
            )
        return cand
    return request.app.state.fit.require_project()


def _resolve_data_path(proj: Path, raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    clean = raw.strip()
    if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ("'", '"'):
        clean = clean[1:-1].strip()
    if not clean:
        return None
    p = Path(clean).expanduser()
    return str(p.resolve() if p.is_absolute() else (proj / p).resolve())


def _read_job_logs(job_dir: Path, limit: int = 200) -> list[dict[str, Any]]:
    log_file = job_dir / "worker.log.jsonl"
    if not log_file.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            entries.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return entries[-max(1, limit) :]


def _read_run_scalar_history(proj: Path, run_id: str | None) -> dict[str, list[dict[str, Any]]]:
    if not run_id:
        return {}
    db_path = proj / "fit.db"
    if not db_path.is_file():
        return {}
    series: dict[str, list[dict[str, Any]]] = {}
    with closing(storage.TelemetryStorage(db_path)) as store:
        keys = store.list_scalar_keys(run_id)
        for key in keys:
            pts = store.query_scalar_metrics(run_id, key, max_points=500)
            series[key] = [p.to_dict() for p in pts]
    return series


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class DatasetValidateRequest(BaseModel):
    project_dir: str | None = None
    stage: Literal["sft", "dpo"] = "sft"
    dataset_path: str
    validation_path: str | None = None
    sample_limit: int = Field(default=3, ge=1, le=20)
    enforce_separation: bool = False


class TemplatePreviewRequest(BaseModel):
    checkpoint_id: str | None = None
    project_dir: str | None = None
    stage: Literal["sft", "dpo"] = "sft"
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    dataset_path: str | None = None
    sample_index: int = Field(default=0, ge=0)
    max_seq_len: int | None = None
    tokenizer_path: str | None = None


class LaunchSFTRequest(BaseModel):
    project_dir: str | None = None
    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    dataset_path: str
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    run_name: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    max_seq_len: int | None = None
    batch_size: int = Field(default=2, ge=1, le=256)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    epochs: int = Field(default=1, ge=1, le=100)
    max_steps: int | None = Field(default=None, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    eval_every_steps: int = Field(default=500, ge=1)
    save_every_steps: int = Field(default=1000, ge=1)
    seed: int = 1337
    discouraged_scripts: list[str] = Field(default_factory=list)
    tuning_method: Literal["full", "lora", "qlora"] = "full"
    lora_rank: int = Field(default=16, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    lora_targets: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    nf4_blocksize: int = Field(default=64, ge=16, le=256)
    merge_on_save: bool = False
    async_job: bool = True


class LaunchDPORequest(BaseModel):
    project_dir: str | None = None
    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    reference_checkpoint_id: str | None = None
    reference_checkpoint_path: str | None = None
    dataset_path: str
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    run_name: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    max_seq_len: int | None = None
    beta: float = Field(default=0.1, gt=0.0, le=10.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    average_log_prob: bool = False
    precompute_ref_logprobs: bool = False
    batch_size: int = Field(default=2, ge=1, le=128)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    epochs: int = Field(default=1, ge=1, le=100)
    max_steps: int | None = Field(default=None, ge=1)
    learning_rate: float = Field(default=5e-6, gt=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    eval_every_steps: int = Field(default=500, ge=1)
    save_every_steps: int = Field(default=1000, ge=1)
    seed: int = 1337
    tuning_method: Literal["full", "lora", "qlora"] = "full"
    lora_rank: int = Field(default=16, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    lora_targets: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    nf4_blocksize: int = Field(default=64, ge=16, le=256)
    merge_on_save: bool = False
    async_job: bool = True


class ImportPretrainedRequest(BaseModel):
    project_dir: str | None = None
    source: str
    source_kind: Literal["hf_hub", "local_dir"] = "hf_hub"
    name: str | None = None
    max_seq_len: int = Field(default=2048, ge=16, le=32768)
    async_job: bool = True


class InspectPretrainedRequest(BaseModel):
    source: str
    source_kind: Literal["hf_hub", "local_dir"] = "hf_hub"


class LaunchArchAdaptRequest(BaseModel):
    project_dir: str | None = None
    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    enable_loop: bool = True
    loop_count: int = Field(default=2, ge=1, le=16)
    loop_start_layer: int | None = Field(default=None, ge=0)
    loop_end_layer: int | None = Field(default=None, ge=1)
    loop_gate: bool = True
    loop_step_embedding: bool = True
    enable_mtp: bool = True
    mtp_num_predict: int = Field(default=2, ge=1, le=8)
    mtp_loss_weight: float = Field(default=0.3, ge=0.0, le=5.0)
    mtp_init_from_last_layer: bool = True
    tuning_mode: Literal["heads_only", "qlora", "lora", "full"] = "heads_only"
    quantize_base_4bit: bool = False
    lora_rank: int = Field(default=16, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    nf4_blocksize: int = Field(default=64, ge=16, le=256)
    merge_on_save: bool = False
    dataset_path: str | None = None
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    max_seq_len: int | None = Field(default=None, ge=16, le=32768)
    batch_size: int = Field(default=2, ge=1, le=128)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    max_steps: int = Field(default=20, ge=0, le=100000)
    learning_rate: float = Field(default=2e-4, gt=0.0, lt=1.0)
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 1337
    run_name: str | None = None
    async_job: bool = True


class LaunchQATRequest(BaseModel):
    project_dir: str | None = None
    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    dataset_path: str
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    scheme: Literal["w4a16", "w8a16", "w8a8"] = "w4a16"
    group_size: int = Field(default=64, ge=16, le=256)
    qat_warmup_steps: int = Field(default=0, ge=0)
    use_lora: bool = False
    lora_rank: int = Field(default=16, ge=1, le=256)
    batch_size: int = Field(default=2, ge=1, le=128)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    epochs: int = Field(default=1, ge=1, le=20)
    max_steps: int | None = Field(default=50, ge=1)
    learning_rate: float = Field(default=1e-5, gt=0.0, lt=1.0)
    max_seq_len: int | None = None
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 1337
    run_name: str | None = None
    async_job: bool = True


class LaunchPruneRequest(BaseModel):
    project_dir: str | None = None
    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    method: Literal["magnitude", "wanda", "structured_depth", "structured_width"] = "wanda"
    sparsity: float = Field(default=0.3, ge=0.05, le=0.9)
    pattern_2_4: bool = False
    drop_layers: int = Field(default=2, ge=1, le=64)
    width_keep_ratio: float = Field(default=0.75, ge=0.25, le=0.95)
    calibration_path: str | None = None
    calibration_samples: int = Field(default=16, ge=1, le=256)
    max_seq_len: int = Field(default=256, ge=16, le=2048)
    device: str = "auto"
    dtype: str = "auto"
    run_name: str | None = None
    async_job: bool = True


class MergeAdapterRequest(BaseModel):
    project_dir: str | None = None
    checkpoint_id: str
    output_name: str | None = None
    device: str = "cpu"
    dtype: str = "auto"


class CancelPostTrainJobRequest(BaseModel):
    project_dir: str | None = None
    force: bool = False


class ChatGenerateRequest(BaseModel):
    project_dir: str | None = None
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    system_prompt: str | None = None
    template: ChatTemplateConfig | None = None
    max_new_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=10000)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=5.0)
    seed: int | None = 1337
    device: str = "auto"
    dtype: str = "auto"
    use_mtp: bool = False
    mtp_steps: int = Field(default=1, ge=1, le=8)
    thinking_level: Literal["off", "low", "medium", "high"] = "off"


class CompareCheckpointsRequest(BaseModel):
    project_dir: str | None = None
    checkpoints: list[str]
    prompts: list[Any]
    template: ChatTemplateConfig | None = None
    use_checkpoint_template: bool = True
    system_prompt: str | None = None
    max_new_tokens: int = Field(default=96, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=10000)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=5.0)
    seed: int | None = 1337
    device: str = "auto"
    dtype: str = "auto"
    use_mtp: bool = False
    mtp_steps: int = Field(default=1, ge=1, le=8)
    thinking_level: Literal["off", "low", "medium", "high"] = "off"
    persist: bool = True
    async_job: bool = False


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/overview")
def get_posttrain_overview(
    request: Request,
    project_dir: str | None = Query(default=None),
) -> dict[str, Any]:
    proj = _resolve_project_dir(request, project_dir)
    cfg = load_config(proj / "fit.yaml")
    checkpoints = [c.to_dict() for c in list_project_checkpoints(proj)]

    tokenizer_info: dict[str, Any] | None = None
    try:
        tok_path = resolve_project_tokenizer(proj)
        tok = Tokenizer.from_file(str(tok_path))
        spec = resolve_special_token_ids(tok, special_tokens=cfg.data.tokenizer.special_tokens)
        tokenizer_info = {
            "path": str(tok_path),
            "vocab_size": spec.vocab_size,
            "bos_id": spec.bos_id,
            "bos_token": spec.bos_token,
            "eos_id": spec.eos_id,
            "eos_token": spec.eos_token,
            "pad_id": spec.pad_id,
            "pad_token": spec.pad_token,
            "vocab_resized": False,
        }
    except FileNotFoundError:
        tokenizer_info = None

    all_jobs = request.app.state.fit.supervisor.list_jobs(proj)
    pt_jobs = [j for j in all_jobs if j.get("kind") in _POSTTRAIN_JOB_KINDS]

    return {
        "project_dir": str(proj),
        "project_name": cfg.project.name,
        "language_preset": cfg.presets.language,
        "default_seq_len": int(cfg.data.packing.seq_len),
        "default_device": cfg.experiment.device,
        "tokenizer": tokenizer_info,
        "template_presets": list(TEMPLATE_PRESETS.values()),
        "script_options": list(SCRIPTS),
        "checkpoints": checkpoints,
        "jobs": pt_jobs,
        "comparisons": list_comparisons(proj, limit=15),
    }


@router.get("/checkpoints")
def get_posttrain_checkpoints(
    request: Request,
    project_dir: str | None = Query(default=None),
) -> dict[str, Any]:
    proj = _resolve_project_dir(request, project_dir)
    return {
        "project_dir": str(proj),
        "checkpoints": [c.to_dict() for c in list_project_checkpoints(proj)],
    }


@router.post("/dataset/validate")
def api_validate_dataset(req: DatasetValidateRequest, request: Request) -> dict[str, Any]:
    proj = _resolve_project_dir(request, req.project_dir)
    train_p = _resolve_data_path(proj, req.dataset_path)
    if not train_p:
        raise HTTPException(status_code=400, detail="dataset_path is required")
    val_p = _resolve_data_path(proj, req.validation_path)
    try:
        return validate_dataset_files(
            req.stage,
            train_p,
            val_p,
            sample_limit=req.sample_limit,
            enforce_separation=req.enforce_separation,
        )
    except DataLeakageError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/template/preview")
def api_template_preview(req: TemplatePreviewRequest, request: Request) -> dict[str, Any]:
    proj = _resolve_project_dir(request, req.project_dir)
    cfg = load_config(proj / "fit.yaml")
    parent = (
        resolve_checkpoint(proj, checkpoint_id=req.checkpoint_id) if req.checkpoint_id else None
    )
    if parent and (parent.path / "config.resolved.yaml").exists():
        cfg = load_config(parent.path / "config.resolved.yaml")
    tok_path = resolve_project_tokenizer(
        proj, checkpoint_dir=parent.path if parent else None, tokenizer_path=req.tokenizer_path
    )
    tok = Tokenizer.from_file(str(tok_path))

    from fit.data.tool_calls import compile_tools

    if req.tools and req.messages and req.template.preset == "qwen35_chat":
        from fit.posttrain.qwen_tools import render_tool_messages

        messages = render_tool_messages(req.messages, req.tools)
    else:
        messages = compile_tools(req.messages, req.tools)
    source_meta: dict[str, Any] = {"source": "inline"}
    if not messages:
        ds_path = _resolve_data_path(proj, req.dataset_path)
        if not ds_path:
            raise HTTPException(
                status_code=400,
                detail="Provide either 'messages' or 'dataset_path' to preview template mask.",
            )
        from itertools import islice

        from fit.data.conversations import iter_rows, normalize

        row = next(islice(iter_rows(Path(ds_path)), req.sample_index, None), None)
        if row is None:
            raise ValueError("No example at this index.")
        ex = normalize(row)
        messages = ex["messages"]
        if req.stage == "dpo":
            if "chosen" not in ex:
                raise ValueError("Choose a preference dataset for DPO.")
            messages = [*messages, {"role": "assistant", "content": ex["chosen"]}]
        source_meta = {
            "source": "dataset_dpo_chosen" if req.stage == "dpo" else "dataset_sft",
            "sample_index": req.sample_index,
            "line_number": req.sample_index + 1,
        }

    eff_max_seq = (
        int(req.max_seq_len) if req.max_seq_len is not None else int(cfg.data.packing.seq_len)
    )
    preview = build_mask_preview(
        messages,
        tok,
        req.template,
        special_tokens=list(cfg.data.tokenizer.special_tokens),
        max_seq_len=eff_max_seq,
    )
    preview["source"] = source_meta
    preview["messages"] = messages
    return preview


@router.post("/sft/launch")
def api_launch_sft(req: LaunchSFTRequest, request: Request) -> dict[str, Any]:
    proj = _resolve_project_dir(request, req.project_dir)
    train_p = _resolve_data_path(proj, req.dataset_path)
    if not train_p:
        raise HTTPException(status_code=400, detail="dataset_path is required")
    val_p = _resolve_data_path(proj, req.validation_path)

    # Pre-validate JSONL format and strict train/val separation before spawning detached worker
    try:
        validate_dataset_files("sft", train_p, val_p, sample_limit=1, enforce_separation=True)
    except DataLeakageError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parent = resolve_checkpoint(
        proj,
        checkpoint_id=req.parent_checkpoint_id,
        checkpoint_path=req.parent_checkpoint_path,
    )
    run_id = f"sft_{uuid.uuid4().hex[:10]}"
    sft_cfg = SFTConfig(
        parent_checkpoint_id=parent.id,
        parent_checkpoint_path=str(parent.path),
        dataset_path=train_p,
        validation_path=val_p,
        tokenizer_path=req.tokenizer_path,
        template=req.template,
        run_id=run_id,
        run_name=req.run_name or run_id,
        device=req.device,
        dtype=req.dtype,
        max_seq_len=req.max_seq_len,
        batch_size=req.batch_size,
        grad_accum_steps=req.grad_accum_steps,
        epochs=req.epochs,
        max_steps=req.max_steps,
        learning_rate=req.learning_rate,
        min_lr_ratio=req.min_lr_ratio,
        warmup_ratio=req.warmup_ratio,
        weight_decay=req.weight_decay,
        grad_clip_norm=req.grad_clip_norm,
        eval_every_steps=req.eval_every_steps,
        save_every_steps=req.save_every_steps,
        seed=req.seed,
        tuning_method=req.tuning_method,
        discouraged_scripts=req.discouraged_scripts,
        lora_rank=req.lora_rank,
        lora_alpha=req.lora_alpha,
        lora_dropout=req.lora_dropout,
        lora_targets=req.lora_targets,
        nf4_blocksize=req.nf4_blocksize,
        merge_on_save=req.merge_on_save,
    )

    if req.async_job:
        job = request.app.state.fit.supervisor.launch_job(
            proj,
            "posttrain_sft",
            sft_cfg.model_dump(mode="json"),
        )
        return {
            "async": True,
            "run_id": run_id,
            "parent_checkpoint": parent.to_dict(),
            "job": job,
        }

    result = run_sft(proj, sft_cfg)
    return {
        "async": False,
        "run_id": run_id,
        "parent_checkpoint": parent.to_dict(),
        "result": result,
    }


@router.post("/dpo/launch")
def api_launch_dpo(req: LaunchDPORequest, request: Request) -> dict[str, Any]:
    proj = _resolve_project_dir(request, req.project_dir)
    train_p = _resolve_data_path(proj, req.dataset_path)
    if not train_p:
        raise HTTPException(status_code=400, detail="dataset_path is required")
    val_p = _resolve_data_path(proj, req.validation_path)

    try:
        validate_dataset_files("dpo", train_p, val_p, sample_limit=1, enforce_separation=True)
    except DataLeakageError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parent = resolve_checkpoint(
        proj,
        checkpoint_id=req.parent_checkpoint_id,
        checkpoint_path=req.parent_checkpoint_path,
    )
    ref_ckpt = (
        resolve_checkpoint(
            proj,
            checkpoint_id=req.reference_checkpoint_id,
            checkpoint_path=req.reference_checkpoint_path,
        )
        if (req.reference_checkpoint_id or req.reference_checkpoint_path)
        else parent
    )
    run_id = f"dpo_{uuid.uuid4().hex[:10]}"
    dpo_cfg = DPOConfig(
        parent_checkpoint_id=parent.id,
        parent_checkpoint_path=str(parent.path),
        reference_checkpoint_id=ref_ckpt.id,
        reference_checkpoint_path=str(ref_ckpt.path),
        dataset_path=train_p,
        validation_path=val_p,
        tokenizer_path=req.tokenizer_path,
        template=req.template,
        run_id=run_id,
        run_name=req.run_name or run_id,
        device=req.device,
        dtype=req.dtype,
        max_seq_len=req.max_seq_len,
        beta=req.beta,
        label_smoothing=req.label_smoothing,
        average_log_prob=req.average_log_prob,
        precompute_ref_logprobs=req.precompute_ref_logprobs,
        batch_size=req.batch_size,
        grad_accum_steps=req.grad_accum_steps,
        epochs=req.epochs,
        max_steps=req.max_steps,
        learning_rate=req.learning_rate,
        min_lr_ratio=req.min_lr_ratio,
        warmup_ratio=req.warmup_ratio,
        weight_decay=req.weight_decay,
        grad_clip_norm=req.grad_clip_norm,
        eval_every_steps=req.eval_every_steps,
        save_every_steps=req.save_every_steps,
        seed=req.seed,
        tuning_method=req.tuning_method,
        lora_rank=req.lora_rank,
        lora_alpha=req.lora_alpha,
        lora_dropout=req.lora_dropout,
        lora_targets=req.lora_targets,
        nf4_blocksize=req.nf4_blocksize,
        merge_on_save=req.merge_on_save,
    )

    if req.async_job:
        job = request.app.state.fit.supervisor.launch_job(
            proj,
            "posttrain_dpo",
            dpo_cfg.model_dump(mode="json"),
        )
        return {
            "async": True,
            "run_id": run_id,
            "parent_checkpoint": parent.to_dict(),
            "reference_checkpoint": ref_ckpt.to_dict(),
            "job": job,
        }

    result = run_dpo(proj, dpo_cfg)
    return {
        "async": False,
        "run_id": run_id,
        "parent_checkpoint": parent.to_dict(),
        "reference_checkpoint": ref_ckpt.to_dict(),
        "result": result,
    }


@router.get("/jobs")
def api_list_posttrain_jobs(
    request: Request,
    project_dir: str | None = Query(default=None),
    kind: str | None = Query(default=None),
    include_metrics: bool = Query(default=False),
) -> dict[str, Any]:
    proj = _resolve_project_dir(request, project_dir)
    all_jobs = request.app.state.fit.supervisor.list_jobs(proj)
    allowed = (kind,) if kind in _POSTTRAIN_JOB_KINDS else _POSTTRAIN_JOB_KINDS
    filtered = [j for j in all_jobs if j.get("kind") in allowed]
    if include_metrics:
        for job in filtered:
            job["metrics"] = _read_run_scalar_history(proj, job.get("run_id"))
    return {"project_dir": str(proj), "jobs": filtered}


@router.get("/jobs/{job_id}")
def api_get_posttrain_job(
    job_id: str,
    request: Request,
    project_dir: str | None = Query(default=None),
    log_limit: int = Query(default=200, ge=1, le=2000),
) -> dict[str, Any]:
    proj = _resolve_project_dir(request, project_dir)
    all_jobs = request.app.state.fit.supervisor.list_jobs(proj)
    target = next((j for j in all_jobs if j.get("job_id") == job_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    job_dir = proj / "jobs" / job_id
    return {
        "job": target,
        "logs": _read_job_logs(job_dir, limit=log_limit),
        "metrics": _read_run_scalar_history(proj, target.get("run_id")),
    }


@router.post("/jobs/{job_id}/cancel")
def api_cancel_posttrain_job(
    job_id: str,
    request: Request,
    req: CancelPostTrainJobRequest | None = None,
) -> dict[str, Any]:
    proj = _resolve_project_dir(request, req.project_dir if req else None)
    force = bool(req.force) if req is not None else False
    return request.app.state.fit.supervisor.cancel_job(proj, job_id, force=force)


@router.post("/chat/generate")
def api_chat_generate(req: ChatGenerateRequest, request: Request) -> dict[str, Any]:
    proj = _resolve_project_dir(request, req.project_dir)
    gen_cfg = GenerationConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        repetition_penalty=req.repetition_penalty,
        seed=req.seed,
        device=req.device,
        dtype=req.dtype,
        use_mtp=req.use_mtp,
        mtp_steps=req.mtp_steps,
        thinking_level=req.thinking_level,
    )
    from fit.data.tool_calls import compile_tools, parse_reply

    messages = req.messages
    if req.tools and req.system_prompt and messages and messages[0].get("role") != "system":
        messages = [{"role": "system", "content": req.system_prompt}, *messages]
    native = bool(req.tools and req.template and req.template.preset == "qwen35_chat")
    if req.tools and (req.template is None or req.template.preset == "auto_chat"):
        info = resolve_checkpoint(
            proj, checkpoint_id=req.checkpoint_id, checkpoint_path=req.checkpoint_path
        )
        caps = info.capabilities or {}
        native = (
            ((info.posttrain_meta or {}).get("chat_template") or {}).get("preset") == "qwen35_chat"
            or caps.get("default_chat_preset") == "qwen35_chat"
            or str(caps.get("model_type") or "").lower() in ("qwen3_5", "qwen3_5_text")
        )
    if native:
        from fit.posttrain.qwen_tools import parse_tool_reply, render_tool_messages

        prepared = render_tool_messages(messages, req.tools, prompt=True)
    else:
        prepared = compile_tools(messages, req.tools, prompt=True)
    if not prepared or any(
        m.get("role") not in ("system", "assistant", "user")
        or not isinstance(m.get("content"), str)
        for m in prepared
    ):
        raise ValueError("Chat messages need a role and text content.")
    eff_template = req.template
    if native and (eff_template is None or eff_template.preset == "auto_chat"):
        eff_template = ChatTemplateConfig(preset="qwen35_chat")
    result = generate_chat_reply(
        proj,
        prepared,
        checkpoint_id=req.checkpoint_id,
        checkpoint_path=req.checkpoint_path,
        template=eff_template,
        system_prompt=None if req.tools else req.system_prompt,
        generation=gen_cfg,
    )
    calls = parse_tool_reply(result["reply"], req.tools) if native else parse_reply(result["reply"])
    if calls and not native:
        try:
            compile_tools([{"role": "assistant", "tool_calls": calls}], req.tools)
        except ValueError:
            calls = []
    result["tool_calls"] = calls
    return result


@router.post("/eval/compare")
def api_compare_checkpoints(req: CompareCheckpointsRequest, request: Request) -> dict[str, Any]:
    proj = _resolve_project_dir(request, req.project_dir)
    gen_cfg = GenerationConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        repetition_penalty=req.repetition_penalty,
        seed=req.seed,
        device=req.device,
        dtype=req.dtype,
        use_mtp=req.use_mtp,
        mtp_steps=req.mtp_steps,
        thinking_level=req.thinking_level,
    )
    if req.async_job:
        job = request.app.state.fit.supervisor.launch_job(
            proj,
            "posttrain_compare",
            {
                "checkpoints": req.checkpoints,
                "prompts": req.prompts,
                "template": req.template.model_dump(mode="json") if req.template else None,
                "use_checkpoint_template": req.use_checkpoint_template,
                "system_prompt": req.system_prompt,
                "generation": gen_cfg.model_dump(mode="json"),
                "persist": req.persist,
            },
        )
        return {"async": True, "job": job}

    report = compare_checkpoints(
        proj,
        checkpoints=req.checkpoints,
        prompts=req.prompts,
        template=req.template,
        use_checkpoint_template=req.use_checkpoint_template,
        system_prompt=req.system_prompt,
        generation=gen_cfg,
        persist=req.persist,
    )
    return {"async": False, "comparison": report}


@router.get("/pretrained/catalog")
def api_pretrained_catalog() -> dict[str, Any]:
    from fit.posttrain.pretrained import POPULAR_PRETRAINED_MODELS

    return {"models": POPULAR_PRETRAINED_MODELS}


@router.get("/pretrained/search")
def api_search_pretrained(
    request: Request,
    q: str = Query(default=""),
    limit: int = Query(default=24, ge=1, le=50),
) -> dict[str, Any]:
    from fit.posttrain.pretrained import search_hf_models

    hf_token = request.headers.get("x-hf-token", "").strip() or None
    try:
        models = search_hf_models(q, limit=limit, hf_token=hf_token)
        return {"query": q, "models": models}
    except Exception:  # noqa: BLE001 - avoid leaking HF tokens in error strings
        raise HTTPException(
            status_code=502,
            detail="Failed to query Hugging Face Hub. Check your network connection or token.",
        ) from None


@router.post("/pretrained/inspect")
def api_inspect_pretrained(req: InspectPretrainedRequest, request: Request) -> dict[str, Any]:
    from fit.posttrain.pretrained import inspect_pretrained_source

    hf_token = request.headers.get("x-hf-token", "").strip() or None
    try:
        return inspect_pretrained_source(
            req.source,
            source_kind=req.source_kind,
            hf_token=hf_token,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail="Could not inspect model weights. Check the repo ID, local path, network, or token.",
        ) from None


@router.post("/arch-adapt/launch")
def api_launch_arch_adapt(req: LaunchArchAdaptRequest, request: Request) -> dict[str, Any]:
    from fit.posttrain.arch_adapt import ArchAdaptConfig, run_arch_adapt

    proj = _resolve_project_dir(request, req.project_dir)
    ds_p = _resolve_data_path(proj, req.dataset_path)
    val_p = _resolve_data_path(proj, req.validation_path)
    parent = resolve_checkpoint(
        proj,
        checkpoint_id=req.parent_checkpoint_id,
        checkpoint_path=req.parent_checkpoint_path,
    )
    run_id = f"arch_{uuid.uuid4().hex[:10]}"
    adapt_cfg = ArchAdaptConfig(
        parent_checkpoint_id=parent.id,
        parent_checkpoint_path=str(parent.path),
        enable_loop=req.enable_loop,
        loop_count=req.loop_count,
        loop_start_layer=req.loop_start_layer,
        loop_end_layer=req.loop_end_layer,
        loop_gate=req.loop_gate,
        loop_step_embedding=req.loop_step_embedding,
        enable_mtp=req.enable_mtp,
        mtp_num_predict=req.mtp_num_predict,
        mtp_loss_weight=req.mtp_loss_weight,
        mtp_init_from_last_layer=req.mtp_init_from_last_layer,
        tuning_mode=req.tuning_mode,
        quantize_base_4bit=req.quantize_base_4bit,
        lora_rank=req.lora_rank,
        lora_alpha=req.lora_alpha,
        lora_dropout=req.lora_dropout,
        nf4_blocksize=req.nf4_blocksize,
        merge_on_save=req.merge_on_save,
        dataset_path=ds_p,
        validation_path=val_p,
        tokenizer_path=req.tokenizer_path,
        template=req.template,
        max_seq_len=req.max_seq_len,
        batch_size=req.batch_size,
        grad_accum_steps=req.grad_accum_steps,
        max_steps=req.max_steps,
        learning_rate=req.learning_rate,
        device=req.device,
        dtype=req.dtype,
        seed=req.seed,
        run_id=run_id,
        run_name=req.run_name or run_id,
    )
    if req.async_job:
        job = request.app.state.fit.supervisor.launch_job(
            proj, "posttrain_arch_adapt", adapt_cfg.model_dump(mode="json")
        )
        return {"async": True, "run_id": run_id, "parent_checkpoint": parent.to_dict(), "job": job}
    try:
        result = run_arch_adapt(proj, adapt_cfg)
        return {
            "async": False,
            "run_id": run_id,
            "parent_checkpoint": parent.to_dict(),
            "result": result,
        }
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/pretrained/import")
def api_import_pretrained(req: ImportPretrainedRequest, request: Request) -> dict[str, Any]:
    from fit.posttrain.pretrained import import_pretrained_hf

    proj = _resolve_project_dir(request, req.project_dir)
    hf_token = request.headers.get("x-hf-token", "").strip() or None
    if req.async_job and not hf_token:
        job = request.app.state.fit.supervisor.launch_job(
            proj,
            "posttrain_import_hf",
            {
                "source": req.source,
                "source_kind": req.source_kind,
                "name": req.name,
                "max_seq_len": int(req.max_seq_len),
            },
        )
        return {"async": True, "job": job}
    try:
        # Never write hf_token to disk job specs; execute directly in memory when a token is passed.
        result = import_pretrained_hf(
            proj,
            source=req.source,
            source_kind=req.source_kind,
            name=req.name,
            hf_token=hf_token,
            max_seq_len=int(req.max_seq_len),
        )
        return {"async": False, "result": result}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:  # noqa: BLE001 - avoid leaking HF tokens in upstream error strings
        raise HTTPException(
            status_code=502,
            detail="Model download/import failed. Check the repo ID, local path, network, and token permissions.",
        ) from None


@router.post("/qat/launch")
def api_launch_qat(req: LaunchQATRequest, request: Request) -> dict[str, Any]:
    from fit.posttrain.qat import QATConfig, run_qat

    proj = _resolve_project_dir(request, req.project_dir)
    train_p = _resolve_data_path(proj, req.dataset_path)
    if not train_p:
        raise HTTPException(status_code=400, detail="dataset_path is required")
    val_p = _resolve_data_path(proj, req.validation_path)
    parent = resolve_checkpoint(
        proj,
        checkpoint_id=req.parent_checkpoint_id,
        checkpoint_path=req.parent_checkpoint_path,
    )
    run_id = f"qat_{uuid.uuid4().hex[:10]}"
    qat_cfg = QATConfig(
        parent_checkpoint_id=parent.id,
        parent_checkpoint_path=str(parent.path),
        dataset_path=train_p,
        validation_path=val_p,
        tokenizer_path=req.tokenizer_path,
        template=req.template,
        scheme=req.scheme,
        group_size=req.group_size,
        qat_warmup_steps=req.qat_warmup_steps,
        use_lora=req.use_lora,
        lora_rank=req.lora_rank,
        batch_size=req.batch_size,
        grad_accum_steps=req.grad_accum_steps,
        epochs=req.epochs,
        max_steps=req.max_steps,
        learning_rate=req.learning_rate,
        max_seq_len=req.max_seq_len,
        device=req.device,
        dtype=req.dtype,
        seed=req.seed,
        run_id=run_id,
        run_name=req.run_name or run_id,
    )
    if req.async_job:
        job = request.app.state.fit.supervisor.launch_job(
            proj, "posttrain_qat", qat_cfg.model_dump(mode="json")
        )
        return {"async": True, "run_id": run_id, "job": job}
    return {"async": False, "run_id": run_id, "result": run_qat(proj, qat_cfg)}


@router.post("/prune/launch")
def api_launch_prune(req: LaunchPruneRequest, request: Request) -> dict[str, Any]:
    from fit.posttrain.pruning import PruneConfig, run_prune

    proj = _resolve_project_dir(request, req.project_dir)
    calib_p = _resolve_data_path(proj, req.calibration_path)
    parent = resolve_checkpoint(
        proj,
        checkpoint_id=req.parent_checkpoint_id,
        checkpoint_path=req.parent_checkpoint_path,
    )
    run_id = f"prune_{uuid.uuid4().hex[:10]}"
    prune_cfg = PruneConfig(
        parent_checkpoint_id=parent.id,
        parent_checkpoint_path=str(parent.path),
        method=req.method,
        sparsity=req.sparsity,
        pattern_2_4=req.pattern_2_4,
        drop_layers=req.drop_layers,
        width_keep_ratio=req.width_keep_ratio,
        calibration_path=calib_p,
        calibration_samples=req.calibration_samples,
        max_seq_len=req.max_seq_len,
        device=req.device,
        dtype=req.dtype,
        run_id=run_id,
        run_name=req.run_name or run_id,
    )
    if req.async_job:
        job = request.app.state.fit.supervisor.launch_job(
            proj, "posttrain_prune", prune_cfg.model_dump(mode="json")
        )
        return {"async": True, "run_id": run_id, "job": job}
    return {"async": False, "run_id": run_id, "result": run_prune(proj, prune_cfg)}


@router.post("/adapters/merge")
def api_merge_adapter(req: MergeAdapterRequest, request: Request) -> dict[str, Any]:
    from fit.posttrain.checkpoints import merge_adapter_checkpoint

    proj = _resolve_project_dir(request, req.project_dir)
    try:
        ckpt = merge_adapter_checkpoint(
            proj,
            req.checkpoint_id,
            output_name=req.output_name,
            device=req.device,
            dtype=req.dtype,
        )
        return {"checkpoint": ckpt.to_dict()}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/eval/comparisons")
def api_list_comparisons(
    request: Request,
    project_dir: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    proj = _resolve_project_dir(request, project_dir)
    return {"project_dir": str(proj), "comparisons": list_comparisons(proj, limit=limit)}


__all__ = ["router"]
