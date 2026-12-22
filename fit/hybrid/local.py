"""Turn a cooled safetensors export into a separate FIT project and evaluate chat."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from fit.config.composer import dump_yaml, load_config
from fit.core.lineage import register_project, sha256
from fit.hybrid.prepare import atomic
from fit.modeling.transformer import DecoderOnlyLM
from fit.telemetry.storage import TelemetryStorage


def import_project(source, project):
    cfg = load_config(source / "config.resolved.yaml")
    cfg.project.name = project.name
    cfg.project.workspace_dir = "."
    cfg.presets.model = "custom"
    state = json.loads((source / "trainer_state.json").read_bytes())
    step = int(state["step"])
    path = source / "model.safetensors"
    weights = load_file(path)
    with torch.device("meta"):
        check = DecoderOnlyLM(cfg)
    check.load_state_dict(weights, strict=True, assign=True)
    digest = sha256(path)
    state.update(
        checkpoint_id=digest, run_id="hybrid", tokenizer_sha256=sha256(source / "tokenizer.json")
    )
    project.mkdir(parents=True, exist_ok=False)
    ckpt = project / "checkpoints" / "hybrid" / f"step_{step:08}"
    ckpt.mkdir(parents=True)
    torch.save(weights, ckpt / "model.pt")
    shutil.copyfile(source / "tokenizer.json", ckpt / "tokenizer.json")
    atomic(ckpt / "trainer_state.json", state)
    yaml = dump_yaml(cfg)
    (ckpt / "config.resolved.yaml").write_text(yaml, "utf8")
    with TelemetryStorage(project / "fit.db") as db:
        key = register_project(db.conn, project, cfg.model_dump(mode="python"))
        db.create_run(
            run_id="hybrid",
            project_id=key,
            name="Imported Thai base",
            mode="pretrain",
            model_preset=cfg.presets.model,
            language_preset=cfg.presets.language,
            status="completed",
            device="cpu",
            config_yaml=yaml,
        )
        db.record_checkpoint(
            checkpoint_id=digest,
            run_id="hybrid",
            step=step,
            tokens_seen=int(state["tokens_seen"]),
            phase="pretrain",
            path=ckpt.relative_to(project).as_posix(),
            is_milestone=True,
            disk_bytes=sum(f.stat().st_size for f in ckpt.iterdir()),
        )
    (project / "fit.yaml").write_text(yaml, "utf8")
    return ckpt


@torch.no_grad()
def evaluate(project, validation, checkpoint=None, device="cuda:0", max_new=96):
    from fit.posttrain.chat import GenerationConfig, _generate_with_loaded
    from fit.posttrain.checkpoints import load_model_for_posttrain
    from fit.posttrain.data import load_sft_jsonl
    from fit.posttrain.sft import _tokenize_sft_examples, evaluate_sft_validation
    from fit.posttrain.template import get_template_preset

    loaded = load_model_for_posttrain(project, checkpoint_path=checkpoint, device=device)
    loaded.model.eval()
    template = get_template_preset("thai_chat")
    samples, skipped = _tokenize_sft_examples(
        load_sft_jsonl(validation),
        tokenizer=loaded.tokenizer,
        template=template,
        special_tokens=list(loaded.config.data.tokenizer.special_tokens),
        max_seq_len=loaded.config.data.packing.seq_len,
    )
    if not samples:
        raise ValueError("No supervised validation tokens")
    metrics = evaluate_sft_validation(
        loaded.model,
        samples,
        batch_size=1,
        pad_id=samples[0].special_ids.pad_id,
        device=loaded.device,
    )
    dialogs = []
    for turns in [
        ("ฉันชื่อเมย์และมีแมวสองตัว ช่วยทักทายฉันหน่อย", "ฉันชื่ออะไร และมีแมวกี่ตัว"),
        ("ทำไมฝนจึงตก อธิบายให้เด็กเข้าใจหน่อย", "สรุปคำตอบเมื่อกี้ให้เหลือประโยคเดียว"),
    ]:
        messages = []
        for prompt in turns:
            messages.append({"role": "user", "content": prompt})
            answer = _generate_with_loaded(
                loaded,
                messages,
                template=template,
                gen_cfg=GenerationConfig(temperature=0, max_new_tokens=max_new, seed=470),
            )
            messages = answer["messages"]
            if not answer["reply"].strip():
                break
        dialogs.append(messages)
    result = {
        "checkpoint": loaded.checkpoint_id,
        "metrics": metrics,
        "skipped": skipped,
        "dialogs": dialogs,
    }
    atomic(project / "thai-eval.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    sub = p.add_subparsers(dest="task", required=True)
    sub.add_parser("import").add_argument("--source", type=Path, required=True)
    e = sub.add_parser("eval")
    e.add_argument("--validation", type=Path, required=True)
    e.add_argument("--checkpoint", type=Path)
    e.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    from fit.hybrid.activity import track

    with track(args.project, args.task):
        if args.task == "import":
            print(import_project(args.source, args.project))
        else:
            print(
                json.dumps(
                    evaluate(args.project, args.validation, args.checkpoint, args.device),
                    ensure_ascii=False,
                    indent=2,
                )
            )
