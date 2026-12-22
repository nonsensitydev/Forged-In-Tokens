"""Core tests for conversational post-training: templates, masking, leakage, CPU SFT/DPO, and chat."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import closing
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from fit.config.composer import compose, dump_yaml
from fit.core import lineage
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.chat import (
    GenerationConfig,
    clear_model_cache,
    compare_checkpoints,
    generate_chat_reply,
)
from fit.posttrain.checkpoints import list_project_checkpoints, load_model_for_posttrain
from fit.posttrain.data import (
    DataLeakageError,
    assert_train_val_separation,
    load_dpo_jsonl,
    load_sft_jsonl,
    validate_dataset_files,
)
from fit.posttrain.dpo import DPOConfig, run_dpo
from fit.posttrain.sft import SFTConfig, run_sft
from fit.posttrain.template import (
    ChatTemplateConfig,
    build_mask_preview,
    get_template_preset,
    render_conversation,
    render_prompt,
)
from fit.telemetry.storage import TelemetryStorage


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_tiny_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a tiny valid CPU FIT project with a real BPE tokenizer and pretrained checkpoint."""
    proj = tmp_path / "tiny_proj"
    proj.mkdir(parents=True, exist_ok=True)

    # Train a tiny real byte-level BPE tokenizer covering English + Thai + headers
    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    corpus = [
        "System:\nUser:\nAssistant:\nระบบ:\nผู้ใช้:\nผู้ช่วย:\n",
        "Hello world how are you doing today? I am a helpful assistant.",
        "What is the capital of Thailand? Bangkok is the capital of Thailand.",
        "Explain gravity simply. Gravity pulls objects with mass toward each other.",
        "สวัสดีครับ ยินดีที่ได้ช่วยเหลือคุณครับ กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย",
        "การนอนหลับช่วยให้สมองฟื้นฟูและเสริมความจำ ควรนอนวันละ 7 ถึง 9 ชั่วโมงครับ",
        "Short clear helpful polite response versus noisy bad answer.",
    ] * 10
    trainer = BpeTrainer(
        vocab_size=512,
        min_frequency=1,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    actual_vocab = tok.get_vocab_size()
    # Ensure vocab_size matches config divisible by 16 (>= actual_vocab)
    cfg_vocab = ((actual_vocab + 15) // 16) * 16

    tok_dir = proj / "artifacts" / "tokenizer" / "tok_test"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_path = tok_dir / "tokenizer.json"
    tok.save(str(tok_path))

    cfg = compose(
        model="custom",
        language="th_en",
        overrides={
            "project": {"name": "tiny_proj", "workspace_dir": str(proj)},
            "experiment": {"device": "cpu", "seed": 42, "run_name": "base_pretrain"},
            "data": {
                "tokenizer": {
                    "vocab_size": cfg_vocab,
                    "special_tokens": ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
                },
                "packing": {"seq_len": 128, "shard_tokens": 1024, "val_holdout_mb": 0.05},
            },
            "model": {
                "d_model": 64,
                "n_layers": 2,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 16,
                "mlp_hidden_dim": 128,
                "tie_embeddings": True,
            },
            "precision_and_kernels": {
                "compute_dtype": "float32",
                "fp8_backend": "none",
                "grad_checkpointing": "none",
                "fused_kernels": {
                    "liger_rmsnorm": False,
                    "liger_rope": False,
                    "liger_swiglu": False,
                    "fused_linear_ce": "eager",
                },
            },
            "optimizer": {
                "batch": {"target_tokens_per_step": 128, "micro_batch_size": 1},
                "schedule": {"total_tokens": 1024, "warmup_tokens": 64},
            },
        },
    )
    (proj / "fit.yaml").write_text(dump_yaml(cfg), encoding="utf-8")

    # Save a real pretrained checkpoint and register it in fit.db
    torch.manual_seed(42)
    model = DecoderOnlyLM(cfg)
    ckpt_dir = proj / "checkpoints" / "run_base001" / "step_00000010"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "model.pt")
    (ckpt_dir / "config.resolved.yaml").write_text(dump_yaml(cfg), encoding="utf-8")
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "checkpoint_id": "ckpt_run_base001_s00000010",
                "run_id": "run_base001",
                "parent_id": None,
                "step": 10,
                "tokens_seen": 1024,
                "phase": "complete",
            }
        ),
        encoding="utf-8",
    )

    with closing(TelemetryStorage(proj / "fit.db")) as store:
        pid = lineage.register_project(store.conn, proj, cfg.model_dump(mode="python"))
        store.record_artifact(
            artifact_id="tok_test",
            project_id=pid,
            kind="tokenizer",
            name="tok_test",
            path=tok_dir.relative_to(proj).as_posix(),
            sha256=_sha256_file(tok_path),
            stats={"vocab_size": actual_vocab},
        )
        store.create_run(
            run_id="run_base001",
            project_id=pid,
            name="base_pretrain",
            mode="scratch",
            model_preset="custom",
            language_preset="th_en",
            status="completed",
            device="cpu",
            config_yaml=dump_yaml(cfg),
        )
        store.record_checkpoint(
            checkpoint_id="ckpt_run_base001_s00000010",
            run_id="run_base001",
            step=10,
            tokens_seen=1024,
            phase="complete",
            path=ckpt_dir.relative_to(proj).as_posix(),
            parent_id=None,
            is_milestone=True,
        )

    return proj, ckpt_dir, tok_path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def test_chat_template_exact_assistant_only_mask_and_no_vocab_resize(tmp_path: Path) -> None:
    _proj, _ckpt, tok_path = _create_tiny_project(tmp_path)
    tok = Tokenizer.from_file(str(tok_path))
    vocab_before = tok.get_vocab_size()

    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "สวัสดีครับ"},
        {"role": "assistant", "content": "สวัสดีครับ ยินดีครับ"},
        {"role": "user", "content": "Capital of Thailand?"},
        {"role": "assistant", "content": "Bangkok"},
    ]

    tmpl = get_template_preset("thai_chat")
    rendered = render_conversation(messages, tok, tmpl, max_seq_len=128)
    preview = build_mask_preview(messages, tok, tmpl, max_seq_len=128)

    # Vocab size strictly untouched
    assert tok.get_vocab_size() == vocab_before
    assert preview["summary"]["vocab_resized"] is False

    # BOS at start (masked), real EOS at end of BOTH assistant turns (supervised)
    bos_id = rendered.special_ids.bos_id
    eos_id = rendered.special_ids.eos_id
    assert rendered.token_ids[0] == bos_id
    assert rendered.loss_mask[0] == 0
    assert rendered.token_ids[-1] == eos_id
    assert rendered.loss_mask[-1] == 1

    eos_positions = [i for i, tid in enumerate(rendered.token_ids) if tid == eos_id]
    assert len(eos_positions) == 2
    assert all(rendered.loss_mask[pos] == 1 for pos in eos_positions)

    # Every non-assistant span is strictly masked (-100 in targets)
    for span in rendered.spans:
        if span.role != "assistant" or span.segment == "header":
            assert span.supervised is False
            if span.index > 0:
                assert rendered.targets[span.index - 1] == -100
        else:
            assert span.supervised is True
            assert rendered.targets[span.index - 1] == span.token_id

    # Preview summary matches training tensors identically
    assert preview["summary"]["supervised_tokens"] == sum(t != -100 for t in rendered.targets)
    assert preview["summary"]["total_tokens"] == len(rendered.token_ids)

    # Prompt rendering matches exact prefix before final assistant response
    prompt_ids, _prompt_text, _ = render_prompt(messages[:-1], tok, tmpl)
    assert rendered.token_ids[: len(prompt_ids)] == prompt_ids


def test_dataset_validation_and_strict_leakage_separation(tmp_path: Path) -> None:
    sft_train = _write_jsonl(
        tmp_path / "sft_train.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "content": "4"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "สวัสดีครับ"},
                    {"role": "assistant", "content": "สวัสดีครับ ยินดีครับ"},
                ]
            },
        ],
    )
    sft_val_clean = _write_jsonl(
        tmp_path / "sft_val_clean.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "Capital of Thailand?"},
                    {"role": "assistant", "content": "Bangkok"},
                ]
            }
        ],
    )
    sft_val_overlap = _write_jsonl(
        tmp_path / "sft_val_overlap.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "What  is 2 + 2?"},
                    {"role": "assistant", "content": "Different answer but leaked prompt"},
                ]
            }
        ],
    )

    clean_rep = validate_dataset_files(
        "sft", sft_train, sft_val_clean, enforce_separation=True
    )
    assert clean_rep["valid"] is True
    assert clean_rep["separation"]["separated"] is True

    # Same file rejected
    with pytest.raises(DataLeakageError, match="same file"):
        assert_train_val_separation(
            load_sft_jsonl(sft_train),
            load_sft_jsonl(sft_train),
            train_path=sft_train,
            val_path=sft_train,
        )

    # Prompt overlap rejected
    with pytest.raises(DataLeakageError, match="prompt overlap"):
        validate_dataset_files("sft", sft_train, sft_val_overlap, enforce_separation=True)

    # DPO validation rejects prompt not ending with user
    bad_dpo = _write_jsonl(
        tmp_path / "bad_dpo.jsonl",
        [
            {
                "messages": [{"role": "assistant", "content": "oops"}],
                "chosen": "good",
                "rejected": "bad",
            }
        ],
    )
    with pytest.raises(ValueError, match="must end with role='user'"):
        load_dpo_jsonl(bad_dpo)


def test_real_cpu_sft_dpo_branching_and_multiturn_chat_compare(tmp_path: Path) -> None:
    clear_model_cache()
    proj, base_ckpt_dir, _tok_path = _create_tiny_project(tmp_path)
    base_model_hash_before = _sha256_file(base_ckpt_dir / "model.pt")
    base_state_hash_before = _sha256_file(base_ckpt_dir / "trainer_state.json")

    sft_train = _write_jsonl(
        tmp_path / "sft_train.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "What is the capital of Thailand?"},
                    {"role": "assistant", "content": "Bangkok is the capital of Thailand."},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "สวัสดีครับ"},
                    {"role": "assistant", "content": "สวัสดีครับ ยินดีที่ได้ช่วยเหลือคุณครับ"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Explain gravity simply."},
                    {
                        "role": "assistant",
                        "content": "Gravity pulls objects with mass toward each other.",
                    },
                ]
            },
        ],
    )
    sft_val = _write_jsonl(
        tmp_path / "sft_val.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "Hello world how are you doing today?"},
                    {"role": "assistant", "content": "I am a helpful assistant."},
                ]
            }
        ],
    )

    tmpl = ChatTemplateConfig(preset="default_chat")
    sft_res = run_sft(
        proj,
        SFTConfig(
            parent_checkpoint_id="ckpt_run_base001_s00000010",
            dataset_path=str(sft_train),
            validation_path=str(sft_val),
            template=tmpl,
            device="cpu",
            dtype="float32",
            max_seq_len=96,
            batch_size=2,
            grad_accum_steps=1,
            max_steps=8,
            learning_rate=5e-3,
            eval_every_steps=4,
            save_every_steps=8,
            seed=7,
        ),
    )

    assert sft_res["status"] == "completed"
    assert sft_res["vocab_resized"] is False
    assert sft_res["steps_completed"] == 8
    assert sft_res["final_loss"] < sft_res["initial_loss"]
    assert "val_loss" in sft_res["val_metrics"]
    assert sft_res["checkpoint"] is not None

    sft_ckpt_dir = Path(sft_res["checkpoint"]["abs_path"])
    assert sft_ckpt_dir.resolve() != base_ckpt_dir.resolve()
    assert (sft_ckpt_dir / "model.pt").is_file()
    assert (sft_ckpt_dir / "posttrain_meta.json").is_file()

    # Parent checkpoint must be completely untouched
    assert _sha256_file(base_ckpt_dir / "model.pt") == base_model_hash_before
    assert _sha256_file(base_ckpt_dir / "trainer_state.json") == base_state_hash_before

    # Verify SFT weights actually changed relative to parent
    base_sd = torch.load(base_ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
    sft_sd = torch.load(sft_ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
    assert any(not torch.equal(base_sd[k], sft_sd[k]) for k in base_sd)
    sft_model_hash_before_dpo = _sha256_file(sft_ckpt_dir / "model.pt")

    # Real CPU DPO from the branched SFT checkpoint with frozen reference
    dpo_train = _write_jsonl(
        tmp_path / "dpo_train.jsonl",
        [
            {
                "messages": [{"role": "user", "content": "What is the capital of Thailand?"}],
                "chosen": "Bangkok is the capital of Thailand.",
                "rejected": "noisy bad answer",
            },
            {
                "messages": [{"role": "user", "content": "สวัสดีครับ"}],
                "chosen": "สวัสดีครับ ยินดีที่ได้ช่วยเหลือคุณครับ",
                "rejected": "noisy bad answer",
            },
        ],
    )
    dpo_val = _write_jsonl(
        tmp_path / "dpo_val.jsonl",
        [
            {
                "messages": [{"role": "user", "content": "Explain gravity simply."}],
                "chosen": "Gravity pulls objects with mass toward each other.",
                "rejected": "noisy bad answer",
            }
        ],
    )

    dpo_res = run_dpo(
        proj,
        DPOConfig(
            parent_checkpoint_id=sft_res["checkpoint"]["id"],
            dataset_path=str(dpo_train),
            validation_path=str(dpo_val),
            template=tmpl,
            device="cpu",
            dtype="float32",
            max_seq_len=96,
            beta=0.1,
            batch_size=2,
            max_steps=5,
            learning_rate=2e-3,
            eval_every_steps=5,
            save_every_steps=5,
            seed=11,
        ),
    )

    assert dpo_res["status"] == "completed"
    assert dpo_res["reference_frozen_verified"] is True
    assert dpo_res["reference_checkpoint_id"] == sft_res["checkpoint"]["id"]
    assert dpo_res["final_loss"] is not None
    assert "val_dpo_loss" in dpo_res["val_metrics"]
    assert dpo_res["checkpoint"] is not None

    dpo_ckpt_dir = Path(dpo_res["checkpoint"]["abs_path"])
    assert dpo_ckpt_dir.resolve() != sft_ckpt_dir.resolve()
    assert _sha256_file(sft_ckpt_dir / "model.pt") == sft_model_hash_before_dpo

    # Verify lineage across all 3 checkpoints in project
    all_ckpts = list_project_checkpoints(proj)
    ids = [c.id for c in all_ckpts]
    assert "ckpt_run_base001_s00000010" in ids
    assert sft_res["checkpoint"]["id"] in ids
    assert dpo_res["checkpoint"]["id"] in ids

    # Real multi-turn chat generation (deterministic with seed)
    chat_msgs = [
        {"role": "user", "content": "สวัสดีครับ"},
        {"role": "assistant", "content": "สวัสดีครับ ยินดีครับ"},
        {"role": "user", "content": "What is the capital of Thailand?"},
    ]
    gen1 = generate_chat_reply(
        proj,
        chat_msgs,
        checkpoint_id=dpo_res["checkpoint"]["id"],
        generation=GenerationConfig(max_new_tokens=16, temperature=0.0, seed=123, device="cpu"),
    )
    gen2 = generate_chat_reply(
        proj,
        chat_msgs,
        checkpoint_id=dpo_res["checkpoint"]["id"],
        generation=GenerationConfig(max_new_tokens=16, temperature=0.0, seed=123, device="cpu"),
    )
    assert gen1["reply"] == gen2["reply"]
    assert gen1["stopped_by"] in ("eos", "stop_string", "max_new_tokens")
    assert len(gen1["messages"]) == len(chat_msgs) + 1

    # Side-by-side checkpoint comparison over identical prompts
    cmp_res = compare_checkpoints(
        proj,
        checkpoints=["ckpt_run_base001_s00000010", sft_res["checkpoint"]["id"], dpo_res["checkpoint"]["id"]],
        prompts=[
            {"id": "p1", "messages": [{"role": "user", "content": "What is the capital of Thailand?"}], "reference": "Bangkok is the capital of Thailand."},
            "สวัสดีครับ",
        ],
        generation=GenerationConfig(max_new_tokens=12, temperature=0.0, seed=99, device="cpu"),
        persist=True,
    )
    assert cmp_res["status"] == "completed"
    assert len(cmp_res["checkpoints"]) == 3
    assert len(cmp_res["rows"]) == 2
    assert Path(cmp_res["path"]).is_file()
    for row in cmp_res["rows"]:
        assert set(row["outputs"].keys()) == {
            "ckpt_run_base001_s00000010",
            sft_res["checkpoint"]["id"],
            dpo_res["checkpoint"]["id"],
        }
    assert cmp_res["rows"][0]["outputs"][sft_res["checkpoint"]["id"]]["reference_loss"] is not None
    clear_model_cache()


_THAI_PROJ_ENV = os.environ.get("FIT_LOCAL_THAI_PROJECT", "").strip()
_THAI_PROJ = Path(_THAI_PROJ_ENV) if _THAI_PROJ_ENV else None


@pytest.mark.skipif(
    not _THAI_PROJ or not (_THAI_PROJ / "fit.yaml").is_file(),
    reason="Set FIT_LOCAL_THAI_PROJECT to run local pretrained project check",
)
def test_readonly_compatibility_with_existing_thai_pretrained_project() -> None:
    """Verify read-only checkpoint discovery, tokenizer resolution, and Thai mask preview (zero writes)."""
    ckpts = list_project_checkpoints(_THAI_PROJ)
    assert len(ckpts) >= 1
    latest = ckpts[-1]
    assert (latest.path / "model.pt").is_file()

    # Load metadata + tokenizer only (do not run heavy training on the 113M model)
    from fit.posttrain.checkpoints import resolve_project_tokenizer

    tok_path = resolve_project_tokenizer(_THAI_PROJ, checkpoint_dir=latest.path)
    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == 32768

    tmpl = get_template_preset("thai_chat")
    preview = build_mask_preview(
        [
            {"role": "user", "content": "ประเทศไทยตั้งอยู่ที่ไหน?"},
            {"role": "assistant", "content": "ประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้ครับ"},
        ],
        tok,
        tmpl,
        max_seq_len=1024,
    )
    assert preview["summary"]["vocab_resized"] is False
    assert preview["summary"]["bos_token_id"] == 0
    assert preview["summary"]["eos_token_id"] == 1
    assert preview["summary"]["supervised_tokens"] > 0

    # Verify real checkpoint loads cleanly on CPU without vocab resize
    loaded = load_model_for_posttrain(
        _THAI_PROJ, checkpoint_id=latest.id, device="cpu", dtype="float32"
    )
    assert loaded.model.vocab_size == 32768
    assert loaded.checkpoint_id == latest.id
