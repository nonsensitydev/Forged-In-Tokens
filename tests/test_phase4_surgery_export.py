"""Phase 4 exit-gate tests: DUS/vocab surgery, HF safetensors parity, GGUF detection, MC eval, model card."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
import torch

from fit.config.composer import compose, load_config
from fit.data.packer import pack_dataset
from fit.data.records import Document
from fit.data.tokenizer_lab import train_tokenizer
from fit.export.gguf_export import export_gguf
from fit.export.hf_export import export_hf, load_hf_to_fit
from fit.export.model_card import generate_model_card
from fit.modeling.surgery import compute_dus_layer_map, cpt_load, depth_upscale, vocab_resize
from fit.modeling.transformer import DecoderOnlyLM
from fit.runtime.trainer import Trainer
from fit.telemetry import storage
from fit.telemetry.eval_suite import evaluate_jsonl_mc_benchmark


def _mini_6layer_project(root: Path, *, tie_embeddings: bool = True) -> tuple[Path, Path, Path]:
    cfg = compose(
        "custom",
        "th_en",
        {
            "experiment": {"device": "cpu", "seed": 77},
            "data": {
                "tokenizer": {"vocab_size": 512},
                "packing": {
                    "seq_len": 64,
                    "shard_tokens": 1024,
                    "val_splits": ["th", "en", "code_switch"],
                },
                "curriculum": [],
            },
            "model": {
                "d_model": 64,
                "n_layers": 6,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 16,
                "mlp_hidden_dim": 128,
                "tie_embeddings": tie_embeddings,
            },
            "precision_and_kernels": {
                "compute_dtype": "float32",
                "fp8_backend": "none",
                "torch_compile": {"enabled": False},
                "grad_checkpointing": "none",
            },
            "optimizer": {
                "width_auto_scale": False,
                "schedule": {"total_tokens": 64 * 8, "warmup_tokens": 64},
                "batch": {"target_tokens_per_step": 64, "micro_batch_size": 1},
            },
            "telemetry_and_watchdog": {
                "log_t0_every_steps": 1,
                "val_eval_every_steps": 2,
                "samples_every_steps": 2,
                "checkpoint_every_tokens": 128,
                "eval_val_splits": ["th", "en", "code_switch"],
            },
        },
    )
    root.mkdir(parents=True, exist_ok=True)
    docs = [
        Document(id=f"en_{i}", text=("English corpus research document text. " * 4), lang="en")
        for i in range(6)
    ] + [
        Document(id=f"th_{i}", text=("เอกสารวิจัยภาษาไทยสำหรับทดสอบระบบ " * 4), lang="th")
        for i in range(6)
    ]
    val_docs = [
        Document(id="ven", text="Validation English sentence.", lang="en"),
        Document(id="vth", text="ประโยคทดสอบภาษาไทย", lang="th"),
        Document(id="vmix", text="Code switch ทดสอบ English text", lang="mixed"),
    ]
    tok, _ = train_tokenizer(iter(docs), cfg.data.tokenizer.model_dump(mode="python"), seed=77)
    tok_path = root / "tokenizer.json"
    tok.save(str(tok_path))
    pack_dir = root / "pack"
    pack_dataset(
        tok, iter(docs), iter(val_docs), pack_dir, cfg.data.packing.model_dump(mode="python")
    )

    trainer = Trainer(
        root,
        cfg,
        pack_dir=pack_dir,
        tokenizer_path=tok_path,
        run_id="run_6l",
        max_steps=2,
        install_signal_handlers=False,
    )
    res = trainer.train()
    return Path(res["last_checkpoint"]), tok_path, pack_dir


def test_dus_expands_6_layers_to_10_layers_with_provenance(tmp_path: Path) -> None:
    ckpt_6l, _, _ = _mini_6layer_project(tmp_path / "proj")
    assert compute_dus_layer_map(6, 10) == [0, 1, 2, 3, 4, 1, 2, 3, 4, 5]

    out_10l = tmp_path / "proj" / "checkpoints" / "dus_10l"
    with closing(storage.TelemetryStorage(tmp_path / "proj" / "fit.db")) as store:
        prov = depth_upscale(
            ckpt_6l,
            out_10l,
            target_n_layers=10,
            storage=store,
            project_dir=tmp_path / "proj",
            run_id="run_6l",
        )
        assert prov["layer_map"] == [0, 1, 2, 3, 4, 1, 2, 3, 4, 5]
        ckpts = store.list_checkpoints("run_6l")
        assert any(c["phase"] == "dus" and c["parent_id"] is not None for c in ckpts)

    cfg_10l = load_config(out_10l / "config.resolved.yaml")
    assert cfg_10l.model.n_layers == 10
    assert cfg_10l.experiment.mode == "dus"

    sd_6 = torch.load(ckpt_6l / "model.pt", map_location="cpu", weights_only=True)
    sd_10 = torch.load(out_10l / "model.pt", map_location="cpu", weights_only=True)
    assert torch.equal(sd_10["layers.5.attn.q_proj.weight"], sd_6["layers.1.attn.q_proj.weight"])
    assert torch.equal(
        sd_10["layers.9.mlp.down_proj.weight"], sd_6["layers.5.mlp.down_proj.weight"]
    )

    model_10l = DecoderOnlyLM(cfg_10l)
    model_10l.load_state_dict(sd_10)
    x = torch.randint(0, 512, (1, 16))
    out = model_10l(x, targets=x)
    assert out.loss is not None and torch.isfinite(out.loss)


def test_vocab_resize_preserves_existing_rows_and_mean_inits_new(tmp_path: Path) -> None:
    ckpt, _, _ = _mini_6layer_project(tmp_path / "proj_v")
    with pytest.raises(ValueError, match="divisible by 16"):
        vocab_resize(ckpt, tmp_path / "bad_v", 520)

    out_dir = tmp_path / "proj_v" / "checkpoints" / "v1024"
    prov = vocab_resize(ckpt, out_dir, 1024)
    assert prov["old_vocab_size"] == 512
    assert prov["new_vocab_size"] == 1024

    sd_old = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
    sd_new = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=True)
    assert sd_new["embed_tokens.weight"].shape == (1024, 64)
    assert torch.equal(sd_new["embed_tokens.weight"][:512], sd_old["embed_tokens.weight"])
    expected_mean = sd_old["embed_tokens.weight"].mean(dim=0)
    assert torch.allclose(sd_new["embed_tokens.weight"][512], expected_mean, atol=1e-6)


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_hf_safetensors_roundtrip_parity_and_cpt_and_gguf_check(
    tmp_path: Path, tie_embeddings: bool
) -> None:
    proj = tmp_path / f"proj_hf_{tie_embeddings}"
    ckpt, tok_path, _ = _mini_6layer_project(proj, tie_embeddings=tie_embeddings)
    hf_dir = tmp_path / f"hf_out_{tie_embeddings}"
    manifest = export_hf(ckpt, tok_path, hf_dir, architecture="llama")
    assert "model.safetensors" in manifest["files"]
    assert "config.json" in manifest["files"]
    assert "tokenizer.json" in manifest["files"]
    assert manifest["tie_word_embeddings"] is tie_embeddings

    # Forward-pass logit parity between original FIT checkpoint and HF round-trip
    orig_cfg = load_config(ckpt / "config.resolved.yaml")
    orig_model = DecoderOnlyLM(orig_cfg)
    orig_model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True))
    orig_model.eval()

    reloaded_model, reloaded_cfg = load_hf_to_fit(hf_dir, device="cpu")
    assert reloaded_cfg.model.tie_embeddings is tie_embeddings

    x = torch.randint(0, 512, (2, 16))
    with torch.no_grad():
        logits_orig = orig_model(x, compute_loss=False, return_logits=True).logits
        logits_hf = reloaded_model(x, compute_loss=False, return_logits=True).logits
    assert logits_orig is not None and logits_hf is not None
    assert float((logits_orig - logits_hf).abs().max().item()) < 1e-5

    # CPT load from HF directory
    cpt_dir = tmp_path / f"cpt_{tie_embeddings}"
    cpt_prov = cpt_load(hf_dir, cpt_dir)
    assert cpt_prov["source_kind"] == "hf_safetensors"
    assert (cpt_dir / "model.pt").is_file()

    # GGUF check (graceful explicit detection when llama.cpp absent)
    if tie_embeddings:
        gguf_res = export_gguf(ckpt, tok_path, tmp_path / "gguf_out")
        assert gguf_res["available"] is False
        assert "convert_hf_to_gguf.py" in gguf_res["missing"]
        assert Path(gguf_res["hf_dir"]).is_dir()


def test_mc_jsonl_benchmark_and_model_card(tmp_path: Path) -> None:
    proj = tmp_path / "proj_card"
    ckpt, tok_path, _ = _mini_6layer_project(proj)

    bench_path = tmp_path / "mc_eval.jsonl"
    bench_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "en_1",
                        "lang": "en",
                        "prompt": "Water freezes at",
                        "choices": ["zero degrees Celsius", "five hundred degrees"],
                        "answer_idx": 0,
                    }
                ),
                json.dumps(
                    {
                        "id": "th_1",
                        "lang": "th",
                        "prompt": "เมืองหลวงของประเทศไทยคือ",
                        "choices": ["กรุงเทพมหานคร", "โตเกียว"],
                        "answer_idx": 0,
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_config(ckpt / "config.resolved.yaml")
    model = DecoderOnlyLM(cfg)
    model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True))
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        mc_res = evaluate_jsonl_mc_benchmark(
            model,
            tok,
            bench_path,
            benchmark_name="mini_bilingual_mc",
            step=2,
            storage=store,
            run_id="run_6l",
        )
        assert mc_res["total_items"] == 2
        assert set(mc_res["by_lang"]) == {"en", "th"}

    card_path = proj / "MODEL_CARD.md"
    card = generate_model_card(proj, ckpt, output_path=card_path)
    assert card_path.is_file()
    assert "Model Card" in card
    assert "val_bpb/overall" in card
    assert "mini_bilingual_mc" in card
    assert "Checkpoint `model.pt` SHA-256" in card
    assert "ประเทศไทย" in card
