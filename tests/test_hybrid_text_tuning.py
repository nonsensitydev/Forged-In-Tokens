import json

import pytest
import torch
from safetensors.torch import save_file
from test_loop_mtp_and_hf_search import _init_project, _write_tiny_tokenizer

from fit.posttrain.checkpoints import load_model_for_posttrain
from fit.posttrain.pretrained import import_pretrained_hf, inspect_pretrained_source


def fixture(tmp_path, mtp=True):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(391)
    cfg = Qwen3_5TextConfig(
        vocab_size=288,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        intermediate_size=96,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    orig = Qwen3_5ForCausalLM(cfg).eval()
    folder = tmp_path / "hf"
    folder.mkdir()
    text = cfg.to_dict()
    text["mtp_num_hidden_layers"] = int(mtp)
    (folder / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": text}), encoding="utf8"
    )
    _write_tiny_tokenizer(folder / "tokenizer.json", vocab_size=288)
    sd = {k.replace("model.", "model.language_model.", 1): v for k, v in orig.state_dict().items()}
    if mtp:
        for k, v in orig.model.layers[-1].state_dict().items():
            sd["mtp.layers.0." + k] = v.clone()
        for k in ["norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"]:
            sd["mtp." + k + ".weight"] = torch.zeros(64)
        sd["mtp.fc.weight"] = torch.randn(64, 128) * 0.01
    save_file(sd, folder / "model.safetensors")
    proj = _init_project(tmp_path)
    info = inspect_pretrained_source(source=str(folder), source_kind="local_dir")
    assert info["compatible"]
    imp = import_pretrained_hf(proj, source=str(folder), source_kind="local_dir", max_seq_len=128)
    return proj, orig, imp["checkpoint_id"]


def test_hybrid_text_parity(tmp_path):
    proj, orig, parent = fixture(tmp_path)

    def load(**kw):
        return load_model_for_posttrain(
            proj, checkpoint_id=parent, device="cpu", dtype="float32", **kw
        ).model

    ids = torch.randint(4, 288, (2, 13))
    model = load().eval()
    with torch.no_grad():
        ref = orig(ids, use_cache=False).logits
        ours = model(ids, return_logits=True).logits
        torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)
        doc = torch.zeros_like(ids)
        doc[:, 5:] = 1
        separate = model(ids, doc_ids=doc, return_logits=True).logits[:, 5:]
        torch.testing.assert_close(
            separate, orig(ids[:, 5:], use_cache=False).logits, atol=1e-5, rtol=1e-5
        )
    model = load(arch_overrides={"mtp_num_predict": 2, "loop_count": 2, "loop_gate": True})
    assert model.native_mtp_loaded
    assert model.init_mtp_from_backbone() == 0
    out = model(ids[:, :-1], targets=ids[:, 1:], return_logits=True)
    torch.testing.assert_close(out.logits, ref[:, :-1], atol=1e-5, rtol=1e-5)
    out.loss.backward()
    assert (
        model.loop_gates.grad.abs().sum() > 0
        and model.mtp_heads[0].proj.weight.grad.abs().sum() > 0
    )
    assert not any(p.is_meta for p in model.parameters())
    model = load(quantize_4bit=True)
    assert model.layers[0].decoder.linear_attn.in_proj_qkv.weight_packed is not None
    assert torch.isfinite(model(ids, return_logits=True).logits).all()


def test_script_adapter_roundtrip(tmp_path):
    from test_loop_mtp_and_hf_search import _write_chat_jsonl

    from fit.posttrain.checkpoints import merge_adapter_checkpoint
    from fit.posttrain.sft import SFTConfig, run_sft

    proj, _, parent = fixture(tmp_path)
    cfg = SFTConfig(
        parent_checkpoint_id=parent,
        dataset_path=str(_write_chat_jsonl(tmp_path / "chat.jsonl")),
        tuning_method="qlora",
        lora_rank=4,
        max_steps=2,
        batch_size=1,
        device="cpu",
        dtype="float32",
        discouraged_scripts=["Latin"],
        lora_targets=["in_proj_qkv", "q_proj", "up_proj"],
    )
    adapter = run_sft(proj, cfg)["checkpoint"]["id"]

    def reload(cid):
        return load_model_for_posttrain(
            proj, checkpoint_id=cid, device="cpu", dtype="float32"
        ).model.eval()

    model = reload(adapter)
    gate = model.script_gate
    assert gate.mask[4] and not gate.mask[0] and gate.direction.abs().sum() > 0
    merged = merge_adapter_checkpoint(proj, adapter, device="cpu", dtype="float32")
    ids = torch.arange(20)[None, :]
    with torch.no_grad():
        torch.testing.assert_close(
            reload(merged.id)(ids, return_logits=True).logits,
            model(ids, return_logits=True).logits,
            atol=2e-5,
            rtol=2e-5,
        )


def test_actual_chat_end_and_matching_prefix(tmp_path):
    from tokenizers import Tokenizer

    from fit.posttrain.template import get_template_preset, render_conversation, render_prompt

    tok = Tokenizer.from_file(str(_write_tiny_tokenizer(tmp_path / "tok.json")))
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<think>", "</think>"])
    template = get_template_preset("auto_chat")
    msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
    train = render_conversation(msgs, tok, template)
    prompt, _, specials = render_prompt(msgs[:1], tok, template)
    assert specials.eos_id == tok.token_to_id("<|im_end|>")
    assert train.token_ids[: len(prompt)] == prompt
    assert not any(train.loss_mask[: len(prompt)])
    assert [i for i, m in zip(train.token_ids, train.loss_mask) if m] == [
        tok.token_to_id("world"),
        specials.eos_id,
    ]


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="BF16 GPU required"
)
def test_gpu_adapter_training(tmp_path):
    from test_loop_mtp_and_hf_search import _write_chat_jsonl

    from fit.posttrain.sft import SFTConfig, run_sft

    proj, _, parent = fixture(tmp_path)
    cfg = SFTConfig(
        parent_checkpoint_id=parent,
        dataset_path=str(_write_chat_jsonl(tmp_path / "chat.jsonl")),
        tuning_method="qlora",
        lora_rank=4,
        max_steps=2,
        batch_size=1,
        device="cuda:0",
        dtype="bfloat16",
        discouraged_scripts=["Latin"],
    )
    result = run_sft(proj, cfg)
    model = load_model_for_posttrain(
        proj, checkpoint_id=result["checkpoint"]["id"], device="cuda:0", dtype="bfloat16"
    ).model
    assert (
        torch.isfinite(model.script_gate.direction).all()
        and model.script_gate.direction.abs().sum() > 0
    )
    with torch.no_grad():
        result, _ = model.eval().generate(torch.arange(9, device="cuda")[None, :], max_new_tokens=2)
        assert result.shape == (1, 11)


def test_architecture_validation_and_mtp_mask(tmp_path):
    from fit.posttrain.arch_adapt import ArchAdaptConfig, run_arch_adapt
    from fit.posttrain.data import DataLeakageError

    proj, _, parent = fixture(tmp_path)
    path = tmp_path / "text.jsonl"
    val = tmp_path / "val.jsonl"
    path.write_text(
        json.dumps({"text": "hello world thai model hello world good answer"}) + "\n", "utf8"
    )
    val.write_bytes(path.read_bytes())
    cfg = ArchAdaptConfig(
        parent_checkpoint_id=parent,
        dataset_path=str(path),
        validation_path=str(val),
        max_steps=1,
        batch_size=1,
        device="cpu",
        dtype="float32",
        quantize_base_4bit=True,
    )
    with pytest.raises(DataLeakageError):
        run_arch_adapt(proj, cfg)
    val.write_text(json.dumps({"text": "question thai world good answer model"}) + "\n", "utf8")
    result = run_arch_adapt(proj, cfg)
    assert result["metrics"]["val_loss"] > 0
    assert result["metrics"]["mtp_warm_started"] == 0
    net = load_model_for_posttrain(
        proj, checkpoint_id=result["checkpoint"]["id"], device="cpu", dtype="float32"
    ).model
    ids = torch.arange(16)[None, :]
    doc = ids.ge(7).long()
    targets = (ids + 1).masked_fill(doc == 0, -100)
    net.train()
    a = net(ids, targets=targets, doc_ids=doc)
    b = net(ids.masked_fill(doc == 0, 117), targets=targets, doc_ids=doc)
    torch.testing.assert_close(a.mtp_loss, b.mtp_loss)
    torch.testing.assert_close(a.ce_loss, b.ce_loss)
    net.eval()
    val_result = net(ids, targets=targets, doc_ids=doc)
    assert val_result.mtp_loss is None
    torch.testing.assert_close(val_result.ce_loss, a.ce_loss)
