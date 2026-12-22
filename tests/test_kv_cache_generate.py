"""KV-cache parity, multi-turn RoPE, looped/MTP/script_gate, and API stop-guard tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from torch import nn

from fit.config.composer import compose
from fit.modeling.transformer import DecoderOnlyLM
from fit.server.app import create_app
from tests.test_posttrain_core import _create_tiny_project


class _DummyScriptGate(nn.Module):
    """Deterministic script-control logit gate for KV-cache parity checks."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.register_buffer("bias", torch.linspace(-0.2, 0.2, vocab_size))

    def forward(self, hidden: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        scale = torch.tanh(hidden.mean(dim=-1, keepdim=True)).float()
        return logits + scale * self.bias.to(dtype=logits.dtype)


def _make_cfg(
    *,
    seq_len: int = 32,
    n_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    norm_placement: str = "pre",
    compute_dtype: str = "float32",
    loop_count: int = 1,
    loop_gate: bool = False,
    loop_step_embedding: bool = False,
    mtp_num_predict: int = 1,
    sliding_window: int | None = None,
) -> Any:
    model_overrides: dict[str, Any] = {
        "d_model": 64,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": 16,
        "mlp_hidden_dim": 128,
        "norm_placement": norm_placement,
        "loop_count": loop_count,
        "loop_gate": loop_gate,
        "loop_step_embedding": loop_step_embedding,
        "mtp_num_predict": mtp_num_predict,
    }
    if sliding_window is not None:
        model_overrides["sliding_window"] = sliding_window
    return compose(
        "5m_starter",
        "en",
        overrides={
            "experiment": {"device": "cpu", "run_name": "test_kv_cache"},
            "data": {
                "tokenizer": {"vocab_size": 288},
                "packing": {"seq_len": seq_len, "val_splits": ["en"]},
            },
            "model": model_overrides,
            "precision_and_kernels": {
                "compute_dtype": compute_dtype,
                "fp8_backend": "none",
                "torch_compile": {"enabled": False},
                "grad_checkpointing": "none",
            },
            "optimizer": {
                "schedule": {"total_tokens": 1024, "warmup_tokens": 64},
                "batch": {"target_tokens_per_step": 64, "micro_batch_size": 2},
            },
        },
    )


def _stepwise_logit_parity(
    model: DecoderOnlyLM,
    prompt: torch.Tensor,
    decode_tokens: torch.Tensor,
    *,
    atol: float = 1e-4,
    override_loop_count: int | None = None,
) -> float:
    """Compare cached incremental decode logits vs full uncached forward pass."""
    model.eval()
    max_diff = 0.0
    with torch.no_grad():
        prefill = model(
            prompt,
            compute_loss=False,
            return_logits=True,
            override_loop_count=override_loop_count,
            last_logit_only=True,
            use_cache=True,
        )
        ref_prefill = model(
            prompt,
            compute_loss=False,
            return_logits=True,
            override_loop_count=override_loop_count,
            last_logit_only=True,
            use_cache=False,
        )
        assert prefill.logits is not None and ref_prefill.logits is not None
        diff0 = float((prefill.logits.float() - ref_prefill.logits.float()).abs().max().item())
        max_diff = max(max_diff, diff0)
        assert diff0 <= atol, f"Prefill logit diff {diff0} > {atol}"

        pkv = prefill.past_key_values
        cur = prompt
        for t in range(decode_tokens.shape[1]):
            step_tok = decode_tokens[:, t : t + 1]
            cur = torch.cat([cur, step_tok], dim=1)
            cached_out = model(
                step_tok,
                compute_loss=False,
                return_logits=True,
                override_loop_count=override_loop_count,
                last_logit_only=True,
                past_key_values=pkv,
                use_cache=True,
            )
            full_out = model(
                cur,
                compute_loss=False,
                return_logits=True,
                override_loop_count=override_loop_count,
                last_logit_only=True,
                use_cache=False,
            )
            pkv = cached_out.past_key_values
            assert cached_out.logits is not None and full_out.logits is not None
            diff = float((cached_out.logits.float() - full_out.logits.float()).abs().max().item())
            max_diff = max(max_diff, diff)
            assert diff <= atol, f"Step {t} logit diff {diff} > {atol}"
    return max_diff


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("gqa_pre", {"n_heads": 4, "n_kv_heads": 2, "norm_placement": "pre"}),
        ("mqa_pre", {"n_heads": 4, "n_kv_heads": 1, "norm_placement": "pre"}),
        ("olmo2_reordered", {"n_heads": 4, "n_kv_heads": 2, "norm_placement": "olmo2_reordered"}),
        ("sliding_window", {"n_heads": 4, "n_kv_heads": 2, "sliding_window": 6}),
        (
            "looped_gated",
            {
                "n_heads": 4,
                "n_kv_heads": 2,
                "loop_count": 2,
                "loop_gate": True,
                "loop_step_embedding": True,
            },
        ),
        ("mtp_equipped", {"n_heads": 4, "n_kv_heads": 2, "mtp_num_predict": 2}),
    ],
)
def test_kv_cache_parity_fp32_architectures(name: str, kwargs: dict[str, Any]) -> None:
    torch.manual_seed(123)
    sliding_window = kwargs.pop("sliding_window", None)
    cfg = _make_cfg(**kwargs)
    model = DecoderOnlyLM(cfg)
    if sliding_window is not None:
        for blk in model.layers:
            blk.attn.sliding_window = sliding_window
    if model.loop_gates is not None:
        with torch.no_grad():
            model.loop_gates.fill_(0.35)
    if model.loop_step_embed is not None:
        with torch.no_grad():
            model.loop_step_embed.normal_(0.0, 0.05)

    prompt = torch.randint(4, 100, (2, 7))
    extra = torch.randint(4, 100, (2, 9))
    _stepwise_logit_parity(model, prompt, extra, atol=1e-4)

    # Greedy generation parity
    tok_c, stats_c = model.generate(prompt, max_new_tokens=12, temperature=0.0, use_cache=True, return_token_probs=True)
    tok_u, stats_u = model.generate(prompt, max_new_tokens=12, temperature=0.0, use_cache=False, return_token_probs=True)
    assert torch.equal(tok_c, tok_u), f"{name}: greedy mismatch"
    assert len(stats_c) == len(stats_u)

    # Seeded sampling generation parity with repetition penalty + top_k + top_p
    s_c, _ = model.generate(
        prompt,
        max_new_tokens=12,
        temperature=0.8,
        top_p=0.9,
        top_k=20,
        repetition_penalty=1.1,
        seed=42,
        use_cache=True,
    )
    s_u, _ = model.generate(
        prompt,
        max_new_tokens=12,
        temperature=0.8,
        top_p=0.9,
        top_k=20,
        repetition_penalty=1.1,
        seed=42,
        use_cache=False,
    )
    assert torch.equal(s_c, s_u), f"{name}: seeded sampling mismatch"


def test_kv_cache_script_gate_multiturn_and_context_overflow() -> None:
    torch.manual_seed(7)
    cfg = _make_cfg(seq_len=16, n_heads=4, n_kv_heads=2)
    model = DecoderOnlyLM(cfg)
    model.script_gate = _DummyScriptGate(288)

    turn1 = torch.randint(4, 100, (1, 6))
    turn2 = torch.randint(4, 100, (1, 5))
    # Multi-turn incremental RoPE continuation
    _stepwise_logit_parity(model, turn1, turn2, atol=1e-4)

    # Context overflow past seq_len=16 (prompt 10 + 14 new = 24 > 16)
    prompt = torch.randint(4, 100, (1, 10))
    tok_c, _ = model.generate(prompt, max_new_tokens=14, temperature=0.0, use_cache=True)
    tok_u, _ = model.generate(prompt, max_new_tokens=14, temperature=0.0, use_cache=False)
    assert torch.equal(tok_c, tok_u)

    # Override loop count at inference time
    tok_lc, _ = model.generate(prompt, max_new_tokens=6, temperature=0.0, override_loop_count=2, use_cache=True)
    tok_lu, _ = model.generate(prompt, max_new_tokens=6, temperature=0.0, override_loop_count=2, use_cache=False)
    assert torch.equal(tok_lc, tok_lu)


def test_kv_cache_bf16_parity() -> None:
    torch.manual_seed(99)
    cfg = _make_cfg(seq_len=32, n_heads=4, n_kv_heads=2, compute_dtype="bfloat16")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DecoderOnlyLM(cfg).to(device=device, dtype=torch.bfloat16)
    prompt = torch.randint(4, 100, (1, 9), device=device)
    extra = torch.randint(4, 100, (1, 12), device=device)

    max_diff = _stepwise_logit_parity(model, prompt, extra, atol=1e-4)
    print(f"\n[BF16 {device.type}] max abs logit diff = {max_diff:.6e}")

    tok_c, _ = model.generate(prompt, max_new_tokens=12, temperature=0.0, use_cache=True)
    tok_u, _ = model.generate(prompt, max_new_tokens=12, temperature=0.0, use_cache=False)
    assert torch.equal(tok_c, tok_u)

    s_c, _ = model.generate(
        prompt, max_new_tokens=12, temperature=0.8, top_p=0.9, top_k=20, seed=42, use_cache=True
    )
    s_u, _ = model.generate(
        prompt, max_new_tokens=12, temperature=0.8, top_p=0.9, top_k=20, seed=42, use_cache=False
    )
    assert torch.equal(s_c, s_u)


def test_posttrain_api_chat_and_compare_use_kv_cache_and_preserve_stop_guards(tmp_path: Path) -> None:
    proj, _base_ckpt_dir, _tok_path = _create_tiny_project(tmp_path)
    app = create_app(project_dir=proj, projects_root=proj.parent)
    with TestClient(app) as client:
        ov = client.get("/api/posttrain/overview", params={"project_dir": str(proj)})
        assert ov.status_code == 200
        ckpt_id = ov.json()["checkpoints"][0]["id"]
        messages = [
            {"role": "user", "content": "Hello model"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "Tell me more"},
        ]
        r_cached = client.post(
            "/api/posttrain/chat/generate",
            json={
                "project_dir": str(proj),
                "checkpoint_id": ckpt_id,
                "messages": messages,
                "generation": {"max_new_tokens": 16, "temperature": 0.0, "seed": 7, "device": "cpu", "use_cache": True},
            },
        )
        r_uncached = client.post(
            "/api/posttrain/chat/generate",
            json={
                "project_dir": str(proj),
                "checkpoint_id": ckpt_id,
                "messages": messages,
                "generation": {"max_new_tokens": 16, "temperature": 0.0, "seed": 7, "device": "cpu", "use_cache": False},
            },
        )
        assert r_cached.status_code == 200
        assert r_uncached.status_code == 200
        d_c, d_u = r_cached.json(), r_uncached.json()
        assert d_c["generated_token_ids"] == d_u["generated_token_ids"]
        assert d_c["stopped_by"] == d_u["stopped_by"]
        assert d_c["reply"] == d_u["reply"]

        cmp_res = client.post(
            "/api/posttrain/eval/compare",
            json={
                "project_dir": str(proj),
                "checkpoints": [ckpt_id],
                "prompts": ["Hello model"],
                "max_new_tokens": 12,
                "temperature": 0.0,
                "seed": 7,
                "device": "cpu",
            },
        )
        assert cmp_res.status_code == 200
        payload = cmp_res.json()
        assert payload["async"] is False
        cmp = payload["comparison"]
        assert cmp["generation"]["use_cache"] is True
        assert cmp["checkpoints"]
        assert cmp["rows"]
        item = cmp["rows"][0]["outputs"][ckpt_id]
        assert item["stopped_by"] in ("eos", "stop_string", "max_new_tokens")
