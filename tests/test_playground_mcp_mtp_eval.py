"""Unit and API tests for MCP client/routes, MTP speculative decoding & telemetry, and eval results discovery."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from fit.config.composer import compose, dump_yaml
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.checkpoints import inspect_checkpoint_capabilities
from fit.posttrain.mcp_client import (
    McpServerConfig,
    call_mcp_tool,
    discover_mcp_tools,
    upsert_mcp_server,
)
from fit.server.app import create_app
from fit.telemetry import storage
from fit.telemetry.eval_results import discover_project_benchmark_results


def _make_mini_project(tmp_path: Path, *, mtp_num_predict: int = 1) -> tuple[Path, str]:
    proj = tmp_path / f"proj_mtp{mtp_num_predict}"
    proj.mkdir(parents=True, exist_ok=True)

    vocab = {
        "<|bos|>": 0,
        "<|eos|>": 1,
        "<|pad|>": 2,
        "<|unk|>": 3,
        "System:": 4,
        "User:": 5,
        "Assistant:": 6,
        "hello": 7,
        "world": 8,
        "thai": 9,
        "test": 10,
        "ok": 11,
        "A": 12,
        "B": 13,
    }
    for i in range(len(vocab), 272):
        vocab[f"tok_{i}"] = i

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = Whitespace()

    cfg = compose(
        "custom",
        "custom",
        {
            "project": {"name": proj.name, "workspace_dir": "."},
            "experiment": {"run_name": "run_base", "mode": "scratch", "device": "cpu"},
            "model": {
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 2,
                "n_kv_heads": 2,
                "head_dim": 16,
                "mlp_hidden_dim": 64,
                "mtp_num_predict": mtp_num_predict,
                "mtp_loss_weight": 0.3 if mtp_num_predict > 1 else 0.0,
            },
            "data": {
                "tokenizer": {"vocab_size": 272},
                "packing": {
                    "seq_len": 64,
                    "shard_tokens": 128,
                    "dtype": "uint16",
                    "val_splits": [],
                    "val_holdout_mb": 0.0,
                },
            },
            "precision_and_kernels": {
                "compute_dtype": "float32",
                "fp8_backend": "none",
                "torch_compile": {"enabled": False},
            },
            "telemetry_and_watchdog": {"eval_val_splits": []},
        },
    )
    (proj / "fit.yaml").write_text(dump_yaml(cfg), encoding="utf-8")

    tok_dir = proj / "artifacts" / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_dir / "tokenizer.json"))

    ckpt_dir = proj / "checkpoints" / "run_base" / "step_00000010"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(ckpt_dir / "tokenizer.json"))
    (ckpt_dir / "config.resolved.yaml").write_text(dump_yaml(cfg), encoding="utf-8")

    torch.manual_seed(42)
    model = DecoderOnlyLM(cfg)
    torch.save(model.state_dict(), ckpt_dir / "model.pt")

    ckpt_id = f"ckpt_base_mtp{mtp_num_predict}"
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps({"checkpoint_id": ckpt_id, "run_id": "run_base", "step": 10, "phase": "pretrain"}),
        encoding="utf-8",
    )

    with storage.TelemetryStorage(proj / "fit.db") as store:
        from fit.core import lineage

        pid = lineage.register_project(store.conn, proj, cfg.model_dump(mode="python"))
        store.create_run(
            run_id="run_base",
            project_id=pid,
            name="run_base",
            mode="scratch",
            model_preset="custom",
            language_preset="custom",
            status="completed",
            parent_checkpoint_id=None,
            device="cpu",
            pid=1,
            config_yaml=dump_yaml(cfg),
            env={},
        )
        store.record_checkpoint(
            checkpoint_id=ckpt_id,
            run_id="run_base",
            step=10,
            tokens_seen=100,
            phase="pretrain",
            path=ckpt_dir.relative_to(proj).as_posix(),
            parent_id=None,
            val_bpb={},
            disk_bytes=(ckpt_dir / "model.pt").stat().st_size,
            is_milestone=True,
        )
    return proj, ckpt_id


# ---------------------------------------------------------------------------
# 1. MTP Speculative Decoding & Telemetry Contract
# ---------------------------------------------------------------------------


def test_mtp_speculative_greedy_parity_and_telemetry(tmp_path: Path) -> None:
    proj, _ = _make_mini_project(tmp_path, mtp_num_predict=2)
    from fit.config.composer import load_config

    cfg = load_config(proj / "fit.yaml")
    torch.manual_seed(7)
    model = DecoderOnlyLM(cfg)
    model.eval()

    prompt = torch.tensor([[0, 7, 8, 9, 10]], dtype=torch.long)
    std_seq, _, std_tel = model.generate_with_telemetry(
        prompt, max_new_tokens=12, temperature=0.0, use_mtp=False
    )
    mtp_seq, _, mtp_tel = model.generate_with_telemetry(
        prompt, max_new_tokens=12, temperature=0.0, use_mtp=True, mtp_steps=1
    )

    # Lossless speculative verification MUST match greedy autoregressive tokens identically
    assert torch.equal(std_seq, mtp_seq)
    assert std_tel["mtp_requested"] is False
    assert std_tel["mtp_active"] is False

    assert mtp_tel["mtp_requested"] is True
    assert mtp_tel["mtp_active"] is True
    assert mtp_tel["mtp_total_drafts"] > 0
    assert 0 <= mtp_tel["mtp_accepted_tokens"] <= mtp_tel["mtp_total_drafts"]
    assert mtp_tel["mtp_acceptance_rate"] == pytest.approx(
        mtp_tel["mtp_accepted_tokens"] / mtp_tel["mtp_total_drafts"], abs=1e-4
    )
    assert mtp_tel["ttft_ms"] >= 0.0
    assert mtp_tel["total_latency_s"] > 0.0
    assert mtp_tel["tokens_per_sec"] > 0.0


def test_mtp_honest_fallback_when_no_mtp_heads(tmp_path: Path) -> None:
    proj, ckpt_id = _make_mini_project(tmp_path, mtp_num_predict=1)
    app = create_app(project_dir=proj, projects_root=tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/posttrain/chat/generate",
        json={
            "checkpoint_id": ckpt_id,
            "messages": [{"role": "user", "content": "hello world"}],
            "max_new_tokens": 8,
            "temperature": 0.0,
            "use_mtp": True,
            "mtp_steps": 2,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["mtp_requested"] is True
    assert data["mtp_active"] is False
    assert data["mtp_accepted_tokens"] == 0
    assert data["mtp_total_drafts"] == 0
    assert data["mtp_acceptance_rate"] is None
    assert data["mtp_note"]
    assert data["ttft_ms"] >= 0.0
    assert data["tokens_per_sec"] >= 0.0
    assert data["total_latency_s"] > 0.0

    # Raw completion endpoint also returns full telemetry and honest MTP fallback
    raw_resp = client.post(
        "/api/inference/generate",
        json={
            "checkpoint_id": ckpt_id,
            "prompt": "hello world",
            "max_new_tokens": 6,
            "temperature": 0.0,
            "use_mtp": True,
            "mtp_steps": 1,
        },
    )
    assert raw_resp.status_code == 200, raw_resp.text
    raw_data = raw_resp.json()
    assert raw_data["mtp_active"] is False
    assert raw_data["mtp_accepted_tokens"] == 0
    assert raw_data["tokens_per_sec"] >= 0.0
    assert len(raw_data["tokens"]) > 0


def test_checkpoint_capability_detection(tmp_path: Path) -> None:
    # 1. Native HF Qwen3.5 checkpoint with MTP
    qwen_dir = tmp_path / "ckpt_qwen35"
    qwen_dir.mkdir()
    (qwen_dir / "pretrained_manifest.json").write_text(
        json.dumps(
            {
                "kind": "pretrained_hf",
                "model_type": "qwen3_5",
                "hf_arch": {
                    "native_mtp_available": True,
                    "hybrid_text": {"mtp_num_hidden_layers": 1, "model_type": "qwen3_5_text"},
                    "vocab_size": 248320,
                    "n_layers": 32,
                    "d_model": 2560,
                },
            }
        ),
        encoding="utf-8",
    )
    caps = inspect_checkpoint_capabilities(qwen_dir)
    assert caps["mtp_capable"] is True
    assert caps["mtp_num_predict"] == 2
    assert caps["mtp_source"] == "native_hf_mtp"
    assert caps["is_hybrid"] is True
    assert caps["default_chat_preset"] == "qwen35_chat"

    # 2. Plain non-MTP checkpoint
    proj, _ = _make_mini_project(tmp_path, mtp_num_predict=1)
    plain_caps = inspect_checkpoint_capabilities(proj / "checkpoints" / "run_base" / "step_00000010")
    assert plain_caps["mtp_capable"] is False
    assert plain_caps["mtp_num_predict"] == 1

    # 3. FIT MTP checkpoint
    proj2, _ = _make_mini_project(tmp_path, mtp_num_predict=3)
    fit_mtp_caps = inspect_checkpoint_capabilities(
        proj2 / "checkpoints" / "run_base" / "step_00000010"
    )
    assert fit_mtp_caps["mtp_capable"] is True
    assert fit_mtp_caps["mtp_num_predict"] == 3
    assert fit_mtp_caps["mtp_source"] == "fit_mtp_heads"


# ---------------------------------------------------------------------------
# 2. MCP Client (HTTP/SSE + Local Stdio) & FastAPI Routes
# ---------------------------------------------------------------------------


def _start_mock_mcp_http_server(*, sse: bool = False) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")

            if req_id is None:
                self.send_response(202)
                self.end_headers()
                return

            if method == "initialize":
                resp_obj = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mock-http-mcp", "version": "1.0"},
                    },
                }
            elif method == "tools/list":
                resp_obj = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "add_numbers",
                                "description": "Add two integers",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "a": {"type": "integer"},
                                        "b": {"type": "integer"},
                                    },
                                    "required": ["a", "b"],
                                },
                            }
                        ]
                    },
                }
            elif method == "tools/call":
                params = body.get("params") or {}
                args = params.get("arguments") or {}
                total = int(args.get("a", 0)) + int(args.get("b", 0))
                resp_obj = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"sum": total})}],
                        "isError": False,
                    },
                }
            else:
                resp_obj = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown method {method}"},
                }

            self.send_response(200)
            self.send_header("Mcp-Session-Id", "sess_test_123")
            if sse:
                payload = f"event: message\ndata: {json.dumps(resp_obj)}\n\n".encode()
                self.send_header("Content-Type", "text/event-stream")
            else:
                payload = json.dumps(resp_obj).encode("utf-8")
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/mcp"


@pytest.mark.parametrize("sse", [False, True])
def test_mcp_http_and_routes_lifecycle(tmp_path: Path, sse: bool) -> None:
    proj, _ = _make_mini_project(tmp_path, mtp_num_predict=1)
    srv, url = _start_mock_mcp_http_server(sse=sse)
    try:
        app = create_app(project_dir=proj, projects_root=tmp_path)
        client = TestClient(app)

        # Create server with an auth header; confirm it is masked in API and absent from fit.yaml
        create_resp = client.post(
            "/api/mcp/servers",
            json={
                "name": "Local Math MCP",
                "transport": "http",
                "url": url,
                "headers": {"Authorization": "Bearer super_secret_token"},
                "timeout_s": 5.0,
            },
        )
        assert create_resp.status_code == 200, create_resp.text
        created = create_resp.json()["server"]
        server_id = created["id"]
        assert created["headers"]["Authorization"] == "••••••••"
        assert "super_secret_token" not in (proj / "fit.yaml").read_text(encoding="utf-8")
        assert (proj / "mcp_servers.json").is_file()

        # Discover tools
        disc = client.post(f"/api/mcp/servers/{server_id}/discover")
        assert disc.status_code == 200, disc.text
        disc_data = disc.json()
        assert disc_data["ok"] is True
        assert len(disc_data["tools"]) == 1
        assert disc_data["tools"][0]["name"] == "add_numbers"
        assert disc_data["openai_tools"][0]["function"]["name"] == "add_numbers"

        # Call tool via MCP
        call_resp = client.post(
            "/api/mcp/call",
            json={
                "server_id": server_id,
                "tool_name": "add_numbers",
                "arguments": {"a": 19, "b": 23},
            },
        )
        assert call_resp.status_code == 200, call_resp.text
        call_data = call_resp.json()
        assert call_data["ok"] is True
        assert json.loads(call_data["content_text"]) == {"sum": 42}

        # List & delete
        list_resp = client.get("/api/mcp/servers")
        assert list_resp.status_code == 200
        assert len(list_resp.json()["servers"]) == 1

        del_resp = client.delete(f"/api/mcp/servers/{server_id}")
        assert del_resp.status_code == 200
        assert client.get("/api/mcp/servers").json()["servers"] == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_stdio_discover_and_call(tmp_path: Path) -> None:
    proj, _ = _make_mini_project(tmp_path, mtp_num_predict=1)
    script = tmp_path / "mini_mcp_stdio.py"
    script.write_text(
        """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    if rid is None:
        continue
    m = req.get("method")
    if m == "initialize":
        out = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
    elif m == "tools/list":
        out = {"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "echo_thai", "description": "Echo text", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}}
    elif m == "tools/call":
        txt = (req.get("params") or {}).get("arguments", {}).get("text", "")
        out = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"ECHO:{txt}"}], "isError": False}}
    else:
        out = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
""".strip(),
        encoding="utf-8",
    )

    saved = upsert_mcp_server(
        proj,
        McpServerConfig(
            name="Mini Stdio",
            transport="stdio",
            command=sys.executable,
            args=[str(script)],
            timeout_s=10.0,
        ),
    )
    disc = discover_mcp_tools(proj, saved.id)
    assert disc["ok"] is True
    assert disc["tools"][0]["name"] == "echo_thai"

    res = call_mcp_tool(proj, saved.id, "echo_thai", {"text": "สวัสดี"})
    assert res["ok"] is True
    assert res["content_text"] == "ECHO:สวัสดี"


# ---------------------------------------------------------------------------
# 3. Eval Results Discovery & Hardware Live Endpoint
# ---------------------------------------------------------------------------


def test_eval_results_discovery_and_routes(tmp_path: Path) -> None:
    proj, ckpt_id = _make_mini_project(tmp_path, mtp_num_predict=1)
    res_dir = proj / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # *_test.jsonl: Belebele Reading + ThaiExam subjects
    (res_dir / "ModelA_test.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"task": "reading", "key": "belebele-1", "gold": 1, "pred": 1, "nll": 0.2}),
                json.dumps({"task": "reading", "key": "belebele-2", "gold": 2, "pred": 0, "nll": 1.4}),
                json.dumps({"task": "exam", "key": "onet_test-1", "gold": 0, "pred": 0, "nll": 0.5}),
                json.dumps({"task": "exam", "key": "tgat_test-1", "gold": 3, "pred": 3, "nll": 0.4}),
                json.dumps({"task": "exam", "key": "tgat_test-2", "gold": 1, "pred": 2, "nll": 1.1}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # *_ifeval.jsonl
    (res_dir / "ModelA_ifeval.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"key": 1, "passed": True, "checks": [True, True], "cjk_leak": False}),
                json.dumps({"key": 2, "passed": False, "checks": [True, False], "cjk_leak": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # *_tools_test.jsonl
    (res_dir / "ModelA_tools_test.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"kind": "call", "passed": True}),
                json.dumps({"kind": "clarify", "passed": True}),
                json.dumps({"kind": "direct", "passed": False}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # *_fresh.jsonl
    (res_dir / "ModelA_fresh.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"kind": "math", "passed": True}),
                json.dumps({"kind": "words", "passed": False}),
                json.dumps({"kind": "tools", "passed": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # *_generalization.json
    (res_dir / "ModelA_generalization.json").write_text(
        json.dumps(
            {
                "clean": {"val_loss": 1.15, "val_ppl": 3.16, "val_supervised_tokens": 50000},
                "train": {"val_loss": 1.02, "val_ppl": 2.77, "val_supervised_tokens": 45000},
            }
        ),
        encoding="utf-8",
    )

    parsed = discover_project_benchmark_results(proj)
    assert parsed["has_results_dir"] is True
    assert parsed["thaiexam_subjects"] == ["onet", "tgat"]
    assert len(parsed["models"]) == 1
    m = parsed["models"][0]
    assert m["model_name"] == "ModelA"
    assert m["reading"]["acc"] == pytest.approx(0.5)
    assert m["thaiexam"]["acc"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["thaiexam"]["subjects"]["onet"]["acc"] == pytest.approx(1.0)
    assert m["thaiexam"]["subjects"]["tgat"]["acc"] == pytest.approx(0.5)
    assert m["ifeval"]["prompt_acc"] == pytest.approx(0.5)
    assert m["ifeval"]["instruction_acc"] == pytest.approx(0.75)
    assert m["ifeval"]["cjk_leak_rate"] == pytest.approx(0.5)
    assert m["ifeval"]["cjk_leak_count"] == 1
    assert m["tools_test"]["acc"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["fresh"]["acc"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["generalization"]["clean_val_ppl"] == pytest.approx(3.16)
    assert m["generalization"]["ppl_gap"] == pytest.approx(0.39)

    app = create_app(project_dir=proj, projects_root=tmp_path)
    client = TestClient(app)

    # GET /api/eval/results
    r_eval = client.get("/api/eval/results")
    assert r_eval.status_code == 200
    assert r_eval.json()["models"][0]["model_name"] == "ModelA"

    # GET /api/hardware/live
    r_hw = client.get("/api/hardware/live?device=cpu")
    assert r_hw.status_code == 200
    assert r_hw.json()["device"] == "cpu"
    assert r_hw.json()["hardware"]["available"] is True

    # POST /api/eval/checkpoint-benchmark (inline sync)
    r_bench = client.post(
        "/api/eval/checkpoint-benchmark",
        json={
            "checkpoint_id": ckpt_id,
            "benchmark_name": "mini_mc",
            "items": [
                {"id": "q1", "lang": "en", "prompt": "hello", "choices": ["A", "B"], "answer_idx": 0}
            ],
            "async_job": False,
        },
    )
    assert r_bench.status_code == 200, r_bench.text
    assert r_bench.json()["async"] is False
    assert r_bench.json()["result"]["benchmark_name"] == "mini_mc"
