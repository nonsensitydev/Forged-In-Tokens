import io
import json
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from test_posttrain_core import _create_tiny_project
from tokenizers import Tokenizer

from fit.data.conversations import normalize
from fit.data.tool_calls import compile_tools, parse_reply
from fit.hybrid.storage import Store
from fit.posttrain.data import load_sft_jsonl
from fit.posttrain.template import get_template_preset, render_conversation
from fit.server import bootstrap
from fit.server.app import create_app
from fit.server.routes import services


def example():
    return {
        "tools": [
            {
                "type": "function",
                "function": {"name": "weather", "parameters": {"required": ["city"]}},
            }
        ],
        "messages": [
            {"role": "user", "content": "เชียงใหม่"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "one",
                        "function": {"name": "weather", "arguments": '{"city":"เชียงใหม่"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "one", "content": "sunny"},
            {"role": "assistant", "content": "มีแดด"},
        ],
    }


def test_tool_import_sft_chat_mask(tmp_path, monkeypatch):
    row = example()
    path = tmp_path / "tools.jsonl"
    path.write_text(json.dumps(row), encoding="utf8")
    messages = normalize(row)["messages"]
    assert load_sft_jsonl(path)[0].messages == messages
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant"]
    assert "<tool_result>" in messages[3]["content"]
    assert parse_reply(messages[2]["content"]) == row["messages"][1]["tool_calls"]
    assert parse_reply("<tool_call>[{}]</tool_call>") == []
    proj, _, tok_path = _create_tiny_project(tmp_path)
    tok = Tokenizer.from_file(str(tok_path))
    with pytest.raises(ValueError, match="tool-call JSON"):
        render_conversation(messages, tok, get_template_preset("thai_chat"))
    from tokenizers.decoders import ByteLevel as ByteDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.decoder = ByteDecoder()
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(
        ["hello"],
        trainer=BpeTrainer(
            vocab_size=300,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        ),
    )
    batch = render_conversation(messages, tok, get_template_preset("thai_chat"), max_seq_len=2048)
    assert all(not span.supervised for span in batch.spans if span.role != "assistant")
    assert (
        sum(t == batch.special_ids.eos_id and m for t, m in zip(batch.token_ids, batch.loss_mask))
        == 2
    )
    trained = tok.decode([t for t, m in zip(batch.token_ids, batch.loss_mask) if m])
    assert "<tool_call>" in trained and "sunny" not in trained and "มีแดด" in trained
    # Run one real optimizer step on a terminal call in the tiny 128-token context.
    from fit.posttrain.sft import SFTConfig, run_sft

    tok.save(str(tok_path))
    compact = tmp_path / "call.jsonl"
    compact.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "a", "function": {"name": "test", "arguments": "{}"}}
                        ],
                    },
                ]
            }
        ),
        encoding="utf8",
    )
    opts = SFTConfig(
        parent_checkpoint_id="ckpt_run_base001_s00000010",
        dataset_path=str(compact),
        device="cpu",
        dtype="float32",
        max_steps=1,
        batch_size=1,
        grad_accum_steps=1,
    )
    outcome = run_sft(proj, opts)
    assert outcome["steps_completed"] == 1 and outcome["checkpoint"]
    opts.dataset_path = str(path)
    with pytest.raises(ValueError, match="Shorten the tool example"):
        run_sft(proj, opts)
    client = TestClient(create_app(project_dir=proj, projects_root=tmp_path))

    def generate(proj, history, **kwargs):
        assert "weather" in history[0]["content"] and "Thai only" in history[0]["content"]
        return {"reply": messages[2]["content"] if len(history) == 2 else "มีแดด"}

    monkeypatch.setattr("fit.server.routes.posttrain.generate_chat_reply", generate)
    for turns in [1, 3]:
        r = client.post(
            "/api/posttrain/chat/generate",
            json={
                "messages": row["messages"][:turns],
                "tools": row["tools"],
                "system_prompt": "Thai only",
            },
        )
        assert r.status_code == 200, r.text
        assert bool(r.json()["tool_calls"]) == (turns == 1)


def test_tool_invalid_and_parallel_calls():
    row = example()
    m = row["messages"]
    c = m[1]["tool_calls"]
    c.append(dict(c[0], id="two"))
    with pytest.raises(ValueError, match="Missing tool result"):
        compile_tools(m[:3], row["tools"])
    m.insert(3, dict(m[2], tool_call_id="two"))
    assert "two" in normalize(row)["messages"][3]["content"]
    c[1]["function"]["arguments"] = "{}"
    with pytest.raises(ValueError, match="required"):
        normalize(row)
    with pytest.raises(ValueError):
        compile_tools([m[2]])
    assert compile_tools(m[:1]) == m[:1]


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(projects_root=tmp_path))


def test_search_budget_and_secret_handling(client, monkeypatch, tmp_path):
    key = "dummy-private-key"

    def get(url, **kwargs):
        if "huggingface" in url:
            assert kwargs["params"]["filter"] == "language:th"
            return httpx.Response(
                200,
                request=httpx.Request("GET", url),
                json=[
                    {
                        "id": "user/thai-chat",
                        "tags": ["format:parquet"],
                        "cardData": {"license": "mit"},
                    },
                    {"id": "bad/image-chat", "tags": ["modality:image"]},
                    {"id": "bad/private-chat", "private": True},
                    {"id": "bad/wiki"},
                    {"id": "org/Instruction-Following-IFEval"},
                    {"id": "org/chat-benchmark"},
                ],
            )
        assert kwargs["headers"]["Authorization"] == "Bearer " + key
        if "console.vast.ai" in url:
            assert url.endswith("/"), f"Vast.ai URL missing trailing slash: {url}"
        if url.rstrip("/").endswith("/instances"):
            return httpx.Response(
                200,
                request=httpx.Request("GET", url),
                json={
                    "instances": [
                        {
                            "id": 31,
                            "actual_status": "running",
                            "public_ipaddr": "192.0.2.45",
                            "ports": {"22/tcp": [{"HostPort": "20000"}]},
                            "gpu_name": "RTX 4090",
                            "dph_total": 0.8,
                            "extra_env": [key],
                        }
                    ]
                },
            )
        return httpx.Response(200, request=httpx.Request("GET", url), json={"balance": "12.25"})

    monkeypatch.setattr(services.httpx, "get", get)
    rows = client.get("/api/server/local/datasets?kind=sft").json()["results"]
    assert len(rows) == 1 and rows[0]["formats"] == ["parquet"]
    path = "/api/server/local/account"
    headers = {"X-FIT-Provider-Key": key}
    payload = {"provider": "vast", "hourly": 3, "hours": 5}
    assert client.post(path, json=payload).status_code == 400
    assert client.post(path, json=payload, headers=headers).json() == {
        "balance": 12.25,
        "credit": 0.0,
        "cash_balance": 12.25,
        "total_spend": 0.0,
        "has_ssh_key": False,
        "estimate": 15,
        "enough": False,
    }
    instances = client.post(path, json=dict(payload, list_instances=True), headers=headers)
    assert instances.json()["instances"] == [
        {"id": 31, "gpu": "RTX 4090", "host": "192.0.2.45", "port": 20000, "hourly": 0.8}
    ]
    assert key not in instances.text
    monkeypatch.setenv("FIT_HYBRID_ROOT", str(tmp_path))
    for provider, location in [
        ("hf", "owner/name"),
        ("gs", "bucket/name"),
        ("sb", "project123/name"),
    ]:
        data = {"provider": provider, "location": location}
        assert (
            client.post("/api/server/local/transfer", headers=headers, json=data).status_code == 409
        )

        def reject(*args, **kwargs):
            raise ValueError(key)

        monkeypatch.setattr(services, "Store", reject)
        r = client.post(path, json=data, headers=headers)
        assert r.status_code == 400 and key not in r.text
        monkeypatch.setattr(
            services,
            "Store",
            lambda *a, **kw: SimpleNamespace(
                bucket=SimpleNamespace(test_iam_permissions=lambda x: x)
            ),
        )
        assert client.post(path, json=data, headers=headers).json() == {"connected": True}
    assert (
        client.post(
            path, json={"provider": "hf", "location": "https://other.site"}, headers=headers
        ).status_code
        == 400
    )


def test_private_storage_tus_roundtrip(tmp_path, monkeypatch):
    received = bytearray()

    def handle(request):
        assert request.headers["Authorization"] == "Bearer key"
        if "/bucket/" in request.url.path:
            return httpx.Response(200, json={"public": False})
        if request.method == "POST":
            return httpx.Response(201, headers={"Location": "/upload/one"})
        if request.method == "PATCH":
            assert int(request.headers["Upload-Offset"]) == len(received)
            received.extend(request.content)
            return httpx.Response(204, headers={"Upload-Offset": str(len(received))})
        assert request.url.path.endswith("/private/x/part")
        return httpx.Response(200, content=bytes(received))

    factory = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: factory(**kw, transport=httpx.MockTransport(handle))
    )
    store = Store("sb://project123/private/x", token="key")
    source = tmp_path / "source"
    source.write_bytes(b"a" * (6 * 1024**2) + b"tail")
    store.put("part", source, create=True)
    store.read("part", tmp_path / "copy")
    assert source.read_bytes() == (tmp_path / "copy").read_bytes()


def test_ssh_bootstrap(client, monkeypatch, tmp_path):
    path = "/api/server/local/ssh"
    for dest in ["-oProxyCommand=x", "a;b", "a b", "user@host\n"]:
        assert client.post(path, json={"name": "x", "destination": dest}).status_code == 422
    code = bootstrap.bundle()
    with zipfile.ZipFile(io.BytesIO(code)) as z:
        assert "fit/server/headless.py" in z.namelist()
        assert all(
            n.startswith("fit/") and n.endswith((".py", ".yaml", ".yml")) for n in z.namelist()
        )
    env = {"HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "PATH": str(tmp_path)}
    import os

    result = subprocess.run(
        [sys.executable, "-c", bootstrap.REMOTE],
        check=False,
        env={**os.environ, **env},
        input=b'{"install":false,"revision":"test"}\n',
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 42, result.stderr
    cmd = []
    process = SimpleNamespace(stdin=io.BytesIO(), poll=lambda: None)

    def spawn(args, **kwargs):
        cmd.extend(args)
        return process

    def check(self, url, **kwargs):
        assert url.startswith("http://127.0.0.1:")
        assert (
            kwargs["headers"]["Authorization"]
            == "Bearer " + json.loads(process.stdin.getvalue())["token"]
        )
        return httpx.Response(200, json={"mode": "headless"})

    monkeypatch.setattr(bootstrap.shutil, "which", lambda name: "ssh")
    monkeypatch.setattr(bootstrap.subprocess, "Popen", spawn)
    monkeypatch.setattr(httpx.Client, "get", check)
    response = client.post(path, json={"destination": "me@gpu", "name": "GPU", "install": True})
    assert response.status_code == 200, response.text
    payload = json.loads(process.stdin.getvalue())
    assert payload["source"] and payload["install"]
    assert "-oStrictHostKeyChecking=yes" in cmd and "-oForwardAgent=no" in cmd
    assert payload["token"] not in str(cmd) + response.text
    assert payload["token"] not in (tmp_path / ".fit_servers.json").read_text()
    client.app.state.fit.security.mode = "headless"
    assert client.post(path, json={"destination": "me@gpu", "name": "GPU"}).status_code == 403
    assert client.post("/api/server/local/account", json={"provider": "vast"}).status_code == 403


def test_transfer_checks_plan_and_serializes_jobs(client, tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("FIT_HYBRID_ROOT", str(tmp_path))
    monkeypatch.setattr(services, "verify", lambda folder: None)
    path = "/api/server/local/transfer"
    body = {"provider": "hf", "location": "owner/data"}
    headers = {"X-FIT-Provider-Key": "local-only"}
    assert client.post(path, json=body, headers=headers).status_code == 409
    (tmp_path / "cloud.json").write_text(json.dumps(body))
    assert (
        client.post(path, json=dict(body, location="other/repo"), headers=headers).status_code
        == 409
    )
    started = threading.Event()
    done = threading.Event()

    def push(folder, token, expected):
        assert token == "local-only" and expected == "hf://owner/data"
        started.set()
        done.wait(timeout=10)

    monkeypatch.setattr(services, "upload", push)
    try:
        assert client.post(path, json=body, headers=headers).json() == {"started": True}
        assert started.wait(timeout=5)
        assert client.post(path, json=body, headers=headers).status_code == 409
    finally:
        done.set()
    lock = client.app.state.fit.transfer_lock
    assert lock.acquire(timeout=5)
    lock.release()
    marker = (tmp_path / ".activity/upload.json").read_text()
    assert "local-only" not in marker and json.loads(marker)["state"] == "completed"
