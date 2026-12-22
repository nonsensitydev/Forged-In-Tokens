"""Exercise real file conversion, review, and a loopback chat-completions endpoint."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import polars as pl
import pytest
from fastapi.testclient import TestClient

from fit.data.conversations import build_splits, normalize, pair, prompt_hash
from fit.data.teacher import TeacherRequest, chat_url, draft
from fit.posttrain.data import load_dpo_jsonl, validate_dataset_files
from fit.server.app import create_app


def test_normalization():
    assert normalize({"user": "Why?", "agent": "Because."}) == pair("Why?", "Because.")
    assert normalize({"Instruction": "ถาม", "Input": "เนื้อหา", "Output": "ตอบ"}) == pair(
        "ถาม\n\nเนื้อหา", "ตอบ"
    )
    assert normalize(
        {"conversations": [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]}
    ) == pair("Q", "A")
    assert (
        normalize({"chosen": pair("Q", "A")["messages"], "rejected": pair("Q", "B")["messages"]})[
            "chosen"
        ]
        == "A"
    )
    for row in (
        {"prompt": "X", "chosen": "ใช่", "rejected": " ใช่ "},
        {"messages": [{"role": "assistant", "content": "only answer"}]},
        {"prompt": "X", "answer": "<|eos|>"},
    ):
        with pytest.raises(ValueError):
            normalize(row)


def test_no_overlap_even_across_duplicates_and_extra_turns(tmp_path):
    samples = [("local", pair(f"ทดสอบที่ {n}", f"ใช่\u2028แล้ว {n}")) for n in range(50)]
    samples.extend(
        [
            (
                "other",
                {
                    "messages": pair("ทดสอบที่\u200b1", "another answer")["messages"]
                    + pair("Question", "Answer")["messages"]
                },
            ),
            ("x", pair("café", "a")),
            ("x", pair("CAFE\u0301", "b")),
        ]
    )
    stats = build_splits(tmp_path, samples, 10)
    assert stats["dropped"] == {"duplicate prompt": 2}
    assert stats["train"] == 46 and stats["validation"] == 5
    assert validate_dataset_files(
        "sft", tmp_path / "train.jsonl", tmp_path / "validation.jsonl", enforce_separation=True
    )["valid"]
    assert prompt_hash("น้ำ") == prompt_hash("น้ํา")


def test_import_review_and_library(tmp_path, monkeypatch):
    monkeypatch.setenv("FIT_THAI_CORPUS", str(tmp_path))
    path = tmp_path / "articles.parquet"
    pl.DataFrame(
        {"body": [f"บทความที่ {i}" for i in range(10)], "summary": ["สรุป"] * 10}
    ).write_parquet(path)
    original = path.read_bytes()
    with TestClient(create_app(projects_root=tmp_path)) as c:
        assert c.post("/api/projects", json={"name": "thai", "language_preset": "th"}).is_success
        api = "/api/conversations/"
        body = {"path": str(path), "layout": "summary"}
        resp = c.post(api + "preview", json=body).json()
        assert "บทความที่ 0" in resp["example"]["messages"][0]["content"]
        assert (
            c.post(api + "preview", json={**body, "text_column": "body", "offset": 1}).json()[
                "text"
            ]
            == "บทความที่ 1"
        )
        result = c.post(api + "import", json=body)
        assert result.status_code == 200, result.text
        assert result.json()["stats"]["train"] == 9 and path.read_bytes() == original
        assert (
            c.post(api + "import", json={"path": result.json()["validation_path"]}).status_code
            == 400
        )
        assert c.post(api + "save", json={"examples": [{"bad": "row"}]}).status_code == 400
        dpo = c.post(
            api + "save", json={"examples": [{"prompt": "Q", "chosen": "A", "rejected": "B"}]}
        )
        assert dpo.is_success, dpo.text
        assert load_dpo_jsonl(dpo.json()["path"])[0].chosen == "A"
        assert len(c.get(api + "library").json()["datasets"]) == 2
        assert (
            c.post(
                api + "teacher",
                json={"endpoint": "http://localhost", "model": "X", "mode": "check"},
            ).status_code
            == 400
        )


def test_real_teacher_loopback():
    calls = []

    class LocalChat(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], payload))
            text = json.dumps({"question": "ทำไม", "answer": "เพราะว่า"})
            out = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

    with ThreadingHTTPServer(("127.0.0.1", 0), LocalChat) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            body = {
                "endpoint": f"http://127.0.0.1:{server.server_port}/v1",
                "api_key": "example",
                "model": "teacher",
                "approved": True,
                "text": "เอกสาร",
            }
            assert draft(TeacherRequest(**body, mode="check"))["connected"]
            assert "เอกสาร" not in str(calls[-1])
            assert draft(TeacherRequest(**body, mode="document")) == pair("ทำไม", "เพราะว่า")
            assert calls[-1][:2] == ("/v1/chat/completions", "Bearer example")
            assert calls[-1][-1]["messages"][-1]["content"] == "เอกสาร"
        finally:
            server.shutdown()
            worker.join()


def test_teacher_rejects_unsafe_urls_and_redacts_errors():
    assert chat_url("https://example.org") == "https://example.org/v1/chat/completions"
    for url in (
        "file:///path",
        "http://example.org",
        "https://key@example.com",
        "https://example.com?token=abc",
    ):
        with pytest.raises(ValueError):
            chat_url(url)
    req = TeacherRequest(
        endpoint="https://example.org",
        model="m",
        mode="answer",
        text="hi",
        api_key="sensitive",
        approved=True,
    )
    for status in (301, 401, 429, 500):
        with pytest.raises(ValueError, match=str(status)) as err:
            draft(
                req,
                transport=httpx.MockTransport(
                    lambda _, code=status: httpx.Response(code, text="sensitive")
                ),
            )
        assert "sensitive" not in str(err.value)


def test_teacher_and_server_boundaries(tmp_path):
    from fit.server.cluster import _resolve_action_endpoint
    from fit.server.nodes import NodeRegistry
    from fit.server.security import ServerSecurityConfig, is_origin_allowed

    registry = NodeRegistry(store_path=tmp_path / "nodes.json")
    with pytest.raises(ValueError, match="HTTPS"):
        registry.add_node(name="Insecure", url="http://node.lan", token="test-token")
    entry = registry.add_node(name="Remote", url="https://node.lan", token="test-token")
    assert "test-token" not in (tmp_path / "nodes.json").read_text("utf-8")
    changed = registry.update_node(entry.id, url="https://other.lan")
    assert not changed.token
    assert not is_origin_allowed("http://127.0.0.1:1111", "127.0.0.1:8420", ServerSecurityConfig())
    for stage in ("sft", "dpo"):
        path, params = _resolve_action_endpoint(stage, {"dataset_path": "chat/train.jsonl"})
        assert path == f"/api/posttrain/{stage}/launch"
        assert params["async_job"] and params["save_every_steps"] == 1000


def test_prompt_leakage_with_added_turns(tmp_path):
    from fit.posttrain.data import DataLeakageError

    train = pair("เปิดไฟอย่างไร", "เปิดสวิตช์")
    val = pair("เปิดไฟอย่างไร", "กดสวิตช์")
    val["messages"].extend(pair("แล้วปิดล่ะ", "กดอีกครั้ง")["messages"])
    for name, row in (("train", train), ("val", val)):
        (tmp_path / name).write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(DataLeakageError):
        validate_dataset_files("sft", tmp_path / "train", tmp_path / "val", enforce_separation=True)
