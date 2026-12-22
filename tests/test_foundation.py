import hashlib
import json

import pytest
from pydantic import ValidationError

from fit.cli import _read
from fit.core import hardware
from fit.core.lineage import canonical, sha256, verify
from fit.core.registry import PluginRegistry, StrictParams
from fit.data.holdout import partition, read_documents
from fit.data.records import Document


def test_registry_validates_and_does_not_replace_implementations():
    class Params(StrictParams):
        prefix: str = "ภาษา"

    registry = PluginRegistry[str]("example")
    registry.register("thai", lambda prefix: prefix + "ไทย", Params, "Prefix", languages=("th",))
    assert registry.create("thai") == "ภาษาไทย"
    assert registry.describe()[0]["parameters"]["properties"]["prefix"]["default"] == "ภาษา"
    assert registry.describe()[0]["languages"] == ["th"]
    with pytest.raises(ValidationError):
        registry.create("thai", typo=1)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register("thai", str, Params, "Replacement")
    with pytest.raises(ValueError, match="Unknown"):
        registry.get("not_installed")


def test_no_implicit_cuda_fallback(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert hardware.probe("cpu")["available"]
    assert not hardware.probe("cuda:0")["available"]
    with pytest.raises(ValueError, match="explicit"):
        hardware.probe("cuda")
    assert "used_bytes" not in hardware.environment("cpu")["hardware"]


def test_yaml_setting_precedence(tmp_path):
    config = tmp_path / "overrides.yaml"
    config.write_text("model:\n  qk_norm: true\n  rope_theta: 10000\n", encoding="utf8")
    assert _read(config, ["model.qk_norm=false", "data.packing.val_splits=[th, en]"]) == {
        "model": {"qk_norm": False, "rope_theta": 10000},
        "data": {"packing": {"val_splits": ["th", "en"]}},
    }
    for item in ("model", "presets.model=other", "model..qk_norm=no"):
        with pytest.raises(ValueError):
            _read(config, [item])


def test_partition_no_content_leakage_even_without_dedup(tmp_path):
    docs = [
        Document(str(i), f"{lang} ภาษาไทย sample {i % 12}", "web", lang, 0.9)
        for lang in ("en", "th", "mixed")
        for i in range(24)
    ]
    held = []
    for number, stream in enumerate((iter(docs), reversed(docs))):
        folder = tmp_path / str(number)
        folder.mkdir()
        splits = ["th", "en", "code_switch"]
        report = partition(stream, folder, splits, 16.0, 1337)
        train = list(read_documents(folder / "train.jsonl"))
        val = list(read_documents(folder / "val.jsonl"))
        assert len(train) + len(val) == len(docs)
        assert all(report["splits"][split]["held_docs"] > 0 for split in splits)
        assert {d.lang for d in val} == {"en", "th", "mixed"}
        held.append({d.text for d in val})
        assert held[-1].isdisjoint(d.text for d in train)
    assert held[0] == held[1]


def test_partition_cannot_make_a_heldout_copy(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        partition(iter([Document("id", "English", lang="en")]), tmp_path, ["en"], 16, 0)


def test_lineage_detects_modified_inputs_outputs_and_manifest(tmp_path):
    raw = tmp_path / "raw"
    raw.write_bytes(b"abc")
    f = tmp_path / "stage"
    f.mkdir()
    data = f / "pack.bin"
    data.write_bytes(b"123")
    manifest = f / "manifest.json"
    manifest.write_bytes(
        canonical({"inputs": {str(raw): sha256(raw)}, "outputs": {"pack.bin": sha256(data)}})
    )
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert verify(f, digest)["inputs"][str(raw)] == hashlib.sha256(b"abc").hexdigest()
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Input changed"):
        verify(f, digest)
    raw.write_bytes(b"abc")
    data.write_bytes(b"124")
    with pytest.raises(ValueError, match="pack.bin"):
        verify(f, digest)
    manifest.write_bytes(json.dumps({}).encode())
    with pytest.raises(ValueError, match="Manifest digest"):
        verify(f, digest)
