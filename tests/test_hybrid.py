import json
import shutil

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fit.core.lineage import sha256
from fit.hybrid.prepare import atomic, records
from fit.hybrid.storage import Store, address, verify
from fit.hybrid.stream import Stream, lr_at
from fit.hybrid.train import configuration, restore, save, state_digest, xla_adamw
from fit.modeling.transformer import DecoderOnlyLM
from fit.server.routes.hybrid import router


def tiny():
    cfg = configuration("configs/thai470.yaml")
    cfg.model = cfg.model.model_copy(
        update={
            "d_model": 64,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 16,
            "mlp_hidden_dim": 128,
            "n_layers": 2,
        }
    )
    cfg.data.tokenizer.vocab_size = 512
    model = DecoderOnlyLM(cfg)
    model.compute_dtype = torch.float32
    model.grad_checkpointing = "none"
    return cfg, model


def data(root):
    root.mkdir(exist_ok=True)
    (root / "tokenizer.json").write_text("{}")
    shards = []
    for n in range(4):
        f = root / f"train-{n:05}.bin"
        np.arange(n * 16, n * 16 + 17, dtype="<u2").tofile(f)
        shards.append({"file": f.name, "sha256": sha256(f), "tokens": 16})
    atomic(
        root / "manifest.json",
        {
            "format": "fit.thai.v1",
            "seq_len": 8,
            "dtype": "<u2",
            "shards": {"train": shards},
            "tokens": {"train": 64},
            "tokenizer_sha256": sha256(root / "tokenizer.json"),
            "complete": True,
        },
    )


def test_model_and_wsd():
    with torch.device("meta"):
        net = DecoderOnlyLM(configuration("configs/thai470.yaml"))
    assert net.lm_head_weight is net.embed_tokens.weight
    assert sum(p.numel() for p in net.parameters()) == 470611200
    assert [
        lr_at(i, 10, 1.0, decay_start=30, decay_length=10) for i in [5, 10, 20, 30, 35, 40, 60]
    ] == pytest.approx([0.5, 1, 1, 1, 0.55, 0.1, 0.1])


def test_shard_boundaries_and_replay(tmp_path):
    data(tmp_path)
    stream = Stream(tmp_path)
    _cfg, net = tiny()
    opt = torch.optim.AdamW(net.parameters())

    def update():
        b = torch.from_numpy(stream.next(3))
        opt.zero_grad()
        loss = net(b[:, :-1], targets=b[:, 1:]).loss
        loss.backward()
        opt.step()
        return loss.item(), stream.cursor(), state_digest(net, opt)

    update()
    save(tmp_path, net, opt, stream, 1, "test", False, torch.device("cpu"))
    expected = update()
    restore(tmp_path, net, opt, stream, "test", torch.device("cpu"))
    assert update() == expected
    with pytest.raises(ValueError):
        stream.restore(dict(stream.cursor(), offset=2))
    assert stream.next(2)[1].tolist() == list(range(56, 65))
    with pytest.raises(StopIteration):
        stream.next(1)
    stream.close()
    with pytest.raises(ValueError):
        restore(tmp_path, net, opt, stream, "changed", torch.device("cpu"))
    (tmp_path / "train-00000.bin").write_bytes(b"bad")
    with pytest.raises(ValueError):
        Stream(tmp_path).next(1)


def test_source_interleaving_resume(tmp_path):
    import polars as pl

    sources = []
    for name in ("a", "b"):
        f = tmp_path / f"{name}.parquet"
        pl.DataFrame({"text": [f"{name}{i}" for i in range(1600)]}).write_parquet(f)
        sources.append((name, "text", f))
    state = {}
    it = records(sources, state)
    first = next(it)
    it.close()
    assert [first, *records(sources, state)] == list(records(sources, {}))


class LocalStore(Store):
    def __init__(self, path):
        self.path = path
        self.previous = None

    def exists(self, name):
        return (self.path / name).is_file()

    def put(self, name, path, **kwargs):
        dest = self.path / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)

    def read(self, name, path, expected=None):
        shutil.copyfile(self.path / name, path)
        if expected and sha256(path) != expected:
            raise ValueError("checksum")


def test_provider_protocol(tmp_path):
    local = tmp_path / "bulk"
    data(local)
    (local / "raw.parquet").write_text("private")
    store = LocalStore(tmp_path / "cloud")
    store.upload(local)
    store.upload(local)
    assert not list(store.path.rglob("*.parquet"))
    folder = tmp_path / "job"
    folder.mkdir()
    for step in range(3):
        f = folder / f"state-{step:08}.pt"
        f.write_text(str(step))
        store.publish(folder, {"file": f.name, "sha256": sha256(f)})
    assert len(list(store.path.rglob("*.pt"))) == 2
    f.unlink()
    cache = tmp_path / "cache"
    store.bootstrap(cache, folder, True)
    assert f.read_text() == "2"
    stream = Stream(cache, fetch=store.fetch)
    assert stream.next(8)[:, :-1].flatten().tolist() == list(range(64))
    stream.close()
    assert len(list(cache.glob("*.bin"))) == 2
    assert len(list(local.glob("*.bin"))) == 4
    with pytest.raises(FileNotFoundError):
        verify(tmp_path)


@pytest.mark.parametrize("provider,location", [("gs", "project/path"), ("hf", "person/repo")])
def test_settings_private_and_offline(tmp_path, monkeypatch, provider, location):
    monkeypatch.setenv("FIT_HYBRID_ROOT", str(tmp_path))
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        for stack in ("xla", "jax"):
            plan = {"provider": provider, "location": location, "stack": stack, "hours": 3}
            assert client.put("/api/hybrid/plan", json=plan).status_code == 200
            status = client.get("/api/hybrid/status").json()
            assert not status["ready"] and status["plan"] == plan
        assert (
            client.put(
                "/api/hybrid/plan", json=dict(plan, location="user/repo?token=123")
            ).status_code
            == 422
        )
    for invalid in (
        "file:///raw",
        "hf://x",
        "gs://bucket/../other",
        "gs://user:secret@bucket/path",
    ):
        with pytest.raises(ValueError):
            address(invalid)


def test_dynamic_adam_matches_torch():
    a = torch.nn.Parameter(torch.ones(8))
    b = torch.nn.Parameter(a.detach().clone())
    opt = torch.optim.AdamW([a], betas=(0.9, 0.95), weight_decay=0.1)
    ref = torch.optim.AdamW([b], betas=(0.9, 0.95), weight_decay=0.1)
    for n in range(1, 8):
        a.grad = b.grad = torch.randn_like(a)
        xla_adamw(opt, n, 0.0001 * n, torch.device("cpu"))
        ref.param_groups[0]["lr"] = 0.0001 * n
        ref.step()
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


def test_flax_parity_and_resume():
    pytest.importorskip("flax")
    import jax.numpy as jnp

    from fit.hybrid.jax_engine import Engine, ThaiDecoder

    cfg, net = tiny()
    w = {k: jnp.array(v.detach().numpy()) for k, v in net.named_parameters()}
    x = np.arange(18, dtype=np.int32).reshape(2, 9)
    actual = ThaiDecoder.from_config(cfg, jnp.float32).apply({}, w, x)
    expected = net(torch.from_numpy(x).long(), return_logits=True).logits
    np.testing.assert_allclose(actual, expected.detach().numpy(), atol=2e-5)
    opt = torch.optim.AdamW(net.parameters())
    engine = Engine(cfg, net, opt, require_tpu=False)
    batch = x[:, None, :]
    engine.update(batch, 0.001, 1)
    engine.materialize(1)
    resumed = Engine(cfg, net, opt, require_tpu=False)
    assert engine.update(batch, 0.001, 2) == resumed.update(batch, 0.001, 2)


def test_local_handoff_and_thai_eval(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    from fit.hybrid.local import evaluate, import_project
    from fit.hybrid.train import export

    cfg, net = tiny()
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        ["สวัสดีครับ", "ตอบคำถามได้ไหม"],
        trainer=trainers.BpeTrainer(
            vocab_size=512,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=cfg.data.tokenizer.special_tokens,
        ),
    )
    tok.save(str(tmp_path / "tokenizer.json"))
    export(tmp_path, net, cfg, tmp_path, 10, 1000)
    proj = tmp_path / "demo"
    ckpt = import_project(tmp_path / "export", proj)
    path = tmp_path / "validation.jsonl"
    path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "สวัสดี"},
                    {"role": "assistant", "content": "สวัสดีครับ"},
                ]
            }
        )
        + "\n"
    )
    result = evaluate(proj, path, ckpt, "cpu", 4)
    assert result["metrics"]["val_ppl"] > 1
    assert len(result["dialogs"]) == 2
    with pytest.raises(FileExistsError):
        import_project(tmp_path / "export", proj)


def test_parquet_to_shards_exact_split_and_restart(tmp_path, monkeypatch):
    import polars as pl
    from tokenizers import Tokenizer, models

    from fit.hybrid import prepare as prep

    folder = tmp_path / "fineweb2_thai"
    folder.mkdir()
    text = "การศึกษาและการเรียนรู้ภาษาไทยมีประโยชน์มากสำหรับเด็กและเยาวชนทุกคนในประเทศไทย พัฒนาคุณภาพชีวิตด้วยเทคโนโลยีที่ทันสมัย "
    docs = [text * 9 + str(i) for i in range(2400)]
    pl.DataFrame({"text": docs + docs[:10]}).write_parquet(folder / "train.parquet")
    tok = Tokenizer(
        models.BPE(
            merges=[], vocab={ch: i + 4 for i, ch in enumerate(sorted(set(text + "0123456789")))}
        )
    )
    tok.save(str(tmp_path / "tok.json"))
    monkeypatch.setattr(prep, "audit", lambda tok: {"passed": True})
    out = tmp_path / "data"
    limits = {"train": 16384, "val": 2048, "cooldown": 4096}

    def build():
        return prep.prepare(tmp_path, out, tmp_path / "tok.json", limits=limits, shard_tokens=4096)

    old = prep.atomic

    def interrupt(path, value):
        if path.name == "progress.json":
            raise InterruptedError
        old(path, value)

    monkeypatch.setattr(prep, "atomic", interrupt)
    with pytest.raises(InterruptedError):
        build()
    monkeypatch.setattr(prep, "atomic", old)
    first = build()
    assert first["complete"] and first["tokens"] == limits
    assert build() == first
    out = tmp_path / "fresh"
    assert build() == first
    for split in limits:
        stream = Stream(out, split)
        assert stream.next(1)[0, 0] == 0
        stream.close()


def test_reserve_json_byte_cursor(tmp_path):
    from fit.hybrid.prepare import training_records

    path = tmp_path / "thai.01.json"
    with path.open("w", encoding="utf8") as f:
        for i in range(523):
            f.write(json.dumps({"text": f"ตัวอย่าง {i}"}, ensure_ascii=False) + "\n")
    state = {}
    it = training_records([], [path], state)
    first = next(it)
    it.close()
    rest = list(training_records([], [path], state))
    assert [first, *rest] == list(training_records([], [path], {}))
    assert len(rest[0][1]) == 11


def test_loop_mtp_hybrid_parity():
    pytest.importorskip("flax")
    import jax.numpy as jnp

    from fit.hybrid.jax_engine import ThaiDecoder

    cfg, _ = tiny()
    cfg.model.loop_count = 2
    cfg.model.loop_gate = True
    cfg.model.mtp_num_predict = 3
    net = DecoderOnlyLM(cfg)
    net.compute_dtype = torch.float32
    net.static_dense_loss = True
    net.loop_gates.data.fill_(0.4)
    w = {k: jnp.array(v.detach().numpy()) for k, v in net.named_parameters()}
    x = np.arange(18, dtype=np.int32).reshape(2, 9)
    actual = ThaiDecoder.from_config(cfg, jnp.float32).apply({}, w, x[:, :-1], x[:, 1:])
    ids = torch.from_numpy(x).long()
    out = net(ids[:, :-1], targets=ids[:, 1:])
    assert out.mtp_loss > 0
    np.testing.assert_allclose(actual, out.loss.detach().numpy(), atol=2e-5)
    out.loss.backward()
    assert (
        net.loop_gates.grad.abs().sum() > 0 and net.mtp_heads[-1].proj.weight.grad.abs().sum() > 0
    )


def test_cloud_recipe_preserves_smoke_architecture(tmp_path):
    from fit.config.composer import dump_yaml
    from fit.hybrid.cloud import cloud_recipe, smoke_architecture
    from fit.hybrid.train import recipe_path

    cfg = configuration(recipe_path())
    cfg.model.loop_count = 2
    cfg.model.loop_gate = True
    cfg.model.mtp_num_predict = 2
    cfg.model.mtp_loss_weight = 0.1
    cfg.project.name = "private-test-name"
    export = tmp_path / "smoke/export"
    export.mkdir(parents=True)
    (export / "config.resolved.yaml").write_text(dump_yaml(cfg), "utf8")
    (export.parent / "plan.json").write_text("{}")
    changes = smoke_architecture(tmp_path)
    assert set(changes) == {"loop_gate", "loop_count", "mtp_num_predict", "mtp_loss_weight"}
    assert configuration(cloud_recipe(tmp_path, changes)).model == cfg.model
    with pytest.raises(ValueError):
        cloud_recipe(tmp_path, {"n_layers": 22})
