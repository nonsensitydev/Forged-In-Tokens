import json
from contextlib import closing

import pytest

from fit.core.lineage import Lineage, sha256, verify
from fit.telemetry import storage


def test_repeat_capture_identity_and_failed_writer(tmp_path):
    config = {
        "project": {"name": "identity"},
        "experiment": {"device": "cpu"},
        "presets": {"model": "500m_dense", "language": "th_en"},
    }
    source = tmp_path / "input"
    source.write_bytes(b"sample")
    inputs = {str(source): sha256(source)}

    def capture(out):
        (out / "sample").write_bytes(source.read_bytes())
        return {"count": 1}

    def fail(out):
        (out / "partial").write_bytes(b"not complete")
        raise RuntimeError("interrupted")

    with closing(storage.connect(tmp_path / "fit.db")) as db:
        lineage = Lineage(tmp_path, config, db)
        parent = lineage.publish("raw", capture, inputs=inputs)
        repeat = Lineage(tmp_path, config, db).publish("raw", capture, inputs=inputs)
        assert repeat.id == parent.id
        child = lineage.publish("clean", capture, parents=[parent])
        assert verify(child.path)["parents"] == [parent.id]
        assert (
            json.loads((child.path / "env_versions.json").read_bytes())["hardware"]["device"]
            == "cpu"
        )
        with pytest.raises(RuntimeError, match="interrupted"):
            lineage.publish("clean", fail, parents=[parent])
        assert list((tmp_path / "artifacts" / "clean").iterdir()) == [child.path]
        assert db.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 2
        (parent.path / "sample").write_bytes(b"different")
        with pytest.raises(ValueError, match="Input changed"):
            verify(child.path)
        with pytest.raises(ValueError, match="changed"):
            lineage.publish("raw", capture, inputs=inputs)
        assert (parent.path / "sample").read_bytes() == b"different"
