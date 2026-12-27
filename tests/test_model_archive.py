"""Distribution checks without requiring trained checkpoints or the test split."""

import json
import zipfile
from pathlib import Path

import pytest

from hopmask import HopMask
from hopmask.weights import dumps
from tools import package_models as archive


@pytest.fixture
def synthetic_fits(tmp_path, monkeypatch):
    for name in archive.NAMES:
        key = Path(name).stem
        architecture, seed = key.split("-")
        model = HopMask(architecture)
        raw = dumps(model)
        path = tmp_path / name
        path.write_bytes(raw)
        if int(seed) == archive.PRIMARY:
            monkeypatch.setitem(archive.WEIGHTS, architecture, path)
        trace = dict(
            config=dict(
                architecture=architecture,
                seed=int(seed),
                parameters=sum(p.numel() for p in model.parameters()),
            ),
            model_sha256=archive.checksum(raw),
            selected_step=1500,
        )
        path.with_suffix(".json").write_text(json.dumps(trace), encoding="utf8")
    return tmp_path


def test_release_contains_nine_models_and_only_expected_documentation(synthetic_fits):
    folder = synthetic_fits
    archive.package(folder, folder / "release", traces=folder)
    path = folder / "release" / archive.NAME
    archive.verify(path, traces=folder)
    with zipfile.ZipFile(path) as payload:
        index = json.loads(payload.read("index.json"))
        assert index["primary"] == "complex-173.hm"
        assert len(index["models"]) == 9
        assert {m["file"] for m in index["models"]} == set(archive.NAMES)
        assert len({m["sha256"] for m in index["models"]}) == 9
        lines = payload.read("SHA256SUMS").decode("ascii").splitlines()
        assert len(lines) == 13
        for line in lines:
            digest, name = line.split("  ")
            assert archive.checksum(payload.read(name)) == digest
        assert all(f.date_time == (2026, 1, 1, 0, 0, 0) for f in payload.infolist())
        assert all(f.external_attr >> 16 == 0o100644 for f in payload.infolist())


def test_seed_mixup_and_duplicated_checkpoint_are_errors(synthetic_fits):
    folder = synthetic_fits
    blobs = {name: (folder / name).read_bytes() for name in archive.NAMES}
    trace = folder / "phase-853.json"
    info = json.loads(trace.read_text(encoding="utf8"))
    info["config"]["seed"] = 419
    trace.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="seed mismatch"):
        archive.members(blobs, folder)
    info["config"]["seed"] = 853
    blobs["phase-853.hm"] = blobs["phase-419.hm"]
    info["model_sha256"] = archive.checksum(blobs["phase-853.hm"])
    trace.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="repeated weight"):
        archive.members(blobs, folder)
    del blobs["phase-853.hm"]
    with pytest.raises(ValueError, match="three seeds"):
        archive.members(blobs, folder)
