"""Pack all nine locked fits, or audit an existing archive without extracting it."""

from __future__ import annotations

import argparse
import json
import stat
import tempfile
import zipfile
from pathlib import Path

from experiments.collect import PRIMARY, SEEDS, VARIANTS
from hopmask.weights import MAX_BYTES, loads

from .package_native import ROOT, VERSION, WEIGHTS, checksum

NAME = f"hopmask-{VERSION}-models.zip"
TRACES = ROOT / "study/runs"
NAMES = tuple(f"{variant}-{seed}.hm" for seed in SEEDS for variant in VARIANTS)


def members(blobs, traces):
    if set(blobs) != set(NAMES):
        raise ValueError("Expected three seeds and three model families")
    contents = dict(blobs)
    entries = []
    seen = set()
    for name in NAMES:
        key = Path(name).stem
        trace = json.loads((traces / (key + ".json")).read_text(encoding="utf8"))
        raw = blobs[name]
        digest = checksum(raw)
        if digest != trace["model_sha256"] or digest in seen:
            raise ValueError(f"Unrecognized or repeated weight digest for {name}")
        seen.add(digest)
        model = loads(raw)
        cfg = trace["config"]
        if (
            model.architecture != cfg["architecture"]
            or key != f"{model.architecture}-{cfg['seed']}"
        ):
            raise ValueError(f"Model family or seed mismatch for {name}")
        if cfg["seed"] == PRIMARY and raw != WEIGHTS[model.architecture].read_bytes():
            raise ValueError(f"Primary model changed in {name}")
        size = sum(p.numel() for p in model.parameters())
        if cfg["parameters"] != size:
            raise ValueError(f"Parameter count mismatch for {name}")
        entries.append(
            dict(
                file=name,
                seed=cfg["seed"],
                architecture=model.architecture,
                parameters=size,
                step=trace["selected_step"],
                sha256=digest,
            )
        )
    index = dict(
        version=VERSION,
        rate_hz=16000,
        hop=128,
        primary=f"complex-{PRIMARY}.hm",
        license="MIT",
        models=entries,
    )
    contents["index.json"] = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode(
        "ascii"
    )
    for name in ("LICENSE", "NOTICE.md", "MODELS.md"):
        contents[name] = (ROOT / name).read_text(encoding="utf8").encode("utf8")
    contents["SHA256SUMS"] = "".join(
        f"{checksum(contents[k])}  {k}\n" for k in sorted(contents)
    ).encode("ascii")
    return contents


def verify(path, traces=TRACES):
    with zipfile.ZipFile(path) as archive:
        if path.name != NAME or len(archive.infolist()) != len(NAMES) + 5:
            raise ValueError("Unexpected model archive name or file count")
        if any(
            f.file_size > MAX_BYTES or (f.external_attr >> 16) != (stat.S_IFREG | 0o644)
            for f in archive.infolist()
        ):
            raise ValueError("Invalid model archive member")
        blobs = {name: archive.read(name) for name in NAMES}
        expected = members(blobs, traces)
        if sorted(expected) != archive.namelist():
            raise ValueError("Unexpected model file list")
        for name, blob in expected.items():
            if archive.read(name) != blob:
                raise ValueError(f"Incorrect model archive content for {name}")
    print(checksum(path.read_bytes()), path.name)


def package(weights, out, traces=TRACES):
    files = members({name: (weights / name).read_bytes() for name in NAMES}, traces)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / NAME
        with zipfile.ZipFile(path, "x") as archive:
            for name, blob in sorted(files.items()):
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                archive.writestr(
                    info, blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )
        verify(path, traces)
        with (out / NAME).open("xb") as f:
            f.write(path.read_bytes())


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="Directory of .hm weights or archive with --verify"
    )
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.path)
    else:
        package(args.path, args.out)
