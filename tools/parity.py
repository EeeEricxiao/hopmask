"""Compare the eager PyTorch, native Rust and WebAssembly engines sample by sample."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from hopmask import HOP, RATE, load_model

NODE = Path(__file__).with_name("wasm.mjs")


def fixtures():
    rng = np.random.default_rng(173)
    yield "empty", np.empty(0, np.float32)
    for n in (1, 17, HOP - 1, HOP, HOP + 1, 2 * HOP, 1023, 1024, 1025, 192 * HOP - 1):
        x = rng.normal(0, 0.07, n).astype(np.float32)
        x[[0, -1]] = [-0.85, 0.9]
        yield f"edge_{n}", x
    yield "silence", np.zeros(13 * HOP, np.float32)
    yield "dc", np.full(19 * HOP, 0.4, np.float32)
    yield "nyquist", np.tile([-0.9, 0.9], 15 * HOP).astype(np.float32)
    t = np.arange(2 * RATE + 17) / RATE
    yield "sweep", (0.2 * np.sin(2 * np.pi * t * (60 + 1920 * t))).astype(np.float32)
    x = np.zeros(2 * RATE, np.float32)
    x[4299:18915] = rng.normal(0, 0.1, 14616)
    yield "gaps", x


def cases(directory):
    yield from fixtures()
    if directory is not None:
        from experiments.data import Corpus

        valid = Corpus(directory, "valid")
        for i, meta in enumerate(valid.entries):
            yield meta["id"], valid[i][:, 0].copy()


def run_backend(cmd, audio):
    process = subprocess.run(
        cmd,
        input=audio.astype("<f4", copy=False).tobytes(),
        capture_output=True,
        timeout=120,
    )
    if process.returncode:
        raise RuntimeError(process.stderr.decode(errors="replace")[:4096])
    return np.frombuffer(process.stdout, dtype="<f4")


def check(args):
    torch.set_num_threads(1)
    net = load_model(args.model)
    commands = {
        "native": [args.native, args.model, "--raw"],
        "wasm": ["node", NODE, args.wasm, args.model],
    }
    rows = []
    for index, (key, x) in enumerate(cases(args.valid)):
        ref = net.enhance(torch.from_numpy(x)[None]).numpy()[0] if len(x) else x
        row = {"id": key, "samples": len(x)}
        for backend, cmd in commands.items():
            actual = run_backend(cmd, x)
            if actual.shape != ref.shape or not np.isfinite(actual).all():
                raise AssertionError(f"{key} {backend} invalid length or non-finite PCM")
            delta = actual.astype(np.float64) - ref
            peak = float(np.max(np.abs(delta), initial=0))
            rms = float(np.sqrt(delta @ delta / max(len(delta), 1)))
            row[f"{backend}_max"] = peak
            row[f"{backend}_rms"] = rms
            if not (peak <= 1e-4 and rms <= 1e-5):
                raise AssertionError(f"{key} {backend} max {peak} rms {rms}")
            if key == "silence" and actual.any():
                raise AssertionError(f"{backend} added sound to silence")
        rows.append(row)
        if (index + 1) % 100 == 0:
            print(f"Verified {index + 1} signals", flush=True)
    if args.csv:
        args.csv.parent.mkdir(exist_ok=True, parents=True)
        with args.csv.open("w", encoding="utf8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary = {k: max(row[k] for row in rows) for k in list(rows[0])[2:]}
    print(
        json.dumps(
            dict(signals=len(rows), samples=sum(r["samples"] for r in rows), worst=summary),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("wasm", type=Path)
    p.add_argument(
        "--valid", type=Path, help="Also compare every validation recording in this cache"
    )
    p.add_argument("--csv", type=Path)
    check(p.parse_args())
