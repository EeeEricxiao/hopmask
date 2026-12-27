"""Collect warm per-hop compute times on a contiguous validation stream."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from experiments.data import Corpus
from hopmask import HOP, RATE

from .parity import NODE

BUDGET_US = 1e6 * HOP / RATE


def summarize(values):
    samples = np.asarray(values, dtype=np.float64)
    if not samples.size or (samples < 0).any() or not np.isfinite(samples).all():
        raise ValueError("Invalid timing samples")
    q = np.percentile(samples, [50, 95, 99, 99.9, 100])
    return dict(
        count=len(samples),
        mean_us=float(samples.mean()),
        median_us=float(q[0]),
        p95_us=float(q[1]),
        p99_us=float(q[2]),
        p999_us=float(q[3]),
        max_us=float(q[4]),
        over_8ms=int((samples > BUDGET_US).sum()),
        rtf=float(samples.mean() / BUDGET_US),
    )


def timing_summary(rows):
    return {
        backend: summarize([r["us"] for r in rows if r["backend"] == backend])
        for backend in sorted({r["backend"] for r in rows})
    }


def measure(args):
    if args.repetitions < 1 or not 1 <= args.hops <= 131072:
        raise ValueError("Need positive repetitions and 1 to 131,072 hops")
    valid = Corpus(args.cache, "valid")
    pcm = valid.samples[: args.hops * HOP, 0].astype("<f4", copy=False).tobytes()
    if len(pcm) != args.hops * HOP * 4:
        raise ValueError("Insufficient audio in validation cache")
    commands = {
        "native": [args.timings, args.model],
        "wasm": ["node", NODE, args.wasm, args.model, "--timings"],
    }
    versions = {
        program: subprocess.check_output([program, "--version"], text=True).strip()
        for program in ("node", "rustc")
    }
    meta = dict(
        system=platform.system(),
        arch=platform.machine(),
        cpu=args.cpu,
        versions=versions,
        hops=args.hops,
        repetitions=args.repetitions,
        warmup=1024,
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        wasm_sha256=hashlib.sha256(args.wasm.read_bytes()).hexdigest(),
        audio_sha256=hashlib.sha256(pcm).hexdigest(),
    )
    rows = []
    for repeat in range(args.repetitions):
        for name in ["wasm", "native"] if repeat % 2 else ["native", "wasm"]:
            raw = subprocess.check_output(commands[name], input=pcm, timeout=300)
            values = json.loads(raw)
            if len(values) != args.hops:
                raise ValueError("Incorrect number of timing samples")
            print(name, repeat, summarize(values), flush=True)
            rows.extend(
                dict(backend=name, trial=repeat, hop=i, us=round(v, 4))
                for i, v in enumerate(values)
            )
    meta["summary"] = timing_summary(rows)
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "timings.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "timings.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf8"
    )
    print(json.dumps(meta["summary"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("timings", type=Path, help="Built Rust timings example")
    p.add_argument("wasm", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cpu", required=True, help="CPU model for the measurement log")
    p.add_argument("--hops", type=int, default=12500)
    p.add_argument("--repetitions", type=int, default=4)
    measure(p.parse_args())
