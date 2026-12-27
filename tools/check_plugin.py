"""Compare host-rate CLAP audio against SciPy FIR conversion around the native model."""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src/hopmask/hopmask.hm"
RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000)
RATE = 16000


def radius(src, dst):
    return 0 if src == dst else math.ceil(64 * src / min(src, dst))


@lru_cache(maxsize=32)
def kernel(src, dst):
    """Single symmetric filter on the conceptual upsampled grid, in float64."""
    up = dst // math.gcd(src, dst)
    width = 0.94 * min(src, dst) / (src * up)
    h = signal.firwin(2 * radius(src, dst) * up + 1, width, window=("kaiser", 10.0))
    phase = np.arange(len(h)) % up
    return h / np.bincount(phase, weights=h)[phase] / up


def convert(x, src, dst):
    if src == dst:
        return x
    return signal.resample_poly(x.astype(np.float64), dst, src, window=kernel(src, dst))


def probes(rate, cache):
    rng = np.random.default_rng(173)
    t = np.arange(2 * rate + 37) / rate
    y = signal.chirp(t, 73, 2.0, 0.48 * rate, method="logarithmic")
    x = 0.07 * y + 0.1 * np.sin(232 * np.pi * t) + rng.normal(0.0, 0.026, len(t))
    x[rate // 2 : rate] = 0
    x[rate - 1] = 0.75
    x[[0, -1]] = [-0.6, 0.55]
    yield "sweep", x
    if cache is not None:
        from experiments.data import Corpus

        valid = Corpus(cache, "valid")
        for index in (0, 120, 274, 502, 769):
            yield valid.entries[index]["id"], convert(valid[index][:, 0], RATE, rate)


def compare(args, name, rate, audio):
    x = np.pad(audio, (0, rate // 5)).astype("<f4")
    plugin = subprocess.run(
        [args.host.resolve(), args.plugin.resolve(), str(rate)],
        input=x.tobytes(),
        capture_output=True,
        timeout=20,
        check=True,
    )
    latency, tail = map(int, plugin.stderr.split())
    expected = radius(rate, RATE) + math.ceil((256 + radius(RATE, rate)) * rate / RATE)
    if latency != expected or not latency < tail < rate // 5:
        raise ValueError(f"reported latency or tail incorrect at {rate} Hz")
    output = np.frombuffer(plugin.stdout, dtype="<f4")
    if output.shape != x.shape or output[:latency].any() or output[len(audio) + tail :].any():
        raise ValueError(f"length, startup or tail mismatch at {rate} Hz")
    low = convert(x, rate, RATE).astype("<f4")
    native = subprocess.run(
        [args.native.resolve(), MODEL, "--raw"],
        input=low.tobytes(),
        capture_output=True,
        timeout=20,
        check=True,
    )
    clean = np.frombuffer(native.stdout, dtype="<f4")
    if clean.shape != low.shape:
        raise ValueError("native output length mismatch")
    reference = convert(clean, RATE, rate)
    delta = output[latency:].astype(float) - reference[: len(output) - latency]
    peak = float(np.max(np.abs(delta)))
    rms = float(np.sqrt(np.mean(delta**2)))
    if not (peak <= 1e-4 and rms <= 1e-5):
        raise AssertionError(f"{name} at {rate} Hz, peak {peak} RMS {rms}")
    return dict(
        id=name, rate=rate, latency=latency, tail=tail, samples=len(delta), peak=peak, rms=rms
    )


def main(args):
    rows = []
    for rate in RATES:
        group = [compare(args, name, rate, x) for name, x in probes(rate, args.valid)]
        print(
            rate,
            group[0]["latency"],
            max(row["peak"] for row in group),
            max(row["rms"] for row in group),
            flush=True,
        )
        rows.extend(group)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{sum(row['samples'] for row in rows):,} aligned output samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--valid", type=Path)
    parser.add_argument("--csv", type=Path)
    main(parser.parse_args())
