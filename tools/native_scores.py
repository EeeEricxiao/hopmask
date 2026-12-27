"""Post-hoc check of held-out endpoint rankings through the independent Rust stream.

The evaluator in experiments.metrics projects the estimate onto the reference.
This check uses the squared centered correlation instead. Recording IDs, lengths,
seeds and paired scores are validated before producing the diagnostic table.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiments.collect import PRIMARY, VARIANTS
from experiments.data import Corpus
from experiments.report import read_scores
from hopmask import RATE

from .build_web import MODELS
from .continuity import pack
from .examples import ROOT

BANDS = (0, 125, 500, 2000, 4000, 8000)
WINDOWS = (0, 250, 1000)
LABELS = [f"hz_{lo}_{hi}" for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True)]
START = [f"ms_{x}" for x in WINDOWS]


def diagnose(clean, signal):
    """Return two dB scores and two additive partitions of the error to signal ratio."""
    ref = clean.astype(np.float64)
    y = signal.astype(np.float64)
    if ref.ndim != 1 or ref.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("Invalid recording pair")
    a, b = ref - ref.mean(), y - y.mean()
    rho2 = np.sum(a * b) ** 2 / (np.sum(a * a) * np.sum(b * b))
    if not 0 < rho2 < 1:
        raise ValueError("Degenerate test correlation")
    err = y - ref
    energy = np.sum(ref**2)
    ratio = err**2 / energy
    sdr = 10 * np.log10(rho2 / (1 - rho2))
    snr = -10 * np.log10(ratio.sum())
    times = [min(len(err), n * RATE // 1000) for n in WINDOWS]
    times.append(len(err))
    blocks = [float(ratio[i:j].sum()) for i, j in zip(times[:-1], times[1:], strict=True)]
    # One-sided whole-utterance DFT. Rectangular window, no padding.
    bins = np.abs(np.fft.rfft(err)) ** 2 / (len(err) * energy)
    bins[1 : len(bins) - (len(err) % 2 == 0)] *= 2
    edges = [(hz * len(err) + RATE - 1) // RATE for hz in BANDS[:-1]] + [len(bins)]
    bands = [float(bins[i:j].sum()) for i, j in zip(edges[:-1], edges[1:], strict=True)]
    np.testing.assert_allclose([sum(bands), sum(blocks)], ratio.sum(), rtol=1e-10, atol=1e-15)
    return dict(
        si_sdr=float(sdr),
        snr=float(snr),
        **dict(zip(START + LABELS, blocks + bands, strict=True)),
    )


def render(model, exe, corpus, expected):
    rows = []
    lengths = [r["length"] for r in corpus.entries]
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as result:
        pack(source, corpus, range(len(lengths)), [0] * len(lengths), lengths)
        subprocess.run(
            [exe, MODELS[model]], stdin=source, stdout=result, timeout=600, check=True
        )
        if result.tell() != 4 * sum(lengths):
            raise ValueError("Output duration changed")
        result.seek(0)
        for i, meta in enumerate(corpus.entries):
            y = np.frombuffer(result.read(4 * lengths[i]), dtype="<f4")
            metrics = diagnose(corpus[i][:, 1], y)
            rows.append(dict(model=model, id=meta["id"], **metrics))
    got = np.asarray([[r["si_sdr"], r["snr"]] for r in rows])
    diff = np.abs(got - expected[:, :2])
    print(model, "mean", got.mean(axis=0), "max |difference|", diff.max(axis=0), flush=True)
    if not np.all(diff < 0.001):
        raise AssertionError("Portable stream score drift")
    return rows


def check(args):
    names = [f"{m}-{PRIMARY}" for m in VARIANTS]
    corpus = Corpus(args.cache, "test")
    meta, scores = read_scores(ROOT / "study" / "scores", names)
    if [r["id"] for r in corpus.entries] != [r["id"] for r in meta]:
        raise ValueError("Test recording order changed")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(render, m, args.segments, corpus, scores[k])
            for m, k in zip(VARIANTS, names, strict=True)
        ]
        rows = [r for job in futures for r in job.result()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("segments", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=1, choices=(1, 2, 3))
    check(p.parse_args())
