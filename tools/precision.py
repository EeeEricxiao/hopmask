"""Isolate the change from training FFT precision to deployment precision on validation audio."""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.data import Corpus
from experiments.objective import ratios
from hopmask import load_model


@torch.inference_mode()
def measure(model: Path, cache: Path, path: Path):
    torch.set_num_threads(2)
    corpus = Corpus(cache, "valid")
    high = load_model(model)
    low = copy.deepcopy(high)
    low.bank.precise_fft = False
    results = []
    for indices, pair, sizes in corpus.batches(range(len(corpus)), 8, "cpu"):
        x, s = pair.unbind(-1)
        a = low.enhance(x)
        b = high.enhance(x)
        sa, na = ratios(a.double(), s.double(), sizes)
        sb, nb = ratios(b.double(), s.double(), sizes)
        for i, k in enumerate(indices):
            diff = (a[i, : sizes[i]] - b[i, : sizes[i]]).double()
            results.append(
                dict(
                    id=corpus.entries[k]["id"],
                    peak=float(diff.abs().max()),
                    rms=float(diff.square().mean().sqrt()),
                    si_sdr_delta=float(sb[i] - sa[i]),
                    snr_delta=float(nb[i] - na[i]),
                )
            )
    results.sort(key=lambda r: r["id"])
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for field in list(results[0])[1:]:
        values = np.array([r[field] for r in results])
        print(field, "avg", values.mean(), "max abs", np.abs(values).max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    measure(args.model, args.cache, args.csv)
