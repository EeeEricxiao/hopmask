"""Recreate the listening examples from the prespecified duration and strata."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from experiments.data import Corpus
from hopmask import RATE

ROOT = Path(__file__).resolve().parents[1]


def select(entries):
    indices = []
    labels = sorted({r["noise"] for r in entries})
    for i, noise in enumerate(labels):
        speaker = ("p232", "p257")[i % 2]
        snr = (2.5, 7.5, 12.5, 17.5)[i % 4]
        pool = [
            k
            for k, r in enumerate(entries)
            if (r["speaker"], r["noise"], r["snr_db"]) == (speaker, noise, snr)
        ]
        indices.append(
            min(
                pool,
                key=lambda k: (abs(entries[k]["length"] - int(RATE * 3.5)), entries[k]["id"]),
            )
        )
    return indices


def pack(corpus, indices):
    records = []
    for i in indices:
        meta = corpus.entries[i]
        clip = {k: meta[k] for k in ("id", "noise", "snr_db")}
        # Interleaved noisy and clean int16 LE. Quantization is only for the
        # listening UI. Study metrics use the pristine float32 cache.
        samples = np.rint(corpus[i] * 32768).clip(-32768, 32767).astype("<i2")
        records.append(dict(**clip, pcm=base64.b64encode(samples.tobytes()).decode("ascii")))
    return records


def examples(cache: Path):
    corpus = Corpus(cache, "test")
    expected = json.loads((ROOT / "study/examples.json").read_text(encoding="utf8"))
    selected = select(corpus.entries)
    for i, spec in zip(selected, expected["examples"], strict=True):
        if any(corpus.entries[i][k] != v for k, v in spec.items()):
            raise ValueError("Listening samples do not match the selection rule")
    return pack(corpus, selected)
