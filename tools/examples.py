"""Recreate the five prespecified pairs and three separate post-hoc error cases."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from experiments.collect import PRIMARY
from experiments.data import Corpus
from experiments.report import read_scores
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


def adverse(entries, scores):
    """Find the worst changes across the test set with deterministic tie breaking."""
    delta = scores[f"complex-{PRIMARY}"] - scores["input"]
    if delta.shape[0] != len(entries) or not np.isfinite(delta).all():
        raise ValueError("Unmatched score table")
    cases = []
    for column, key in ((0, "SI-SDR"), (2, "STOI")):
        i = min(range(len(entries)), key=lambda j: (delta[j, column], entries[j]["id"]))
        fields = dict(
            worst=key, si_sdr=round(float(delta[i, 0]), 6), stoi=round(float(delta[i, 2]), 6)
        )
        cases.append((i, fields))
    gap = scores[f"complex-{PRIMARY}"] - scores[f"magnitude-{PRIMARY}"]
    if gap.shape != delta.shape or not np.isfinite(gap).all():
        raise ValueError("Unmatched gain scores")
    i = min(range(len(entries)), key=lambda j: (gap[j, 0], entries[j]["id"]))
    cases.append(
        (
            i,
            dict(
                worst="gain", si_sdr=round(float(gap[i, 0]), 6), stoi=round(float(gap[i, 2]), 6)
            ),
        )
    )
    return cases


def listening(corpus, scores):
    regular = pack(corpus, select(corpus.entries))
    for i, fields in adverse(corpus.entries, scores):
        regular.append(dict(**pack(corpus, [i])[0], case=fields))
    return regular


def examples(cache: Path):
    corpus = Corpus(cache, "test")
    expected = json.loads((ROOT / "study/examples.json").read_text(encoding="utf8"))
    selected = select(corpus.entries)
    for i, spec in zip(selected, expected["examples"], strict=True):
        if any(corpus.entries[i][k] != v for k, v in spec.items()):
            raise ValueError("Listening samples do not match the selection rule")
    metadata, scores = read_scores(
        ROOT / "study/scores", ["input", f"complex-{PRIMARY}", f"magnitude-{PRIMARY}"]
    )
    if [r["id"] for r in metadata] != [r["id"] for r in corpus.entries]:
        raise ValueError("Test scores and clips are in different orders")
    return listening(corpus, scores)
