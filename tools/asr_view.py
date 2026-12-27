"""Derive the offline, per-reader view directly from the reproducible edit counts."""

from __future__ import annotations

import json

import numpy as np

from experiments.asr_cases import PER_READER, SYSTEMS
from experiments.asr_report import GROUPS, summarize, tables
from experiments.report import rounded


def reader_view(counts, readers, summary):
    data = {}
    for name, indices in GROUPS.items():

        def total(key, selected=indices):
            return np.take(counts[key], selected, axis=2).sum(axis=(1, 2))

        words = total("words")
        errors = sum(total("word_" + op) for op in ("sub", "del", "ins"))
        absolute = total("si_sdr") / (len(indices) * PER_READER)
        gains = absolute - absolute[:, :1]
        group = summary["groups"][name]
        rows = []
        for i, reader in enumerate(readers):
            rows.append(
                dict(
                    reader=reader,
                    words=int(words[i, 0]),
                    errors=errors[i].tolist(),
                    gain=None if name == "clean" else gains[i].tolist(),
                )
            )
        data[name] = dict(
            rows=sorted(rows, key=lambda r: r["reader"]),
            intervals=[group["contrasts"][f"{s}_minus_input"]["wer_pp"] for s in SYSTEMS[1:]],
        )
    return rounded(data)


def packed_asr(directory):
    values = tables(directory)
    summary = summarize(values)
    run = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    if json.loads((directory / "summary.json").read_text(encoding="utf8")) != summary:
        raise ValueError("Stale ASR summary")
    readers = [r["reader"] for r in run["cases"][::PER_READER]]
    return reader_view(values, readers, summary)
