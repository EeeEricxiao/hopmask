"""Audit transcriptions and bootstrap complete pairs of readers from error counts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .asr import GROUP, recorded
from .asr_assets import FILES, LIBRI_SHA, MODEL_ID, REVISION
from .asr_cases import (
    CONDITIONS,
    ID,
    MODEL_SHA,
    PER_READER,
    RATE,
    READERS,
    SYSTEMS,
    generator,
    save_json,
)
from .report import rounded

DRAWS = 10_000
SEED = 6186
COMPARISONS = ((1, 0), (2, 0), (1, 2))
GROUPS = {"nonspeech": (1, 2, 3, 4), **{key: (i,) for i, key in enumerate(CONDITIONS)}}
COUNT_FIELDS = (
    "words",
    "chars",
    "word_sub",
    "word_del",
    "word_ins",
    "char_sub",
    "char_del",
    "char_ins",
    "unknown",
)


def audit_manifest(run):
    front, asr, cases = run["front_ends"], run["recognizer"], run["cases"]
    if (
        front["corpus_sha256"] != LIBRI_SHA
        or front["model_sha256"] != MODEL_SHA
        or tuple(front["systems"]) != SYSTEMS
        or tuple(front["conditions"]) != CONDITIONS
    ):
        raise ValueError("Unexpected corpus or speech systems")
    if (
        asr["id"],
        asr["revision"],
        asr["files"],
        asr["tf32"],
        asr["dtype"],
        asr["batch"],
        asr["attention"],
    ) != (MODEL_ID, REVISION, FILES, False, "float32", 3, "eager"):
        raise ValueError("Unexpected recognizer")
    if len(cases) != READERS * PER_READER or len({r["id"] for r in cases}) != len(cases):
        raise ValueError("Wrong target coverage")
    readers = sorted({r["reader"] for r in cases})
    if len(readers) != READERS:
        raise ValueError("Wrong reader count")
    order = generator(6181).permutation(readers).tolist()
    seen = set()
    offset = 0
    for i, r in enumerate(cases):
        index, slot = divmod(i, PER_READER)
        if slot == 0:
            offset = 0
        if (r["reader"], r["partner"], r["slot"], r["pair"], r["background_offset"]) != (
            order[index],
            order[index ^ 1],
            slot,
            index // 2,
            offset,
        ):
            raise ValueError("Broken reader pairing, order or background position")
        if (
            not ID.fullmatch(r["id"])
            or int(r["id"].split("-")[0]) != r["reader"]
            or not 3 * RATE <= r["length"] <= 12 * RATE
            or len(r["inputs"]) != len(CONDITIONS)
        ):
            raise ValueError("Invalid target metadata")
        offset += r["length"]
        for digest in r["inputs"]:
            if digest in seen or not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("Duplicate or invalid stimulus digest")
            seen.add(digest)
    return cases


def tables(directory):
    run = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    cases = audit_manifest(run)
    rows = recorded(directory / "edits.csv", cases)
    if len(rows) != len(cases) * GROUP:
        raise ValueError("Missing transcription results")
    shape = (READERS, PER_READER, len(CONDITIONS), len(SYSTEMS))
    counts = {k: np.array([int(r[k]) for r in rows]).reshape(shape) for k in COUNT_FIELDS}
    if any(np.min(x) < 0 or np.max(x) > 10_000 for x in counts.values()):
        raise ValueError("Invalid edit count")
    for unit in ("word", "char"):
        n = counts[unit + "s"]
        if n.min() < 1 or not np.all(n == n[:, :, :1, :1]):
            raise ValueError("Reference differs between matched rows")
        if np.any(counts[unit + "_del"] + counts[unit + "_sub"] > n):
            raise ValueError("Too many edits of reference tokens")
    if np.any(counts["words"] > counts["chars"]):
        raise ValueError("Invalid reference lengths")

    def predictions(unit):
        return counts[unit + "s"] + counts[unit + "_ins"] - counts[unit + "_del"]

    if np.any(predictions("word") > predictions("char")) or np.any(
        counts["unknown"] > predictions("char")
    ):
        raise ValueError("Invalid hypothesis lengths")
    sdr = []
    for row in rows:
        if row["condition"] == "clean":
            if row["si_sdr"] != "":
                raise ValueError("Clean waveform cannot be used to score input SI-SDR gain")
            sdr.append(0.0)
        else:
            sdr.append(float(row["si_sdr"]))
    if not np.isfinite(sdr).all():
        raise ValueError("Invalid SI-SDR")
    counts["si_sdr"] = np.asarray(sdr).reshape(shape)
    return counts


def paired(delta, draws):
    if delta.shape != (READERS,) or not np.isfinite(delta).all():
        raise ValueError("One finite contrast is required for each reader")
    pairs = delta.reshape(READERS // 2, 2).mean(axis=1)
    values = pairs[draws].mean(axis=1)
    low, high = np.percentile(values, [2.5, 97.5])
    return dict(mean=float(np.mean(delta)), low=float(low), high=float(high))


def group(counts, indices, draws):
    # Preserve the reader axis and the three matched systems.
    def total(key):
        return np.take(counts[key], indices, axis=2).sum(axis=(1, 2))

    words = total("words")
    chars = total("chars")
    edits = sum(total("word_" + op) for op in ("sub", "del", "ins"))
    char_edits = sum(total("char_" + op) for op in ("sub", "del", "ins"))
    wer = 100.0 * edits / words
    cer = 100.0 * char_edits / chars
    gains = None
    if 0 not in indices:
        absolute = total("si_sdr") / (len(indices) * PER_READER)
        gains = absolute - absolute[:, :1]
    systems = {}
    for i, key in enumerate(SYSTEMS):
        systems[key] = dict(
            wer=float(wer[:, i].mean()),
            cer=float(cer[:, i].mean()),
            micro_wer=100.0 * int(edits[:, i].sum()) / int(words[:, i].sum()),
            word_errors=int(edits[:, i].sum()),
            unknown=int(total("unknown")[:, i].sum()),
            word_sub=int(total("word_sub")[:, i].sum()),
            word_del=int(total("word_del")[:, i].sum()),
            word_ins=int(total("word_ins")[:, i].sum()),
            si_sdri=None if gains is None else float(gains[:, i].mean()),
        )
    contrasts = {}
    for a, b in COMPARISONS:
        diff = edits[:, a] - edits[:, b]
        contrasts[f"{SYSTEMS[a]}_minus_{SYSTEMS[b]}"] = dict(
            wer_pp=paired(wer[:, a] - wer[:, b], draws),
            cer_pp=paired(cer[:, a] - cer[:, b], draws),
            fewer_errors=int((diff < 0).sum()),
            more_errors=int((diff > 0).sum()),
            tied=int((diff == 0).sum()),
            si_sdri_db=None if gains is None else paired(gains[:, a] - gains[:, b], draws),
        )
    return dict(
        n=PER_READER * READERS * len(indices),
        words=int(words[:, 0].sum()),
        chars=int(chars[:, 0].sum()),
        systems=systems,
        contrasts=contrasts,
    )


def summarize(counts, n=DRAWS):
    pairs = READERS // 2
    draws = generator(SEED).integers(0, pairs, size=(n, pairs))
    result = dict(
        bootstrap=dict(unit="reader_pair", clusters=pairs, draws=n, seed=SEED, confidence=0.95),
        groups={name: group(counts, idx, draws) for name, idx in GROUPS.items()},
    )
    return rounded(result)


def report(directory, check):
    result = summarize(tables(directory))
    path = directory / "summary.json"
    if check:
        if result != json.loads(path.read_text(encoding="utf8")):
            raise ValueError("Stale transcription summary")
    else:
        save_json(path, result)
    for label, g in result["groups"].items():
        systems = g["systems"]
        change = g["contrasts"]["hopmask_minus_input"]["wer_pp"]
        gain = systems["hopmask"]["si_sdri"]
        print(
            f"{label:14}",
            *(f"{systems[k]['wer']:6.2f}" for k in SYSTEMS),
            f"delta {change['mean']:+.2f} [{change['low']:+.2f},{change['high']:+.2f}] pp",
            "-" if gain is None else f"{gain:+.2f} dB",
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("study/asr"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    report(args.directory, args.check)
