"""Swap hidden states after digital silence. See study/onset-plan.md."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.data import Corpus
from experiments.prepare import VALIDATION
from hopmask import HOP, load_model

from .build_web import MODELS
from .onset import FREQUENCIES, PAST, PER_VOICE, ratios, select, stimulus

SCHEMA = ("id", "hz", "model", "reset", "early", "late", "whole")
RESETS = ("neither", "global", "local", "both")
GROUPS = {
    "clean": (0,),
    "below125": tuple(f for f in FREQUENCIES if f < 125),
    "above125": tuple(f for f in FREQUENCIES if f > 125),
}


def interventions(model, size):
    cold = model.initial_state(size)
    zeros = cold.history.new_zeros(size, PAST)
    y, state = model.step(zeros)
    if torch.count_nonzero(y) or any(not torch.count_nonzero(h) for h in state[-2:]):
        raise ValueError("Expected silent output and two nonzero GRU states")
    both = state._replace(global_hidden=cold.global_hidden, local_hidden=cold.local_hidden)
    if not all(torch.equal(a, b) for a, b in zip(both, cold, strict=True)):
        raise ValueError("Nonzero filterbank history after silence")
    return {
        "neither": state,
        "global": state._replace(global_hidden=cold.global_hidden),
        "local": state._replace(local_hidden=cold.local_hidden),
        "both": both,
    }


@torch.inference_mode()
def measure(clips):
    for name, path in MODELS.items():
        model = load_model(path).eval()
        states = interventions(model, len(clips))
        for hz in (0, *FREQUENCIES):
            dry = [
                stimulus(x, hz, phase)[0] if hz else x.astype("<f4") for _, x, phase in clips
            ]
            signal = torch.nn.functional.pad(torch.from_numpy(np.stack(dry)), (0, HOP))
            for label, state in states.items():
                output, _ = model.step(signal, state)
                aligned = output[:, HOP:].numpy()
                for (key, x, _), y in zip(clips, aligned, strict=True):
                    yield [key, hz, name, label, *ratios(x, y)]
            print(name, hz or "clean", flush=True)


def summarize(records, native):
    scores = {}
    for key, hz, model, reset, *s in records:
        item = (key, int(hz), model, reset)
        values = np.asarray(s, dtype=np.float64)
        if (
            item in scores
            or item[1] not in (0, *FREQUENCIES)
            or model not in MODELS
            or reset not in RESETS
            or values.shape != (3,)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Unexpected or repeated intervention")
        scores[item] = values
    clips = sorted({r[0] for r in scores})
    if len(clips) != PER_VOICE * len(VALIDATION) or any(
        sum(k.startswith(s + "_") for k in clips) != PER_VOICE for s in VALIDATION
    ):
        raise ValueError("Unmatched validation speakers")
    expected = len(clips) * len(MODELS) * (1 + len(FREQUENCIES)) * len(RESETS)
    if len(scores) != expected:
        raise ValueError("Incomplete intervention data")

    matched = {}
    for row in native:
        if row["history"] == "tone":
            continue
        reset = {"cold": "both", "silence": "neither"}[row["history"]]
        ident = row["id"], int(row["hz"]), row["model"], reset
        if ident in matched or ident not in scores or not ident[1]:
            raise ValueError("Unmatched Rust trial")
        other = np.asarray([row[k] for k in SCHEMA[-3:]], dtype=np.float64)
        matched[ident] = np.abs(scores[ident] - other).max()
    if len(matched) != len(clips) * len(MODELS) * len(FREQUENCIES) * 2:
        raise ValueError("Missing Rust trial")
    gap = np.max(list(matched.values()))
    if not np.isfinite(gap) or gap > 0.01:
        raise ValueError(f"Rust and PyTorch boundary results differ by {gap} dB")

    groups = []
    for group, tones in GROUPS.items():
        for model in MODELS:
            record = {}
            for reset in RESETS:
                a = np.stack([scores[k, hz, model, reset] for k in clips for hz in tones])
                record[reset] = {
                    s: round(float(v), 7) for s, v in zip(SCHEMA[-3:], a.mean(0), strict=True)
                }
            groups.append(dict(group=group, model=model, **record))
    return {
        "trials": expected,
        "matched": len(matched),
        "max_native_gap_db": round(float(gap), 9),
        "groups": groups,
    }


def verify(folder):
    with (
        (folder / "state.csv").open(encoding="utf8", newline="") as f,
        (folder / "onset.csv").open(encoding="utf8", newline="") as g,
    ):
        rows = csv.reader(f)
        if tuple(next(rows)) != SCHEMA:
            raise ValueError("Incorrect state probe columns")
        return summarize(rows, csv.DictReader(g))


def main(args):
    if not args.check:
        if args.cache is None:
            raise ValueError("Pass --cache for the validation audio")
        torch.set_num_threads(args.threads)
        recordings = list(select(Corpus(args.cache, "valid")))
        data = list(measure(recordings))
        with (args.folder / "state.csv").open("w", encoding="utf8", newline="") as f:
            rows = csv.writer(f, lineterminator="\n")
            rows.writerow(SCHEMA)
            rows.writerows(data)
    result = verify(args.folder)
    path = args.folder / "state.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8")) != result:
            raise ValueError("Stale intervention summary")
    else:
        path.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result["matched"], "paired trials, max native gap", result["max_native_gap_db"])
    for row in result["groups"]:
        print(row["group"], row["model"], *[row[r]["early"] for r in RESETS])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--folder", type=Path, default=Path("study/runtime"))
    p.add_argument("--threads", type=int, default=2)
    main(p.parse_args())
