"""Summarize the supplementary RNNoise systems comparison on the paired test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .build_rnnoise import SHA256, URL
from .collect import PRIMARY
from .report import (
    DRAWS,
    RESAMPLE_SEED,
    bootstrap_counts,
    describe,
    paired,
    read_scores,
    rounded,
    strata,
)
from .rnnoise import DELAY, FRAME, RATE

SYSTEMS = ("rnnoise-test-native48", "rnnoise-test-shared16")


def external(directory, metadata, scores, *, draws=DRAWS):
    current, values = read_scores(directory / "reference", SYSTEMS)
    if current != metadata:
        raise ValueError("External systems are not paired with the primary study")
    key = f"complex-{PRIMARY}"
    counts = bootstrap_counts([m["speaker"] for m in metadata], draws=draws)
    report = dict(
        n=len(metadata),
        source=dict(url=URL, sha256=SHA256, rate_hz=RATE, frame=FRAME, alignment_samples=DELAY),
        primary=key,
        bootstrap=dict(
            draws=draws, seed=RESAMPLE_SEED, strata="speaker", unit="utterance", confidence=0.95
        ),
        means={
            k: describe(v)
            for k, v in {key: scores[key], "input": scores["input"], **values}.items()
        },
        paired={f"{key}_minus_{k}": paired(scores[key] - x, counts) for k, x in values.items()},
        by=strata(metadata, values),
    )
    return rounded(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("study"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    metadata, scores = read_scores(args.directory / "scores")
    result = external(args.directory, metadata, scores)
    path = args.directory / "reference/summary.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8")) != result:
            raise SystemExit("Stale reference summary")
    else:
        path.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf8",
        )
    for key, row in result["means"].items():
        print(f"{key:24} {row['si_sdr']:8.4f} {row['snr']:8.4f} {row['stoi']:9.6f}")


if __name__ == "__main__":
    main()
