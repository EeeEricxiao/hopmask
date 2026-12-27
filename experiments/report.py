"""Build the study tables from per-recording CSVs. No audio or checkpoint needed."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .collect import PRIMARY, SEEDS, VARIANTS
from .evaluate import FIELDS, METRICS, plans

DRAWS = 10000
RESAMPLE_SEED = 2731


def read_scores(directory: Path, names=None):
    metadata = None
    scores = {}
    if names is None:
        names = [row[0] for row in plans()]
    for name in names:
        with (directory / f"{name}.csv").open(encoding="utf8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != [*FIELDS, *METRICS]:
                raise ValueError(f"Incorrect schema for {name}")
            rows = list(reader)
        current = [{k: r[k] for k in FIELDS} for r in rows]
        if metadata is None:
            metadata = current
            if len({r["id"] for r in rows}) != 824 or Counter(r["speaker"] for r in rows) != {
                "p232": 393,
                "p257": 431,
            }:
                raise ValueError("Missing or duplicated test utterances")
            if {r["noise"] for r in rows} != {"bus", "cafe", "living", "office", "psquare"}:
                raise ValueError("Wrong noise strata")
            if {float(r["snr_db"]) for r in rows} != {2.5, 7.5, 12.5, 17.5}:
                raise ValueError("Wrong nominal SNR strata")
            if any(r["id"].split("_")[0] != r["speaker"] or int(r["length"]) < 1 for r in rows):
                raise ValueError("Invalid metadata")
        elif current != metadata:
            raise ValueError(f"Unpaired rows for {name}")
        data = np.array([[float(r[k]) for k in METRICS] for r in rows], dtype=np.float64)
        outliers = data[:, -1]
        length = np.array([int(r["length"]) for r in rows])
        if (
            not np.isfinite(data).all()
            or (np.abs(data[:, 2]) > 1.000001).any()
            or (outliers < 0).any()
            or (outliers > length).any()
            or (outliers != np.floor(outliers)).any()
        ):
            raise ValueError(f"Invalid scores in {name}")
        scores[name] = data
    return metadata, scores


def bootstrap_counts(groups, draws=DRAWS, seed=RESAMPLE_SEED):
    """Resample utterances within each speaker, keeping fixed stratum sizes."""
    labels = np.asarray(groups)
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, len(labels)), dtype=np.float64)
    for label in np.unique(labels):
        mask = labels == label
        n = int(mask.sum())
        counts[:, mask] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return counts


def paired(deltas, counts):
    """All comparisons share the same paired draws. Never resample model outputs independently."""
    samples = counts @ deltas[:, :3] / len(deltas)
    bounds = np.percentile(samples, [2.5, 97.5], axis=0)
    return {
        k: dict(
            mean=float(deltas[:, i].mean()),
            median=float(np.median(deltas[:, i])),
            low=float(bounds[0, i]),
            high=float(bounds[1, i]),
            wins=int((deltas[:, i] > 0).sum()),
            losses=int((deltas[:, i] < 0).sum()),
        )
        for i, k in enumerate(METRICS[:3])
    }


def describe(data):
    result = {k: float(data[:, i].mean()) for i, k in enumerate(METRICS[:-1])}
    return dict(
        **result,
        out_of_range=int(data[:, -1].sum()),
        si_sdr_p10=float(np.percentile(data[:, 0], 10)),
    )


def strata(metadata, scores):
    cells = {}
    for field in ("speaker", "noise", "snr_db"):
        labels = np.array([row[field] for row in metadata])
        groups = {}
        for value in sorted(set(labels), key=float if field == "snr_db" else str):
            subset = labels == value
            groups[str(value)] = dict(
                count=int(subset.sum()),
                scores={k: describe(v[subset]) for k, v in scores.items()},
            )
        cells[field] = groups
    return cells


def make_report(metadata, scores, draws=DRAWS):
    counts = bootstrap_counts([r["speaker"] for r in metadata], draws=draws)
    primary = f"complex-{PRIMARY}"
    stats = {k: describe(x) for k, x in scores.items()}
    contrasts = {}
    for seed in SEEDS:
        key = f"complex-{seed}"
        for comparison in ["input", f"magnitude-{seed}", f"phase-{seed}"]:
            contrasts[f"{key}_minus_{comparison}"] = paired(
                scores[key] - scores[comparison], counts
            )
    for taps in range(3):
        contrasts[f"{primary}_minus_taps-{taps}"] = paired(
            scores[primary] - scores[f"taps-{taps}"], counts
        )

    models = ["input", *[f"{variant}-{PRIMARY}" for variant in VARIANTS]]
    cells = strata(metadata, {m: scores[m] for m in models})

    delta = scores[primary] - scores["input"]
    failures = []
    for i in np.argsort(delta[:, 0], kind="stable")[:10]:
        failures.append(
            dict(
                **metadata[i],
                noisy=float(scores["input"][i, 0]),
                enhanced=float(scores[primary][i, 0]),
                change=float(delta[i, 0]),
            )
        )
    regressions = {
        "si_sdr_loss_gt_1db": int((delta[:, 0] < -1.0).sum()),
        "stoi_loss_gt_0.01": int((delta[:, 2] < -0.01).sum()),
        "both_improved": int(((delta[:, 0] > 0) & (delta[:, 2] > 0)).sum()),
    }
    return dict(
        n=len(metadata),
        samples=sum(int(r["length"]) for r in metadata),
        primary=primary,
        bootstrap=dict(
            draws=draws, seed=RESAMPLE_SEED, strata="speaker", unit="utterance", confidence=0.95
        ),
        means=stats,
        paired=contrasts,
        by=cells,
        worst_si_sdr_changes=failures,
        regressions=regressions,
    )


def rounded(value):
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("study"))
    p.add_argument("--check", action="store_true", help="Compare with the published JSON")
    args = p.parse_args()
    meta, values = read_scores(args.directory / "scores")
    report = rounded(make_report(meta, values))
    path = args.directory / "summary.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8")) != report:
            raise SystemExit("Published summary differs from the trial table")
    else:
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf8",
        )
    for name, row in report["means"].items():
        print(f"{name:24} {row['si_sdr']:8.4f} {row['snr']:8.4f} {row['stoi']:9.6f}")
    print(json.dumps(report["regressions"], indent=2))


if __name__ == "__main__":
    main()
