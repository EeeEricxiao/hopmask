"""Generate the supplementary measurement tables from audited records."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from experiments.asr_cases import CONDITIONS
from experiments.collect import PRIMARY, SEEDS
from experiments.reference_report import SYSTEMS

FILTERS = {"magnitude": "Gain", "phase": "Phase", "complex": "HopMask"}
EXTERNAL = dict(zip(SYSTEMS, ("RNNoise at 48 kHz", "RNNoise via 16 kHz"), strict=True))


def table(columns, rows):
    text = ["| " + " | ".join(columns) + " |", "| --- |" + " ---: |" * (len(columns) - 1)]
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("Mismatched table width")
        text.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(text)


def contrast(row, digits=3):
    avg, lo, hi = (row[k] for k in ("mean", "low", "high"))
    return f"{avg:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def enhancement(data, ref, read):
    means = {**data["means"], **ref["means"]}
    paired = {**data["paired"], **ref["paired"]}
    noisy = means["input"]["si_sdr"]
    lines = [
        "## VoiceBank + DEMAND",
        f"Each filter processed the same {data['n']} complete utterances. "
        "SI-SDR, SNR and level use dB. The level column measures output power "
        "relative to the clean reference. The last column counts floating-point "
        "samples with absolute value above 1 before conversion to PCM16. "
        f"Each system produced {data['samples']:,} samples.",
        "### Paired test scores",
    ]

    def stats(name, key):
        x = means[key]
        return [
            name,
            f"{x['si_sdr']:.3f}",
            f"{x['si_sdr'] - noisy:+.3f}",
            f"{x['snr']:.3f}",
            f"{x['stoi']:.5f}",
            f"{x['level_db']:+.2f}",
            f"{x['out_of_range']:,}",
        ]

    rows = [stats("Input", "input")]
    for seed in SEEDS:
        for model, label in FILTERS.items():
            rows.append(stats(f"{label} {seed}", f"{model}-{seed}"))
    for key, name in EXTERNAL.items():
        rows.append(stats(name, key))
    lines.append(
        table(["System", "SI-SDR", "Gain vs input", "SNR", "STOI", "Level", "Outside ±1"], rows)
    )
    lines += [
        "### Paired differences",
        "Each entry subtracts the named comparison from HopMask at the indicated seed. "
        "The win count is the number of strictly positive SI-SDR changes. "
        "Brackets give the 95% percentile interval over "
        f"{data['bootstrap']['draws']:,} paired utterance resamples within speaker. "
        "Repeat seeds reuse the same test set.",
    ]

    def compare(label, seed, other):
        r = paired[f"complex-{seed}_minus_{other}"]
        return [
            label,
            seed,
            contrast(r["si_sdr"]),
            r["si_sdr"]["wins"],
            contrast(r["snr"]),
            contrast(r["stoi"], 5),
        ]

    rows = []
    for seed in SEEDS:
        rows.extend(
            [
                compare("Gain", seed, f"magnitude-{seed}"),
                compare("Phase", seed, f"phase-{seed}"),
                compare("Input", seed, "input"),
            ]
        )
    for key, label in EXTERNAL.items():
        rows.append(compare(label, PRIMARY, key))
    cols = ["Comparator", "Seed", "Δ SI-SDR", "Wins", "Δ SNR", "Δ STOI"]
    lines.append(table(cols, rows))
    lines += [
        "### Inference intervention",
        "Keep the primary checkpoint fixed and restrict its synthesis terms. "
        "The differences below measure the loss incurred by removing terms. "
        "The separately trained controls above can adapt to their output restrictions.",
        table(
            cols,
            [
                compare(label, PRIMARY, f"taps-{i}")
                for i, label in enumerate(
                    ("Real gain only", "Current complex term", "Current and one past term")
                )
            ],
        ),
    ]
    lines += [
        "### Strata at seed 173",
        "Each row averages SI-SDR over one subset. Speakers, noise classes and "
        "nominal SNR bands partition the same utterances three different ways.",
    ]
    rows = []
    for field in ("speaker", "noise", "snr_db"):
        for label, group in sorted(
            data["by"][field].items(), key=lambda r: float(r[0]) if field == "snr_db" else r[0]
        ):
            scores = group["scores"]
            names = ["input", *[f"{m}-{PRIMARY}" for m in FILTERS]]
            values = [scores[k]["si_sdr"] for k in names]
            rows.append(
                [
                    label + (" dB" if field == "snr_db" else ""),
                    group["count"],
                    *(f"{v:.3f}" for v in values),
                    f"{values[-1] - values[1]:+.3f}",
                ]
            )
    lines.append(table(["Subset", "N", "Input", "Gain", "Phase", "HopMask", "Δ vs gain"], rows))
    lines += [
        "### Smallest SI-SDR changes against input",
        "These ten recordings were selected **after** evaluation by sorting change from lowest to highest. "
        "The lab's [five main examples](examples.json) use a separate score-independent rule. "
        "Three extra cases show the largest losses in SI-SDR and STOI against "
        "the input and the largest SI-SDR loss against the gain-only control.",
        table(
            ["Utterance", "Noise", "Nominal SNR", "Input", "HopMask", "Δ dB"],
            [
                [
                    r["id"],
                    r["noise"],
                    r["snr_db"],
                    f"{r['noisy']:.3f}",
                    f"{r['enhanced']:.3f}",
                    f"{r['change']:+.3f}",
                ]
                for r in data["worst_si_sdr_changes"]
            ],
        ),
    ]
    lines += [
        "### Clean input and checkpoint selection",
        "Feed the clean test recordings to each filter and compare the output "
        "with that same clean input. The step was selected independently on "
        "770 validation utterances. Each clean SI-SDR and SNR is an absolute "
        "score, so a higher value indicates less distortion.",
    ]
    rows = []
    for seed in SEEDS:
        for key, label in FILTERS.items():
            name = f"{key}-{seed}"
            selected = read(f"runs/{name}.json")["selected_step"]
            stats_clean = stats(label, "clean-" + name)
            rows.append([label, seed, f"{selected:,}", stats_clean[1], *stats_clean[3:]])
    lines.append(
        table(["Filter", "Seed", "Step", "SI-SDR", "SNR", "STOI", "Level", "Outside ±1"], rows)
    )
    return lines


def recognition(data):
    lines = [
        "## LibriSpeech with controlled interference",
        "Word error rate (WER) and character error rate (CER) are percentages. "
        "Compute each reader's rate over the selected conditions, then average "
        "readers equally. S, D and I count substitutions, deletions and insertions "
        "across all readers. The pooled WER weights by reference word count. "
        "The nonspeech group combines pink and burst conditions at both SNRs.",
    ]
    rates, changes = [], []
    for condition in ("nonspeech", *CONDITIONS):
        row = data["groups"][condition]
        for system in ("input", "hopmask", "rnnoise"):
            stats = row["systems"][system]
            rates.append(
                [
                    f"{condition} / {system}",
                    f"{stats['wer']:.2f}",
                    f"{stats['micro_wer']:.2f}",
                    f"{stats['cer']:.2f}",
                    row["words"],
                    *(stats["word_" + key] for key in ("sub", "del", "ins")),
                ]
            )
        for other in ("input", "rnnoise"):
            comp = row["contrasts"]["hopmask_minus_" + other]
            gain = comp["si_sdri_db"]
            changes.append(
                [
                    f"{condition} / {other}",
                    contrast(comp["wer_pp"], 2),
                    comp["fewer_errors"],
                    comp["tied"],
                    comp["more_errors"],
                    "—" if gain is None else contrast(gain, 2),
                ]
            )
    lines += [
        table(
            ["Condition / system", "WER", "Pooled WER", "CER", "Words", "S", "D", "I"], rates
        ),
        "### Paired effects across readers",
        "Subtract the named system from HopMask. Negative WER differences favor HopMask. "
        "Positive SI-SDR differences favor HopMask. Fewer, tied and more count readers "
        "by word edits. The 95% intervals resample 20 disjoint reader pairs. "
        "The input of a clean trial is its own reference, so no SI-SDR change is defined.",
        table(
            ["Condition / comparator", "Δ WER (pp)", "Fewer", "Tied", "More", "Δ SI-SDR (dB)"],
            changes,
        ),
    ]
    return lines


def runtime(read):
    lines = [
        "## Timing samples",
        "Durations are in microseconds, on one Windows x64 laptop. "
        "The first measurement set below ran without concurrent model fitting. "
        "The other ran while a GPU fit was in progress. These are separate runs "
        "under ordinary OS scheduling. They do not isolate a causal effect of load.",
    ]
    for category in ("timings", "callbacks"):
        rows = []
        for prefix, label in (("", "No fit"), ("loaded/", "During fit")):
            content = read("runtime/" + prefix + category + ".json")
            if category == "timings":
                sample = [
                    (name, 8000, row["over_8ms"], row)
                    for name, row in content["summary"].items()
                ]
            else:
                sample = [
                    (f"{r['rate']} Hz / {r['frames']}", r["budget_us"], r["over_budget"], r)
                    for r in content
                ]
            for item, budget, misses, row in sample:
                rows.append(
                    [
                        f"{label} / {item}",
                        f"{row['count']:,}",
                        *(f"{row[k + '_us']:.1f}" for k in ("median", "p99", "p999", "max")),
                        f"{budget:.1f}",
                        misses,
                    ]
                )
        lines += [
            "### Model hop" if category == "timings" else "### CLAP host callback",
            table(
                [
                    "Run / engine or frames",
                    "Calls",
                    "Median",
                    "p99",
                    "p99.9",
                    "Maximum",
                    "Period",
                    "Over",
                ],
                rows,
            ),
        ]
    return lines


def diagnostic(root, read):
    from .native_scores import LABELS, START
    from .state_probe import RESETS

    with (root / "runtime/test-native.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (root / "scores/input.csv").open(encoding="utf8", newline="") as f:
        classes = {r["id"]: r["noise"] for r in csv.DictReader(f)}
    partitions = []
    for label in ["All", *sorted(set(classes.values()))]:
        for model, name in FILTERS.items():
            use = [
                r
                for r in rows
                if r["model"] == model and (label == "All" or classes[r["id"]] == label)
            ]
            values = [statistics.mean(float(r[k]) for r in use) * 10000 for k in START + LABELS]
            partitions.append([label + " / " + name, *(f"{v:.2f}" for v in values)])
    tones = []
    for row in read("runtime/onset.json"):
        label = {"below125": "40–120", "above125": "160–4k"}.get(row["group"], row["group"])
        diff = row["tone"]["early"] - row["silence"]["early"]
        tones.append(
            [
                f"{label} / {FILTERS[row['model']]}",
                *[f"{row[k]['early']:.2f}" for k in ["cold", "silence", "tone"]],
                f"{diff:+.2f}",
                f"{row['silence']['late']:.2f}",
                f"{row['tone']['late']:.2f}",
            ]
        )
    swap = read("runtime/state.json")
    probes = []
    for row in swap["groups"]:
        label = {"clean": "Clean", "below125": "40–120", "above125": "160–4k"}[row["group"]]
        probes.append(
            [
                f"{label} / {FILTERS[row['model']]}",
                *[f"{row[name][key]:.2f}" for key in ("early", "late") for name in RESETS],
            ]
        )
    return [
        "## Post-hoc diagnostics",
        "[Protocol and interpretation limits](onset-plan.md) · [Rust stream scores](runtime/test-native.csv) · [Tone trials](runtime/onset.csv)",
        "### Error by time and frequency",
        "Each entry is 10,000 times the mean of squared error energy divided by whole-recording clean energy. "
        "The first three and last five columns each add to the same total, up to rounding. "
        "The first three use elapsed milliseconds. The rest use Hz. Lower is better.",
        table(
            [
                "Subset / filter",
                "0–250",
                "250–1k",
                "1k+",
                "0–125",
                "125–500",
                "500–2k",
                "2–4k",
                "4–8k",
            ],
            partitions,
        ),
        "### Controlled tone histories",
        "Early and late are the first and second 1.024 seconds. Each value is the mean SNR in dB over 48 clean validation crops with synthetic interference. "
        "The first two groups each average six tones. Δ subtracts the early silence score from the early tone score. Higher is better.",
        table(
            [
                "Hz / filter",
                "Early cold",
                "Early silence",
                "Early tone",
                "Δ early",
                "Late silence",
                "Late tone",
            ],
            tones,
        ),
        "### Reset at the end of the silent prefix",
        f"Mean SNR in dB from [all {swap['trials']:,} state interventions](runtime/state.csv). "
        "The first four columns show the first 1.024 seconds and the next four columns show the second 1.024 seconds. "
        "G resets both global layers. L resets the local tile state. Both resets restore the cold state. "
        f"Over {swap['matched']:,} paired trials the largest absolute SNR difference against Rust was {swap['max_native_gap_db']:.6f} dB.",
        table(
            [
                "Hz / filter",
                *[
                    window + " " + reset
                    for window in ("Early", "Late")
                    for reset in ("none", "G", "L", "both")
                ],
            ],
            probes,
        ),
    ]


def render_tables(root, check=False):
    def read(path):
        return json.loads((root / path).read_text(encoding="utf8"))

    content = [
        "# Measurement tables",
        "Rebuild with `python -m tools.tables` after regenerating the study summaries. "
        "[Results](results.md) · [Protocol](protocol.md) · [External baseline](reference.md) · "
        "[Transcription design](transcription.md) · [Callback method](plugin.md#callback-budget)",
        *enhancement(read("summary.json"), read("reference/summary.json"), read),
        *recognition(read("asr/summary.json")),
        *diagnostic(root, read),
        *runtime(read),
    ]
    text = ("\n\n".join(content) + "\n").encode("utf8")
    path = root / "tables.md"
    if check:
        if path.read_bytes() != text:
            raise ValueError("Stale measurement tables")
    else:
        path.write_bytes(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("study"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    render_tables(args.directory, args.check)
