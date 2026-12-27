"""Audit the committed study and offline demo, without downloading audio.

The optional --weights and --cache arguments also check external replicates
and recreate the example pairs from their original float32 source.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from experiments.collect import PRIMARY, SEEDS, VARIANTS, validate_log
from experiments.data import Corpus
from experiments.evaluate import FIELDS, verify_weights
from experiments.prepare import NUMBERS, VALIDATION
from experiments.reference_report import external
from experiments.report import make_report, read_scores, rounded
from hopmask import HOP, load_model

from .asr_view import packed_asr
from .benchmark import timing_summary
from .build_web import MODELS, assets, page
from .bundle_data import embedded
from .check_plugin import RATES, radius
from .continuity import MODES, SHUFFLE_SEED
from .examples import ROOT, adverse, listening, select
from .figures import render
from .native_scores import LABELS, START
from .onset import select as onset_clips
from .onset import verify as verify_onset
from .parity import fixtures
from .plugin_timings import summarize as plugin_summary
from .state_probe import verify as verify_states
from .tables import render_tables

STUDY = ROOT / "study"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_csv(path):
    with path.open("r", encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def training(directory, weights=None):
    shared = None
    seen = set()
    for family in VARIANTS:
        packaged = MODELS[family]
        model = load_model(packaged)
        require(model.architecture == family, f"Wrong architecture in {packaged}")
        size = sum(p.numel() for p in model.parameters())
        for seed in SEEDS:
            name = f"{family}-{seed}"
            trace = read_json(directory / f"{name}.json")
            cfg = trace["config"]
            require((cfg["architecture"], cfg["seed"]) == (family, seed), name)
            require(cfg["parameters"] == size, f"Parameter count for {name}")
            step, score = validate_log(cfg, trace["history"])
            require(
                (step, score) == (trace["selected_step"], trace["score"]),
                f"Checkpoint selection for {name}",
            )
            digest = trace["model_sha256"]
            require(
                re.fullmatch("[0-9a-f]{64}", digest) and digest not in seen,
                f"Invalid or duplicate digest for {name}",
            )
            seen.add(digest)
            if seed == PRIMARY:
                require(digest == sha(packaged.read_bytes()), f"Packaged weights for {name}")
            common = {
                k: v for k, v in cfg.items() if k not in {"architecture", "seed", "parameters"}
            }
            if shared is None:
                shared = common
                require((cfg["batch"], cfg["hops"]) == (32, 192), "Unexpected crop settings")
            require(common == shared, f"Unmatched setup for {name}")
    if weights:
        verify_weights(weights, directory)
    return shared


def timings(directory):
    meta = read_json(directory / "timings.json")
    rows = read_csv(directory / "timings.csv")
    hops, repeats = meta["hops"], meta["repetitions"]
    require({r["backend"] for r in rows} == {"native", "wasm"}, "Timing backends")
    require(len(rows) == 2 * hops * repeats, "Timing table length")
    for key in ("native", "wasm"):
        trials = (r for r in rows if r["backend"] == key)
        for i, r in enumerate(trials):
            require(
                (int(r["trial"]), int(r["hop"])) == divmod(i, hops), f"Timing index for {key}"
            )
    summary = timing_summary(rows)
    for key, actual in summary.items():
        expected = meta["summary"][key]
        for name, value in actual.items():
            require(
                math.isclose(value, expected[name], rel_tol=1e-10, abs_tol=1e-10),
                f"Timing aggregate {key}.{name} in {directory}",
            )
    return meta


def validation(runtime):
    rows = read_csv(runtime / "continuity.csv")
    keys = [r["id"] for r in rows]
    n = NUMBERS["valid"]
    require(len(rows) == len(set(keys)) == n, "Validation identities")
    order = np.random.default_rng(SHUFFLE_SEED).permutation(n)
    require(keys == np.array(sorted(keys))[order].tolist(), "Unexpected validation order")
    require({k.split("_")[0] for k in keys} == VALIDATION, "Unexpected validation speaker")
    for key in ["input", *MODES]:
        for row in rows:
            for field in ("si_sdr", "snr", "onset_sse", "rest_sse"):
                value = float(row[f"{key}_{field}"])
                require(
                    math.isfinite(value) and (not field.endswith("sse") or value >= 0),
                    f"Invalid {key} {field} for {row['id']}",
                )
    precision = read_csv(runtime / "precision.csv")
    require([r["id"] for r in precision] == sorted(keys), "FFT check coverage")
    for r in precision:
        for field in ["si_sdr_delta", "snr_delta"]:
            require(abs(float(r[field])) < 1e-3, f"Precision drift in {r['id']}")
    expected = [(k, len(x)) for k, x in fixtures()]
    expected += sorted((r["id"], int(r["samples"])) for r in rows)
    for suffix in ("", "-phase", "-magnitude"):
        recorded = read_csv(runtime / f"parity{suffix}.csv")
        require(
            [(r["id"], int(r["samples"])) for r in recorded] == expected,
            f"Parity coverage for {suffix or 'primary'}",
        )
        for r in recorded:
            for backend in ("native", "wasm"):
                peak, rms = (float(r[f"{backend}_{stat}"]) for stat in ("max", "rms"))
                require(
                    0 <= peak <= 1e-4 and 0 <= rms <= min(peak + 1e-12, 1e-5),
                    f"Parity error for {r['id']} in {backend}",
                )
    return rows


def plugin(runtime, valid):
    rows = read_csv(runtime / "plugin.csv")
    clips = sorted((r["id"], int(r["samples"])) for r in valid)
    selected = [clips[i] for i in (0, 120, 274, 502, 769)]
    expect = []
    for rate in RATES:
        latency = radius(rate, 16000) + math.ceil((256 + radius(16000, rate)) * rate / 16000)
        tail = (
            latency
            + radius(rate, 16000)
            + math.ceil((896 + radius(16000, rate)) * rate / 16000)
            + 2
        )
        lengths = [("sweep", rate * 2 + 37)] + [
            (key, math.ceil(n * rate / 16000)) for key, n in selected
        ]
        for key, n in lengths:
            expect.append((key, rate, latency, tail, n + rate // 5 - latency))
    actual = [
        (r["id"], int(r["rate"]), int(r["latency"]), int(r["tail"]), int(r["samples"]))
        for r in rows
    ]
    require(actual == expect, "Host-rate coverage, tail and alignment")
    for r in rows:
        peak, rms = float(r["peak"]), float(r["rms"])
        require(
            0 <= peak <= 1e-4 and 0 <= rms <= min(peak + 1e-12, 1e-5), "Plugin sample errors"
        )
        require(int(r["rate"]) != 16000 or peak == 0, "Direct plugin path")
    for root in (runtime, runtime / "loaded"):
        expected = read_json(root / "callbacks.json")
        for a, b in zip(plugin_summary(root / "callbacks.csv"), expected, strict=True):
            for key, value in a.items():
                require(
                    math.isclose(value, b[key], rel_tol=1e-10, abs_tol=1e-10),
                    f"Plugin timing {key}",
                )


def check_clips(metadata, clips, scores):
    entries = [dict(r, snr_db=float(r["snr_db"]), length=int(r["length"])) for r in metadata]
    expected = read_json(STUDY / "examples.json")["examples"]
    regular = select(entries)
    for i, spec, clip in zip(regular, expected, clips[: len(regular)], strict=True):
        require("case" not in clip, "Post-hoc recording in primary examples")
        require(
            all(entries[i][k] == v == clip[k] for k, v in spec.items()), "Listening example"
        )
        raw = base64.b64decode(clip["pcm"], validate=True)
        require(len(raw) == 4 * entries[i]["length"], f"Clip length for {clip['id']}")
    for (i, fields), clip in zip(adverse(entries, scores), clips[len(regular) :], strict=True):
        require(clip["case"] == fields, "Incorrect endpoint changes")
        require(all(clip[k] == entries[i][k] for k in ("id", "snr_db", "noise")), "Error case")
        require(
            len(base64.b64decode(clip["pcm"], validate=True)) == 4 * entries[i]["length"],
            "Error case duration",
        )


def check_independent(root, metadata, scores):
    records = read_csv(root / "test-native.csv")
    for family in VARIANTS:
        actual = [r for r in records if r["model"] == family]
        require([r["id"] for r in actual] == [m["id"] for m in metadata], "Native test order")
        values = np.asarray(
            [[float(row[k]) for k in ("si_sdr", "snr", *START, *LABELS)] for row in actual]
        )
        require(
            np.isfinite(values).all() and not (values[:, 2:] < 0).any(),
            "Native scores or partitions",
        )
        errors = np.abs(values[:, :2] - scores[f"{family}-{PRIMARY}"][:, :2])
        require(errors.max() < 0.001, f"Native test differences for {family}")
        ratio = 10 ** (-values[:, 1] / 10)
        cut = 2 + len(START)
        for groups in [values[:, 2:cut], values[:, cut:]]:
            np.testing.assert_allclose(groups.sum(axis=1), ratio, rtol=1e-10, atol=1e-15)
    require(len(records) == len(VARIANTS) * len(metadata), "Unknown native test system")
    require(
        verify_onset(root / "onset.csv") == read_json(root / "onset.json"), "Stale tone summary"
    )
    require(
        verify_states(root) == read_json(root / "state.json"), "Stale GRU intervention summary"
    )


def audit(cache=None, weights=None):
    cfg = training(STUDY / "runs", weights)
    print("All selected checkpoints, schedules and packaged model identities agree.")
    runtime = STUDY / "runtime"
    rows = validation(runtime)
    plugin(runtime, rows)
    asr = packed_asr(STUDY / "asr")
    timing = timings(runtime)
    loaded = timings(runtime / "loaded")
    for key in ("model_sha256", "wasm_sha256", "audio_sha256", "hops", "repetitions", "warmup"):
        require(timing[key] == loaded[key], f"Timing mismatch {key}")
    require(timing["model_sha256"] == sha(MODELS["complex"].read_bytes()), "Timed model")
    memory = read_json(runtime / "memory.json")
    require(memory["wasm_sha256"] == timing["wasm_sha256"], "Memory benchmark module")
    for family, path in MODELS.items():
        data = path.read_bytes()
        row = memory["models"][family]
        require(
            row["sha256"] == sha(data) and row["file_bytes"] == len(data),
            f"Memory model {family}",
        )
        require(
            row["native"]["processing_allocations"] == 0 and not row["wasm"]["grew_after_load"],
            f"Processing memory check {family}",
        )
    print("Validation coverage, numerical error bounds and timing summaries agree.")
    metadata, scores = read_scores(STUDY / "scores")
    check_independent(runtime, metadata, scores)
    report = read_json(STUDY / "summary.json")
    require(
        rounded(make_report(metadata, scores)) == report, "Summary differs from paired scores"
    )
    print(f"{len(scores)} conditions, {len(metadata)} records, paired comparisons reproduced.")
    reference = read_json(STUDY / "reference/summary.json")
    require(
        external(STUDY, metadata, scores) == reference,
        "External reference differs from paired recordings",
    )
    render(STUDY, check=True)
    render_tables(STUDY, check=True)
    print("Training, paired effects, recognition and onset charts match the study.")
    html = ROOT / "docs/index.html"
    data = embedded(html)
    wasm = base64.b64decode(data["wasm"], validate=True)
    require(sha(wasm) == timing["wasm_sha256"], "Timed module differs from demo")
    clips = data["examples"]
    check_clips(metadata, clips, scores)
    if cache is not None:
        require(Corpus(cache, "train").digest == cfg["train_sha256"], "Training audio")
        source = Corpus(cache, "valid")
        verify_onset(runtime / "onset.csv", onset_clips(source))
        require(source.digest == cfg["valid_sha256"], "Validation audio")
        require(
            {r["id"]: int(r["samples"]) for r in rows}
            == {r["id"]: r["length"] for r in source.entries},
            "Validation sample counts",
        )
        pcm = source.samples[: timing["hops"] * HOP, 0].astype("<f4").tobytes()
        require(sha(pcm) == timing["audio_sha256"], "Timed PCM")
        heldout = Corpus(cache, "test")
        for meta, entry in zip(metadata, heldout.entries, strict=True):
            require(
                all(meta[k] == str(entry[k]) for k in FIELDS), f"Test metadata for {meta['id']}"
            )
        require(
            clips == listening(heldout, scores),
            "Demo audio differs from original pairs",
        )
    require(
        page(assets(wasm, MODELS, clips, report, asr, reference)) == html.read_bytes(),
        "Stale offline page",
    )
    print("Rebuilt demo with the timed WASM, packaged models, example pairs and study tables.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(args.cache, args.weights)
