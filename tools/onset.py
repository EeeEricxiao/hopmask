"""Measure response to a tone with three known histories. See study/onset-plan.md."""

from __future__ import annotations

import argparse
import csv
import json
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiments.collect import VARIANTS
from experiments.data import Corpus
from experiments.prepare import VALIDATION
from hopmask import HOP, RATE

from .build_web import MODELS

LENGTH = 256 * HOP
START = 32 * HOP
PAST = 128 * HOP
FREQUENCIES = (40, 50, 60, 80, 100, 120, 160, 250, 500, 1000, 2000, 4000)
HISTORIES = ("cold", "silence", "tone")
PER_VOICE = 24
SCHEMA = ("id", "hz", "history", "model", "early", "late", "whole")


def rms(x):
    return np.sqrt(np.mean(x * x))


def select(corpus):
    if corpus.split != "valid":
        raise ValueError("Diagnostic requires validation clean speech")
    for speaker in sorted(VALIDATION):
        pool = []
        for i, item in enumerate(corpus.entries):
            if item["speaker"] != speaker or item["length"] < START + LENGTH:
                continue
            x = corpus[i][START : START + LENGTH, 1].astype(np.float64)
            scale = rms(x)
            if scale < 0.01:
                continue
            y = x * (0.05 / scale)
            if np.max(np.abs(y)) <= 0.75:
                pool.append((item["id"], y))
        if len(pool) < PER_VOICE:
            raise ValueError("Insufficient clean examples")
        pool.sort(key=lambda t: t[0])
        sid = int(speaker[1:])
        order = np.random.default_rng([706, sid]).permutation(len(pool))
        for j, k in enumerate(order[:PER_VOICE]):
            phase = np.random.default_rng([707, sid, j]).uniform(0, 2 * np.pi)
            yield pool[k][0], pool[k][1], float(phase)


def stimulus(clean, hz, phase):
    if clean.shape != (LENGTH,) or hz not in FREQUENCIES:
        raise ValueError("Invalid probe")
    time = np.arange(-PAST, LENGTH, dtype=np.float64) / RATE
    wave = np.sin((2 * np.pi * hz) * time + phase)
    wave *= rms(clean) / rms(wave[PAST:])
    mixed = (clean + wave[PAST:]).astype("<f4")
    if abs(20 * np.log10(rms(clean) / rms(mixed - clean))) > 1e-5:
        raise AssertionError("Mismatched level")
    silence = np.concatenate((np.zeros(PAST, dtype="<f4"), mixed))
    tone = np.concatenate((wave[:PAST].astype("<f4"), mixed))
    return mixed, silence, tone


def prepare(clips, fh):
    count = len(clips) * len(FREQUENCIES) * len(HISTORIES)
    fh.write(struct.pack("<I", count))
    cases = []
    for key, clean, phase in clips:
        for hz in FREQUENCIES:
            probes = stimulus(clean, hz, phase)
            for name, signal in zip(HISTORIES, probes, strict=True):
                assert np.array_equal(probes[0], signal[-LENGTH:])
                assert (len(signal) - LENGTH) % HOP == 0 and np.max(np.abs(signal)) < 1.0
                fh.write(struct.pack("<I", len(signal)))
                fh.write(signal.astype("<f4", copy=False).tobytes())
                cases.append((key, clean, hz, name, len(signal)))
    return cases


def ratios(clean, result):
    if clean.shape != result.shape or not np.isfinite(result).all():
        raise ValueError("Invalid suffix")
    x = clean.reshape(2, -1)
    y = result.reshape(2, -1)
    a = np.sum(x * x, axis=1)
    b = np.sum((x - y) ** 2, axis=1)
    values = 10 * np.log10(np.r_[a, a.sum()] / np.r_[b, b.sum()])
    if not np.isfinite(values).all():
        raise ValueError("Degenerate score")
    return values.tolist()


def evaluate(exe, source, cases, model):
    rows = []
    with source.open("rb") as f, tempfile.TemporaryFile() as target:
        subprocess.run([exe, MODELS[model]], stdin=f, stdout=target, check=True, timeout=900)
        if target.tell() != sum(k[-1] for k in cases) * 4:
            raise AssertionError("Unexpected stream length")
        target.seek(0)
        for key, clean, hz, name, n in cases:
            suffix = np.frombuffer(target.read(n * 4), dtype="<f4")[-LENGTH:]
            rows.append([key, hz, name, model, *ratios(clean, suffix)])
    print(model, len(rows), "conditions complete", flush=True)
    return rows


def summarize(records):
    expected = len(VALIDATION) * PER_VOICE * len(FREQUENCIES) * len(HISTORIES) * len(VARIANTS)
    if len(records) != expected:
        raise ValueError("Missing tone observations")
    seen = set()
    by = {}
    for item in records:
        key, hz, name, model = item[:4]
        hz = int(hz)
        ident = (key, hz, name, model)
        if (
            ident in seen
            or hz not in FREQUENCIES
            or name not in HISTORIES
            or model not in VARIANTS
        ):
            raise ValueError("Unknown or duplicated condition")
        seen.add(ident)
        values = np.asarray(item[4:], dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("Invalid SNRs")
        by.setdefault((hz, model, name), {})[key] = values
    keys = sorted({k[0] for k in seen})
    if len(keys) != PER_VOICE * len(VALIDATION) or any(
        sum(k.startswith(v + "_") for k in keys) != PER_VOICE for v in VALIDATION
    ):
        raise ValueError("Unmatched validation speakers")
    result = []
    for group in ["below125", "above125", *FREQUENCIES]:
        tones = [
            hz
            for hz in FREQUENCIES
            if group == hz
            or (group == "below125" and hz < 125)
            or (group == "above125" and hz > 125)
        ]
        for model in VARIANTS:
            summary = {}
            for name in HISTORIES:
                v = np.array([by[hz, model, name][key] for key in keys for hz in tones])
                summary[name] = {
                    s: round(float(x), 7)
                    for s, x in zip(("early", "late", "whole"), v.mean(0), strict=True)
                }
            result.append(dict(group=group, model=model, **summary))
    return result


def verify(path, clips=None):
    with path.open(encoding="utf8", newline="") as f:
        rows = csv.reader(f)
        if tuple(next(rows)) != SCHEMA:
            raise ValueError("Invalid onset table")
        data = list(rows)
    result = summarize(data)
    if clips is not None and {r[0] for r in data} != {k for k, x, phase in clips}:
        raise ValueError("Onset recordings differ")
    return result


def main(args):
    if not args.check:
        if args.cache is None or args.segments is None:
            raise ValueError("Specify both --cache and --segments")
        clips = list(select(Corpus(args.cache, "valid")))
        print("Selected", len(clips), "validation clips", flush=True)
        with (
            tempfile.TemporaryDirectory() as tmp,
            ThreadPoolExecutor(max_workers=args.jobs) as pool,
        ):
            source = Path(tmp) / "tones.bin"
            with source.open("wb") as f:
                cases = prepare(clips, f)
            jobs = [
                pool.submit(evaluate, args.segments, source, cases, model) for model in VARIANTS
            ]
            data = [item for job in jobs for item in job.result()]
        summarize(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf8", newline="") as out:
            rows = csv.writer(out, lineterminator="\n")
            rows.writerow(SCHEMA)
            rows.writerows(data)
    result = verify(args.output)
    summary = args.output.with_suffix(".json")
    if args.check:
        if json.loads(summary.read_text(encoding="utf8")) != result:
            raise ValueError("Stale tone summary")
    else:
        summary.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    for row in result[:6]:
        print(row["group"], row["model"], *[row[t]["early"] for t in HISTORIES])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--segments", type=Path)
    p.add_argument("--jobs", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--output", type=Path, default=Path("study/runtime/onset.csv"))
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
