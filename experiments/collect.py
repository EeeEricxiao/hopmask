"""Freeze selected models, validate training logs and publish portable training traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .export import export

SEEDS = (173, 419, 853)
VARIANTS = ("complex", "phase", "magnitude")
PRIMARY = SEEDS[0]


def validate_log(config, rows):
    if config["steps"] != 60000 or config["interval"] != 1500:
        raise ValueError("Protocol requires 60k steps and 40 validation passes")
    expected = [1, *range(250, 60001, 250)]
    if [r["step"] for r in rows] != expected:
        raise ValueError("Missing or repeated training updates")
    checks = [r for r in rows if "si_sdr" in r]
    if [r["step"] for r in checks] != list(range(1500, 60001, 1500)):
        raise ValueError("Invalid validation sequence")
    baseline = checks[0]["si_sdr"] - checks[0]["si_sdri"]
    best = -math.inf
    selected = None
    for r in rows:
        if not all(math.isfinite(v) for v in r.values()):
            raise ValueError("Non-finite training log")
    for row in checks:
        if abs(row["si_sdr"] - row["si_sdri"] - baseline) > 1e-5:
            raise ValueError("Validation mixture changed across updates")
        score = (row["si_sdr"] + row["snr"]) / 2
        if row["selected"] != (score > best):
            raise ValueError("Unexpected validation selection")
        if score > best:
            selected = row["step"]
            best = score
    return selected, best


def collect(runs: Path, weights: Path, traces: Path):
    traces.mkdir(parents=True, exist_ok=True)
    common = None
    for seed in SEEDS:
        for architecture in VARIANTS:
            name = f"{architecture}-{seed}"
            source = runs / name
            cfg = json.loads((source / "config.json").read_text())
            if cfg["seed"] != seed or cfg["architecture"] != architecture:
                raise ValueError(f"Run identity mismatch for {name}")
            settings = {
                k: v for k, v in cfg.items() if k not in ("seed", "architecture", "parameters")
            }
            if common is None:
                common = settings
            if settings != common:
                raise ValueError(f"Unmatched training settings for {name}")
            events = [
                json.loads(line) for line in (source / "metrics.jsonl").read_text().splitlines()
            ]
            step, score = validate_log(cfg, events)
            ckpt = source / "best.pt"
            chosen = torch.load(ckpt, map_location="cpu", weights_only=True)
            if (step, score, cfg) != (chosen["step"], chosen["score"], chosen["config"]):
                raise ValueError(f"Wrong checkpoint for {name}")
            dst = weights / f"{name}.hm"
            export(ckpt, dst)
            summary = dict(
                config=cfg,
                selected_step=step,
                score=score,
                model_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
                history=events,
            )
            (traces / f"{name}.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf8",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("traces", type=Path)
    args = p.parse_args()
    collect(args.runs, args.weights, args.traces)
