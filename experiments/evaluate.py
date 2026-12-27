"""Evaluate frozen portable weights against the official paired test set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from hopmask import load_model

from .collect import PRIMARY, SEEDS, VARIANTS
from .data import Corpus
from .metrics import score

FIELDS = ("id", "speaker", "noise", "snr_db", "length")
METRICS = ("si_sdr", "snr", "stoi", "level_db", "out_of_range")


def plans():
    yield "input", None, None, None, False
    for architecture in VARIANTS:
        for seed in SEEDS:
            name = f"{architecture}-{seed}"
            yield name, architecture, seed, None, False
            yield f"clean-{name}", architecture, seed, None, True
    for taps in (0, 1, 2):
        yield f"taps-{taps}", "complex", PRIMARY, taps, False


def verify_weights(weights, traces):
    paths = {}
    for architecture in VARIANTS:
        for seed in SEEDS:
            name = f"{architecture}-{seed}"
            path = weights / f"{name}.hm"
            trace = json.loads((traces / f"{name}.json").read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest() != trace["model_sha256"]:
                raise ValueError(f"Incorrect weights for {name}")
            cfg = trace["config"]
            if cfg["architecture"] != architecture or cfg["seed"] != seed:
                raise ValueError(f"Incorrect run identity for {name}")
            paths[architecture, seed] = path
    return paths


def write_csv(path: Path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=[*FIELDS, *METRICS], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


@torch.inference_mode()
def evaluate(corpus, net, pool, *, device, batch_size, taps, clean):
    """Compute in length-sorted batches but store one record per original utterance."""
    rows = [None] * len(corpus)
    for indices, audio, _ in corpus.batches(range(len(corpus)), batch_size, device):
        x = audio[..., 1 if clean else 0]
        predictions = x if net is None else net.enhance(x, taps=taps)
        predictions = predictions.cpu().numpy()
        futures = []
        for i, key in enumerate(indices):
            target = corpus[key][:, 1]
            futures.append(pool.submit(score, target, predictions[i, : len(target)]))
        for key, future in zip(indices, futures, strict=True):
            rec = {field: corpus.entries[key][field] for field in FIELDS}
            rows[key] = dict(**rec, **future.result())
    return rows


def main(args):
    torch.set_num_threads(args.threads)
    paths = verify_weights(args.weights, args.traces)
    corpus = Corpus(args.cache, "test")
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, arch, seed, taps, clean in plans():
            if args.only and name not in args.only:
                continue
            net = load_model(paths[arch, seed], device=args.device) if arch else None
            if net is not None and net.architecture != arch:
                raise ValueError(f"Wrong architecture for {name}")
            records = evaluate(
                corpus,
                net,
                pool,
                device=args.device,
                batch_size=args.batch,
                taps=taps,
                clean=clean,
            )
            write_csv(args.output / f"{name}.csv", records)
            values = [sum(r[k] for r in records) / len(records) for k in METRICS[:3]]
            print(name, *[round(v, 6) for v in values], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only", nargs="+", choices=[row[0] for row in plans()])
    main(p.parse_args())
