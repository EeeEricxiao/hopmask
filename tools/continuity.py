"""Study state handling on the validation split using the native streaming API.

This is an integration stress test, separate from the held-out study. The Rust
example consumes 160 samples per call (10 ms), even across analysis hop and
utterance boundaries. No silent time is inserted except in the aligned control.
"""

from __future__ import annotations

import argparse
import csv
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.data import Corpus
from experiments.objective import ratios
from hopmask import HOP, RATE

SHUFFLE_SEED = 3989
MODES = ("reset", "carry", "aligned", "restart_64", "restart_12")


def schedule(lengths, mode):
    """Return each utterance's right padding and the lengths of independent streams."""
    if mode not in MODES or not lengths or min(lengths) < 1:
        raise ValueError("Invalid stream plan")
    gaps = [(-n) % HOP if mode == "aligned" else 0 for n in lengths]
    if mode in ("carry", "aligned"):
        return gaps, [sum(lengths) + sum(gaps)]
    if mode == "reset":
        return gaps, list(lengths)
    size = int(mode.split("_")[-1]) * HOP
    return gaps, [min(n - i, size) for n in lengths for i in range(0, n, size)]


def pack(file, corpus, order, gaps, segments):
    """Frame raw PCM for rust/examples/segments.rs without buffering the corpus."""
    file.write(struct.pack("<I", len(segments)))
    next_segment = iter(segments)
    left = 0
    for index, gap in zip(order, gaps, strict=True):
        x = memoryview(corpus[index][:, 0].astype("<f4").tobytes() + bytes(4 * gap))
        while x:
            if not left:
                n = next(next_segment)
                file.write(struct.pack("<I", n))
                left = 4 * n
            take = min(left, len(x))
            file.write(x[:take])
            x = x[take:]
            left -= take
    if left or next(next_segment, None) is not None:
        raise ValueError("Inconsistent segment lengths")
    file.seek(0)


def identical(a, b):
    a.seek(0)
    b.seek(0)
    while True:
        x = a.read(1 << 20)
        if x != b.read(1 << 20):
            return False
        if not x:
            return True


def check_cli(cli, model, source, result):
    # Unframed raw CLI input is the same single segment without its two counts.
    source.seek(8)
    with tempfile.TemporaryFile() as check:
        subprocess.run([cli, model, "--raw"], stdin=source, stdout=check, check=True)
        if not identical(result, check):
            raise ValueError("Different samples for different input chunk sizes")
    print("Continuous output agrees bit for bit with the native raw CLI.")


def record(row, key, clean, y):
    if clean.shape != y.shape or not torch.isfinite(y).all():
        raise ValueError("Invalid output waveform")
    si, snr = ratios(y[None].double(), clean[None].double(), torch.tensor([len(y)]))
    row[f"{key}_si_sdr"] = si.item()
    row[f"{key}_snr"] = snr.item()
    # Preserve energy in linear units for pooled boundary statistics. Many
    # utterances start with near silence, so averaging local dB would mislead.
    error = (clean.double() - y.double()).square()
    row[f"{key}_onset_sse"] = error[: RATE // 4].sum().item()
    row[f"{key}_rest_sse"] = error[RATE // 4 :].sum().item()


def evaluate(args, mode, corpus, order, rows):
    lengths = [r["samples"] for r in rows]
    gaps, segments = schedule(lengths, mode)
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as out:
        pack(source, corpus, order, gaps, segments)
        subprocess.run([args.segments, args.model], stdin=source, stdout=out, check=True)
        if out.tell() != 4 * sum(segments):
            raise ValueError("Duration changed")
        if mode == "carry":
            check_cli(args.cli, args.model, source, out)
        out.seek(0)
        for index, row, n, gap in zip(order, rows, lengths, gaps, strict=True):
            pair = torch.from_numpy(corpus[index])
            if mode == "reset":
                record(row, "input", pair[:, 1], pair[:, 0])
            y = torch.frombuffer(bytearray(out.read(4 * n)), dtype=torch.float32)
            out.seek(4 * gap, 1)
            record(row, mode, pair[:, 1], y)
    values = np.array([r[f"{mode}_si_sdr"] for r in rows])
    print(
        f"{mode:14} {len(segments):7d} streams, mean SI-SDR {values.mean():.6f} dB", flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("segments", type=Path)
    p.add_argument("cli", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    corpus = Corpus(args.cache, "valid")
    order = np.random.default_rng(SHUFFLE_SEED).permutation(len(corpus))
    rows = []
    for i in order:
        e = corpus.entries[i]
        rows.append(
            dict(
                id=e["id"],
                speaker=e["speaker"],
                noise=e["noise"],
                snr_db=e["snr_db"],
                samples=e["length"],
            )
        )
    print(
        f"{len(rows)} clips, {sum(r['samples'] for r in rows) / RATE:.4f} seconds", flush=True
    )
    for mode in MODES:
        evaluate(args, mode, corpus, order, rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
