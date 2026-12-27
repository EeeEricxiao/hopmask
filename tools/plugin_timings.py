"""Summarize end-to-end processing deadlines from the independent C host."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

CASES = [
    (16000, 128),
    (44100, 128),
    (48000, 32),
    (48000, 64),
    (48000, 128),
    (48000, 256),
    (48000, 512),
    (96000, 128),
]
COUNT = 10_000


def summarize(source):
    data = np.loadtxt(source, delimiter=",", skiprows=1)
    if data.shape != (len(CASES) * COUNT, 3) or not np.isfinite(data).all() or np.min(data) < 0:
        raise ValueError("Wrong callback timing dimensions or invalid values")
    rows = []
    for (rate, frames), block in zip(CASES, data.reshape(-1, COUNT, 3), strict=True):
        if not (block[:, :2] == (rate, frames)).all():
            raise ValueError("Wrong rate or block size")
        us = block[:, 2]
        budget = 1e6 * frames / rate
        p50, p95, p99, p999, worst = np.percentile(us, [50, 95, 99, 99.9, 100])
        rows.append(
            dict(
                rate=rate,
                frames=frames,
                budget_us=budget,
                count=len(us),
                mean_us=float(us.mean()),
                median_us=p50,
                p95_us=p95,
                p99_us=p99,
                p999_us=p999,
                max_us=worst,
                over_budget=int((us > budget).sum()),
            )
        )
    return rows


def main(args):
    path = args.directory / "callbacks.csv"
    if args.run:
        args.directory.mkdir(exist_ok=True, parents=True)
        host, plugin = args.run
        result = subprocess.check_output(
            [host.resolve(), plugin.resolve(), "bench"], timeout=300
        )
        path.write_bytes(result.replace(b"\r\n", b"\n"))
    summary = summarize(path)
    (args.directory / "callbacks.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print("   rate  frames    median       p99     p99.9    maximum  deadline (us)  misses")
    for row in summary:
        print(
            "{rate:7d} {frames:7d} {median_us:9.1f} {p99_us:9.1f} {p999_us:9.1f} "
            "{max_us:10.1f} {budget_us:13.1f} {over_budget:7d}".format(**row)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--run", nargs=2, metavar=("HOST", "PLUGIN"), type=Path)
    main(p.parse_args())
