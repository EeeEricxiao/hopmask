"""Compare the float adapter to the separately compiled upstream PCM16 demo."""

from __future__ import annotations

import argparse
import io
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .build_rnnoise import DEMO, LIBRARY
from .prepare import ASSETS, VALIDATION, acquire, index_wavs
from .rnnoise import DELAY, FRAME, RATE, RNNoise, calibration


def probes(archives):
    x = np.random.default_rng(781).integers(-4100, 4100, size=RATE + 317, dtype=np.int16)
    yield "noise", x
    if archives is None:
        return
    meta = next(v for v in ASSETS if v["name"] == "noisy_trainset_28spk_wav.zip")
    path = acquire(archives, meta, False)
    with zipfile.ZipFile(path) as archive:
        mapping = index_wavs(archive)
        ids = sorted(key for key in mapping if key.split("_")[0] in VALIDATION)
        for i in np.linspace(0, len(ids) - 1, num=16, dtype=int):
            name = ids[i]
            rate, pcm = wavfile.read(io.BytesIO(archive.read(mapping[name])))
            if rate != RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
                raise ValueError("Unexpected WAV")
            yield name, pcm


def compare(directory, archives=None):
    net = RNNoise(directory / LIBRARY)
    demo = (directory / DEMO).resolve(strict=True)
    print("Delay checks", calibration(net))
    total = 0
    for key, pcm in probes(archives):
        with tempfile.TemporaryDirectory() as tmp:
            # The upstream demo consumes complete frames and skips exactly
            # the first output frame. Include zeros to make its tail visible.
            padded = np.pad(pcm, (0, DELAY + (-len(pcm)) % FRAME))
            padded.tofile(Path(tmp) / "input.raw")
            subprocess.run([demo, "input.raw", "output.raw"], cwd=tmp, check=True)
            actual = np.fromfile(Path(tmp) / "output.raw", dtype=np.int16)
        raw = net.process(pcm.astype(np.float32) / 32768.0)
        scaled = np.trunc(raw[FRAME:] * 32768.0)
        if scaled.max() > 32767 or scaled.min() < -32768:
            raise ValueError(f"PCM conversion would overflow for {key}")
        np.testing.assert_array_equal(actual, scaled.astype(np.int16), err_msg=key)
        # The study removes both delayed blocks, independent of the demo's I/O policy.
        expected = actual[DELAY - FRAME : DELAY - FRAME + len(pcm)]
        got = np.trunc(net.enhance(pcm.astype(np.float32) / 32768.0) * 32768.0).astype(np.int16)
        np.testing.assert_array_equal(got, expected, err_msg=key)
        print(key, len(actual), "PCM16 samples matched")
        total += len(actual)
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, help="Directory produced by experiments.build_rnnoise"
    )
    p.add_argument("--archives", type=Path, help="Include 16 validation recordings")
    args = p.parse_args()
    print("Total PCM16 samples", compare(args.directory, args.archives))
