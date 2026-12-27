"""Optional, independently released RNNoise v0.2 comparison at its native 48 kHz."""

from __future__ import annotations

import argparse
import ctypes as ct
import io
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, resample_poly

from .evaluate import FIELDS, write_csv
from .metrics import score
from .prepare import ASSETS, acquire, index_wavs

RATE = 48_000
FRAME = 480
DELAY = 2 * FRAME
WINDOW = ("kaiser", 8.6)


class RNNoise:
    """Use the upstream default model and a fresh denoiser state for each recording."""

    def __init__(self, library):
        lib = ct.CDLL(str(library.resolve(strict=True)))
        lib.rnnoise_get_frame_size.argtypes = []
        lib.rnnoise_get_frame_size.restype = ct.c_int
        if lib.rnnoise_get_frame_size() != FRAME:
            raise ValueError("Expected RNNoise v0.2 with 480-sample frames")
        lib.rnnoise_create.argtypes = [ct.c_void_p]
        lib.rnnoise_create.restype = ct.c_void_p
        lib.rnnoise_destroy.argtypes = [ct.c_void_p]
        lib.rnnoise_destroy.restype = None
        pcm = np.ctypeslib.ndpointer(
            dtype=np.float32, ndim=1, shape=(FRAME,), flags=("ALIGNED", "C_CONTIGUOUS")
        )
        lib.rnnoise_process_frame.argtypes = [ct.c_void_p, pcm, pcm]
        lib.rnnoise_process_frame.restype = ct.c_float
        self.lib = lib

    def process(self, samples):
        """Return padded, delayed samples without integer rounding or clipping."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1 or len(samples) == 0 or not (np.abs(samples) <= 16).all():
            raise ValueError("Expected finite, normalized mono audio")
        # The float API expects 16-bit PCM units, as in the upstream demo.
        x = np.pad(samples * 32768.0, (0, DELAY + (-len(samples)) % FRAME))
        y = np.empty_like(x)
        handle = self.lib.rnnoise_create(None)
        if not handle:
            raise MemoryError("Could not load default model")
        try:
            for start in range(0, len(x), FRAME):
                end = start + FRAME
                self.lib.rnnoise_process_frame(handle, y[start:end], x[start:end])
        finally:
            self.lib.rnnoise_destroy(handle)
        if not np.isfinite(y).all():
            raise ValueError("Non-finite RNNoise output")
        return y / 32768.0

    def enhance(self, samples):
        return self.process(samples)[DELAY : DELAY + len(samples)]


def calibration(net):
    """Detect delay using a synthetic broadband probe, never a clean speech target."""
    result = []
    for seed, length in [(71, RATE), (137, RATE + 1), (263, RATE - 7)]:
        x = np.random.default_rng(seed).normal(0, 0.1, length).astype(np.float32)
        y = net.process(x)
        correlation = correlate(y.astype("f8"), x.astype("f8"), method="fft")
        lag = int(np.argmax(np.abs(correlation)) - len(x) + 1)
        if lag != DELAY:
            raise ValueError(f"Measured {lag} samples of delay, expected {DELAY}")
        aligned = net.enhance(x)
        np.testing.assert_array_equal(aligned, y[lag : lag + length])
        if len(aligned) != len(x) or not np.any(aligned[-FRAME:]):
            raise ValueError("Invalid duration or tail")
        result.append(lag)
    return result


def input48(raw, halfband):
    rate, pcm = wavfile.read(io.BytesIO(raw))
    if rate != RATE or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("Expected mono 48 kHz PCM16")
    full = pcm.astype(np.float32) / 32768.0
    # Catch wrong versions of the archive, channel swaps and resampling drift.
    np.testing.assert_array_equal(resample_poly(full, 1, 3, window=WINDOW), halfband)
    return full


def variants(net, full, narrow):
    shared = resample_poly(narrow, 3, 1, window=WINDOW)
    for name, signal in (("native48", full), ("shared16", shared)):
        enhanced = resample_poly(net.enhance(signal), 1, 3, window=WINDOW)
        if len(enhanced) != len(narrow):
            raise ValueError(f"Length changed for {name}")
        yield name, enhanced


def evaluate(net, corpus, archives):
    name = "noisy_testset_wav.zip" if corpus.split == "test" else "noisy_trainset_28spk_wav.zip"
    info = next(v for v in ASSETS if v["name"] == name)
    source = acquire(archives, info, False)
    results = {"native48": [], "shared16": []}
    with zipfile.ZipFile(source) as archive:
        mapping = index_wavs(archive)
        for i, entry in enumerate(corpus.entries):
            pair = corpus[i]
            full = input48(archive.read(mapping[entry["id"]]), pair[:, 0])
            meta = {field: entry[field] for field in FIELDS}
            for label, y in variants(net, full, pair[:, 0]):
                results[label].append(dict(**meta, **score(pair[:, 1], y)))
            if (i + 1) % 100 == 0:
                print(f"{i + 1} paired utterances", flush=True)
    return results


def main():
    from .data import Corpus

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "library", type=Path, help="Trusted local library built with experiments.build_rnnoise"
    )
    p.add_argument(
        "--split", choices=["valid", "test"], help="Default is synthetic calibration only"
    )
    p.add_argument("--cache", type=Path)
    p.add_argument("--archives", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    net = RNNoise(args.library)
    print("Synthetic probe delays (48 kHz samples)", calibration(net), flush=True)
    if not args.split:
        return
    if not (args.output and args.cache and args.archives):
        p.error("Corpus evaluation needs --cache, --archives and --output")
    records = evaluate(net, Corpus(args.cache, args.split), args.archives)
    args.output.mkdir(exist_ok=True, parents=True)
    for label, rows in records.items():
        write_csv(args.output / f"rnnoise-{args.split}-{label}.csv", rows)
        print(label, *[np.mean([r[k] for r in rows]) for k in ("si_sdr", "snr", "stoi")])


if __name__ == "__main__":
    main()
