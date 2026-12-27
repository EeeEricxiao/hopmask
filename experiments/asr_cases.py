"""Construct the locked set of reader-paired ASR stimuli and front-end outputs.

All audio and transcript text stay in the user's working directory. Publication
uses aggregate scores and a text-free subset of the case metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .asr_assets import LIBRI_SHA, verify_archive
from .prepare import checksum
from .rnnoise import WINDOW, RNNoise, calibration

RATE = 16_000
READERS = 40
PER_READER = 10
SYSTEMS = ("input", "hopmask", "rnnoise")
MASKERS = ("pink", "bursts", "speech")
CONDITIONS = ("clean", *(f"{m}-{snr}" for m in MASKERS for snr in (0, 10)))
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src/hopmask/hopmask.hm"
MODEL_SHA = "c316ff5f19ca3ff8c4c1ebafb4dc4a9779a7de17e5188f590ca0564a2d287c7b"
ID = re.compile(r"[0-9]+-[0-9]+-[0-9]{4}")


def read_corpus(archive):
    """Read only the verified archive. No archive paths are extracted."""
    import soundfile as sf

    verify_archive(archive)
    audio, texts = {}, {}
    with tarfile.open(archive, "r|gz") as f:
        for m in f:
            if not m.isfile():
                continue
            if m.name.endswith(".flac"):
                key = Path(m.name).stem
                if not ID.fullmatch(key) or key in audio or m.size > 4 << 20:
                    raise ValueError("Unexpected speech archive member")
                signal, rate = sf.read(io.BytesIO(f.extractfile(m).read()), dtype="int16")
                if rate != RATE or signal.ndim != 1 or not signal.size:
                    raise ValueError(f"Expected 16 kHz mono audio for {key}")
                audio[key] = signal
            elif m.name.endswith(".trans.txt"):
                for line in f.extractfile(m).read().decode("ascii").splitlines():
                    key, text = line.split(" ", 1)
                    words = " ".join(text.split())
                    if not re.fullmatch(r"[A-Z' ]+", words) or key in texts:
                        raise ValueError(f"Malformed reference for {key}")
                    texts[key] = words
    if audio.keys() != texts.keys() or len(audio) != 2620:
        raise ValueError("Incomplete LibriSpeech test-clean partition")
    return audio, texts


def generator(*seed):
    return np.random.Generator(np.random.PCG64(list(seed)))


def choose(lengths):
    """Return ordered targets and disjoint background pools for all readers."""
    by_reader = defaultdict(list)
    for key in sorted(lengths):
        if not ID.fullmatch(key):
            raise ValueError("Invalid LibriSpeech ID")
        by_reader[int(key.split("-")[0])].append(key)
    if len(by_reader) != READERS:
        raise ValueError("Expected 40 readers")
    order = generator(6181).permutation(sorted(by_reader)).tolist()
    targets, maskers = {}, {}
    for reader in order:
        keys = by_reader[reader]
        eligible = [k for k in keys if 3 * RATE <= lengths[k] <= 12 * RATE]
        if len(eligible) < PER_READER:
            raise ValueError(f"Not enough eligible recordings for {reader}")
        chosen = generator(6182, reader).permutation(eligible)[:PER_READER].tolist()
        pool = sorted(set(keys) - set(chosen))
        if not pool:
            raise ValueError("Need unused speech for interference")
        targets[reader] = chosen
        maskers[reader] = generator(6185, reader).permutation(pool).tolist()
    return order, targets, maskers


def unit(x):
    """Center and normalize a complete recording, including its pauses."""
    a = np.asarray(x, dtype=np.float64)
    ac = a - a.mean()
    rms = float(np.sqrt(np.mean(ac**2)))
    if not np.isfinite(rms) or rms <= 1e-12:
        raise ValueError("A nonconstant, finite signal is required")
    return ac / rms


def noise(reader, slot, n):
    """Two deterministic nonspeech backgrounds with a common pink realization."""
    white = generator(6183, reader, slot).standard_normal(n)
    freq = np.fft.rfftfreq(n, 1 / RATE)
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(freq, 60.0)), n=n)
    gate = generator(6184, reader, slot)
    envelope = np.empty(n)
    pos = 0
    on = bool(gate.integers(2))
    while pos < n:
        lo, hi = (40, 360) if on else (130, 670)
        end = pos + int(gate.integers(lo, hi + 1)) * 16
        envelope[pos:end] = 1.0 if on else 0.04
        pos = end
        on = not on
    smooth = np.convolve(
        np.pad(envelope, (80, 79), mode="edge"), np.ones(160) / 160.0, mode="valid"
    )
    return unit(pink), unit(pink * smooth)


def mixtures(signal, background, reader, slot):
    target = 0.05 * unit(np.asarray(signal, dtype=float) / 32768.0)
    if background.shape != target.shape:
        raise ValueError("Masker length mismatch")
    values = [target]
    for masker in (
        *noise(reader, slot, len(target)),
        unit(np.asarray(background, dtype=float) / 32768.0),
    ):
        values.extend(target + 0.05 * 10.0 ** (-snr / 20.0) * masker for snr in (0, 10))
    x = np.stack(values).astype("<f4")
    if not (np.abs(x) <= 16.0).all():
        raise ValueError("Incompatible signal peak")
    return x


def jobs(audio, texts):
    order, targets, pools = choose({k: len(v) for k, v in audio.items()})
    for i, reader in enumerate(order):
        partner = order[i ^ 1]
        pool = np.concatenate([audio[k] for k in pools[partner]])
        offset = 0
        for slot, key in enumerate(targets[reader]):
            source = audio[key]
            n = len(source)
            background = pool[(offset + np.arange(n)) % len(pool)]
            meta = dict(
                id=key,
                reader=reader,
                pair=i // 2,
                partner=partner,
                slot=slot,
                length=n,
                background_offset=offset,
            )
            yield meta, texts[key], source, background
            offset += n


def enhance(x, native, rn):
    out = subprocess.run(
        [native, MODEL, "--raw"], input=x.tobytes(), capture_output=True, timeout=45, check=True
    )
    neural = np.frombuffer(out.stdout, dtype="<f4")
    up = resample_poly(x, 3, 1, window=WINDOW)
    reference = resample_poly(rn.enhance(up), 1, 3, window=WINDOW)
    y = np.stack([x, neural, reference]).astype("<f4")
    if y.shape != (len(SYSTEMS), len(x)) or not np.isfinite(y).all():
        raise ValueError("Front-end length or numerical failure")
    return y


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    tmp.replace(path)


def prepare(args):
    """Create a resumable, local-only audio cache. One NPZ per source utterance."""
    if not 1 <= args.workers <= 16:
        raise ValueError("Expected 1–16 workers")
    if checksum(MODEL, "sha256") != MODEL_SHA:
        raise ValueError("This comparison requires the original complex-173 weights")
    config = dict(
        corpus_sha256=LIBRI_SHA,
        model_sha256=MODEL_SHA,
        cli_sha256=checksum(args.native, "sha256"),
        rnnoise_sha256=checksum(args.library, "sha256"),
        generator_sha256=checksum(Path(__file__), "sha256"),
        systems=list(SYSTEMS),
        conditions=list(CONDITIONS),
        numpy=np.__version__,
    )
    directory = args.output
    index = directory / "index.json"
    if index.exists():
        old = json.loads(index.read_text(encoding="utf8"))
        if not args.resume or old["config"] != config:
            raise ValueError("Choose a new directory or use --resume with matching inputs")
    else:
        old = {"config": config, "cases": []}
        directory.mkdir(parents=True, exist_ok=True)
        save_json(index, old)
    cached = {item["id"]: item for item in old["cases"]}
    native = args.native.resolve(strict=True)
    rn = RNNoise(args.library)
    calibration(rn)
    audio, texts = read_corpus(args.archive)

    def render(job):
        info, text, source, background = job
        key = info["id"]
        path = directory / f"{key}.npz"
        if key in cached:
            saved = cached[key]
            if checksum(path, "sha256") != saved["file_sha256"] or any(
                saved[k] != v for k, v in info.items()
            ):
                raise ValueError(f"Cached record differs for {key}")
            return saved
        mixtures_in = mixtures(source, background, info["reader"], info["slot"])
        waveforms = np.stack([enhance(x, native, rn) for x in mixtures_in])
        digests = [hashlib.sha256(x.tobytes()).hexdigest() for x in mixtures_in]
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(f, reference=text, waveforms=waveforms)
        tmp.replace(path)
        return dict(**info, inputs=digests, file_sha256=checksum(path, "sha256"))

    prepared = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(render, jobs(audio, texts)):
            prepared.append(row)
            if len(prepared) % 10 == 0:
                if len(prepared) >= len(cached):
                    save_json(index, dict(config=config, cases=prepared))
                print(
                    f"{len(prepared)} targets with {len(CONDITIONS) * len(SYSTEMS)} waveforms each",
                    flush=True,
                )
    return prepared


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    prepare(p.parse_args())
