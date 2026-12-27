"""Build a paired, memory-mappable 16 kHz VoiceBank + DEMAND cache.

Only --download accesses the network. Source ZIPs stay intact. Paths inside a
ZIP are never used to create files.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ASSETS = json.loads(Path(__file__).with_name("assets.json").read_text(encoding="utf8"))["files"]
VALIDATION = {"p226", "p287"}
TEST = {"p232", "p257"}
NUMBERS = {"train": 10802, "valid": 770, "test": 824}
RATE = 16000


def checksum(path: Path, algorithm: str):
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(directory: Path, meta: dict, download: bool):
    path = directory / meta["name"]
    if not path.exists() and download:
        partial = path.with_suffix(".zip.part")
        for attempt in range(5):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == meta["size"]:
                break
            if offset > meta["size"]:
                raise ValueError(f"Unexpected length of {partial}")
            request = urllib.request.Request(meta["url"])
            if offset:
                request.add_header("Range", f"bytes={offset}-")
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    if offset and response.status != 206:
                        raise ValueError(f"Source did not resume {partial}")
                    if offset and not response.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise ValueError("Incorrect byte range")
                    with partial.open("ab") as out:
                        while data := response.read(1 << 20):
                            out.write(data)
                            if out.tell() > meta["size"]:
                                raise ValueError(f"Unexpected payload in {partial}")
                if partial.stat().st_size == meta["size"]:
                    break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        if not partial.exists() or partial.stat().st_size != meta["size"]:
            raise ValueError(f"Incomplete download at {partial}")
        if checksum(partial, "md5") != meta["md5"]:
            raise ValueError(f"Download checksum mismatch at {partial}")
        partial.replace(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Use --download or supply the original ZIP.")
    if path.stat().st_size != meta["size"] or checksum(path, "md5") != meta["md5"]:
        raise ValueError(f"Unexpected source file {path}")
    return path


def groups(log: bytes, test: bool):
    result = {}
    for line in log.decode("ascii").splitlines():
        if not line.strip():
            continue
        name, noise, snr = line.split()
        if not re.fullmatch(r"p\d+_\d+", name) or name in result:
            raise ValueError(f"Unexpected utterance ID {name}")
        speaker = name.split("_")[0]
        if (speaker in TEST) != test:
            raise ValueError(f"Unexpected speaker split for {name}")
        split = "test" if test else "valid" if speaker in VALIDATION else "train"
        result[name] = dict(
            id=name, speaker=speaker, noise=noise, snr_db=float(snr), split=split
        )
    return result


def index_wavs(archive):
    mapping = {}
    for info in archive.infolist():
        basename = info.filename.rsplit("/", 1)[-1]
        if not re.fullmatch(r"p\d+_\d+\.wav", basename) or info.filename.startswith(
            "__MACOSX/"
        ):
            continue
        name = basename[:-4]
        if info.file_size > 32 << 20 or name in mapping:
            raise ValueError(f"Unexpected WAV member {info.filename}")
        mapping[name] = info
    return mapping


def decode(raw: bytes):
    rate, x = wavfile.read(io.BytesIO(raw))
    if rate != 48000 or x.ndim != 1 or x.dtype != np.int16 or not x.size:
        raise ValueError(f"Expected 48 kHz, mono PCM16. Got {rate}, {x.shape}, {x.dtype}")
    samples = x.astype(np.float32) * (1 / 32768)
    # Offline corpus preparation only. Deployment accepts 16 kHz PCM directly.
    return resample_poly(samples, 1, 3, window=("kaiser", 8.6))


def pair(archives, keys, name):
    channels = [
        decode(archive.read(mapping[name]))
        for archive, mapping in zip(archives, keys, strict=True)
    ]
    if len(channels[0]) != len(channels[1]):
        raise ValueError(f"Alignment error in {name}")
    return np.stack(channels, axis=-1).astype("<f4", copy=False)


def convert(a, b, entries, output, workers):
    from contextlib import ExitStack

    splits = sorted({v["split"] for v in entries.values()})
    names = sorted(entries)
    records = {split: [] for split in splits}
    with ExitStack() as stack:
        files = [stack.enter_context(zipfile.ZipFile(path)) for path in (a, b)]
        indexes = [index_wavs(archive) for archive in files]
        for lookup in indexes:
            missing = set(names) ^ set(lookup)
            if missing:
                raise ValueError(
                    f"ZIP/log member mismatch. First differences {sorted(missing)[:5]}"
                )
        for split in splits:
            count = sum(x["split"] == split for x in entries.values())
            if count != NUMBERS[split]:
                raise ValueError(f"Expected {NUMBERS[split]} examples for {split}, got {count}")
        sinks = {s: stack.enter_context((output / f"{s}.f32.part").open("wb")) for s in splits}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        for start in range(0, len(names), 128):
            subset = names[start : start + 128]
            samples = pool.map(lambda name: pair(files, indexes, name), subset)
            for key, signal in zip(subset, samples, strict=True):
                meta = entries[key]
                split = meta["split"]
                sink = sinks[split]
                records[split].append(dict(**meta, offset=sink.tell() // 8, length=len(signal)))
                sink.write(signal.data)
            if start % 1024 == 0:
                print(f"{start + len(subset)}/{len(names)} paired waveforms", flush=True)
    for split in splits:
        pcm = output / f"{split}.f32"
        index = output / f"{split}.json"
        tmp = output / f"{split}.f32.part"
        header = {
            "rate": RATE,
            "channels": ["noisy", "clean"],
            "samples": tmp.stat().st_size // 8,
            "sha256": checksum(tmp, "sha256"),
            "entries": records[split],
        }
        tmp_index = index.with_suffix(".json.part")
        tmp_index.write_text(json.dumps(header, separators=(",", ":")) + "\n", encoding="utf8")
        os.replace(tmp, pcm)
        os.replace(tmp_index, index)
        print(
            split,
            len(records[split]),
            f"{header['samples'] / RATE / 3600:.3f} h",
            header["sha256"],
            flush=True,
        )


def prepare(source: Path, output: Path, which: str, workers: int, download: bool):
    if workers < 1:
        raise ValueError("At least one worker required")
    source.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    meta = {v["name"]: v for v in ASSETS}
    logs = acquire(source, meta["logfiles.zip"], download)
    for dataset in ("train", "test"):
        if which not in ("both", dataset):
            continue
        label = "testset" if dataset == "test" else "trainset_28spk"
        with zipfile.ZipFile(logs) as z:
            entries = groups(z.read("log_" + label + ".txt"), dataset == "test")
        paths = []
        for prefix in ("noisy", "clean"):
            original = meta[f"{prefix}_{label}_wav.zip"]
            print("Checking", original["name"], flush=True)
            paths.append(acquire(source, original, download))
        convert(*paths, entries, output, workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--only", choices=("train", "test", "both"), default="both")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    prepare(args.source, args.output, args.only, args.workers, args.download)


if __name__ == "__main__":
    main()
