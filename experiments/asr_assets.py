"""Pin and verify data and ASR assets. Network access requires --download."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from .prepare import checksum

ARCHIVE = "test-clean.tar.gz"
LIBRI_URL = f"https://www.openslr.org/resources/12/{ARCHIVE}"
LIBRI_SHA = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"
MODEL_ID = "facebook/wav2vec2-base-960h"
REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
FILES = {
    "config.json": "d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3",
    "vocab.json": "19727f8944fe6459fc3f240ae2c198395b740f6a029bd23e06656266b83bcf64",
    "preprocessor_config.json": "b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a",
    "tokenizer_config.json": "dc790594f5bc351a4311c6624f40acd95850d4aaf2a5cb3c656c9b610720b608",
    "special_tokens_map.json": "bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675",
    "model.safetensors": "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a",
}


def acquire(path, url, sha, download):
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=180) as f, part.open("wb") as out:
            while block := f.read(4 << 20):
                out.write(block)
                if out.tell() > 400_000_000:
                    raise ValueError(f"Unexpected payload length for {path.name}")
        if checksum(part, "sha256") != sha:
            raise ValueError(f"Download checksum mismatch for {path.name}")
        part.replace(path)
    if checksum(path, "sha256") != sha:
        raise ValueError(f"Asset digest mismatch for {path.name}")


def verify_archive(archive, download=False):
    acquire(archive, LIBRI_URL, LIBRI_SHA, download)
    if checksum(archive, "md5") != "32fa31d27d2e1cad72775fee3f4849a9":
        raise ValueError("OpenSLR checksum mismatch")


def verify_model(directory, download=False):
    for name, sha in FILES.items():
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
        acquire(directory / name, url, sha, download)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("recognizer", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    verify_archive(args.archive, args.download)
    verify_model(args.recognizer, args.download)
    print("LibriSpeech and Wav2Vec2 files match the fixed identities.")
