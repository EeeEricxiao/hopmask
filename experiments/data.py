"""Verified paired audio, deterministic crop sampling and padded evaluation batches."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .prepare import RATE, TEST, VALIDATION, checksum


class Corpus:
    def __init__(self, directory: Path, split: str, *, verify: bool = True):
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Unknown split {split}")
        meta = json.loads((directory / f"{split}.json").read_text(encoding="utf8"))
        if meta["rate"] != RATE or meta["channels"] != ["noisy", "clean"]:
            raise ValueError("Invalid sample rate or channel order")
        path = directory / f"{split}.f32"
        self.digest = meta["sha256"]
        if verify and checksum(path, "sha256") != self.digest:
            raise ValueError(f"Checksum mismatch for {path}")
        self.split = split
        self.entries = meta["entries"]
        offset = 0
        ids = set()
        for rec in self.entries:
            key = rec["id"]
            speaker = key.split("_")[0]
            expected = (
                "test" if speaker in TEST else "valid" if speaker in VALIDATION else "train"
            )
            if (
                expected != split
                or rec["split"] != split
                or rec["speaker"] != speaker
                or rec["length"] < 1
                or rec["offset"] != offset
                or key in ids
            ):
                raise ValueError(f"Invalid index entry {key} in {split}")
            ids.add(key)
            offset += rec["length"]
        if not offset or offset != meta["samples"] or path.stat().st_size != offset * 8:
            raise ValueError("Incorrect or empty audio cache")
        self.samples = np.memmap(path, mode="c", dtype="<f4", shape=(offset, 2))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index: int) -> np.ndarray:
        r = self.entries[index]
        return self.samples[r["offset"] : r["offset"] + r["length"]]

    def batches(
        self, indices, batch_size: int, device: str
    ) -> Iterator[tuple[list, Tensor, Tensor]]:
        """Sort by length to reduce padding. Callers use the returned indices for ordering."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        order = sorted(indices, key=lambda i: self.entries[i]["length"])
        for i in range(0, len(order), batch_size):
            subset = order[i : i + batch_size]
            sizes = [self.entries[k]["length"] for k in subset]
            audio = np.zeros((len(subset), max(sizes), 2), dtype=np.float32)
            for j, k in enumerate(subset):
                audio[j, : sizes[j]] = self[k]
            yield subset, torch.from_numpy(audio).to(device), torch.tensor(sizes, device=device)


class Crops:
    """Random-access sampler resident on the training device (~2 GiB for fp16 PCM).

    Choose utterances uniformly with replacement. Never read through an
    utterance boundary. Short examples are zero padded on the right.
    """

    def __init__(self, corpus: Corpus, length: int, device: str, seed: int):
        if corpus.split != "train":
            raise ValueError("Only the training partition can be used for augmentation")
        if length < 1:
            raise ValueError("Crop length must be positive")
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.offsets = torch.tensor([r["offset"] for r in corpus.entries], device=device)
        self.lengths = torch.tensor([r["length"] for r in corpus.entries], device=device)
        self.time = torch.arange(length, device=device)
        self.length = length
        self.device = device
        self.pcm = torch.empty(corpus.samples.shape, dtype=torch.float16, device=device)
        for start in range(0, len(self.pcm), 1 << 22):
            end = start + (1 << 22)
            self.pcm[start:end].copy_(torch.from_numpy(corpus.samples[start:end]))

    def __call__(self, count: int, augment: bool = True) -> tuple[Tensor, Tensor]:
        idx = torch.randint(
            len(self.offsets), (count,), generator=self.generator, device=self.device
        )
        rand = torch.rand((4, count, 1), generator=self.generator, device=self.device)
        sizes = self.lengths[idx, None]
        choices = (sizes - self.length).clamp_min(0) + 1
        starts = self.offsets[idx, None] + (rand[0] * choices).long().minimum(choices - 1)
        positions = starts + self.time.minimum(sizes - 1)
        frames = (
            self.pcm.index_select(0, positions.flatten()).view(count, self.length, 2).float()
        )
        frames = frames * (self.time < sizes).unsqueeze(-1)
        noisy, clean = frames.unbind(-1)
        if not augment:
            return noisy, clean
        # Amplitude jitter [-12,+6] dB, SNR jitter ±3 dB, 8% clean passthrough.
        gain = torch.exp2((rand[1] * 18 - 12) / 6.020599913)
        noise = torch.exp2((rand[2] * 6 - 3) / 6.020599913) * (rand[3] >= 0.08)
        return gain * (clean + noise * (noisy - clean)), gain * clean
