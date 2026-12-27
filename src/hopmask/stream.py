"""A one-channel, arbitrary-chunk adapter to the batched PyTorch core."""

from __future__ import annotations

import torch
from torch import Tensor

from .filterbank import HOP
from .model import HopMask, StreamState


class Stream:
    """One independent utterance at a time. Input is a flat float32 tensor.

    Use `push` with chunks of any length, concatenate the results and append
    `finish()` once. The concatenated output is aligned to the input. Use
    `reset` between utterances. Keep the model on its original device.
    """

    def __init__(self, model: HopMask, *, chunk_hops: int = 192):
        if type(chunk_hops) is not int or chunk_hops < 1:
            raise ValueError("chunk_hops must be a positive integer")
        self.model = model
        self.chunk_hops = chunk_hops
        self.reset()

    def reset(self) -> None:
        self._state: StreamState | None = None
        self._tail = self.model.bank.analysis.new_empty(0)
        self._finished = False

    @property
    def pending(self) -> int:
        """Input samples waiting for aligned output, in [0, 255]."""
        return len(self._tail) + HOP * int(self._state is not None)

    @torch.inference_mode()
    def push(self, audio: Tensor) -> Tensor:
        if self._finished:
            raise RuntimeError("Stream finished. Call reset() before reuse.")
        if audio.ndim != 1 or audio.dtype != torch.float32 or audio.device != self._tail.device:
            raise ValueError("Expected 1D float32 audio on the model device")
        if not (audio.abs() <= 16).all():
            raise ValueError("Expected finite audio samples in [-16,16]")
        samples = torch.cat((self._tail, audio)) if len(self._tail) else audio
        complete = len(samples) // HOP * HOP
        state = self._state
        parts = []
        for frames in samples[:complete].split(self.chunk_hops * HOP):
            if len(frames):
                y, next_state = self.model.step(frames[None], state)
                parts.append(y[0, HOP:] if state is None else y[0])
                state = next_state
        out = torch.cat(parts) if parts else samples.new_empty(0)
        self._tail = samples[complete:].clone()
        self._state = state
        return out

    @torch.inference_mode()
    def finish(self) -> Tensor:
        """Emit exactly `pending` samples, including the truncated final block."""
        if self._finished:
            raise RuntimeError("Stream finished. Call reset() before reuse.")
        n = self.pending
        zeros = self._tail.new_zeros((-len(self._tail)) % HOP + HOP)
        result = self.push(zeros)[:n] if n else self._tail
        self.reset()
        self._finished = True
        return result
