"""HopMask, a recurrent filter with full-band context and shared subband weights."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .filterbank import BANDS, BINS, FFT, HOP, TILE, TILES, Filterbank, tile_features

GLOBAL = 128
CONTEXT = 16
LOCAL = 48


class StreamState(NamedTuple):
    """State belongs to one batch of streams in a fixed order."""

    history: Tensor
    carry: Tensor
    past: Tensor
    global_hidden: Tensor
    local_hidden: Tensor

    def detach(self) -> StreamState:
        return StreamState(*(value.detach() for value in self))


class HopMask(nn.Module):
    """Causal 16 kHz mono enhancer. Supply [batch, samples] float32 audio.

    `architecture="magnitude"` constructs the independently trainable gain-only
    control. `"phase"` learns a single complex mask. A `"complex"` model
    uses two additional lagged spectra and can be evaluated with taps disabled.
    """

    def __init__(self, architecture: str = "complex", *, precise_fft: bool = True):
        super().__init__()
        tap_counts = {"complex": 3, "phase": 1, "magnitude": 0}
        if architecture not in tap_counts:
            raise ValueError("Expected architecture 'complex', 'phase' or 'magnitude'")
        self.architecture = architecture
        self.taps = tap_counts[architecture]
        self.outputs = max(1, 2 * self.taps)
        self.bank = Filterbank(precise_fft=precise_fft)
        self.encoder = nn.Sequential(
            nn.Linear(4 * BANDS, GLOBAL), nn.LayerNorm(GLOBAL), nn.SiLU()
        )
        self.global_gru = nn.GRU(GLOBAL, GLOBAL, num_layers=2, batch_first=True)
        self.scatter = nn.Linear(GLOBAL, TILES * CONTEXT)
        self.local_gru = nn.GRU((TILE + 4) * 5 + CONTEXT, LOCAL, batch_first=True)
        self.readout = nn.Sequential(
            nn.Linear(LOCAL, LOCAL), nn.SiLU(), nn.Linear(LOCAL, TILE * self.outputs)
        )
        with torch.no_grad():
            self.readout[-1].weight.mul_(0.25)
            self.readout[-1].bias.zero_()

    def initial_state(self, batch_size: int = 1) -> StreamState:
        """Create silence history on the model device."""
        ref = self.bank.analysis
        return StreamState(
            ref.new_zeros(batch_size, FFT - HOP),
            ref.new_zeros(batch_size, HOP),
            ref.new_zeros(batch_size, 2, BINS, dtype=torch.complex64),
            ref.new_zeros(2, batch_size, GLOBAL),
            ref.new_zeros(1, batch_size * TILES, LOCAL),
        )

    def _predict(self, features: Tensor, global_hidden: Tensor, local_hidden: Tensor):
        batch, time = features.shape[:2]
        encoded = self.encoder(features[..., :4].flatten(2))
        wide, global_next = self.global_gru(encoded, global_hidden)
        context = self.scatter(wide).view(batch, time, TILES, CONTEXT)
        local = tile_features(features).to(context.dtype)
        fused = torch.cat([local, context], dim=-1).transpose(1, 2).flatten(0, 1)
        bands, local_next = self.local_gru(fused, local_hidden)
        raw = self.readout(bands).float().view(batch, TILES, time, TILE, self.outputs)
        return raw.transpose(1, 2).flatten(2, 3), global_next, local_next

    def _check(self, samples: Tensor, taps: int | None):
        if samples.ndim != 2 or not samples.numel() or samples.dtype != torch.float32:
            raise ValueError("Expected nonempty float32 [batch, samples] audio")
        if taps is not None and (type(taps) is not int or not 0 <= taps <= self.taps):
            raise ValueError(f"taps must be an integer in [0, {self.taps}]")

    def step(
        self, samples: Tensor, state: StreamState | None = None, *, taps: int | None = None
    ) -> tuple[Tensor, StreamState]:
        """Consume whole hops. Output includes one hop of startup delay.

        Discard the first output hop. Flush with one all-zero input hop at
        end of stream, then trim to the original length. Keep the returned
        state for the next call. No mutable stream data lives in the module.
        """
        self._check(samples, taps)
        if samples.size(1) % HOP:
            raise ValueError(f"step needs whole hops of {HOP} samples")
        if state is None:
            state = self.initial_state(samples.size(0))
        spectrum, history = self.bank.analyze(samples, state.history)
        fields, lag1, lag2, past = self.bank.features(spectrum, state.past)
        raw, wide, local = self._predict(fields, state.global_hidden, state.local_hidden)
        filtered = self.bank.apply_filter(
            raw, spectrum, lag1, lag2, self.taps if taps is None else taps
        )
        output, carry = self.bank.synthesize(filtered, state.carry)
        return output, StreamState(history, carry, past, wide, local)

    @torch.inference_mode()
    def enhance(
        self, samples: Tensor, chunk_hops: int = 192, *, taps: int | None = None
    ) -> Tensor:
        """Length-preserving inference with bounded recurrent workspace.

        All chunks have the same frame count, including the zero-padded flush.
        This keeps FFT plan and allocator caches small across files of varying length.
        """
        self._check(samples, taps)
        if type(chunk_hops) is not int or chunk_hops < 1:
            raise ValueError("chunk_hops must be a positive integer")
        block = chunk_hops * HOP
        length = samples.size(1)
        state = None
        aligned = torch.empty_like(samples)
        for start in range(0, length + HOP, block):
            chunk = samples[:, start : start + block]
            chunk = F.pad(chunk, (0, block - chunk.size(1)))
            output, state = self.step(chunk, state, taps=taps)
            first = max(0, start - HOP)
            last = min(length, start + block - HOP)
            aligned[:, first:last] = output[:, first + HOP - start : last + HOP - start]
        return aligned

    def forward(self, samples: Tensor, *, taps: int | None = None) -> Tensor:
        """Process complete utterances, aligning and trimming the delayed output."""
        self._check(samples, taps)
        length = samples.size(1)
        padded = F.pad(samples, (0, HOP + (-length % HOP)))
        result, _ = self.step(padded, taps=taps)
        return result[:, HOP : HOP + length]
