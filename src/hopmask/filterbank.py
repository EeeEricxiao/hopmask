"""Asymmetric weighted overlap-add and phase-aligned causal features."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

RATE = 16_000
HOP = 128
FFT = 4 * HOP
BINS = FFT // 2 + 1
BANDS = 128
TILE = 4
TILES = BANDS // TILE
FLOOR = 1e-10


def band_mean(values: Tensor) -> Tensor:
    """Average one, two or four bins per band. Ignore the Nyquist singleton."""
    return torch.cat(
        [
            values[..., :64],
            values[..., 64:128].unflatten(-1, (32, 2)).mean(-1),
            values[..., 128:256].unflatten(-1, (32, 4)).mean(-1),
        ],
        dim=-1,
    )


def _power(spectrum: Tensor) -> Tensor:
    return spectrum.real.square() + spectrum.imag.square()


class Filterbank(nn.Module):
    """32 ms analysis window with only 16 ms of nonzero synthesis support."""

    def __init__(self, *, precise_fft: bool = True):
        super().__init__()
        self.precise_fft = precise_fft
        lead = (torch.arange(3 * HOP, dtype=torch.float64) + 0.5) * (math.pi / (6 * HOP))
        angle = (torch.arange(HOP, dtype=torch.float64) + 0.5) * (math.pi / (2 * HOP))
        analysis = torch.cat([lead.sin(), angle.cos()])
        synthesis = torch.cat([angle.sin().square() / analysis[-2 * HOP : -HOP], angle.cos()])
        rotation = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex64).repeat(HOP // 2 + 1)
        bins = [
            *range(64),
            *[64 + i // 2 for i in range(64)],
            *[96 + i // 4 for i in range(128)],
            127,
        ]
        self.register_buffer("analysis", analysis.float(), persistent=False)
        self.register_buffer("synthesis", synthesis.float(), persistent=False)
        self.register_buffer("rotation", rotation[:BINS], persistent=False)
        self.register_buffer("which_band", torch.tensor(bins), persistent=False)
        self.scale = 1.0 / float(analysis.square().sum())

    def analyze(self, samples: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """One frame per received hop, without any right padding."""
        timeline = torch.cat([history, samples], dim=1)
        frames = timeline.unfold(1, FFT, HOP) * self.analysis
        # Loud single bins can leak enough roundoff energy to move near-silent
        # log features. Match the native double accumulators at deployment.
        bins = torch.fft.rfft(frames.double() if self.precise_fft else frames)
        return bins.cfloat(), timeline[:, -(FFT - HOP) :].clone()

    def synthesize(self, frames: Tensor, carry: Tensor) -> tuple[Tensor, Tensor]:
        values = torch.fft.irfft(frames.cdouble() if self.precise_fft else frames, n=FFT)
        recent = values[..., -2 * HOP :].float() * self.synthesis
        now, future = recent.split(HOP, dim=-1)
        previous = torch.cat([carry[:, None], future[:, :-1]], dim=1)
        return (now + previous).flatten(1), future[:, -1].clone()

    def features(self, spectrum: Tensor, past: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The previous two frames are in chronological order, without phase rotation."""
        full = torch.cat([past, spectrum], dim=1)
        # A bin-centred sinusoid advances by i^k per hop. Compensate exactly.
        lag1 = full[:, 1:-1] * self.rotation
        lag2 = full[:, :-2] * self.rotation.square()
        bin_power = _power(full) * self.scale
        power = band_mean(bin_power[:, 1:]) + FLOOR
        log_amp = 0.5 * power.log()
        log_level = 0.5 * (bin_power[:, 2:, :256].mean(-1, keepdim=True) + FLOOR).log()
        corr = band_mean(spectrum * lag1.conj()) * self.scale
        corr = corr * torch.rsqrt(power[:, 1:] * power[:, :-1])
        current = log_amp[:, 1:]
        fields = torch.stack(
            [
                (current + 6) * 0.25,
                (current - log_level) / 3,
                (current - log_amp[:, :-1]).clamp(-4, 4) / 3,
                corr.real,
                corr.imag,
            ],
            dim=-1,
        )
        return fields, lag1, lag2, full[:, -2:].clone()

    def apply_filter(
        self, raw: Tensor, current: Tensor, lag1: Tensor, lag2: Tensor, taps: int
    ) -> Tensor:
        """Expand band coefficients only after bounding them.

        taps=0 is magnitude-only. taps=1 includes current-frame phase.
        taps=2 or 3 additionally mixes one or two preceding complex frames.
        """
        gain = (1.2 * torch.sigmoid(raw[..., 0])).index_select(-1, self.which_band)
        if taps == 0:
            return gain * current
        others = torch.tanh(raw[..., 1 : 2 * taps]).index_select(-2, self.which_band)
        output = torch.complex(gain, 0.5 * others[..., 0]) * current
        for i, delayed in enumerate((lag1, lag2)[: taps - 1]):
            coeff = torch.complex(others[..., 2 * i + 1], others[..., 2 * i + 2])
            output = output + (0.4 * coeff) * delayed
        return output


def tile_features(features: Tensor) -> Tensor:
    """Two neighbouring bands on each side of a tile, zero outside the spectrum."""
    surrounding = F.pad(features, (0, 0, 2, 2)).unfold(2, TILE + 4, TILE)
    return surrounding.transpose(-1, -2).flatten(-2)
