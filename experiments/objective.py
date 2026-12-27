"""Multi-resolution compressed STFT objective with a time-domain distortion term."""

import torch
from torch import Tensor, nn

from hopmask import HOP


class Objective(nn.Module):
    def __init__(self, sizes: tuple[int, ...] = (256, 512, 1024), burn_in: int = 12 * HOP):
        super().__init__()
        if not sizes or min(sizes) < 4 or burn_in < 0:
            raise ValueError("Invalid window sizes or burn-in")
        self.sizes = sizes
        self.burn_in = burn_in
        for n in sizes:
            window = torch.hann_window(n)
            self.register_buffer(f"window_{n}", window / window.norm())

    @staticmethod
    def compress(signal: Tensor, n: int, window: Tensor):
        stft = torch.fft.rfft(signal.unfold(-1, n, n // 4) * window)
        power = stft.real.square() + stft.imag.square() + 1e-6
        return power.pow(0.15), stft * power.pow(-0.35)

    def forward(self, estimate: Tensor, clean: Tensor) -> Tensor:
        if estimate.shape != clean.shape or estimate.size(-1) < self.burn_in + max(self.sizes):
            raise ValueError(
                "Need equal length waveforms with at least one frame after burn-in"
            )
        y = estimate[..., self.burn_in :]
        s = clean[..., self.burn_in :]
        norm = (s.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        y, s = y * norm, s * norm
        # Smooth log signal distortion. The floor caps the incentive to overfit silence.
        waveform = ((y - s).square().mean(-1) * 100).log1p().mean()
        spectral = y.new_zeros(())
        for n in self.sizes:
            window = getattr(self, f"window_{n}")
            mag_y, spec_y = self.compress(y, n, window)
            mag_s, spec_s = self.compress(s, n, window)
            diff = spec_y - spec_s
            spectral = (
                spectral
                + (
                    (mag_y - mag_s).square() + 0.3 * (diff.real.square() + diff.imag.square())
                ).mean()
            )
        return spectral / len(self.sizes) + 0.025 * waveform


def ratios(estimate: Tensor, target: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
    """Return per-utterance zero-mean SI-SDR and uncentred SNR, in dB."""
    time = torch.arange(target.size(1), device=target.device)
    valid = time < lengths[:, None]
    y = estimate * valid
    s = target * valid

    def db(a: Tensor, b: Tensor):
        return 10 * torch.log10(
            a.square().sum(-1).clamp_min(1e-12) / b.square().sum(-1).clamp_min(1e-12)
        )

    snr = db(s, y - s)
    y = y - (y.sum(-1) / lengths)[:, None] * valid
    s = s - (s.sum(-1) / lengths)[:, None] * valid
    alpha = (y * s).sum(-1) / s.square().sum(-1).clamp_min(1e-12)
    reference = alpha[:, None] * s
    return db(reference, y - reference), snr
