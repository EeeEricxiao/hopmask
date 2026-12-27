import numpy as np
import pytest
import torch

from hopmask import HOP, load_model
from tools.build_web import MODELS
from tools.native_scores import LABELS, START, diagnose
from tools.onset import FREQUENCIES, LENGTH, PAST, ratios, rms, stimulus
from tools.state_probe import RESETS, interventions


@pytest.mark.parametrize("n", [15999, 16000, 32001, 33000])
def test_spectral_and_time_partitions_preserve_error(n):
    rng = np.random.default_rng(1234)
    clean = rng.normal(size=n)
    signal = clean + rng.normal(0, 0.1, n)
    x = diagnose(clean, signal)
    total = np.sum((clean - signal) ** 2) / np.sum(clean**2)
    assert sum(x[k] for k in START) == pytest.approx(total, rel=1e-12)
    assert sum(x[k] for k in LABELS) == pytest.approx(total, rel=1e-12)
    s = clean - clean.mean()
    y = signal - signal.mean()
    target = s * ((s * y).sum() / (s * s).sum())
    assert x["si_sdr"] == pytest.approx(
        10 * np.log10(np.sum(target**2) / np.sum((y - target) ** 2)), abs=1e-10
    )


@pytest.mark.parametrize(
    "hz,band", [(0, 0), (124, 0), (125, 1), (500, 2), (2000, 3), (4000, 4), (8000, 4)]
)
def test_bin_boundaries_and_nyquist(hz, band):
    target = np.random.default_rng(173).normal(size=16000)
    error = 0.1 * np.cos(2 * np.pi * hz * np.arange(16000) / 16000)
    # A constant error has unit centered correlation. Also add a second
    # in-band tone to make the SI-SDR well defined for the DC case.
    if hz == 0:
        error += 0.01 * np.cos(2 * np.pi * 60 * np.arange(16000) / 16000)
    estimate = diagnose(target, target + error)
    assert estimate[LABELS[band]] == pytest.approx(
        np.sum(error**2) / np.sum(target**2), rel=1e-11
    )


@pytest.mark.parametrize("freq", FREQUENCIES)
def test_histories_change_only_the_prefix_and_keep_exact_level(freq):
    clean = np.random.default_rng(13).normal(0, 0.05, LENGTH)
    dry, silence, tone = stimulus(clean, freq, 0.42)
    np.testing.assert_array_equal(silence[PAST:], dry)
    np.testing.assert_array_equal(tone[PAST:], dry)
    assert not silence[:PAST].any() and tone[:PAST].any()
    assert rms(clean) == pytest.approx(rms(dry - clean), rel=1e-7)
    a, b, total = ratios(clean, dry)
    assert abs(total) < 1e-6
    assert max(abs(a), abs(b)) < 1.0


@pytest.mark.parametrize("model", list(MODELS))
@torch.inference_mode()
def test_state_replacement_and_uninterrupted_boundary(model):
    m = load_model(MODELS[model])
    states = interventions(m, 2)
    assert tuple(states) == RESETS
    x = torch.randn(2, 9 * HOP) * 0.1
    prefix = torch.zeros(2, PAST)
    contiguous, _ = m.step(torch.cat([prefix, x], dim=-1))
    direct, _ = m.step(x)
    resumed, _ = m.step(x, states["neither"])
    after_reset, _ = m.step(x, states["both"])
    torch.testing.assert_close(resumed, contiguous[:, PAST:], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(direct, after_reset, rtol=0, atol=0)
    for name in ("global", "local"):
        key = name + "_hidden"
        other = "local_hidden" if name == "global" else "global_hidden"
        assert not getattr(states[name], key).count_nonzero()
        assert torch.equal(getattr(states[name], other), getattr(states["neither"], other))
