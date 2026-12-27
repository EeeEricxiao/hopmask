import math

import pytest
import torch
from torch.nn.functional import pad

from hopmask import HOP, HopMask
from hopmask.filterbank import (
    BANDS,
    BINS,
    FFT,
    TILE,
    TILES,
    Filterbank,
    band_mean,
    tile_features,
)


def test_overlap_is_partition_of_unity():
    bank = Filterbank()
    weight = bank.analysis[-2 * HOP :] * bank.synthesis
    torch.testing.assert_close(
        weight[:HOP] + weight[HOP:], torch.ones(HOP), atol=1.2e-7, rtol=0
    )
    assert bank.scale == pytest.approx(1 / 256)


@pytest.mark.parametrize("length", [1, HOP - 1, HOP, HOP + 1, 2 * HOP, 11967])
def test_identity_filter_including_boundary_impulses(length):
    state = HopMask().initial_state(4)
    bank = Filterbank()
    x = torch.randn(4, length)
    x[:2] = 0
    x[0, 0] = 1
    x[1, -1] = 1
    x[2] = 1
    x = pad(x, (0, -length % HOP))
    frames, _ = bank.analyze(pad(x, (0, HOP)), state.history)
    y, _ = bank.synthesize(frames, state.carry)
    torch.testing.assert_close(y[:, HOP:], x, atol=8e-7, rtol=5e-7)


def test_band_map_and_tile_edges():
    bank = Filterbank()
    for band in range(BANDS):
        selected = torch.where(bank.which_band[:256] == band)[0]
        assert len(selected) == (1 if band < 64 else 2 if band < 96 else 4)
        mean = band_mean(torch.arange(BINS).float())[band]
        assert mean == selected.float().mean()
    assert bank.which_band[-1] == BANDS - 1
    fields = torch.arange(BANDS * 5).view(1, 1, BANDS, 5)
    first = tile_features(fields).view(TILES, TILE + 4, 5)
    assert not first[0, :2].any() and not first[-1, -2:].any()
    torch.testing.assert_close(first[1:, :4], first[:-1, -4:])
    torch.testing.assert_close(first[:, 2:-2].flatten(), fields.flatten())


def test_expected_phase_advance_for_every_bin():
    bank = Filterbank()
    k = torch.arange(BINS, dtype=torch.float64)
    phase = 2 * math.pi * HOP * k / FFT
    rotation = torch.exp(1j * phase).cfloat()
    x = torch.randn(1, 1, BINS, dtype=torch.complex64)
    prev = torch.cat([x, x * rotation], 1)
    now = x * rotation.square()
    fields, one, two, _ = bank.features(now, prev)
    torch.testing.assert_close(one, now)
    torch.testing.assert_close(two, now)
    torch.testing.assert_close(
        fields[..., 4], torch.zeros_like(fields[..., 4]), atol=2e-7, rtol=0
    )
    assert fields[..., 3].min() > 0.98
    assert fields[..., 3].max() < 1.000001


def test_known_complex_filter():
    bank = Filterbank()
    cur = torch.full((1, 2, BINS), 1 + 2j)
    lag1 = cur.conj()
    lag2 = 2j * cur
    raw = torch.zeros(1, 2, BANDS, 6)
    raw[..., 1:] = math.atanh(0.5)
    y = bank.apply_filter(raw, cur, lag1, lag2, 3)
    reference = (0.6 + 0.25j) * cur + (0.2 + 0.2j) * (lag1 + lag2)
    torch.testing.assert_close(y, reference)
