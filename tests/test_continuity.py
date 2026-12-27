import io
import struct

import numpy as np
import pytest
import torch

from experiments.metrics import score
from hopmask import HOP, RATE
from tools.continuity import MODES, identical, pack, record, schedule


@pytest.mark.parametrize("mode", MODES)
def test_segment_schedule_preserves_order_and_samples(mode):
    rng = np.random.default_rng(9981)
    corpus = [
        rng.normal(size=(n, 2)).astype("f4")
        for n in [1, HOP, HOP - 1, HOP + 1, HOP * 12, HOP * 64 + 2]
    ]
    order = rng.permutation(len(corpus))
    lengths = [len(corpus[k]) for k in order]
    gaps, segments = schedule(lengths, mode)
    assert (
        len(segments)
        == {"reset": 6, "carry": 1, "aligned": 1, "restart_64": 7, "restart_12": 11}[mode]
    )
    assert all(0 <= n < HOP for n in gaps)
    if mode == "aligned":
        assert all((n + g) % HOP == 0 for n, g in zip(lengths, gaps, strict=True))
    else:
        assert sum(gaps) == 0
    file = io.BytesIO()
    pack(file, corpus, order, gaps, segments)
    assert int.from_bytes(file.read(4), "little") == len(segments)
    pcm = io.BytesIO()
    for n in segments:
        assert file.read(4) == struct.pack("<I", n)
        assert pcm.write(file.read(4 * n)) == 4 * n
    assert not file.read()
    expected = io.BytesIO()
    for index, gap in zip(order, gaps, strict=True):
        expected.write(corpus[index][:, 0].astype("<f4").tobytes())
        expected.write(bytes(gap * 4))
    assert identical(expected, pcm)
    pcm.write(b"x")
    assert not identical(expected, pcm)


def test_pooled_error_and_metric_agreement():
    rng = np.random.default_rng(173)
    clean = rng.normal(0, 0.1, RATE).astype("f4")
    estimate = clean * 0.85 + rng.normal(0, 0.03, len(clean)).astype("f4")
    result = {}
    record(result, "y", torch.tensor(clean), torch.tensor(estimate))
    other = score(clean, estimate)
    for metric in ("si_sdr", "snr"):
        assert result[f"y_{metric}"] == pytest.approx(other[metric], abs=1e-9)
    error = (clean.astype("f8") - estimate) ** 2
    assert result["y_onset_sse"] == pytest.approx(error[:4000].sum(), abs=1e-9)
    assert result["y_rest_sse"] == pytest.approx(error[4000:].sum(), abs=1e-9)
    with pytest.raises(ValueError):
        record(result, "short", torch.tensor(clean), torch.tensor(estimate[:-1]))
