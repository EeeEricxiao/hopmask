import io

import numpy as np
import pytest
from scipy.io import wavfile

from experiments.build_rnnoise import unpack
from experiments.prepare import decode
from experiments.rnnoise import DELAY, FRAME, RATE, RNNoise, calibration, input48, variants


class DelayLine:
    """A deterministic device with the upstream API's scale, state and frame size."""

    def __init__(self):
        self.pending = []
        self.calls = 0
        self.disposed = 0
        self.peak = 0

    def rnnoise_create(self, model):
        assert model is None
        self.pending = [np.zeros(FRAME, dtype=np.float32) for _ in range(DELAY // FRAME)]
        return 1

    def rnnoise_process_frame(self, state, dest, source):
        assert state == 1 and source.shape == dest.shape == (FRAME,)
        assert source.dtype == dest.dtype == np.float32
        self.peak = max(self.peak, float(np.max(np.abs(source))))
        self.pending.append(source.copy())
        dest[:] = self.pending.pop(0)
        self.calls += 1

    def rnnoise_destroy(self, state):
        assert state == 1
        self.disposed += 1


@pytest.fixture
def device():
    net = RNNoise.__new__(RNNoise)
    net.lib = DelayLine()
    return net


@pytest.mark.parametrize("length", [1, 479, 480, 481, 947, 960, 961, 16169])
def test_adapter_scale_and_flush(device, length):
    x = np.linspace(-1, 0.7, length, dtype=np.float32)
    assert np.array_equal(device.enhance(x), x)
    assert device.lib.calls == (length + FRAME - 1) // FRAME + 2
    assert device.lib.peak == 32768
    assert device.lib.disposed == 1


def test_delay_calibration_and_fresh_state(device):
    assert calibration(device) == [DELAY] * 3
    assert device.lib.disposed == 6
    with pytest.raises(ValueError):
        device.enhance([np.nan])
    assert device.lib.disposed == 6


@pytest.mark.parametrize("length", [479, 480, 481, 16480])
def test_rate_conversion_matches_corpus_and_catches_wrong_pairs(device, length):
    b = io.BytesIO()
    wavfile.write(b, RATE, np.arange(length, dtype=np.int16))
    narrow = decode(b.getvalue())
    full = input48(b.getvalue(), narrow)
    results = dict(variants(device, full, narrow))
    assert np.array_equal(narrow, results["native48"])
    assert len(narrow) == len(results["shared16"])
    with pytest.raises(AssertionError):
        input48(b.getvalue(), -narrow)


def test_rejects_unknown_reference_source_before_extracting(tmp_path):
    archive = tmp_path / "wrong.tar.gz"
    archive.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="published"):
        unpack(archive, tmp_path)
    assert list(tmp_path.iterdir()) == [archive]
