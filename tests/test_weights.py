import struct
import zlib

import pytest
import torch

from hopmask import HopMask, load_model
from hopmask.weights import HEADER, MAX_BYTES, dumps, loads


@pytest.mark.parametrize("architecture", ["magnitude", "phase", "complex"])
def test_export_roundtrip_and_cpu_rng(tmp_path, architecture):
    net = HopMask(architecture)
    data = dumps(net)
    path = tmp_path / "trained.hm"
    path.write_bytes(data)
    rng = torch.random.get_rng_state().clone()
    ref = load_model(path)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert dumps(ref) == data
    assert ref.architecture == net.architecture and not ref.training
    assert sum(p.numel() for p in net.parameters()) * 4 + 32 == len(data)
    x = torch.randn(2, 5678)
    torch.testing.assert_close(net(x), ref(x), rtol=0, atol=0)


@pytest.mark.parametrize("field", [0, 7, 8, 12, 16, 20, 24, 28, 32, 78423, MAX_BYTES - 1])
def test_mutations(field):
    original = bytearray(dumps(HopMask()))
    original[field] ^= 0x81
    with pytest.raises(ValueError):
        loads(original)


def test_bounds():
    data = dumps(HopMask())
    assert len(data) == MAX_BYTES
    for bad in [b"", data[:31], data[:-4], data + b"0"]:
        with pytest.raises(ValueError):
            loads(bad)
    for x in [float("inf"), float("nan"), -257.0]:
        bad = bytearray(data)
        struct.pack_into("<f", bad, HEADER.size, x)
        struct.pack_into("<I", bad, 24, zlib.crc32(bad[HEADER.size :]))
        with pytest.raises(ValueError, match="finite"):
            loads(bad)
    model = HopMask()
    with torch.no_grad():
        next(model.parameters())[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        dumps(model)
