import wave

import numpy as np
import pytest
import torch

from hopmask import HOP, RATE, HopMask, Stream
from hopmask.cli import convert, main
from hopmask.weights import dumps


@pytest.mark.parametrize("length", [0, 1, 127, 128, 129, 255, 256, 257, 1984, 2355])
def test_irregular_chunks_and_reset(length):
    x = torch.randn(length) * 0.2
    net = HopMask()
    stream = Stream(net, chunk_hops=3)
    for chunk in [11, 128, 150, 1023]:
        sent = received = 0
        results = []
        for piece in x.split(chunk):
            y = stream.push(piece)
            sent += len(piece)
            received += len(y)
            results.append(y)
            assert sent - received == stream.pending < 2 * HOP
        expected = stream.pending
        tail = stream.finish()
        assert len(tail) == expected and not stream.pending
        actual = torch.cat([*results, tail])
        assert len(actual) == len(x)
        if length:
            torch.testing.assert_close(actual, net(x[None])[0], atol=1e-6, rtol=1e-5)
        with pytest.raises(RuntimeError, match="finished"):
            stream.push(x)
        with pytest.raises(RuntimeError, match="finished"):
            stream.finish()
        stream.reset()


def test_error_does_not_advance_state():
    x = torch.randn(511)
    net = HopMask()
    stream = Stream(net)
    assert not len(stream.push(x[:HOP]))
    for bad in [torch.tensor([float("nan")]), torch.tensor([20.0]), x[None], x.long()]:
        with pytest.raises(ValueError):
            stream.push(bad)
        assert stream.pending == HOP
    y = torch.cat([stream.push(x[HOP:]), stream.finish()])
    torch.testing.assert_close(y, net(x[None])[0])
    with pytest.raises(ValueError):
        Stream(net, chunk_hops=0)


def make_wav(path, samples, rate=RATE):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, len(samples), "NONE", "not compressed"))
        out.writeframes(samples.astype("<i2").tobytes())


def test_pcm_cli_and_exclusive_output(tmp_path):
    src, dst, weights = [tmp_path / name for name in ("in.wav", "out.wav", "local.hm")]
    net = HopMask()
    x = np.random.default_rng(12).integers(-12000, 12000, 3651, dtype=np.int16)
    weights.write_bytes(dumps(net))
    make_wav(src, x)
    main([str(src), str(dst), "--model", str(weights), "--chunk-hops", "2"])
    with wave.open(str(dst), "rb") as r:
        assert r.getparams()[:4] == (1, 2, RATE, len(x))
        got = np.frombuffer(r.readframes(len(x)), "<i2")
    ref = net.enhance(torch.tensor(x, dtype=torch.float32)[None] / 32768)[0] * 32768
    np.testing.assert_allclose(got, ref.round().numpy(), rtol=0, atol=1)
    data = dst.read_bytes()
    with pytest.raises(FileExistsError):
        convert(src, dst, Stream(net))
    assert dst.read_bytes() == data


def test_invalid_audio_does_not_leave_output(tmp_path):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    stream = Stream(HopMask())
    make_wav(src, np.zeros(151), 8000)
    with pytest.raises(ValueError, match="mono"):
        convert(src, dst, stream)
    make_wav(src, np.zeros(651))
    src.write_bytes(src.read_bytes()[:-16])
    with pytest.raises(ValueError, match="Truncated"):
        convert(src, dst, stream)
    assert not dst.exists()
