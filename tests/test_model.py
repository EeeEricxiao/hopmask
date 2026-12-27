import pytest
import torch
from torch.nn.functional import pad

from hopmask import HOP, HopMask


@pytest.mark.parametrize("arch", ["complex", "phase", "magnitude"])
@pytest.mark.parametrize("length", [1, 127, 128, 129, 256, 257, 1296, 2560, 5523])
def test_forward_step_and_chunked(arch, length):
    net = HopMask(arch).eval()
    src = torch.randn(2, length) * 0.1
    with torch.inference_mode():
        ref = net(src)
        assert ref.shape == src.shape
        for n in [1, 4, 11]:
            torch.testing.assert_close(net.enhance(src, n), ref, atol=1e-6, rtol=1e-5)
        padded = pad(src, (0, -length % HOP + HOP))
        output = []
        state = None
        for piece in padded.split(3 * HOP, dim=1):
            y, state = net.step(piece, state)
            output.append(y)
        y = torch.cat(output, 1)[:, HOP : HOP + length]
        torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-5)


def test_future_chunk_cannot_affect_already_released_audio():
    net = HopMask().eval()
    x = torch.randn(1, 24 * HOP) * 0.05
    other = x.clone()
    other[:, 9 * HOP :] = torch.randn_like(other[:, 9 * HOP :])
    with torch.inference_mode():
        ref = net(x)
        alternate = net(other)
    torch.testing.assert_close(ref[:, : 8 * HOP], alternate[:, : 8 * HOP], rtol=0, atol=0)
    assert (ref[:, 8 * HOP : 9 * HOP] - alternate[:, 8 * HOP : 9 * HOP]).abs().max() > 1e-5


def test_state_is_independent_per_stream():
    net = HopMask().eval()
    a, b = torch.randn(2, 1, HOP * 4)
    _, state = net.step(a)
    expect, next_state = net.step(b, state)
    _ = net.step(7 * a)
    again, next_again = net.step(b, state)
    torch.testing.assert_close(expect, again)
    for x, y in zip(next_state, next_again.detach(), strict=True):
        torch.testing.assert_close(x, y)
        assert not y.requires_grad
    joint = net(torch.cat([a, b], 0))
    torch.testing.assert_close(joint[:1], net(a), atol=1e-6, rtol=1e-5)


def test_silence_and_gradients():
    net = HopMask()
    silence = torch.zeros(2, 4 * HOP, requires_grad=True)
    zero = net(silence)
    assert not zero.any()
    zero.sum().backward()
    assert torch.isfinite(silence.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_taps_and_input_errors():
    net = HopMask()
    s = torch.zeros(1, 128)
    for taps in range(4):
        assert not net(s, taps=taps).any()
    with pytest.raises(ValueError, match="taps"):
        HopMask("magnitude")(s, taps=1)
    for taps in [-1, 4, True, 1.5]:
        with pytest.raises(ValueError, match="taps"):
            net(s, taps=taps)
    for x in [s[0], s.long(), s[:0], s[:, :0]]:
        with pytest.raises(ValueError, match="float32"):
            net(x)
    with pytest.raises(ValueError, match="whole hops"):
        net.step(s[:, 1:])
    with pytest.raises(ValueError, match="positive"):
        net.enhance(s, 0)
    with pytest.raises(ValueError, match="architecture"):
        HopMask("unknown")
