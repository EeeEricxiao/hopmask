"""Verify the browser's time-frequency inspector against independent PyTorch operations."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from hopmask import HOP, RATE, load_model
from hopmask.filterbank import BINS

BRIDGE = Path(__file__).with_name("dump-trace.mjs")


@torch.inference_mode()
def reference(model, samples):
    """Probe the linear filter with basis vectors after predicting all parameters."""
    state = model.initial_state()
    x = torch.from_numpy(samples)[None]
    spectrum, _ = model.bank.analyze(F.pad(x, (0, -len(samples) % HOP)), state.history)
    features, lag1, lag2, _ = model.bank.features(spectrum, state.past)
    raw, _, _ = model._predict(features, state.global_hidden, state.local_hidden)

    current = [spectrum, lag1, lag2]
    coefficients = []
    for k in range(3):
        basis = [
            torch.ones_like(spectrum) if i == k else torch.zeros_like(spectrum)
            for i in range(3)
        ]
        coefficients.append(model.bank.apply_filter(raw, *basis, model.taps))
    filtered = model.bank.apply_filter(raw, *current, model.taps)
    filtered.imag[..., [0, -1]] = 0
    values = torch.stack([*current, *coefficients, filtered], dim=-1)
    return torch.view_as_real(values[0]).numpy()


def verify(wasm, path):
    t = np.arange(531 * HOP + 3, dtype=np.float64) / RATE
    x = 0.07 * np.random.default_rng(386).standard_normal(len(t))
    x += 0.3 * np.sin(2 * np.pi * (290 + 75 * t) * t)
    x[: 2 * HOP] = 0
    x = x.astype("<f4")
    blob = subprocess.run(["node", BRIDGE, wasm, path], input=x.tobytes(), capture_output=True)
    if blob.returncode:
        raise RuntimeError(blob.stderr.decode("utf8", errors="replace")[:1500])
    data = blob.stdout
    count = int.from_bytes(data[:4], "little")
    indices = np.frombuffer(data, dtype="<u4", offset=4, count=count)
    browser = np.frombuffer(data, dtype="<f4", offset=(1 + count) * 4).reshape(
        count, BINS, 7, 2
    )
    model = load_model(path)
    ref = reference(model, x)
    np.testing.assert_array_equal(indices, np.floor(np.linspace(0, len(ref) - 1, 256) + 0.5))
    expected = ref[indices]
    if not np.isfinite(browser).all():
        raise ValueError("Non-finite diagnostic")
    print(model.architecture, count * BINS, "time-frequency cells")
    for name, columns, tolerance in [
        ("aligned", slice(0, 3), 2e-6),
        ("coefficient", slice(3, 6), 3e-5),
    ]:
        a, b = browser[:, :, columns], expected[:, :, columns]
        print(f"  {name} max abs {np.max(np.abs(a - b)):.8g}")
        np.testing.assert_allclose(a, b, atol=tolerance, rtol=2e-5)
    # Test two distinct properties. First the traced operands must recreate
    # every Rust output component exactly, including the order of f32 sums.
    a, b = browser[:, :, :3].transpose(3, 0, 1, 2)
    c, d = browser[:, :, 3:6].transpose(3, 0, 1, 2)
    products = np.stack([a * c - b * d, a * d + b * c], axis=-1)
    total = products[:, :, 0] + products[:, :, 1] + products[:, :, 2]
    total[:, [0, -1], 1] = 0
    np.testing.assert_array_equal(total, browser[:, :, 6])
    # A fixed tolerance on the *output* of unnormalized complex products
    # fails near cancellation. Measure forward error per unit input magnitude.
    magnitude = np.linalg.norm(expected[:, :, :3], axis=-1).sum(axis=-1)
    delta = np.abs(total - expected[:, :, 6]).max(axis=-1)
    normalized = delta / np.maximum(1.0, magnitude)
    print(f"  filtered max abs {delta.max():.8g}, normalized {normalized.max():.8g}")
    if normalized.max() > 3e-5:
        raise ValueError("Filtered spectrum exceeds normalized error budget")
    if model.taps < 3:
        assert not browser[:, :, 4:6].any()
    if model.taps == 0:
        assert not browser[:, :, 3, 1].any()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm", type=Path)
    parser.add_argument("weights", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in args.weights:
        verify(args.wasm, path)
