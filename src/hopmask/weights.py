"""Small, fixed-order weight format shared with the dependency-free Rust engine."""

from __future__ import annotations

import struct
import zlib
from importlib import resources
from pathlib import Path

import numpy as np
import torch

from .filterbank import HOP, RATE
from .model import HopMask

MAGIC = b"HOPMASK\x01"
HEADER = struct.Struct("<8s6I")
ARCHITECTURES = {1: "magnitude", 2: "phase", 6: "complex"}
MAX_ABS = 256.0
NAMES = (
    "encoder.0.weight",
    "encoder.0.bias",
    "encoder.1.weight",
    "encoder.1.bias",
    "global_gru.weight_ih_l0",
    "global_gru.weight_hh_l0",
    "global_gru.bias_ih_l0",
    "global_gru.bias_hh_l0",
    "global_gru.weight_ih_l1",
    "global_gru.weight_hh_l1",
    "global_gru.bias_ih_l1",
    "global_gru.bias_hh_l1",
    "scatter.weight",
    "scatter.bias",
    "local_gru.weight_ih_l0",
    "local_gru.weight_hh_l0",
    "local_gru.bias_ih_l0",
    "local_gru.bias_hh_l0",
    "readout.0.weight",
    "readout.0.bias",
    "readout.2.weight",
    "readout.2.bias",
)
# Fixed trunk and 4 bands × (48 weights + 1 bias) per output.
TRUNK = 347728
MAX_BYTES = HEADER.size + 4 * (TRUNK + 196 * 6)


def _check(values: np.ndarray):
    if not np.isfinite(values).all() or (np.abs(values) > MAX_ABS).any():
        raise ValueError("Weight must be finite and bounded")


def dumps(model: HopMask) -> bytes:
    state = model.state_dict()
    if set(state) != set(NAMES):
        raise ValueError("Unexpected architecture for weight format v1")
    flat = np.concatenate([state[k].detach().float().cpu().numpy().ravel() for k in NAMES])
    _check(flat)
    if flat.size != TRUNK + 196 * model.outputs:
        raise ValueError("Incorrect parameter count")
    payload = flat.astype("<f4", copy=False).tobytes()
    return (
        HEADER.pack(MAGIC, RATE, HOP, model.outputs, flat.size, zlib.crc32(payload), 0)
        + payload
    )


def loads(blob: bytes) -> HopMask:
    """Decode only the supported v1 tensors. No pickle or executable graph."""
    if len(blob) < HEADER.size or len(blob) > MAX_BYTES:
        raise ValueError("Bad weight file length")
    magic, rate, hop, outputs, count, crc, reserved = HEADER.unpack_from(blob)
    if (magic, rate, hop, reserved) != (MAGIC, RATE, HOP, 0) or outputs not in ARCHITECTURES:
        raise ValueError("Unsupported weight header")
    if count != TRUNK + 196 * outputs or len(blob) != HEADER.size + 4 * count:
        raise ValueError("Bad parameter count")
    payload = memoryview(blob)[HEADER.size :]
    if zlib.crc32(payload) != crc:
        raise ValueError("Weight checksum mismatch")
    values = np.frombuffer(payload, dtype="<f4")
    _check(values)
    # Do not perturb an application's CPU RNG by constructing a trained model.
    with torch.random.fork_rng(devices=[]):
        net = HopMask(ARCHITECTURES[outputs])
    tensors = net.state_dict()
    start = 0
    for name in NAMES:
        dst = tensors[name]
        end = start + dst.numel()
        dst.copy_(torch.from_numpy(values[start:end].astype(np.float32)).reshape(dst.shape))
        start = end
    return net.eval()


def load_model(
    path: str | Path | None = None, *, device: str | torch.device = "cpu"
) -> HopMask:
    """Load the packaged model, or a specified .hm file, onto the requested device."""
    source = resources.files("hopmask") / "hopmask.hm" if path is None else Path(path)
    with source.open("rb") as f:
        return loads(f.read(MAX_BYTES + 1)).to(device)
