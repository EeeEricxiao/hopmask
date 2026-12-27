"""Per-recording metrics in float64, independent of the training objective."""

from __future__ import annotations

import numpy as np
from pystoi import stoi

from hopmask import RATE


def db_ratio(signal: np.ndarray, residual: np.ndarray) -> float:
    a = float(np.sum(signal * signal))
    b = float(np.sum(residual * residual))
    return float(10 * np.log10(max(a, 1e-12) / max(b, 1e-12)))


def score(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    if reference.shape != estimate.shape or reference.ndim != 1 or len(reference) < RATE // 2:
        raise ValueError("Expected matching mono utterances of at least 0.5 s")
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    if not (np.isfinite(s).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite waveform")
    target = s - s.mean()
    output = y - y.mean()
    norm = float((target * target).sum())
    if norm <= 1e-12:
        raise ValueError("Silent or constant reference")
    projection = target * (np.sum(output * target) / norm)
    values = dict(
        si_sdr=db_ratio(projection, output - projection),
        snr=db_ratio(s, y - s),
        stoi=float(stoi(s, y, RATE, extended=False)),
        level_db=db_ratio(y, s),
        out_of_range=int(np.count_nonzero(np.abs(y) > 1.0)),
    )
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Non-finite metric")
    return values
