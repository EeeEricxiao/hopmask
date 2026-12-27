import numpy as np
import pytest

from tools.examples import adverse


def test_case_selection_breaks_ties_by_id_and_preserves_both_deltas():
    gain = np.array([[-0.12, 0.5, 0.1], [2, 0, -0.02], [-0.12, 1, 0.25]])
    scores = {"input": np.ones_like(gain), "complex-173": gain + 1}
    scores["magnitude-173"] = np.array([[11, 1, 2], [1, 2, 3], [1, 1, 1]])
    entries = [{"id": name} for name in ("later", "other", "earlier")]
    (i, a), (j, b), (k, c) = adverse(entries, scores)
    assert k == 0 and c == dict(worst="gain", si_sdr=-10.12, stoi=-0.9)
    assert (i, j) == (2, 1)
    assert a == dict(worst="SI-SDR", si_sdr=-0.12, stoi=0.25)
    assert b == dict(worst="STOI", si_sdr=2.0, stoi=-0.02)
    with pytest.raises(ValueError):
        adverse(entries[:-1], scores)
    scores["input"][0, 1] = np.nan
    with pytest.raises(ValueError):
        adverse(entries, scores)
