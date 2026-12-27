import numpy as np
import pytest
import torch

from experiments.collect import validate_log
from experiments.metrics import score
from experiments.objective import ratios
from experiments.report import bootstrap_counts, paired


def test_numpy_evaluator_and_training_ratios_match():
    rng = np.random.default_rng(77)
    clean = rng.normal(0, 0.03, 20000)
    degraded = 0.87 * clean + 0.001 + rng.normal(0, 0.009, len(clean))
    result = score(clean, degraded)
    si, snr = ratios(
        torch.from_numpy(degraded)[None],
        torch.from_numpy(clean)[None],
        torch.tensor([len(clean)]),
    )
    assert result["si_sdr"] == pytest.approx(si.item(), abs=1e-9)
    assert result["snr"] == pytest.approx(snr.item(), abs=1e-9)
    assert result["level_db"] == pytest.approx(
        20 * np.log10(np.linalg.norm(degraded) / np.linalg.norm(clean))
    )
    assert result["out_of_range"] == 0
    assert score(clean, clean)["stoi"] == pytest.approx(1.0, abs=1e-8)
    assert result["stoi"] < 1.0


def test_score_rejects_invalid_signals():
    x = np.ones(20000)
    for a, b in [(x, x[:10]), (x, x), (x, x * np.nan), (x[:10], x[:10])]:
        with pytest.raises(ValueError):
            score(a, b)


def test_stratified_paired_bootstrap():
    groups = ["a"] * 3 + ["b"] * 5
    counts = bootstrap_counts(groups, draws=250)
    np.testing.assert_array_equal(counts, bootstrap_counts(groups, draws=250))
    assert np.all(counts[:, :3].sum(1) == 3) and np.all(counts[:, 3:].sum(1) == 5)
    delta = np.array([[3.0, 1.0, 0.0]] * 3 + [[-1.0, 1.0, 0.0]] * 5)
    summary = paired(delta, counts)
    si = summary["si_sdr"]
    assert si["mean"] == si["low"] == si["high"] == 0.5
    assert si["wins"] == 3 and si["losses"] == 5
    assert summary["snr"]["wins"] == 8 and not summary["stoi"]["wins"]


def test_checkpoint_selection_and_tie_rule():
    config = {"steps": 60000, "interval": 1500}
    rows = [dict(step=1)]
    for n in range(250, 60001, 250):
        row = dict(step=n)
        if n % 1500 == 0:
            row.update(si_sdr=12.0, snr=14.0, si_sdri=4.0, selected=n == 1500)
        rows.append(row)
    assert validate_log(config, rows) == (1500, 13.0)
    rows[-1]["selected"] = True
    with pytest.raises(ValueError, match="selection"):
        validate_log(config, rows)
    with pytest.raises(ValueError, match="updates"):
        validate_log(config, rows[1:])
