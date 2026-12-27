import xml.etree.ElementTree as ET

import pytest

from experiments.asr_cases import CONDITIONS
from experiments.collect import SEEDS, VARIANTS
from tools.figures import paired, ticks, training, transfer


@pytest.mark.parametrize("bounds", [(0, 0), (-12, -0.3), (0.2, 0.4), (-0.009, 0.001), (-8, 19)])
def test_whiskers_and_zero_are_on_axis(bounds):
    axis = ticks(*bounds)
    assert 0 in axis and axis == sorted(set(axis))
    assert axis[0] <= bounds[0] and axis[-1] >= bounds[1]
    assert 2 <= len(axis) <= 8


def markers(chart):
    root = ET.fromstring(chart)
    assert root.attrib["aria-labelledby"] == "title desc"
    return len(root.findall("{http://www.w3.org/2000/svg}circle"))


def test_training_includes_selected_and_full_curve():
    rows = [
        dict(step=n, snr=14.0, si_sdr=14.0 - abs(45000 - n) / 30000)
        for n in range(1500, 60001, 1500)
    ]
    traces = {
        f"{v}-{seed}": dict(history=rows, selected_step=45000)
        for v in VARIANTS
        for seed in SEEDS
    }
    assert markers(training(traces)) == 1 + 2 * 9
    traces["complex-173"]["selected_step"] = 60000
    with pytest.raises(ValueError, match="selection"):
        training(traces)
    rows.pop()
    with pytest.raises(ValueError, match="validation passes"):
        training(traces)


def test_contrasts_and_clean_signal_have_different_denominators():
    row = dict(mean=0.2, low=-0.35, high=0.64, wins=662)
    pairs = {
        f"complex-{s}_minus_{v}-{s}": dict(si_sdr=row)
        for s in SEEDS
        for v in ("phase", "magnitude")
    }
    assert markers(paired(dict(n=824, paired=pairs))) == 6
    groups = {
        c: dict(
            contrasts={
                f"{model}_minus_input": dict(
                    wer_pp=row, si_sdri_db=None if c == "clean" else row
                )
                for model in ("hopmask", "rnnoise")
            }
        )
        for c in ["nonspeech", *CONDITIONS]
    }
    assert markers(transfer(dict(groups=groups))) == 2 * (8 + 7)
