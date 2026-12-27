import csv
import json

import pytest

from experiments.evaluate import FIELDS, METRICS, write_csv
from experiments.reference_report import SYSTEMS, external
from experiments.report import make_report, read_scores
from tools.audit import timings
from tools.benchmark import timing_summary


def test_timing_audit_detects_partial_or_reordered_runs(tmp_path):
    rows = [
        dict(backend=kind, trial=r, hop=i, us=42.5 + i + r)
        for kind in ("native", "wasm")
        for r in range(2)
        for i in range(6)
    ]

    def save(values):
        with (tmp_path / "timings.csv").open("w", encoding="utf8", newline="") as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(values)

    info = dict(hops=6, repetitions=2, summary=timing_summary(rows))
    (tmp_path / "timings.json").write_text(json.dumps(info), encoding="utf8")
    save(rows)
    assert timings(tmp_path) == info
    save(rows[:-1])
    with pytest.raises(ValueError, match="length"):
        timings(tmp_path)
    save([rows[1], rows[0], *rows[2:]])
    with pytest.raises(ValueError, match="index"):
        timings(tmp_path)
    save([*rows[:-1], dict(rows[-1], us=9001.0)])
    with pytest.raises(ValueError, match="aggregate"):
        timings(tmp_path)


def synthetic_scores():
    noises = ("bus", "cafe", "living", "office", "psquare")
    for speaker, n in (("p232", 393), ("p257", 431)):
        for i in range(n):
            fields = (
                f"{speaker}_{i:03d}",
                speaker,
                noises[i % 5],
                2.5 + 5 * (i % 4),
                32000 + i,
            )
            values = (float(i % 7), 3.0, 0.8, -0.5, 1)
            yield dict(zip((*FIELDS, *METRICS), (*fields, *values), strict=True))


@pytest.mark.parametrize("bad", [-1, 0.5, 10**7])
def test_rejects_impossible_clipping_counts(tmp_path, bad):
    rows = list(synthetic_scores())
    rows[1]["out_of_range"] = bad
    write_csv(tmp_path / "input.csv", rows)
    with pytest.raises(ValueError, match="Invalid scores"):
        read_scores(tmp_path)


def test_paired_report_and_alignment_guard(tmp_path):
    from experiments.evaluate import plans

    baseline = list(synthetic_scores())
    for name, *_ in plans():
        delta = 2.0 if name.startswith("complex-") else 0.0
        rows = [dict(row, si_sdr=row["si_sdr"] + delta) for row in baseline]
        write_csv(tmp_path / f"{name}.csv", rows)
    meta, scores = read_scores(tmp_path)
    report = make_report(meta, scores, draws=60)
    result = report["paired"]["complex-173_minus_magnitude-173"]["si_sdr"]
    assert (result["low"], result["mean"], result["high"]) == (2, 2, 2)
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    for name in SYSTEMS:
        write_csv(reference_dir / f"{name}.csv", baseline)
    independent = external(tmp_path, meta, scores, draws=60)
    for field in ("noise", "speaker", "snr_db"):
        assert sum(r["count"] for r in independent["by"][field].values()) == 824
        for key, subset in independent["by"][field].items():
            assert subset["count"] == report["by"][field][key]["count"]
            assert set(subset["scores"]) == set(SYSTEMS)
    assert all(v["si_sdr"] == result for v in independent["paired"].values())
    with pytest.raises(ValueError, match="not paired"):
        external(tmp_path, meta[::-1], scores, draws=60)
    assert result["wins"] == 824 and result["losses"] == 0
    assert report["by"]["speaker"]["p257"]["count"] == 431
    assert sum(x["count"] for x in report["by"]["noise"].values()) == 824
    # Reordering one condition preserves its mean but breaks every paired contrast.
    write_csv(tmp_path / "phase-419.csv", reversed(baseline))
    with pytest.raises(ValueError, match="Unpaired"):
        read_scores(tmp_path)
