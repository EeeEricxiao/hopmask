import itertools
from functools import lru_cache

import numpy as np
import pytest

from experiments.asr import decode, edits, errors, recorded, si_sdr, write
from experiments.asr_assets import FILES, LIBRI_SHA, MODEL_ID, REVISION
from experiments.asr_cases import (
    CONDITIONS,
    MODEL_SHA,
    PER_READER,
    RATE,
    READERS,
    SYSTEMS,
    choose,
    mixtures,
    unit,
)
from experiments.asr_report import audit_manifest, paired, summarize, tables
from experiments.metrics import score


def test_ctc_blanks_and_consecutive_words():
    labels = {0: "<pad>", 1: "T", 2: "O", 3: "|", 4: "<unk>"}
    assert decode([0, 1, 1, 2, 2, 0, 2, 3, 3, 1, 2, 4, 0], labels) == "TOO TO?"
    assert decode([0, 0, 3, 3, 0], labels) == ""
    row = errors("WE'RE HERE", "WERE HERE")
    assert (row["words"], row["chars"], row["word_sub"], row["char_del"]) == (2, 9, 1, 1)
    row = errors("NO WORD", "")
    assert (row["word_del"], row["char_del"]) == (2, 6)


def test_edit_counts_are_optimal_for_short_sequences():
    @lru_cache
    def distance(a, b):
        if not a or not b:
            return len(a) + len(b)
        return min(
            distance(a[:-1], b) + 1,
            distance(a, b[:-1]) + 1,
            distance(a[:-1], b[:-1]) + int(a[-1] != b[-1]),
        )

    strings = ["".join(s) for n in range(6) for s in itertools.product("AB", repeat=n)]
    for a, b in itertools.product(strings, repeat=2):
        s, d, i = edits(a, b)
        assert s + d + i == distance(a, b)
        assert len(a) - d + i == len(b)
    assert edits("AT", "TA") == (2, 0, 0)


@pytest.mark.parametrize("n", [3 * RATE, 3 * RATE + 1])
def test_stimuli_hit_both_levels_with_shared_masker(n):
    rng = np.random.default_rng(713)
    a, b = rng.integers(-25000, 25000, (2, n), dtype=np.int16)
    x = mixtures(a, b, 81, 7)
    np.testing.assert_array_equal(x, mixtures(a, b, 81, 7))
    assert x.shape == (7, n)
    np.testing.assert_allclose(x[0], unit(a) * 0.05, rtol=1e-6, atol=1e-9)
    for u, v in [(1, 2), (3, 4), (5, 6)]:
        n0 = x[u] - x[0]
        n10 = x[v] - x[0]
        np.testing.assert_allclose(n0, n10 * np.sqrt(10), atol=1e-7)
        assert np.mean(n0**2) ** 0.5 == pytest.approx(0.05, abs=1e-7)
    assert not np.allclose(x[1], x[3])
    assert si_sdr(x[0], x[-1]) == pytest.approx(score(x[0], x[-1])["si_sdr"])
    with pytest.raises(ValueError, match="nonconstant"):
        unit(np.ones(100))


def manifest():
    lengths = {f"{r}-12-{n:04}": 3 * RATE + n for r in range(1, 41) for n in range(16)}
    order, targets, pools = choose(lengths)
    assert (order, targets, pools) == choose(dict(reversed(list(lengths.items()))))
    front = dict(
        corpus_sha256=LIBRI_SHA, model_sha256=MODEL_SHA, systems=SYSTEMS, conditions=CONDITIONS
    )
    asr = dict(
        id=MODEL_ID,
        revision=REVISION,
        files=FILES,
        tf32=False,
        dtype="float32",
        batch=3,
        attention="eager",
    )
    cases = []
    for i, r in enumerate(order):
        assert not set(targets[r]) & set(pools[r])
        offset = 0
        for j, key in enumerate(targets[r]):
            digests = [f"{i * 100 + j * 7 + k:064x}" for k in range(7)]
            cases.append(
                dict(
                    id=key,
                    reader=r,
                    pair=i // 2,
                    partner=order[i ^ 1],
                    slot=j,
                    length=lengths[key],
                    inputs=digests,
                    background_offset=offset,
                )
            )
            offset += lengths[key]
    return dict(front_ends=front, recognizer=asr, cases=cases)


def test_manifest_validation_and_masker_pool_guards():
    run = manifest()
    assert len(audit_manifest(run)) == READERS * PER_READER
    run["cases"][1]["partner"] = 9999
    with pytest.raises(ValueError, match="reader pairing"):
        audit_manifest(run)
    run = manifest()
    run["cases"][2]["inputs"][0] = run["cases"][0]["inputs"][0]
    with pytest.raises(ValueError, match="digest"):
        audit_manifest(run)
    with pytest.raises(ValueError, match="unused"):
        choose({f"{r}-12-{n:04}": 4 * RATE for r in range(40) for n in range(10)})


def test_reader_pairs_stay_together():
    delta = np.tile([-20.0, 40.0], 20)
    draws = np.random.default_rng(912).integers(0, 20, size=(500, 20))
    assert paired(delta, draws) == dict(mean=10.0, low=10.0, high=10.0)


def test_report_refuses_unmatched_references_and_weighting_drift(tmp_path):
    from experiments.asr_cases import save_json

    run = manifest()
    save_json(tmp_path / "manifest.json", run)
    rows = []
    for i, r in enumerate(run["cases"]):
        n = 10 if i < 200 else 50
        for condition in CONDITIONS:
            for j, name in enumerate(SYSTEMS):
                rows.append(
                    dict(
                        id=r["id"],
                        condition=condition,
                        system=name,
                        words=n,
                        chars=3 * n,
                        word_sub=2 - j,
                        word_del=0,
                        word_ins=0,
                        char_sub=2 - j,
                        char_del=0,
                        char_ins=0,
                        unknown=0,
                        si_sdr="" if condition == "clean" else j * 3.0,
                    )
                )
    path = tmp_path / "edits.csv"
    write(path, rows)
    from tools.asr_view import reader_view

    counts = tables(tmp_path)
    result = summarize(counts, n=50)
    readers = [r["reader"] for r in run["cases"][::10]]
    view = reader_view(counts, readers, result)
    assert [r["reader"] for r in view["clean"]["rows"]] == sorted(readers)
    assert view["clean"]["rows"][0]["gain"] is None
    example = view["nonspeech"]["rows"][0]
    assert example["gain"] == [0.0, 3.0, 6.0] and example["errors"] == [80, 40, 0]
    main = result["groups"]["nonspeech"]
    assert main["n"] == 1600 and main["systems"]["input"]["wer"] == 12.0
    assert main["systems"]["input"]["micro_wer"] == pytest.approx(100 * 2 / 30)
    change = main["contrasts"]["hopmask_minus_input"]
    assert change["wer_pp"]["mean"] == -6.0 and change["fewer_errors"] == 40
    assert change["si_sdri_db"]["mean"] == 3.0
    assert result["groups"]["clean"]["systems"]["input"]["si_sdri"] is None

    rows[1]["words"] = 3
    write(path, rows)
    with pytest.raises(ValueError, match="Reference differs"):
        tables(tmp_path)
    rows[1]["system"] = "input"
    write(path, rows)
    with pytest.raises(ValueError, match="pair"):
        recorded(path, run["cases"])
