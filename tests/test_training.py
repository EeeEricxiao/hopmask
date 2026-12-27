import json

import numpy as np
import pytest
import torch

from experiments import train
from experiments.objective import Objective, ratios
from experiments.prepare import RATE, checksum
from hopmask import HOP


@pytest.mark.parametrize("level", [0.0, 1e-6, 0.2])
def test_objective_finite_at_silence_and_has_zero_at_match(level):
    loss = Objective()
    x = level * torch.randn(3, 28 * HOP)
    y = (x * 0.9).requires_grad_()
    v = loss(y, x)
    v.backward()
    assert torch.isfinite(y.grad).all()
    assert loss(x, x) == 0.0
    if level:
        assert v > 0 and y.grad.abs().sum() > 0


def test_metrics_ignore_padding_and_signal_scale():
    clean = torch.tensor([[1.0, -1.0, 1.0, -1.0, 100.0]])
    noise = torch.tensor([[0.5, 0.5, -0.5, -0.5, 0.0]])
    length = torch.tensor([4])
    noisy = clean + noise
    noisy[0, -1] = -1000
    si, snr = ratios(noisy, clean, length)
    target = 10 * np.log10(4.0)
    assert si.item() == pytest.approx(target)
    assert snr.item() == pytest.approx(target)
    other_si, other_snr = ratios(noisy * 1.5 + 0.012, clean, length)
    torch.testing.assert_close(other_si, si)
    assert other_snr < snr


def test_schedule():
    assert train.schedule(1, 10, 2) == 0.5
    assert train.schedule(2, 10, 2) == 1.0
    assert train.schedule(10, 10, 2) == pytest.approx(0.05)
    assert all(train.schedule(i + 1, 10, 2) < train.schedule(i, 10, 2) for i in range(2, 10))


def tiny(directory, split, speaker):
    rng = np.random.default_rng(10)
    records = []
    blocks = []
    for i, n in enumerate([2905, 3210]):
        clean = rng.normal(0, 0.04, n)
        noisy = clean + rng.normal(0, 0.02, n)
        records.append(
            dict(
                id=f"{speaker}_{i:03}",
                speaker=speaker,
                split=split,
                offset=sum(len(x) for x in blocks),
                length=n,
            )
        )
        blocks.append(np.stack([noisy, clean], -1))
    samples = np.concatenate(blocks)
    pcm = directory / f"{split}.f32"
    samples.astype("<f4").tofile(pcm)
    index = dict(
        entries=records,
        channels=["noisy", "clean"],
        rate=RATE,
        samples=len(samples),
        sha256=checksum(pcm, "sha256"),
    )
    (directory / f"{split}.json").write_text(json.dumps(index))


def test_resuming_restores_sampler_optimizer_and_best(tmp_path, monkeypatch):
    tiny(tmp_path, "train", "p258")
    tiny(tmp_path, "valid", "p287")
    args = train.parser().parse_args(
        [
            str(tmp_path),
            str(tmp_path / "complete"),
            "--steps",
            "4",
            "--warmup",
            "1",
            "--interval",
            "2",
            "--batch",
            "2",
            "--report",
            "1",
            "--hops",
            "20",
            "--device",
            "cpu",
        ]
    )
    train.run(args)
    with pytest.raises(FileExistsError):
        train.run(args)
    args.output = tmp_path / "resumed"
    emit = train.emit

    def stop(path, record):
        emit(path, record)
        if record["step"] == 3:
            raise InterruptedError

    monkeypatch.setattr(train, "emit", stop)
    with pytest.raises(InterruptedError):
        train.run(args)
    # Simulate both a torn log write and an uncommitted replacement best file.
    with (args.output / "metrics.jsonl").open("a", encoding="utf8") as f:
        f.write('{"step":4,"lo')
    (args.output / "best.pt").write_bytes(b"incomplete")
    monkeypatch.setattr(train, "emit", emit)
    args.resume = True
    train.run(args)
    for f in ["latest.pt", "best.pt"]:
        states = [
            torch.load(tmp_path / d / f, map_location="cpu", weights_only=True)
            for d in ("complete", "resumed")
        ]
        if f == "best.pt":
            assert states[0].pop("config") == states[1].pop("config")
        torch.testing.assert_close(*states, rtol=0, atol=0)
    rows = (args.output / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(s)["step"] for s in rows] == [1, 2, 3, 4]
    args.seed += 1
    with pytest.raises(ValueError, match="resume"):
        train.run(args)
