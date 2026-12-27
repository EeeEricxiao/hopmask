import io
import json
import zipfile

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from experiments import prepare
from experiments.data import Corpus, Crops


def wav(value, length=4800, rate=48000, dtype=np.int16):
    f = io.BytesIO()
    wavfile.write(f, rate, np.full(length, value, dtype=dtype))
    return f.getvalue()


def test_decode_and_bad_formats():
    signal = prepare.decode(wav(16384))
    assert signal.shape == (1600,) and signal.dtype == np.float32
    np.testing.assert_allclose(signal[24:-24], 0.5, atol=1e-6)
    for raw in [wav(0, 0), wav(0, rate=22050), wav(0, dtype=np.float32)]:
        with pytest.raises(ValueError, match="48 kHz"):
            prepare.decode(raw)


def test_groups():
    entries = prepare.groups(b"p226_001 car 5\np258_030 ssn 10\np287_003 car 0\n", False)
    assert [v["split"] for v in entries.values()] == ["valid", "train", "valid"]
    assert prepare.groups(b"p232_001 cafe 2.5", True)["p232_001"]["snr_db"] == 2.5
    for log in [b"p232_001 car 5", b"a_01 car 0", b"p1_2 a 0\np1_2 b 1"]:
        with pytest.raises(ValueError):
            prepare.groups(log, False)


def test_sources_are_checked_in_place(tmp_path):
    path = tmp_path / "tiny.zip"
    meta = {"name": path.name}
    with pytest.raises(FileNotFoundError):
        prepare.acquire(tmp_path, meta, False)
    path.write_bytes(b"123456789")
    meta.update(size=9, md5="25f9e794323b453885f5181f1b624d0b")
    assert prepare.acquire(tmp_path, meta, False) == path
    path.write_bytes(b"923456789")
    with pytest.raises(ValueError, match="Unexpected"):
        prepare.acquire(tmp_path, meta, False)


def test_zip_member_selection_and_duplicates(tmp_path):
    path = tmp_path / "members.zip"
    with zipfile.ZipFile(path, "w") as f:
        f.writestr("folder/p226_001.wav", b"a")
        f.writestr("__MACOSX/p226_001.wav", b"unwanted")
        f.writestr("unrelated.txt", b"abc")
        assert list(prepare.index_wavs(f)) == ["p226_001"]
        f.writestr("duplicates/p226_001.wav", b"b")
        with pytest.raises(ValueError, match="Unexpected WAV"):
            prepare.index_wavs(f)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    ids = ["p258_001", "p226_002", "p258_003"]
    pairs = [tmp_path / "noisy.zip", tmp_path / "clean.zip"]
    for k, path in enumerate(pairs, 1):
        with zipfile.ZipFile(path, "w") as f:
            for i, key in enumerate(ids):
                f.writestr(f"dir/{key}.wav", wav((i + 1) * 1024 * k, length=4800 + 30 * i))
    records = prepare.groups("\n".join(f"{key} car 10" for key in ids).encode(), False)
    monkeypatch.setattr(prepare, "NUMBERS", {"train": 2, "valid": 1})
    prepare.convert(*pairs, records, tmp_path, workers=2)
    return tmp_path


def test_pairing_and_batches(sample):
    corpus = Corpus(sample, "train")
    assert len(corpus) == 2
    assert corpus[0].shape == (1600, 2)
    np.testing.assert_allclose(corpus[0][20, 1], 0.0625, atol=1e-6)
    indices, audio, sizes = next(corpus.batches([1, 0], 2, "cpu"))
    assert indices == [0, 1]
    assert sizes.tolist() == [1600, 1620]
    assert not audio[0, 1600:].any()
    assert (audio[1, 1600:] != 0).all()
    torch.testing.assert_close(audio[..., 0] * 2, audio[..., 1])
    with pytest.raises(ValueError):
        Crops(Corpus(sample, "valid"), 120, "cpu", 0)


def test_crop_sampler_is_reproducible_and_respects_boundaries(sample):
    corpus = Corpus(sample, "train")
    for n in [900, 1600, 1851]:
        a = Crops(corpus, n, "cpu", 57)
        b = Crops(corpus, n, "cpu", 57)
        assert all(torch.equal(x, y) for x, y in zip(a(16), b(16), strict=True))
        x, y = a(32, augment=False)
        assert x.shape == (32, n)
        torch.testing.assert_close(x * 2, y)
        if n > 1620:
            assert not x[:, 1620:].any()
            assert ((x != 0).sum(1) == 1600).any() and ((x != 0).sum(1) == 1620).any()


@pytest.mark.parametrize(
    "field,value",
    [("id", "p232_001"), ("offset", 1), ("speaker", "p287"), ("length", 0), ("split", "test")],
)
def test_detect_cross_split_or_index_corruption(sample, field, value):
    index = sample / "train.json"
    data = json.loads(index.read_text())
    data["entries"][0][field] = value
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid index"):
        Corpus(sample, "train")


def test_detect_pcm_corruption(sample):
    path = sample / "train.f32"
    with path.open("ab") as f:
        f.write(b"corrupted")
    with pytest.raises(ValueError, match="Checksum"):
        Corpus(sample, "train")
