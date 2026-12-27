import plistlib
import struct
import zipfile

import numpy as np
import pytest

from tools import package_plugin as pkg
from tools import plugin_timings as timing
from tools.check_plugin import convert


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 44100, 48000, 192000])
def test_reference_resampler_preserves_dc_and_center(rate):
    signal = np.ones(rate // 10)
    back = convert(convert(signal, rate, 16000), 16000, rate)
    guard = rate // 40
    np.testing.assert_allclose(back[guard:-guard], 1.0, atol=1e-11, rtol=0.0)
    signal.fill(0.0)
    signal[guard + 7] = 1.0
    impulse = convert(convert(signal, rate, 16000), 16000, rate)
    assert np.argmax(impulse) == guard + 7


def test_mac_package_manifest_and_notice_checks(tmp_path):
    # Non-runnable structural fixture with the minimum header used by target().
    stub = struct.pack("<II", 0xFEEDFACF, 0x100000C)
    with pytest.raises(ValueError, match="weights"):
        pkg.members(stub)
    binary = stub + pkg.WEIGHTS["complex"].read_bytes()
    filename, executable, files = pkg.members(binary)
    assert filename.endswith("-clap-macos-arm64.zip")
    assert executable == pkg.MAC_BIN
    info = plistlib.loads(files["HopMask.clap/Contents/Info.plist"])
    assert (
        info["CFBundleExecutable"] == "HopMask" and info["CFBundleIdentifier"] == pkg.BUNDLE_ID
    )
    assert files[pkg.MAC_BIN] == binary

    def save():
        with zipfile.ZipFile(tmp_path / filename, "w") as archive:
            for name, data in sorted(files.items()):
                item = zipfile.ZipInfo(name)
                item.external_attr = pkg.mode(name) << 16
                archive.writestr(item, data)

    save()
    pkg.verify(tmp_path / filename)
    files["licenses/CLAP.txt"] = b""
    save()
    with pytest.raises(ValueError, match="content"):
        pkg.verify(tmp_path / filename)


def test_callback_summary_catches_mislabeled_blocks_and_overruns(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "COUNT", 2)
    monkeypatch.setattr(timing, "CASES", [(48_000, 48)])
    path = tmp_path / "frames.csv"
    path.write_bytes(b"rate,frames,us\n48000,48,1000\n48000,48,1000.1\n")
    assert timing.summarize(path)[0]["over_budget"] == 1
    path.write_bytes(b"rate,frames,us\n48000,48,1000\n48000,96,1200\n")
    with pytest.raises(ValueError, match="block size"):
        timing.summarize(path)
