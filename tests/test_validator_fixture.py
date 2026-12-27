"""Reproduce the three upstream layouts offline using non-executable dummy data."""

import hashlib
import io
import tarfile
import zipfile

import pytest

from tools import validator_fixture as fixture


@pytest.mark.parametrize("platform", ["Windows", "Linux", "Darwin"])
def test_pinned_layout(monkeypatch, platform):
    program = b"test fixture"
    suffix, _ = fixture.FIXTURES[platform]
    path = {
        "Windows": "clap-validator.exe",
        "Linux": "clap-validator",
        "Darwin": "binaries/clap-validator",
    }[platform]
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        if platform == "Windows":
            z.writestr(path, program)
        else:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as a:
                item = tarfile.TarInfo(path)
                item.size = len(program)
                a.addfile(item, io.BytesIO(program))
            z.writestr(f"clap-validator-0.3.2-127-g152b982-{suffix}.tar.gz", buf.getvalue())
    blob = data.getvalue()
    assert fixture.PROGRAMS[platform][0] == path
    monkeypatch.setitem(fixture.FIXTURES, platform, (suffix, hashlib.sha256(blob).hexdigest()))
    with pytest.raises(ValueError, match="binary"):
        fixture.unpack(blob, platform)
    monkeypatch.setitem(fixture.PROGRAMS, platform, (path, hashlib.sha256(program).hexdigest()))
    assert fixture.unpack(blob, platform) == program
    with pytest.raises(ValueError, match="ZIP"):
        fixture.unpack(blob + b".", platform)
