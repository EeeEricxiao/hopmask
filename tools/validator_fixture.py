"""Fetch a digest-pinned optional CLAP release test, without installing or running it."""

from __future__ import annotations

import hashlib
import io
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

RELEASE = "https://github.com/free-audio/clap-validator/releases/download/0.4.1"
FIXTURES = {
    "Windows": ("windows", "d935c3af0a45c3911ea2e900f4aa5d6709dac82bb485f0c4ce28648ab2cd0c10"),
    "Darwin": (
        "macos-universal",
        "bbec8cd7d18274e549d5d8c12ece3cec54be966129388dd2e742b9957f2ba9f1",
    ),
    "Linux": (
        "ubuntu-22.04",
        "49edadcfb407ea0dd946ce418300e853fbd2660fa4b0d00e4f19ff8eef24ad90",
    ),
}


def fetch(directory):
    system = platform.system()
    suffix, digest = FIXTURES[system]
    name = "clap-validator" + (".exe" if system == "Windows" else "")
    url = f"{RELEASE}/clap-validator-0.4.1-127-g152b982-{suffix}.zip"
    with urllib.request.urlopen(url, timeout=45) as f:
        data = f.read(4 << 20)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected validator ZIP")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        (entry,) = [item for item in z.infolist() if Path(item.filename).name == name]
        binary = z.read(entry)
    path = directory / name
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(binary)
    path.chmod(0o755)
    print(path)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
