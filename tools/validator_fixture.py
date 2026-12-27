"""Fetch a digest-pinned optional CLAP release test, without installing or running it."""

from __future__ import annotations

import hashlib
import io
import platform
import sys
import tarfile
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
PROGRAMS = {
    "Windows": (
        "clap-validator.exe",
        "825439ad3ff98770a24656013eeb11591407687b97058e1db9549c4f7d53e38a",
    ),
    "Linux": (
        "clap-validator",
        "d9a78bfe781719de450bc5013141496eb13e1d9a538c67de1b8d325628670dbf",
    ),
    "Darwin": (
        "binaries/clap-validator",
        "78f2ec8aafd202aa13220b95778a38ac2c03dd37d57e5eddba74eab8fa86e665",
    ),
}


def unpack(data, system):
    """Read the pinned program in memory. Never extract arbitrary archive paths."""
    path, binary_digest = PROGRAMS[system]
    suffix, digest = FIXTURES[system]
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected validator ZIP")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if system == "Windows":
            binary = z.read(path)
        else:
            # Both Unix release ZIPs wrap a tarball with this older version label.
            nested = f"clap-validator-0.3.2-127-g152b982-{suffix}.tar.gz"
            with tarfile.open(fileobj=io.BytesIO(z.read(nested)), mode="r:gz") as archive:
                member = archive.getmember(path)
                if not member.isfile():
                    raise ValueError("Expected a regular validator program")
                with archive.extractfile(member) as f:
                    binary = f.read()
    if hashlib.sha256(binary).hexdigest() != binary_digest:
        raise ValueError("Unexpected validator binary")
    return binary


def fetch(directory):
    system = platform.system()
    suffix, _ = FIXTURES[system]
    name = "clap-validator" + (".exe" if system == "Windows" else "")
    url = f"{RELEASE}/clap-validator-0.4.1-127-g152b982-{suffix}.zip"
    with urllib.request.urlopen(url, timeout=45) as f:
        data = f.read(4 << 20)
    binary = unpack(data, system)
    path = directory / name
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(binary)
    path.chmod(0o755)
    print(path)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
