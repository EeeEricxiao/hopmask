"""Compare a built source archive with all tracked files in this checkout."""

from __future__ import annotations

import argparse
import subprocess
import tarfile
from pathlib import Path


def verify(folder: Path, copy_to: Path | None = None):
    archives = list(folder.glob("hopmask-*.tar.gz"))
    if len(archives) != 1:
        raise ValueError("Expected exactly one source distribution")
    archive = archives[0]
    prefix = archive.name.removesuffix(".tar.gz") + "/"
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf8")
    expected = set(tracked.rstrip("\0").split("\0"))
    if "pyproject.toml" not in expected:
        raise ValueError("Run this command in the repository root")
    if copy_to is not None:
        copy_to.mkdir(parents=True, exist_ok=False)
    seen = set()
    with tarfile.open(archive, "r:gz") as package:
        for item in package:
            key = item.name.removeprefix(prefix)
            if not item.isfile() or key == item.name or key in seen:
                raise ValueError(f"Unexpected source archive entry {item.name}")
            seen.add(key)
            if key == "PKG-INFO":
                continue
            if key not in expected:
                raise ValueError(f"Untracked file {key}")
            original = Path(key)
            if original.is_symlink() or not original.is_file():
                raise ValueError(f"Expected a regular source file {key}")
            with package.extractfile(item) as fh:
                data = fh.read()
            if data != original.read_bytes():
                raise ValueError(f"Source file changed during packaging: {key}")
            if copy_to is not None:
                path = copy_to / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    missing = (expected | {"PKG-INFO"}) - seen
    if missing:
        raise ValueError(f"Missing files: {sorted(missing)}")
    print(f"All {len(expected)} tracked files match {archive.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--copy-to", type=Path, help="New directory for validated source files")
    args = parser.parse_args()
    verify(args.folder, args.copy_to)
