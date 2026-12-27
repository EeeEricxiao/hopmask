"""Build an external comparison library from Xiph's exact release tarball.

This optional build never runs a package-supplied script, fetches dependencies
or installs system-wide files. The resulting library belongs outside the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

URL = "https://github.com/xiph/rnnoise/releases/download/v0.2/rnnoise-0.2.tar.gz"
SHA256 = "90fce4b00b9ff24c08dbfe31b82ffd43bae383d85c5535676d28b0a2b11c0d37"
SOURCES = (
    "denoise",
    "rnn",
    "pitch",
    "kiss_fft",
    "celt_lpc",
    "nnet",
    "nnet_default",
    "parse_lpcnet_weights",
    "rnnoise_data",
    "rnnoise_tables",
)
LIBRARY = (
    "rnnoise.dll"
    if os.name == "nt"
    else ("librnnoise.dylib" if sys.platform == "darwin" else "librnnoise.so")
)
DEMO = "rnnoise_demo.exe" if os.name == "nt" else "rnnoise_demo"
EXAMPLE = "examples/rnnoise_demo.c"


def unpack(archive, temp):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Use the published rnnoise-0.2.tar.gz from {URL}")
    with tarfile.open(archive, "r:gz") as source:
        (temp / "examples").mkdir()
        with (
            source.extractfile(f"rnnoise-0.2/{EXAMPLE}") as data,
            (temp / EXAMPLE).open("xb") as out,
        ):
            shutil.copyfileobj(data, out)
        for entry in source:
            path = PurePosixPath(entry.name)
            if (
                not entry.isfile()
                or path.parent.as_posix()
                not in {"rnnoise-0.2/src", "rnnoise-0.2/include", "rnnoise-0.2/src/x86"}
                or not (path.suffix == ".h" or path.name in {f"{n}.c" for n in SOURCES})
            ):
                continue
            file = temp.joinpath(*path.parts[1:])
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as out, source.extractfile(entry) as data:
                shutil.copyfileobj(data, out)


def build(archive: Path, output: Path, compiler: str):
    output.mkdir(parents=True, exist_ok=True)
    lib = output / LIBRARY
    for filename in (LIBRARY, DEMO):
        if (output / filename).exists():
            raise FileExistsError(output / filename)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp)
        unpack(archive, root)
        sources = [f"src/{s}.c" for s in SOURCES]
        if Path(compiler).stem.lower() == "cl":
            flags = [
                "/nologo",
                "/std:c11",
                "/O2",
                "/fp:precise",
                "/DRNNOISE_BUILD",
                "/DWIN32",
                "/DOPUS_X86_MAY_HAVE_SSE",
                "/DOPUS_X86_MAY_HAVE_SSE2",
                "/Iinclude",
                "/Isrc",
            ]
            command = [compiler, *flags, "/LD", "/DDLL_EXPORT", *sources, f"/Fe:{LIBRARY}"]
            example = [compiler, *flags, *sources, EXAMPLE, f"/Fe:{DEMO}"]
        else:
            flags = [
                "-std=c99",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-DRNNOISE_BUILD",
                "-Iinclude",
                "-Isrc",
            ]
            example = [compiler, *flags, *sources, EXAMPLE, "-lm", "-o", DEMO]
            if os.name == "nt":
                flags += ["-DDLL_EXPORT", "-shared"]
            else:
                flags += ["-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
            command = [compiler, *flags, *sources, "-lm", "-o", LIBRARY]
        subprocess.run(command, cwd=root, check=True)
        subprocess.run(example, cwd=root, check=True)
        for filename in (LIBRARY, DEMO):
            with (root / filename).open("rb") as data, (output / filename).open("xb") as out:
                shutil.copyfileobj(data, out)
    return lib


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help=URL)
    p.add_argument("output", type=Path)
    p.add_argument("--cc", default="cl" if os.name == "nt" else "cc", help="cl, clang or gcc")
    args = p.parse_args()
    print(build(args.archive, args.output, args.cc))
