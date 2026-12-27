"""Build and verify a self-contained, single-platform HopMask CLI archive."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import stat
import struct
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path

from .bundle_data import embedded
from .native_io import check

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/index.html"
VERSION = "0.1.0"
WEIGHTS = {
    "complex": ROOT / "src/hopmask/hopmask.hm",
    "phase": ROOT / "study/controls/phase-173.hm",
    "magnitude": ROOT / "study/controls/magnitude-173.hm",
}


def target(binary):
    """Read the target from the executable, so a cross build cannot be mislabeled."""
    if binary.startswith(b"MZ"):
        pos = struct.unpack_from("<I", binary, 60)[0]
        if binary[pos : pos + 4] != b"PE\0\0":
            raise ValueError("Expected a PE executable")
        machine = struct.unpack_from("<H", binary, pos + 4)[0]
        return "windows-" + {0x8664: "x86_64", 0xAA64: "arm64"}[machine]
    if binary.startswith(b"\x7fELF\x02\x01"):
        return "linux-" + {62: "x86_64", 183: "arm64"}[struct.unpack_from("<H", binary, 18)[0]]
    if binary.startswith(b"\xcf\xfa\xed\xfe"):
        return (
            "macos-"
            + {0x1000007: "x86_64", 0x100000C: "arm64"}[struct.unpack_from("<I", binary, 4)[0]]
        )
    raise ValueError("Unrecognized executable")


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def wav_channel(interleaved, channel):
    if channel not in {0, 1} or len(interleaved) % 4 or not interleaved:
        raise ValueError("Expected an interleaved PCM16 pair")
    pcm = bytearray(len(interleaved) // 2)
    pcm[0::2] = interleaved[channel * 2 :: 4]
    pcm[1::2] = interleaved[channel * 2 + 1 :: 4]
    target = io.BytesIO()
    with wave.open(target, "wb") as out:
        out.setparams((1, 2, 16000, len(pcm) // 2, "NONE", "not compressed"))
        out.writeframes(pcm)
    return target.getvalue()


def members(binary, page):
    system = target(binary)
    command = "hopmask-native.exe" if system.startswith("windows-") else "hopmask-native"
    names = {"complex": "hopmask.hm", "phase": "phase.hm", "magnitude": "magnitude.hm"}
    data = embedded(page)
    sample = data["examples"][0]
    pair = base64.b64decode(sample["pcm"], validate=True)
    content = {command: binary}
    for family, path in WEIGHTS.items():
        weights = path.read_bytes()
        if base64.b64decode(data["models"][family]["weights"], validate=True) != weights:
            raise ValueError(f"Offline and native weights differ for {family}")
        content[names[family]] = weights
    for name in ("LICENSE", "NOTICE.md", "rust/USAGE.md"):
        text = (ROOT / name).read_text(encoding="utf8")
        content[Path(name).name] = text.replace("@RECORDING@", sample["id"]).encode("utf8")
    content["sample-noisy.wav"] = wav_channel(pair, 0)
    content["sample-clean.wav"] = wav_channel(pair, 1)
    content["SHA256SUMS"] = "".join(
        f"{checksum(content[k])}  {k}\n" for k in sorted(content)
    ).encode("ascii")
    return command, content


def filename(binary):
    return f"hopmask-{VERSION}-{target(binary)}.zip"


def mode(name):
    return stat.S_IFREG | (0o755 if name.startswith("hopmask-native") else 0o644)


def verify(path, page=PAGE):
    """Inspect only. Never execute or extract a downloaded binary."""
    with zipfile.ZipFile(path) as file:
        names = file.namelist()
        if len(names) != 10 or any(i.file_size > 5 << 20 for i in file.infolist()):
            raise ValueError("Unexpected archive dimensions")
        binaries = [n for n in names if n in {"hopmask-native", "hopmask-native.exe"}]
        if len(binaries) != 1:
            raise ValueError("Expected one native program")
        blob = file.read(binaries[0])
        _, expected = members(blob, page)
        if names != sorted(expected) or filename(blob) != path.name:
            raise ValueError("Archive file list or platform mismatch")
        for entry in file.infolist():
            if (entry.external_attr >> 16) != mode(entry.filename):
                raise ValueError(f"Incorrect permissions for {entry.filename}")
            if file.read(entry) != expected[entry.filename]:
                raise ValueError(f"Incorrect content for {entry.filename}")
    print(checksum(path.read_bytes()), path.name)


def package(exe, out, page=PAGE):
    binary = exe.read_bytes()
    command, files = members(binary, page)
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename(binary)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        archive = root / path.name
        with zipfile.ZipFile(archive, "x") as z:
            for name, blob in sorted(files.items()):
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = mode(name) << 16
                z.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        verify(archive, page)
        with zipfile.ZipFile(archive) as z:
            for name in files:
                (root / name).write_bytes(z.read(name))
        candidate = root / command
        candidate.chmod(0o755)
        check(candidate, root / "hopmask.hm")
        with wave.open(str(root / "sample-noisy.wav"), "rb") as w:
            n = w.getnframes()
        for i, weights in enumerate(("hopmask.hm", "phase.hm", "magnitude.hm")):
            output = f"enhanced-{i}.wav"
            subprocess.run(
                [candidate, weights, "sample-noisy.wav", output],
                cwd=root,
                check=True,
                timeout=15,
            )
            with wave.open(str(root / output), "rb") as w:
                if w.getparams()[:4] != (1, 2, 16000, n):
                    raise ValueError("Sample duration or format changed")
        with path.open("xb") as target_file:
            target_file.write(archive.read_bytes())
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, help="Local executable, or ZIP for --verify")
    p.add_argument("--page", type=Path, default=PAGE)
    p.add_argument("--out", type=Path, default=Path("dist"))
    p.add_argument(
        "--verify",
        action="store_true",
        help="Inspect an archive without running the executable",
    )
    args = p.parse_args()
    if args.verify:
        verify(args.file, args.page)
    else:
        package(args.file, args.out, args.page)
