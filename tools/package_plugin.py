"""Test a local CLAP build after unpacking, or verify an archive without loading code."""

from __future__ import annotations

import argparse
import json
import plistlib
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .package_native import ROOT, VERSION, WEIGHTS, checksum, target

PLUGIN = ROOT / "plugin"
NAME = "HopMask.clap"
MAC_BIN = NAME + "/Contents/MacOS/HopMask"
BUNDLE_ID = "io.github.eeeericxiao.hopmask"


def plist():
    return plistlib.dumps(
        {
            "CFBundleDevelopmentRegion": "en",
            "CFBundleExecutable": "HopMask",
            "CFBundleIdentifier": BUNDLE_ID,
            "CFBundleInfoDictionaryVersion": "6.0",
            "CFBundleName": "HopMask",
            "CFBundlePackageType": "BNDL",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
        }
    )


def members(binary):
    system = target(binary)
    mac = system.startswith("macos-")
    executable = MAC_BIN if mac else NAME
    if binary.count(WEIGHTS["complex"].read_bytes()) != 1:
        raise ValueError("Missing or duplicated primary weights in plugin")
    files = {executable: binary}
    if mac:
        files[NAME + "/Contents/Info.plist"] = plist()
    for name in (
        "LICENSE",
        "NOTICE.md",
        "plugin/README.md",
        "plugin/licenses/CLAP.txt",
        "plugin/licenses/clap-sys.txt",
    ):
        key = name.removeprefix("plugin/")
        files[key] = (ROOT / name).read_text(encoding="utf8").encode("utf8")
    files["SHA256SUMS"] = "".join(f"{checksum(files[k])}  {k}\n" for k in sorted(files)).encode(
        "ascii"
    )
    return f"hopmask-{VERSION}-clap-{system}.zip", executable, files


def mode(name):
    return stat.S_IFREG | (0o755 if name in {NAME, MAC_BIN} else 0o644)


def verify(path):
    """Compare names, file modes, notices, weights, platform and checksums."""
    with zipfile.ZipFile(path) as archive:
        items = archive.infolist()
        if len(items) not in (7, 8) or any(entry.file_size > 8 << 20 for entry in items):
            raise ValueError("Unexpected CLAP package dimensions")
        programs = [entry for entry in items if entry.filename in {NAME, MAC_BIN}]
        if len(programs) != 1:
            raise ValueError("Expected one audio effect")
        filename, _, expected = members(archive.read(programs[0]))
        if path.name != filename or archive.namelist() != sorted(expected):
            raise ValueError("CLAP platform or contents mismatch")
        for item in items:
            name = item.filename
            if (item.external_attr >> 16) != mode(name) or archive.read(item) != expected[name]:
                raise ValueError(f"Bad content or permissions for {name}")
    print(checksum(path.read_bytes()), path.name, flush=True)


def validate(tool, bundle):
    result = subprocess.run(
        [tool.resolve(), "validate", "--json", "--jobs", "2", bundle.resolve()],
        capture_output=True,
        timeout=180,
    )
    if not result.stdout:
        raise RuntimeError(result.stderr.decode(errors="replace")[:2000])
    rows = json.loads(result.stdout)["results"]
    passed = 0
    for row in rows:
        status = row["status"]["code"]
        if status == "success":
            passed += 1
        elif status != "skipped":
            print(row, flush=True)
    print(f"CLAP validator: {passed} passed out of {len(rows)} including skips")
    if result.returncode or passed < 20 or any(r["status"]["code"] == "failed" for r in rows):
        raise ValueError("CLAP validation failed")


def package(args):
    filename, executable, files = members(args.file.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        zipped = root / filename
        with zipfile.ZipFile(zipped, "x") as archive:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = mode(name) << 16
                archive.writestr(
                    info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )
        verify(zipped)
        with zipfile.ZipFile(zipped) as archive:
            for name in files:
                dst = root / name
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(archive.read(name))
        effect = root / executable
        effect.chmod(0o755)
        subprocess.run([args.host.resolve(), effect], check=True, timeout=60)
        if args.native:
            from .check_plugin import main

            main(
                argparse.Namespace(
                    host=args.host, plugin=effect, native=args.native, valid=None, csv=None
                )
            )
        if args.validator:
            validate(args.validator, root / NAME)
        with (args.out / filename).open("xb") as f:
            f.write(zipped.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, help="Local cdylib or an existing ZIP with --verify")
    p.add_argument(
        "--verify", action="store_true", help="Inspect ZIP contents without loading the plugin"
    )
    p.add_argument("--host", type=Path, help="Compiled C host required for local builds")
    p.add_argument("--native", type=Path, help="Also compare audio with SciPy and this CLI")
    p.add_argument(
        "--validator", type=Path, help="Additionally run the external clap-validator"
    )
    p.add_argument("--out", type=Path, default=Path("dist"))
    args = p.parse_args()
    if args.verify:
        verify(args.file)
    elif not args.host:
        p.error("--host is required for packaging")
    else:
        package(args)
