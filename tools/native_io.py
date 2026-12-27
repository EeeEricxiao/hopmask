"""Test the compiled Rust executable via files and a back-pressured PCM pipe.

Only the Python standard library is required. The pipe producer waits for all
currently available samples before sending the next fragment, so buffering
until EOF or splitting a float incorrectly cannot silently pass.
"""

from __future__ import annotations

import argparse
import itertools
import math
import struct
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOP = 128
RATE = 16000


def exchange(proc, audio):
    output = bytearray()
    i = 0
    for n in itertools.cycle([1, 2, 509, 3, 509, 5, 639, 3840, 13, 7]):
        part = audio[i : i + n]
        if not part:
            break
        proc.stdin.write(part)
        proc.stdin.flush()
        i += len(part)
        available = max(0, i // (4 * HOP) - 1) * 4 * HOP
        if available > len(output):
            output.extend(proc.stdout.read(available - len(output)))
            if len(output) != available:
                raise EOFError("Pipe ended mid-hop")
    proc.stdin.close()
    output.extend(proc.stdout.read())
    return bytes(output)


def live_pipe(command, audio):
    with (
        ThreadPoolExecutor(max_workers=1) as driver,
        subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child,
    ):
        try:
            future = driver.submit(exchange, child, audio)
            result = future.result(timeout=15)
            if child.wait(timeout=5):
                raise ValueError("Pipe command failed")
            return result
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def invoke(args, pcm=b"", *, success=True):
    p = subprocess.run(args, input=pcm, capture_output=True, timeout=20)
    if (p.returncode == 0) != success:
        raise AssertionError(f"Unexpected exit {p.returncode} {p.stderr[:200]!r}")
    return p.stdout


def check(exe, weights):
    command = [exe.resolve(), weights.resolve()]
    raw = [*command, "--raw"]
    n = HOP * 53 + 17
    samples = [
        int(10000 * math.sin(2 * math.pi * i * (300 + 0.09 * i) / RATE)) for i in range(n)
    ]
    source = struct.pack(f"<{n}f", *(v / 32768 for v in samples))
    full = invoke(raw, source)
    assert len(full) == len(source)
    assert live_pipe(raw, source) == full
    assert invoke(raw) == b""
    for invalid in (
        source[:-1],
        b"x",
        struct.pack("<f", math.nan),
        struct.pack("<f", math.inf),
        struct.pack("<f", 17),
    ):
        invoke(raw, invalid, success=False)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "input WAV.wav"
        with wave.open(str(path), "wb") as src:
            src.setparams((1, 2, RATE, n, "NONE", "not compressed"))
            src.writeframes(struct.pack(f"<{n}h", *samples))
        output = root / "新录音.wav"
        invoke([*command, path, output])
        with wave.open(str(output), "rb") as enhanced:
            assert enhanced.getparams()[:4] == (1, 2, RATE, n)
            data = struct.unpack(f"<{n}h", enhanced.readframes(n))
        # Rust rounds halves away from zero. Compare against the raw floats.
        for value, (x,) in zip(data, struct.iter_unpack("<f", full), strict=True):
            y = math.copysign(math.floor(abs(x) * 32768 + 0.5), x)
            assert value == min(32767, max(-32768, y))
        output_bytes = output.read_bytes()
        invoke([*command, path, output], success=False)
        assert output.read_bytes() == output_bytes
        bad = root / "incomplete.wav"
        bad.write_bytes(path.read_bytes()[:-1])
        absent = root / "absent.wav"
        invoke([*command, bad, absent], success=False)
        assert not absent.exists()
        broken = root / "broken.hm"
        broken.write_bytes(weights.read_bytes()[:-4])
        invoke([exe, broken, path, absent], success=False)
        assert not absent.exists()
    print("Live pipe, empty input, raw sample framing, WAV parity and error handling passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    check(args.executable, args.weights)
