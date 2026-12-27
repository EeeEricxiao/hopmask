"""Enhance a mono 16 kHz PCM16 WAV file and preserve its exact sample count."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

from .filterbank import HOP, RATE
from .stream import Stream
from .weights import load_model


def convert(source: Path, destination: Path, stream: Stream) -> tuple[int, int]:
    """Validate and transform first, then create a new destination exclusively."""
    if destination.exists():
        raise FileExistsError(f"Output exists: {destination}")
    with (
        wave.open(str(source), "rb") as src,
        tempfile.SpooledTemporaryFile(max_size=8 << 20) as tmp,
    ):
        fmt = (src.getnchannels(), src.getframerate(), src.getsampwidth(), src.getcomptype())
        if fmt != (1, RATE, 2, "NONE") or not src.getnframes():
            raise ValueError("Expected a non-empty mono, 16 kHz PCM16 WAV")
        frames = src.getnframes()
        stream.reset()
        with wave.open(tmp, "wb") as dest:
            dest.setparams((1, 2, RATE, frames, "NONE", "not compressed"))

            def write(audio):
                pcm = torch.round(audio * 32768)
                count = int(((pcm < -32768) | (pcm > 32767)).sum())
                data = pcm.clamp(-32768, 32767).to(torch.int16).cpu().numpy()
                dest.writeframesraw(data.astype("<i2", copy=False).tobytes())
                return count

            clipped = 0
            for offset in range(0, frames, HOP * stream.chunk_hops):
                n = min(frames - offset, HOP * stream.chunk_hops)
                data = src.readframes(n)
                if len(data) != 2 * n:
                    raise ValueError("Truncated WAV input")
                x = np.frombuffer(data, dtype="<i2").astype(np.float32) * (1 / 32768)
                audio = torch.from_numpy(x).to(stream.model.bank.analysis.device)
                clipped += write(stream.push(audio))
            clipped += write(stream.finish())
            if dest.tell() != frames:
                raise RuntimeError("Internal error. Audio length changed.")
        tmp.seek(0)
        with destination.open("xb") as sink:
            shutil.copyfileobj(tmp, sink)
    return frames, clipped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument(
        "output", type=Path, help="New WAV file. Existing paths are never overwritten."
    )
    p.add_argument("--model", type=Path, help="Alternative .hm weights")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1, help="PyTorch intra-op threads")
    p.add_argument("--chunk-hops", type=int, default=192)
    args = p.parse_args(argv)
    if not 1 <= args.threads <= 256 or not 1 <= args.chunk_hops <= 4096:
        p.error("Use 1–256 threads and 1–4096 hops")
    try:
        torch.set_num_threads(args.threads)
        net = load_model(args.model, device=args.device)
        stream = Stream(net, chunk_hops=args.chunk_hops)
        n, clipped = convert(args.input, args.output, stream)
    except (OSError, RuntimeError, ValueError, wave.Error, EOFError) as exc:
        p.error(str(exc) or "Unreadable WAV file")
    print(f"{n} samples at {RATE} Hz, {clipped} clipped")


if __name__ == "__main__":
    main()
