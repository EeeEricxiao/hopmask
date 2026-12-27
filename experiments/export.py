"""Export a validation-selected checkpoint to the native and browser weight format."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from hopmask import HopMask
from hopmask.weights import dumps, loads


def export(source: Path, output: Path):
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = HopMask(config["architecture"]).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    blob = dumps(model)
    restored = loads(blob)
    for name, v in restored.state_dict().items():
        if not torch.equal(model.state_dict()[name], v):
            raise ValueError(f"Parameter changed when serialized: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(blob)
    print(
        config["architecture"],
        config["seed"],
        checkpoint["step"],
        len(blob),
        hashlib.sha256(blob).hexdigest(),
        output.name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
