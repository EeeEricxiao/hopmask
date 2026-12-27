"""Build the offline lab, embedding only local assets into a single HTML file."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

from hopmask.weights import loads

from .asr_view import packed_asr
from .bundle_data import embedded
from .examples import ROOT, examples

WEB = ROOT / "web"
MODELS = {
    "complex": ROOT / "src/hopmask/hopmask.hm",
    "phase": ROOT / "study/controls/phase-173.hm",
    "magnitude": ROOT / "study/controls/magnitude-173.hm",
}


def encode(blob):
    return base64.b64encode(blob).decode("ascii")


def bundle(*names):
    # All imports are local named ESM imports, sources listed in dependency order.
    scripts = []
    for name in names:
        source = (WEB / f"{name}.mjs").read_text(encoding="utf8")
        source = re.sub(
            r"""(?m)^import\s*\{[^}]*\}\s*from\s*["']\./[^"']+["'];\s*""", "", source
        )
        source = re.sub(r"(?m)^export (?=(?:class|const|function) )", "", source)
        if re.search(r"(?m)^(?:import|export) ", source) or "</script" in source.lower():
            raise ValueError(f"Unsupported bundle content in {name}")
        scripts.append(source.strip())
    combined = '"use strict";\n(() => {\n' + "\n\n".join(scripts) + "\n})();\n"
    subprocess.run(["node", "--check"], input=combined.encode("utf8"), check=True)
    return combined


def assets(
    wasm: Path | bytes, models: dict, clips: list, report: dict | None, asr=None, reference=None
):
    values = {}
    for name, path in models.items():
        data = path.read_bytes()
        net = loads(data)
        if net.architecture != name:
            raise ValueError(f"Wrong architecture for {name}")
        values[name] = dict(
            weights=encode(data), parameters=sum(p.numel() for p in net.parameters())
        )
    module = wasm if isinstance(wasm, bytes) else wasm.read_bytes()
    return dict(
        wasm=encode(module),
        models=values,
        examples=clips,
        study=report,
        asr=asr,
        reference=reference,
    )


def page(data):
    source = (WEB / "template.html").read_text(encoding="utf8")
    license_text = (ROOT / "LICENSE").read_text(encoding="utf8")
    if "--" in license_text:
        raise ValueError("Expected a license safe to include in an HTML comment")
    replacements = {
        "__LICENSE__": license_text.strip(),
        "/*__CSS__*/": (WEB / "style.css").read_text(encoding="utf8"),
        "/*__APP__*/": bundle(
            "engine",
            "pcm",
            "spectrum",
            "icons",
            "copy",
            "render",
            "player",
            "live",
            "trace",
            "inspect",
            "readers",
            "app",
        ),
        "__WORKER__": bundle("engine", "wave", "spectrum", "worker"),
        "__WORKLET__": bundle("engine", "live-dsp", "worklet"),
        "__ASSETS__": json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    }
    for key, content in replacements.items():
        if source.count(key) != 1:
            raise ValueError(f"Expected exactly one {key} slot")
        source = source.replace(key, content)
    return source.encode("utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wasm", type=Path)
    p.add_argument(
        "--cache", type=Path, help="Regenerate the listening examples from the verified corpus"
    )
    p.add_argument("--output", type=Path, default=ROOT / "docs/index.html")
    p.add_argument("--check", action="store_true", help="Compare with the committed HTML")
    args = p.parse_args()
    if args.cache:
        clips = examples(args.cache)
    else:
        clips = embedded(ROOT / "docs/index.html")["examples"]
    for name, path in MODELS.items():
        trace = json.loads((ROOT / f"study/runs/{name}-173.json").read_text(encoding="utf8"))
        if trace["model_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Weight digest mismatch for {name}")
    report = json.loads((ROOT / "study/summary.json").read_text(encoding="utf8"))
    reference = json.loads((ROOT / "study/reference/summary.json").read_text(encoding="utf8"))
    output = page(
        assets(args.wasm, MODELS, clips, report, packed_asr(ROOT / "study/asr"), reference)
    )
    if args.check:
        if args.output.read_bytes() != output:
            raise ValueError(
                "Bundle differs. Check the Rust target, flags and toolchain version."
            )
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_bytes(output)
    print(len(output), hashlib.sha256(output).hexdigest())


if __name__ == "__main__":
    main()
