"""Transcribe the fixed cases offline. Publish edit counts without transcript text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np
import torch

from .asr_assets import FILES, LIBRI_SHA, MODEL_ID, REVISION, verify_model
from .asr_cases import (
    CONDITIONS,
    ID,
    MODEL_SHA,
    PER_READER,
    RATE,
    READERS,
    SYSTEMS,
    save_json,
)
from .metrics import db_ratio
from .prepare import checksum

GROUP = len(CONDITIONS) * len(SYSTEMS)
META = ("id", "reader", "pair", "partner", "slot", "length", "background_offset")
FIELDS = (
    "id",
    "condition",
    "system",
    "words",
    "chars",
    "word_sub",
    "word_del",
    "word_ins",
    "char_sub",
    "char_del",
    "char_ins",
    "unknown",
    "si_sdr",
)


def edits(reference, hypothesis):
    """Return substitution, deletion and insertion counts, in tie-break order."""
    previous = [(i, 0, 0, i) for i in range(len(hypothesis) + 1)]
    for i, x in enumerate(reference, 1):
        row = [(i, 0, i, 0)]
        for j, y in enumerate(hypothesis, 1):
            diag, delete, insert = previous[j - 1], previous[j], row[-1]
            if x == y:
                cell = diag
            elif diag[0] <= min(delete[0], insert[0]):
                cost, s, d, a = diag
                cell = (cost + 1, s + 1, d, a)
            elif delete[0] <= insert[0]:
                cost, s, d, a = delete
                cell = (cost + 1, s, d + 1, a)
            else:
                cost, s, d, a = insert
                cell = (cost + 1, s, d, a + 1)
            row.append(cell)
        previous = row
    return previous[-1][1:]


def decode(tokens, labels):
    """CTC merges repeats *before* removing blanks, so E blank E gives EE."""
    result = []
    for token, _ in itertools.groupby(tokens):
        label = labels[token]
        if label == "<pad>":
            continue
        if label == "|":
            result.append(" ")
        elif len(label) == 1:
            result.append(label)
        else:
            result.append("?")
    return " ".join("".join(result).split())


def errors(text, hyp):
    truth, output = text.split(), hyp.split()
    words = edits(truth, output)
    chars = edits("".join(truth), "".join(output))
    return dict(
        words=len(truth),
        chars=len("".join(truth)),
        word_sub=words[0],
        word_del=words[1],
        word_ins=words[2],
        char_sub=chars[0],
        char_del=chars[1],
        char_ins=chars[2],
        unknown=hyp.count("?"),
    )


def si_sdr(target, audio):
    s = np.asarray(target, dtype=np.float64)
    y = np.asarray(audio, dtype=np.float64)
    s = s - s.mean()
    y = y - y.mean()
    projection = s * (np.sum(y * s) / np.sum(s * s))
    return db_ratio(projection, y - projection)


class Recognizer:
    """No code or model lookup outside the two pinned local assets."""

    def __init__(self, directory, device):
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        verify_model(directory)
        vocab = json.loads((directory / "vocab.json").read_text(encoding="utf8"))
        self.labels = {v: k for k, v in vocab.items()}
        self.device = device
        self.extract = Wav2Vec2FeatureExtractor.from_pretrained(
            directory, local_files_only=True
        )
        # The original checkpoint does not carry the training-only mask vector.
        # Disable SpecAugment at construction to require a strict match of all keys.
        model, info = Wav2Vec2ForCTC.from_pretrained(
            directory,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
            attn_implementation="eager",
            apply_spec_augment=False,
            mask_time_prob=0.0,
            mask_feature_prob=0.0,
            dtype=torch.float32,
        )
        if any(info.values()) or model.config.pad_token_id != vocab["<pad>"]:
            raise ValueError(f"Incompatible ASR model {info}")
        self.model = model.eval().to(device)

    @torch.inference_mode()
    def transcribe(self, x):
        if x.dtype != np.float32 or x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Expected finite equal-length float32 utterances")
        batch = self.extract(list(x), sampling_rate=RATE, return_tensors="pt", padding=False)
        if set(batch.keys()) != {"input_values"} or batch.input_values.shape != x.shape:
            raise ValueError("Unexpected ASR padding or normalization")
        logits = self.model(batch.input_values.to(self.device)).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite CTC logits")
        return [decode(ids, self.labels) for ids in logits.argmax(-1).tolist()]


def load_case(cache, meta):
    key = meta["id"]
    if not ID.fullmatch(key):
        raise ValueError("Invalid case id")
    path = cache / f"{key}.npz"
    if checksum(path, "sha256") != meta["file_sha256"]:
        raise ValueError(f"Unverified front-end cache for {key}")
    with np.load(path, allow_pickle=False) as source:
        reference = source["reference"].item()
        audio = source["waveforms"]
    if not re.fullmatch(r"[A-Z' ]+", reference):
        raise ValueError(f"Unexpected reference for {key}")
    if (
        audio.shape != (len(CONDITIONS), len(SYSTEMS), meta["length"])
        or audio.dtype != np.float32
    ):
        raise ValueError(f"Incorrect waveform dimensions for {key}")
    clean = audio[0, 0].astype(float)
    if abs(np.mean(clean**2) ** 0.5 - 0.05) > 1e-7:
        raise ValueError(f"Wrong reference level for {key}")
    for condition, matrix, digest in zip(CONDITIONS, audio, meta["inputs"], strict=True):
        if hashlib.sha256(matrix[0].tobytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input for {key}/{condition}")
        if condition != "clean":
            snr = db_ratio(clean, clean - matrix[0])
            if abs(snr - int(condition.split("-")[1])) > 1e-4:
                raise ValueError(f"Wrong SNR for {key}/{condition}")
    return reference, audio


def score_case(recognizer, meta, reference, audio):
    rows = []
    target = audio[0, 0]
    for condition, batch in zip(CONDITIONS, audio, strict=True):
        # All three systems see the same word sequence. No length padding
        # can change convolutional group normalization between systems.
        texts = recognizer.transcribe(batch)
        for system, hyp, x in zip(SYSTEMS, texts, batch, strict=True):
            rows.append(
                dict(
                    id=meta["id"],
                    condition=condition,
                    system=system,
                    **errors(reference, hyp),
                    si_sdr="" if condition == "clean" else si_sdr(target, x),
                )
            )
    return rows


def read_index(cache):
    index = json.loads((cache / "index.json").read_text(encoding="utf8"))
    config = index["config"]
    cases = index["cases"]
    if (
        config["corpus_sha256"] != LIBRI_SHA
        or config["model_sha256"] != MODEL_SHA
        or tuple(config["conditions"]) != CONDITIONS
        or tuple(config["systems"]) != SYSTEMS
        or len(cases) != READERS * PER_READER
        or len({r["id"] for r in cases}) != len(cases)
    ):
        raise ValueError("Incomplete or incompatible ASR cache")
    return index


def write(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf8") as out:
        table = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    temp.replace(path)


def recorded(path, cases):
    with path.open(newline="", encoding="utf8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected ASR columns")
        rows = list(reader)
    if len(rows) % GROUP or len(rows) > len(cases) * GROUP:
        raise ValueError("Incomplete utterance or excess rows")
    for i, r in enumerate(rows):
        key = cases[i // GROUP]["id"]
        cond = CONDITIONS[(i % GROUP) // len(SYSTEMS)]
        system = SYSTEMS[i % len(SYSTEMS)]
        if (r["id"], r["condition"], r["system"]) != (key, cond, system):
            raise ValueError(f"Wrong ASR pair near row {i}")
    return rows


def main(args):
    import transformers

    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    index = read_index(args.cache)
    recognizer = Recognizer(args.recognizer, args.device)
    cases = index["cases"]
    run = dict(
        front_ends=index["config"],
        recognizer=dict(
            id=MODEL_ID,
            revision=REVISION,
            files=FILES,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            device=args.device,
            hardware=torch.cuda.get_device_name(args.device)
            if args.device.startswith("cuda")
            else "cpu",
            dtype="float32",
            tf32=False,
            attention="eager",
            batch=len(SYSTEMS),
        ),
        evaluator_sha256=checksum(Path(__file__), "sha256"),
        cases=[{k: r[k] for k in (*META, "inputs")} for r in cases],
    )
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    scores = root / "edits.csv"
    if manifest.exists() or scores.exists():
        if not args.resume or json.loads(manifest.read_text(encoding="utf8")) != run:
            raise ValueError("Use a fresh output or resume an identical run with --resume")
    else:
        save_json(manifest, run)
    rows = recorded(scores, cases) if scores.exists() else []
    start = len(rows) // GROUP
    for i, meta in enumerate(cases[start:], start):
        text, audio = load_case(args.cache, meta)
        rows.extend(score_case(recognizer, meta, text, audio))
        if (i + 1) % 10 == 0:
            write(scores, rows)
            print(
                f"{i + 1}/{len(cases)} utterances, {len(rows)} independent decodes", flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("recognizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
