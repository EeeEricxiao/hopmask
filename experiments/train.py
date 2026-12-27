"""Train from paired recordings. The official test split is never opened here."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from hopmask import HOP, HopMask

from .data import Corpus, Crops
from .objective import Objective, ratios


def schedule(step: int, steps: int, warmup: int):
    if step <= warmup:
        return step / warmup
    t = (step - warmup) / (steps - warmup)
    return 0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * t))


@torch.no_grad()
def update_ema(ema: HopMask, net: HopMask, step: int):
    weight = max(0.007, 2 / (step + 1))
    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), weight)


@torch.inference_mode()
def validate(net: HopMask, valid: Corpus, batch_size: int, device: str):
    if valid.split != "valid":
        raise ValueError("Use the validation set for checkpoint selection")
    values = []
    for _, audio, sizes in valid.batches(range(len(valid)), batch_size, device):
        noisy, clean = audio.unbind(-1)
        enhanced = net.enhance(noisy)
        si, snr = ratios(enhanced, clean, sizes)
        base, _ = ratios(noisy, clean, sizes)
        values.append(torch.stack([si, snr, si - base], dim=1))
    average = torch.cat(values).double().mean(0).tolist()
    return dict(zip(("si_sdr", "snr", "si_sdri"), average, strict=True))


def save(path: Path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def emit(path: Path, record):
    line = json.dumps(record, allow_nan=False, sort_keys=True)
    print(line, flush=True)
    with path.open("a", encoding="utf8") as out:
        out.write(line + "\n")


def restore_log(path: Path, done: int):
    """Roll back to a complete validation boundary, ignoring a torn tail."""
    rows = []
    with path.open(encoding="utf8") as f:
        for line in f:
            rows.append(line)
            if json.loads(line)["step"] == done:
                break
        else:
            raise ValueError("Training log does not contain the checkpoint step")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(rows).rstrip() + "\n", encoding="utf8")
    os.replace(tmp, path)


def config(args, train, valid, net):
    settings = {k: v for k, v in vars(args).items() if k not in {"cache", "output", "resume"}}
    return dict(
        **settings,
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        train_sha256=train.digest,
        valid_sha256=valid.digest,
        parameters=sum(p.numel() for p in net.parameters()),
    )


def run(args):
    if not 0 < args.warmup < args.steps or min(args.batch, args.interval, args.report) < 1:
        raise ValueError(
            "Need positive intervals, batch size and warm-up shorter than training"
        )
    if args.hops < 20 or args.lr <= 0 or not math.isfinite(args.lr):
        raise ValueError("Need at least 20 hops and a positive finite learning rate")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    spec = out / "config.json"
    log = out / "metrics.jsonl"
    last = out / "latest.pt"
    if not args.resume and any(p.exists() for p in (spec, log, last, out / "best.pt")):
        raise FileExistsError("Use an empty run directory or --resume")
    torch.manual_seed(args.seed)
    cuda = torch.device(args.device).type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # Keep the original single-precision training and selection protocol.
    # Portable inference promotes FFT accumulation only.
    net = HopMask(args.architecture, precise_fft=False).to(args.device)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    train = Corpus(args.cache, "train")
    valid = Corpus(args.cache, "valid")
    settings = config(args, train, valid, net)
    print(json.dumps(settings, sort_keys=True), flush=True)
    crop = Crops(train, args.hops * HOP, args.device, args.seed + 1)
    objective = Objective().to(args.device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98), fused=cuda
    )
    best = -math.inf
    best_snapshot = None
    done = 0
    if args.resume:
        if json.loads(spec.read_text(encoding="utf8")) != settings:
            raise ValueError("Cannot resume a run with different settings or data")
        previous = torch.load(last, weights_only=True, map_location="cpu")
        net.load_state_dict(previous["model"])
        ema.load_state_dict(previous["ema"])
        optimizer.load_state_dict(previous["optimizer"])
        crop.generator.set_state(previous["sampler"])
        done, best = previous["step"], previous["best"]
        restore_log(log, done)
        best_snapshot = previous.get("best_snapshot")
        if best_snapshot is None:
            old = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
            best_snapshot = {k: old[k] for k in ("model", "step", "score")}
        if best_snapshot["step"] > done or best_snapshot["score"] != best:
            raise ValueError("Inconsistent checkpoint selection")
        save(out / "best.pt", dict(**best_snapshot, config=settings))
    else:
        spec.write_text(json.dumps(settings, sort_keys=True, indent=2) + "\n", encoding="utf8")

    stats = torch.zeros(2, device=args.device)
    tick = time.perf_counter()
    n = 0
    for step in range(done + 1, args.steps + 1):
        noisy, clean = crop(args.batch)
        lr = args.lr * schedule(step, args.steps, args.warmup)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        enhanced = net(noisy)
        loss = objective(enhanced, clean)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimizer.step()
        update_ema(ema, net, step)
        stats += torch.stack((loss.detach(), norm))
        n += 1
        check = step % args.interval == 0 or step == args.steps
        if step % args.report and not check and step != 1:
            continue
        loss_mean, norm_mean = (stats / n).tolist()
        if not math.isfinite(loss_mean + norm_mean):
            raise RuntimeError(f"Non-finite loss or gradients at step {step}")
        row = dict(
            step=step,
            loss=loss_mean,
            grad_norm=norm_mean,
            lr=lr,
            ms_per_step=round((time.perf_counter() - tick) * 1000 / n, 3),
        )
        if check:
            row.update(validate(ema, valid, min(16, args.batch), args.device))
            score = 0.5 * (row["si_sdr"] + row["snr"])
            row["selected"] = score > best
            if score > best:
                best = score
                # A distinct CPU copy survives a later interruption between
                # writing a new best.pt and committing the next latest.pt.
                best_snapshot = dict(
                    model={k: v.to("cpu", copy=True) for k, v in ema.state_dict().items()},
                    step=step,
                    score=score,
                )
                save(out / "best.pt", dict(**best_snapshot, config=settings))
        emit(log, row)
        if check:
            save(
                last,
                dict(
                    model=net.state_dict(),
                    ema=ema.state_dict(),
                    best=best,
                    best_snapshot=best_snapshot,
                    step=step,
                    optimizer=optimizer.state_dict(),
                    sampler=crop.generator.get_state(),
                ),
            )
        n = 0
        stats.zero_()
        tick = time.perf_counter()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--architecture", choices=["complex", "phase", "magnitude"], default="complex"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--warmup", type=int, default=750)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--hops", type=int, default=192)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--interval", type=int, default=1500, help="Validate every N updates")
    p.add_argument("--report", type=int, default=250)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
