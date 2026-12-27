"""Render the study figures from the same machine-readable records used in the lab."""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path

from experiments.asr_cases import CONDITIONS
from experiments.collect import PRIMARY, SEEDS

INK = "#161c29"
GRID = "#dce0df"
MUTED = "#555e6c"
GREEN = "#007451"
ORANGE = "#ad4918"
PURPLE = "#6451b9"
FIT = {
    "complex": ("Three taps", GREEN, ""),
    "phase": ("Phase mask", PURPLE, "8 4"),
    "magnitude": ("Gain only", ORANGE, "3 4"),
}
WIDTH = 1080


class Chart:
    """A fixed, opaque canvas that also works in dark-mode READMEs."""

    def __init__(self, height, title, description):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'width="{WIDTH}" height="{height}" role="img" aria-labelledby="title desc" '
            'font-family="Inter,Segoe UI,Arial,sans-serif">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<rect width="100%" height="100%" rx="16" fill="#fafbf8"/>',
        ]
        self.text(35, 46, title, 26, weight=700)

    def text(self, x, y, s, size=16, *, anchor="start", color=INK, weight=400):
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def path(self, points, color=GRID, width=1, dash=""):
        shape = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<polyline points="{shape}" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round" fill="none"{pattern}/>'
        )

    def dot(self, x, y, color, r=5):
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" '
            'stroke="#fafbf8" stroke-width="2"/>'
        )

    def key(self, x, y, label, color, dash=""):
        self.path([(x, y - 5), (x + 28, y - 5)], color, 3, dash)
        self.text(x + 39, y, label, 16, weight=600)

    def render(self):
        return "\n".join([*self.parts, "</svg>", ""]).encode("utf8")


def training(traces):
    chart = Chart(
        603,
        "Which training update was kept?",
        "Each panel shows all 40 validation passes for one seed. The lower row expands the "
        "second half. Circles mark the selected maximum of the mean of SI-SDR and SNR.",
    )
    chart.text(35, 77, "Validation score in dB    /    Mean of SI-SDR and SNR", 17, color=MUTED)
    for i, (label, color, dash) in enumerate(FIT.values()):
        chart.key(560 + 163 * i, 45, label, color, dash)
    chart.dot(569, 72, INK, 5)
    chart.text(587, 77, "Selected checkpoint", 16, color=MUTED)
    chart.path([(35, 95), (WIDTH - 35, 95)])

    curves = {}
    for variant in FIT:
        for seed in SEEDS:
            trace = traces[f"{variant}-{seed}"]
            scores = {
                r["step"]: (r["si_sdr"] + r["snr"]) / 2
                for r in trace["history"]
                if "si_sdr" in r
            }
            if list(scores) != list(range(1500, 60001, 1500)) or any(
                not math.isfinite(v) for v in scores.values()
            ):
                raise ValueError("Expected all 40 validation passes in order")
            if trace["selected_step"] != max(scores, key=scores.get):
                raise ValueError("Incorrect validation selection")
            curves[variant, seed] = scores, trace["selected_step"]

    for start, top, step, ticks in [(0, 154, 0.5, 20000), (30000, 371, 0.1, 10000)]:
        values = [v for scores, _ in curves.values() for k, v in scores.items() if k >= start]
        lo, hi = math.floor(min(values) / step), math.ceil(max(values) / step)

        def ordinate(v, hi=hi, lo=lo, top=top, step=step):
            return top + 151 * (hi - v / step) / max(1, hi - lo)

        for i, seed in enumerate(SEEDS):
            x = 84 + 335 * i

            def at(k, x=x, start=start):
                return x + 286 * (k - start) / (60000 - start)

            if not start:
                label = f"Seed {seed}" + ("   /   primary" if seed == PRIMARY else "")
                chart.text(x, 128, label, 18, weight=650)
            for value in range(lo, hi + 1):
                y = ordinate(value * step)
                chart.path([(x, y), (x + 286, y)])
                if i == 0:
                    chart.text(
                        x - 10, y + 5, f"{value * step:.1f}", 15, color=MUTED, anchor="end"
                    )
            for k in range(start, 60001, ticks):
                chart.text(
                    at(k),
                    top + 177,
                    "0" if k == 0 else f"{k // 1000}k",
                    15,
                    color=MUTED,
                    anchor="middle",
                )
            for variant, (_, color, dash) in reversed(FIT.items()):
                scores, selected = curves[variant, seed]
                points = [(at(k), ordinate(v)) for k, v in scores.items() if k >= start]
                chart.path(points, color, 2.6, dash)
                if selected >= start:
                    chart.dot(at(selected), ordinate(scores[selected]), color, 6)

    chart.text(
        35,
        584,
        "Optimizer updates    /    Bottom row enlarges updates 30,000–60,000 on a shared scale.",
        16,
        color=MUTED,
    )
    return chart.render()


def ticks(low, high):
    """A shared zero-inclusive domain with room for the largest whisker."""
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError("Invalid plot interval")
    span = max(high, 0) - min(0, low)
    if span == 0:
        return [-1, 0, 1]
    base = 10 ** math.floor(math.log10(span / 5))
    step = next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= span / 5)
    return [
        n * step
        for n in range(math.floor(min(0, low) / step), math.ceil(max(0, high) / step) + 1)
    ]


def scale(chart, estimates, x, width, top, bottom):
    low = min(min(row["low"], row["mean"]) for row in estimates)
    high = max(max(row["high"], row["mean"]) for row in estimates)
    labels = ticks(low, high)

    def pos(value):
        return x + width * (value - labels[0]) / (labels[-1] - labels[0])

    for value in labels:
        chart.path(
            [(pos(value), top), (pos(value), bottom)],
            GRID if value else MUTED,
            1 if value else 1.5,
        )
        chart.text(pos(value), bottom + 24, f"{value:g}", 15, color=MUTED, anchor="middle")
    return pos


def interval(chart, row, pos, y, color):
    left, right = pos(row["low"]), pos(row["high"])
    chart.path([(left, y), (right, y)], color, 2)
    for x in (left, right):
        chart.path([(x, y - 4), (x, y + 4)], color, 2)
    chart.dot(pos(row["mean"]), y, color, 6.5)


def paired(report):
    chart = Chart(
        458,
        "Do the extra coefficients help?",
        "Mean paired SI-SDR difference between HopMask and each independently retrained "
        "control. Positive values favor HopMask. Each row reports one seed on the same clips.",
    )
    chart.text(
        35,
        78,
        f"{report['n']} recordings across two speakers    /    Positive values favor HopMask",
        17,
        color=MUTED,
    )
    entries = []
    for family in ("magnitude", "phase"):
        for seed in SEEDS:
            key = f"complex-{seed}_minus_{family}-{seed}"
            entries.append((family, seed, report["paired"][key]["si_sdr"]))
    for x, title in [
        (35, "Control"),
        (184, "Seed"),
        (315, "SI-SDR difference in dB"),
        (723, "Mean  [95% interval]"),
        (958, "Wins"),
    ]:
        chart.text(x, 120, title, 16, weight=650)
    pos = scale(chart, [entry[2] for entry in entries], 315, 354, 136, 363)
    for i, (family, seed, row) in enumerate(entries):
        y = 151 + 36 * i + (15 if i >= 3 else 0)
        label, color, _ = FIT[family]
        if i % 3 == 0:
            chart.text(35, y + 5, label, 17, weight=650, color=color)
        chart.text(184, y + 5, seed, 17, weight=650 if seed == PRIMARY else 400)
        interval(chart, row, pos, y, color)
        chart.text(
            723, y + 5, f"{row['mean']:+.2f}  [{row['low']:+.2f}, {row['high']:+.2f}]", 17
        )
        chart.text(958, y + 5, f"{row['wins'] / report['n']:.1%}", 17)
    chart.path([(35, 248), (WIDTH - 35, 248)])
    chart.text(
        35,
        430,
        "Speaker-stratified paired bootstrap    /    Intervals condition on both speakers and each fitted pair.",
        16,
        color=MUTED,
    )
    return chart.render()


def transfer(report):
    chart = Chart(
        638,
        "Does the recognizer benefit?",
        "Changes relative to the unprocessed input for two denoisers. More SI-SDR is better. "
        "Less word error is better. Whiskers are percentile intervals from paired readers.",
    )
    chart.text(
        35,
        80,
        "40 readers    /    400 utterances per condition    /    Greedy CTC decoding",
        17,
        color=MUTED,
    )
    models = {"hopmask": ("HopMask", GREEN), "rnnoise": ("RNNoise", PURPLE)}
    for i, (label, color) in enumerate(models.values()):
        chart.key(750 + 160 * i, 45, label, color)
    conditions = ["nonspeech", *CONDITIONS[1:], "clean"]
    labels = {
        "clean": "Clean speech",
        "nonspeech": "All non-speech",
        "pink": "Pink noise",
        "bursts": "Bursts",
        "speech": "Other voice",
    }
    chart.text(35, 126, "Masker", 16, weight=650)
    chart.text(191, 126, "SNR", 16, weight=650)

    def contrast(condition, system, metric):
        return report["groups"][condition]["contrasts"][f"{system}_minus_input"][metric]

    for metric, x, title in [
        ("si_sdri_db", 295, "SI-SDR change (dB)    /    higher is better"),
        ("wer_pp", 700, "WER change (points)    /    lower is better"),
    ]:
        chart.text(x, 126, title, 16, weight=650)
        estimates = [
            contrast(c, k, metric)
            for c in conditions
            for k in models
            if contrast(c, k, metric) is not None
        ]
        pos = scale(chart, estimates, x, 319, 146, 556)
        for i, c in enumerate(conditions):
            mid = 170 + 52 * i
            if metric == "si_sdri_db":
                label, _, snr = c.partition("-")
                chart.text(35, mid + 6, labels[label], 17, weight=700 if i == 0 else 400)
                chart.text(191, mid + 6, f"{snr} dB" if snr else "—", 16, color=MUTED)
                if i in (0, 2, 4, 6):
                    chart.path([(35, mid + 26), (WIDTH - 35, mid + 26)])
                if c == "clean":
                    chart.text(x + 128, mid + 6, "Undefined", 16, color=MUTED, anchor="middle")
                    continue
            for j, (model, (_, color)) in enumerate(models.items()):
                interval(chart, contrast(c, model, metric), pos, mid + (j - 0.5) * 18, color)
    chart.text(
        35,
        613,
        "Mean changes by reader with 95% paired intervals    /    First row pools the four pink-noise and burst conditions.",
        16,
        color=MUTED,
    )
    return chart.render()


def onset(summary):
    """Categorical frequencies, with a shared linear SNR scale for all three filters."""
    chart = Chart(
        698,
        "What did the filter hear first?",
        "Each group measures the same scored speech plus a tone. Before speech, "
        "the filter starts fresh, hears silence or hears the tone alone. "
        "The 40 Hz point dominates the three-tap filter's average response below 125 Hz.",
    )
    chart.text(35, 77, "Output SNR over the first 1.024 s    /    dB", 17, color=MUTED)
    styles = (
        ("cold", "Cold start", PURPLE),
        ("silence", "Silence", ORANGE),
        ("tone", "Tone alone", GREEN),
    )
    for i, (_, label, color) in enumerate(styles):
        x = 570 + i * 159
        chart.path([(x, 36), (x, 47)], color, 8)
        chart.text(x + 17, 47, label, 16, weight=600)
    chart.text(570, 77, "Prefix length    /    0 or 128 hops", 16, color=MUTED)
    chart.path([(35, 95), (WIDTH - 35, 95)])
    data = {
        (row["model"], row["group"]): row for row in summary if isinstance(row["group"], int)
    }
    tones = sorted({hz for _, hz in data})
    if len(tones) != 12 or len(data) != 36:
        raise ValueError("Missing stimulus frequency")
    for i, (model, (name, _, _)) in enumerate(FIT.items()):
        base = 244 + i * 173
        chart.text(35, base - 119, name, 17, weight=650)
        for db in (0, 5, 10):
            y = base - db * 8
            chart.text(61, y + 5, str(db), 15, color=MUTED, anchor="end")
            chart.path([(73, y), (1044, y)], MUTED if db == 0 else GRID)
        for j, hz in enumerate(tones):
            x = 114 + j * 81
            for n, (key, _, color) in enumerate(styles):
                value = data[model, hz][key]["early"]
                if not -2 < value < 15:
                    raise ValueError("Extend the SNR scale")
                u = x + (n - 1) * 15
                end = base - 8 * value
                chart.parts.append(
                    f'<path d="M{u} {base} V{end:.3f}" stroke="{color}" stroke-width="10"/>'
                )
                chart.path([(u - 4, end), (u + 4, end)], color, 1.6)
            chart.text(x, base + 28, f"{hz:,}", 15, anchor="middle", color=MUTED)
    chart.path([(35, 642), (WIDTH - 35, 642)])
    chart.text(
        35,
        675,
        "Frequency in Hz    /    48 validation clips per group    /    One 0 dB tone per trial    /    Equal spacing for readability",
        16,
        color=MUTED,
    )
    return chart.render()


def figures(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf8"))

    names = [f"{family}-{seed}" for family in FIT for seed in SEEDS]
    traces = {name: read(f"runs/{name}.json") for name in names}
    return {
        "training.svg": training(traces),
        "paired.svg": paired(read("summary.json")),
        "recognition.svg": transfer(read("asr/summary.json")),
        "onset.svg": onset(read("runtime/onset.json")),
    }


def render(root, check=False):
    folder = root / "images"
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, data in figures(root).items():
        path = folder / name
        if check:
            if data != path.read_bytes():
                raise ValueError(f"Stale study figure {path}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("study"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    render(args.directory, args.check)
