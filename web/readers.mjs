// One chart marker per reader. Nothing in this view touches user audio.
const readerSeries = {
  nonspeech: "asrNonspeech",
  clean: "asrClean",
  pink: "asrPink",
  bursts: "asrBursts",
  speech: "asrSpeech",
};
const readerInk = ["#90f2c4", "#c9cde0", "#ff9e7d"];

function signedDelta(value) {
  const sign = Math.abs(value) < 0.005 ? "" : value < 0 ? "−" : "+";
  return sign + Math.abs(value).toFixed(2);
}

function readerTicks(values, target) {
  let lo = Math.min(0, ...values),
    hi = Math.max(0, ...values);
  const range = hi - lo || 1;
  const power = 10 ** Math.floor(Math.log10(range / target));
  const step = ([1, 2, 2.5, 5, 10].find((k) => power * k >= range / target) || 10) * power;
  lo = Math.floor(lo / step);
  hi = Math.ceil(hi / step);
  if (lo === hi) hi++;
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) =>
    Number(((lo + i) * step).toPrecision(8))
  );
  return { ticks, unit: (v) => (v - lo * step) / ((hi - lo) * step) };
}

function readerSvg(kind, attrs, label) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", kind);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (label !== undefined) n.textContent = label;
  return n;
}

export class ReaderStudy {
  constructor($, t, report) {
    this.$ = $;
    this.t = t;
    this.report = report;
    this.mode = 1;
    this.group = "nonspeech";
    this.index = 0;
    this.points = [];
    if (!report) return;
    $("transcription").hidden = false;
    this.chart = $("readerMap");
    this.buttons = Array.from(document.querySelectorAll("[data-asr]"));
    for (const b of this.buttons)
      b.onclick = () => {
        this.mode = Number(b.dataset.asr);
        this.draw();
      };
    $("asrCondition").onchange = (e) => {
      this.group = e.target.value;
      this.draw();
    };
    $("asrReader").onchange = (e) => this.select(Number(e.target.value));
    this.chart.addEventListener("click", (e) => {
      const box = this.chart.getBoundingClientRect();
      let best = Infinity,
        index = this.index;
      this.points.forEach(({ x, y }, i) => {
        const d = Math.hypot(e.clientX - box.left - x, e.clientY - box.top - y);
        if (d < best) {
          index = i;
          best = d;
        }
      });
      if (best < 27) this.select(index);
    });
    this.observer = new ResizeObserver(() => this.plot());
    this.observer.observe(this.chart);
  }

  get data() {
    return this.report[this.group];
  }

  refresh() {
    if (!this.report) return;
    const t = this.t,
      $ = this.$;
    const options = Object.keys(this.report).map((key) => {
      const [family, snr] = key.split("-");
      return new Option(t(readerSeries[family]) + (snr ? ` · ${snr} dB` : ""), key);
    });
    $("asrCondition").replaceChildren(...options);
    $("asrCondition").value = this.group;
    $("asrReader").replaceChildren(
      ...this.data.rows.map((r, i) => new Option(`#${r.reader}`, String(i)))
    );
    this.draw();
  }

  draw() {
    const $ = this.$,
      t = this.t;
    const { rows, intervals } = this.data;
    for (const b of this.buttons)
      b.setAttribute("aria-pressed", String(Number(b.dataset.asr) === this.mode));
    const scale = 100 / rows.length;
    const means = [0, this.mode].map((i) =>
      rows.reduce((sum, r) => sum + (scale * r.errors[i]) / r.words, 0)
    );
    const interval = intervals[this.mode - 1];
    $("asrMean").textContent = signedDelta(interval.mean) + " " + t("asrPP");
    $("asrInterval").textContent =
      `${t("asrInterval")}  [${signedDelta(interval.low)}, ${signedDelta(interval.high)}]`;
    $("asrLevel").textContent = `WER   ${means[0].toFixed(2)}%  →  ${means[1].toFixed(2)}%`;
    const note =
      this.group === "nonspeech"
        ? t("asrPool")
        : this.group.startsWith("speech-")
          ? t("asrDuel")
          : "";
    $("asrNote").textContent = [note, t("asrNote")].filter(Boolean).join(" ");
    const counts = [0, 0, 0];
    for (const row of rows) counts[this.outcome(row)]++;
    for (const [i, key] of ["asrFewer", "asrSame", "asrMore"].entries()) {
      $(key).textContent = counts[i] + " " + t(key);
    }
    this.select(this.index);
  }

  outcome(row) {
    return Math.sign(row.errors[this.mode] - row.errors[0]) + 1;
  }

  select(index) {
    const r = this.data.rows[index],
      t = this.t;
    this.index = index;
    this.$("asrReader").value = String(index);
    const before = r.errors[0],
      after = r.errors[this.mode];
    const change = (100 * (after - before)) / r.words;
    const entries = [
      [t("asrWords"), r.words.toLocaleString("en-US")],
      [t("asrErrors"), `${before} → ${after}`],
      [
        "WER",
        `${((100 * before) / r.words).toFixed(1)}% → ${((100 * after) / r.words).toFixed(1)}%`,
      ],
      [t("asrChange"), signedDelta(change) + " " + t("asrPP")],
    ];
    if (r.gain) entries.push([t("asrGain"), signedDelta(r.gain[this.mode]) + " dB"]);
    this.$("readerSummary").replaceChildren(
      ...entries.flatMap(([label, value]) => {
        const a = document.createElement("dt"),
          b = document.createElement("dd");
        a.textContent = label;
        b.textContent = value;
        return [a, b];
      })
    );
    this.plot();
  }

  plot() {
    const svg = this.chart;
    const { width: w, height: h } = svg.getBoundingClientRect();
    if (w < 120 || h < 120) return;
    const x0 = 43,
      x1 = w - 22,
      y0 = 42,
      y1 = h - 53;
    const t = this.t;
    const rows = this.data.rows;
    const xx = rows.map((r) => (r.gain ? r.gain[this.mode] : (100 * r.errors[0]) / r.words));
    const yy = rows.map((r) => (100 * (r.errors[this.mode] - r.errors[0])) / r.words);
    const xs = readerTicks(xx, w < 460 ? 4 : 7),
      ys = readerTicks(yy, 5);
    const x = (v) => x0 + xs.unit(v) * (x1 - x0);
    const y = (v) => y1 - ys.unit(v) * (y1 - y0);
    const clean = this.group === "clean";
    const fragment = document.createDocumentFragment();
    const add = (tag, attrs, label) => fragment.append(readerSvg(tag, attrs, label));
    const label = (dx, dy, text, anchor = "middle", kind = "tick") =>
      add("text", { x: dx, y: dy, "text-anchor": anchor, class: kind }, text);
    const line = (x1, y1, x2, y2, v) =>
      add("line", { x1, y1, x2, y2, class: v === 0 ? "zero" : "guide" });
    label(10, 17, t("asrAxis"), "start", "axis-label");
    label(
      w / 2,
      h - 5,
      clean ? t("asrBefore") + " (%)" : t("asrGain") + " (dB)",
      "middle",
      "axis-label"
    );
    for (const v of xs.ticks) {
      line(x(v), y0, x(v), y1, v);
      label(x(v), y1 + 20, String(v));
    }
    for (const v of ys.ticks) {
      line(x0, y(v), x1, y(v), v);
      label(x0 - 10, y(v) + 4, String(v), "end");
    }
    this.points = rows.map((r, i) => ({ x: x(xx[i]), y: y(yy[i]) }));
    rows.forEach((r, i) => {
      const pt = this.points[i];
      const mark = readerSvg("circle", {
        cx: pt.x,
        cy: pt.y,
        r: w < 480 ? 4.2 : 5.1,
        fill: readerInk[this.outcome(r)],
        class: "reader-dot",
        "data-reader": i,
      });
      mark.append(readerSvg("title", {}, `#${r.reader} · ${signedDelta(yy[i])} ${t("asrPP")}`));
      fragment.append(mark);
    });
    const pt = this.points[this.index];
    add("circle", { cx: pt.x, cy: pt.y, r: 9.2, class: "reader-ring" });
    add("circle", {
      cx: pt.x,
      cy: pt.y,
      r: 4.8,
      fill: readerInk[this.outcome(rows[this.index])],
      "pointer-events": "none",
    });
    // Prefer nearby empty space over hiding a second observation.
    let dx,
      dy,
      cost = Infinity;
    for (const [sx, sy] of [
      [13, -12],
      [-76, -12],
      [-31.5, 13],
      [-31.5, -37],
      [12, 6],
      [12, -30],
      [-75, 6],
      [-75, -30],
    ]) {
      const tx = Math.min(w - 65, Math.max(x0 - 4, pt.x + sx));
      const ty = Math.min(y1 - 20, Math.max(y0 - 4, pt.y + sy));
      const distance = (p) =>
        Math.hypot(Math.max(tx - p.x, 0, p.x - tx - 63), Math.max(ty - p.y, 0, p.y - 24));
      if (distance(pt) < 11) continue;
      const score = this.points.reduce((v, p) => v + Math.max(0, 8 - distance(p)), 0);
      if (score < cost) {
        dx = tx;
        dy = ty;
        cost = score;
      }
    }
    add("rect", { x: dx, y: dy, width: 63, height: 24, rx: 6, class: "reader-tag" });
    label(dx + 31.5, dy + 16, "#" + rows[this.index].reader, "middle", "reader-id");
    svg.replaceChildren(fragment);
  }
}
