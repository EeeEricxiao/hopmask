import { BINS, HOP, RATE } from "./engine.mjs";
import { readCell, gainDb, gainMap, locate } from "./trace.mjs";

const tapColors = ["#8af3c2", "#ffb574", "#c9a2ff"];

function drawPhasors(canvas, taps, output) {
  const context = canvas.getContext("2d");
  const start = [0, 0],
    original = taps[0].x;
  const points = [start];
  for (const { product } of taps) {
    const [a, b] = points.at(-1);
    points.push([a + product[0], b + product[1]]);
  }
  const max = Math.max(1e-8, ...[...points, output, original].map((z) => Math.hypot(...z)));
  // Conventional math orientation. The radius changes to fit each cell.
  const scale = 89 / max;
  const xy = ([re, im]) => [140 + scale * re, 111 - scale * im];
  context.setTransform(2, 0, 0, 2, 0, 0);
  context.clearRect(0, 0, 280, 222);
  const segment = (a, b, color, width) => {
    context.beginPath();
    context.lineWidth = width;
    context.strokeStyle = color;
    context.moveTo(...a);
    context.lineTo(...b);
    context.stroke();
  };
  const circle = (p, r, color, w = 1) => {
    context.strokeStyle = color;
    context.lineWidth = w;
    context.beginPath();
    context.arc(...p, r, 0, Math.PI * 2);
    context.stroke();
  };
  const grid = "#343b50";
  segment([18, 111], [261, 111], grid, 1);
  segment([140, 15], [140, 208], grid, 1);
  for (const r of [45, 89]) circle(xy(start), r, grid);
  context.font = "12px monospace";
  context.fillStyle = "#bbc4d2";
  context.fillText("Re", 247, 104);
  context.fillText("Im", 148, 18);
  context.setLineDash([4, 3]);
  segment(xy(start), xy(original), "#adbad6", 2);
  context.setLineDash([]);
  circle(xy(original), 3, "#adbad6", 1.7);
  for (let i = 0; i < taps.length; i++) {
    const a = xy(points[i]),
      b = xy(points[i + 1]);
    const dx = b[0] - a[0],
      dy = b[1] - a[1];
    const length = Math.hypot(dx, dy);
    if (length < 0.2) continue;
    segment(a, b, tapColors[i], 3);
    if (length > 12) {
      const c = dx / length,
        s = dy / length;
      for (const sign of [-1, 1]) {
        segment([b[0] - 7 * c + sign * 4 * s, b[1] - 7 * s - sign * 4 * c], b, tapColors[i], 2);
      }
    }
  }
  circle(xy(output), 5, "#fff", 2.5);
  circle(xy(start), 1.5, "#fff", 2);
}

function complexText([re, im]) {
  const number = (x) => {
    if (x === 0) return "0";
    if (Math.abs(x) < 0.001 || Math.abs(x) >= 1000) return x.toExponential(1);
    return x.toFixed(3);
  };
  return number(re) + (im < 0 ? " − " : " + ") + number(Math.abs(im)) + "i";
}

export class FilterView {
  constructor($, t, position) {
    this.ui = $;
    this.t = t;
    this.frame = 0;
    this.bin = 32;
    this.panel = $("inspection");
    this.panel.ontoggle = () => this.refresh();
    const move = (event) => {
      if (!this.data) return;
      const bounds = $("gainMap").getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width;
      const y = (event.clientY - bounds.top) / bounds.height;
      [this.frame, this.bin] = locate(x, y, this.data.indices.length);
      this.draw();
    };
    $("gainMap").onpointerdown = (event) => {
      if (!event.isPrimary || event.button !== 0) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      move(event);
    };
    $("gainMap").onpointermove = (event) => {
      if (event.isPrimary && event.buttons === 1) move(event);
    };
    $("probeTime").oninput = (e) => {
      this.frame = Number(e.target.value);
      this.draw();
    };
    $("probeBin").oninput = (e) => {
      this.bin = Number(e.target.value);
      this.draw();
    };
    $("fromHistory").onclick = () => {
      if (!this.data || !this.historical) return;
      this.frame = this.historical.frame;
      this.bin = this.historical.bin;
      this.draw();
    };
    $("fromPlayhead").onclick = () => {
      if (!this.data) return;
      const hop = (position() * RATE) / HOP;
      const indices = this.data.indices;
      this.frame = indices.reduce(
        (best, n, i) => (Math.abs(n - hop) < Math.abs(indices[best] - hop) ? i : best),
        0
      );
      this.draw();
    };
  }

  clear(newClip) {
    this.data = null;
    this.ui("probeBody").hidden = true;
    this.ui("probeWait").hidden = false;
    if (newClip) this.pickPeak = true;
  }

  load(data, model) {
    this.data = data;
    this.model = model;
    this.ui("probeWait").hidden = true;
    this.ui("probeBody").hidden = false;
    this.ui("probeTime").max = String(data.indices.length - 1);
    this.ui("probeTime").disabled = data.indices.length === 1;
    this.ui("fromPlayhead").hidden = typeof AudioContext !== "function";
    this.mapReady = false;
    this.refresh();
  }

  refresh() {
    if (!this.data || !this.panel.open) return;
    if (!this.mapReady) {
      const field = gainMap(this.data);
      this.historical = field.historical;
      this.ui("fromHistory").hidden = !this.historical;
      const canvas = this.ui("gainMap");
      canvas.width = field.width;
      canvas.height = BINS;
      const context = canvas.getContext("2d", { alpha: false });
      const image = context.createImageData(field.width, BINS);
      image.data.set(field.pixels);
      context.putImageData(image, 0, 0);
      if (this.pickPeak) {
        this.frame = field.frame;
        this.bin = field.bin;
        this.pickPeak = false;
      }
      this.mapReady = true;
    }
    this.draw();
  }

  draw() {
    if (!this.data) return;
    const $ = this.ui,
      t = this.t;
    const n = this.data.indices.length;
    const { hop, taps, output } = readCell(this.data, this.frame, this.bin);
    const used = this.model === "complex" ? taps : taps.slice(0, 1);
    const name = this.model === "complex" ? "HopMask" : t(this.model);
    $("probeTime").value = String(this.frame);
    $("probeBin").value = String(this.bin);
    $("probeFrame").textContent = ((hop * HOP) / RATE).toFixed(3) + " s";
    $("probeHz").textContent = (this.bin * RATE) / (4 * HOP) + " Hz";
    $("probeTime").setAttribute("aria-valuetext", $("probeFrame").textContent);
    $("probeBin").setAttribute("aria-valuetext", $("probeHz").textContent);
    $("probeName").textContent = name + " · " + n + " " + t("snapshots");
    $("probeV").style.left = ((this.frame + 0.5) * 100) / n + "%";
    $("probeH").style.top = ((BINS - this.bin - 0.5) * 100) / BINS + "%";
    const db = gainDb(Math.hypot(...taps[0].x), Math.hypot(...output));
    $("probeDb").textContent =
      db === null
        ? "—"
        : (db > 0 ? "+" : "") + (Number.isFinite(db) ? db.toFixed(2) : "−∞") + " dB";
    $("probeCells").replaceChildren();
    for (const [i, { x, h, product }] of used.entries()) {
      const tr = document.createElement("tr");
      const title = document.createElement("th");
      title.scope = "row";
      title.className = "tap tap" + i;
      title.textContent = i === 0 ? t("now") : "−" + i * 8 + " ms";
      tr.append(title);
      for (const [j, pair] of [x, h, product].entries()) {
        const cell = document.createElement("td");
        cell.dataset.label = t(["aligned", "weight", "contribution"][j]);
        cell.textContent = complexText(pair);
        tr.append(cell);
      }
      $("probeCells").append(tr);
    }
    $("probeSum").textContent = complexText(output);
    $("endpoint").hidden = this.bin !== 0 && this.bin !== BINS - 1;
    drawPhasors($("phasors"), used, output);
  }
}
