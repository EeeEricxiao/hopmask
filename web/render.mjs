import { frequencyY, intensities } from "./spectrum.mjs";

const stops = [
  [13, 17, 34],
  [34, 39, 91],
  [72, 75, 167],
  [149, 71, 152],
  [223, 83, 120],
  [255, 144, 84],
  [255, 223, 160],
  [255, 247, 228],
];
const pixels = new Uint8ClampedArray(256 * 4);
for (let i = 0; i < 256; i++) {
  const index = (i * (stops.length - 1)) / 255;
  const j = Math.min(stops.length - 2, Math.floor(index)),
    f = index - j;
  for (let k = 0; k < 3; k++) pixels[4 * i + k] = (1 - f) * stops[j][k] + f * stops[j + 1][k];
  pixels[4 * i + 3] = 255;
}

export function plot(canvas, field, mix) {
  if (canvas.width !== field.width) canvas.width = field.width;
  if (canvas.height !== field.height) canvas.height = field.height;
  const context = canvas.getContext("2d", { alpha: false });
  const img = context.createImageData(field.width, field.height);
  const levels = intensities(field, mix);
  for (let k = 0; k < levels.length; k++) {
    const i = 4 * k,
      j = 4 * levels[k];
    img.data[i] = pixels[j];
    img.data[i + 1] = pixels[j + 1];
    img.data[i + 2] = pixels[j + 2];
    img.data[i + 3] = 255;
  }
  context.putImageData(img, 0, 0);
}

export function axes($, length) {
  for (const id of ["axisTop", "axisBottom"]) {
    const axis = $(id);
    axis.replaceChildren();
    for (const f of [8000, 4000, 1000, 0]) {
      const e = document.createElement("span");
      e.style.top = frequencyY(f) * 100 + "%";
      e.textContent = f ? f / 1000 + "k" : "0 Hz";
      axis.append(e);
    }
  }
  const ticks = $("ticks"),
    grid = $("grid");
  ticks.replaceChildren();
  grid.replaceChildren();
  const count = $("plots").clientWidth < 435 ? 4 : 6;
  for (let i = 0; i <= count; i++) {
    const e = document.createElement("span");
    e.style.left = (i * 100) / count + "%";
    e.textContent = ((length * i) / count).toFixed(length < 1 ? 2 : 1) + "s";
    ticks.append(e);
    grid.append(document.createElement("span"));
  }
}

export function timestamp(t) {
  const tenth = Math.round(10 * Math.max(0, t));
  return (
    Math.floor(tenth / 600) +
    ":" +
    String(Math.floor(tenth / 10) % 60).padStart(2, "0") +
    "." +
    (tenth % 10)
  );
}

export function renderStudy($, t, report, reference) {
  const group = $("group");
  const previous = group.value;
  group.replaceChildren(new Option(t("all"), "all"));
  if (!report) {
    $("studyInfo").textContent = t("studyEmpty");
    group.disabled = true;
    return;
  }
  for (const field of ["noise", "snr_db", "speaker"]) {
    const segment = document.createElement("optgroup");
    segment.label = t("by_" + field);
    let keys = Object.keys(report.by[field]);
    if (field === "snr_db") keys = keys.sort((a, b) => Number(a) - Number(b));
    for (const value of keys) {
      const text = field === "snr_db" ? value + " dB SNR" : t(value);
      segment.append(new Option(text, field + "/" + value));
    }
    group.append(segment);
  }
  group.value = previous || "all";
  const [field, value] = group.value.split("/");
  const subset = report.by[field]?.[value];
  const scores = subset ? subset.scores : report.means;
  const baseline = subset ? reference.by[field][value].scores : reference.means;
  $("studyInfo").textContent = (subset ? subset.count : report.n) + " " + t("studyCaption");
  $("limits").textContent = t("limits");
  $("results").replaceChildren();
  for (const [key, label] of [
    ["input", "noisy"],
    ["magnitude-173", "magnitude"],
    ["phase-173", "phase"],
    ["complex-173", "HopMask"],
    ["rnnoise-test-shared16", "RNNoise · 16k"],
    ["rnnoise-test-native48", "RNNoise · 48k"],
  ]) {
    const row = document.createElement("tr");
    if (key === "complex-173") row.className = "selected";
    const s = scores[key] || baseline[key];
    for (const value of [t(label), s.si_sdr.toFixed(2), s.snr.toFixed(2), s.stoi.toFixed(4)]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    $("results").append(row);
  }
}
