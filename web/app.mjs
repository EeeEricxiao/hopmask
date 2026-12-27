import { RATE } from "./engine.mjs";
import { copy } from "./copy.mjs";
import { icon } from "./icons.mjs";
import { encodeWave, unpackPair, siSdr, mixAudio } from "./pcm.mjs";
import { Audition } from "./player.mjs";
import { installLive } from "./live.mjs";
import { FilterView } from "./inspect.mjs";
import { ReaderStudy } from "./readers.mjs";
import { plot, axes, renderStudy, timestamp } from "./render.mjs";

const $ = (id) => document.getElementById(id);
const all = (selector) => Array.from(document.querySelectorAll(selector));
const packed = JSON.parse($("assets").textContent);
const bytes = (encoded) => Uint8Array.from(atob(encoded), (ch) => ch.charCodeAt(0));
const assets = {
  binary: bytes(packed.wasm),
  weights: Object.fromEntries(Object.entries(packed.models).map(([k, v]) => [k, bytes(v.weights)])),
};
delete packed.wasm;
for (const item of Object.values(packed.models)) delete item.weights;
$("assets").remove();

const requested = new URLSearchParams(location.search).get("lang") || navigator.language || "en";
let lang = requested.toLowerCase().startsWith("zh") ? "zh" : "en";
const t = (key) => copy[lang][key] || key;
const state = {
  model: "complex",
  mix: 1,
  track: "enhanced",
  sample: 0,
  clip: null,
  result: null,
  cache: new Map(),
  autoResume: false,
  request: 0,
  stage: "loading",
  ready: false,
  sourceName: "",
};
const player = new Audition(drawTransport);
const inspector = new FilterView($, t, () => player.position);
const recognition = new ReaderStudy($, t, packed.asr);
const canPlay = typeof AudioContext === "function";
const canLive = canPlay && window.isSecureContext && typeof AudioWorkletNode === "function";
let timer;
function notify(text) {
  const n = $("toast");
  n.textContent = text;
  n.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => (n.hidden = true), 4500);
}

function setBusy(key) {
  state.stage = key;
  $("busy").hidden = !key;
  $("status").textContent = t(key);
  $("progress").removeAttribute("value");
  $("progress").hidden = key === "engineError" || key === "runError";
  const disabled = !!key || !state.result;
  for (const id of ["mix", "save"]) $(id).disabled = disabled;
  for (const id of ["seek", "play", "loop"]) $(id).disabled = disabled || !canPlay;
  $("live").disabled = disabled || !canLive;
  $("live").title = canLive ? t("live") : t("noLive");
  $("open").disabled = !state.ready;
  for (const b of all("[data-model]")) {
    b.disabled = !state.ready || key === "reading" || !assets.weights[b.dataset.model];
    b.setAttribute("aria-pressed", String(b.dataset.model === state.model));
  }
  for (const b of all("[data-track]")) {
    const unavailable = b.dataset.track === "clean" && !state.clip?.clean;
    b.disabled = disabled || unavailable || !canPlay;
    b.title = unavailable ? t("refNote") : "";
    b.setAttribute("aria-pressed", String(b.dataset.track === state.track));
  }
  for (const b of all("[data-sample]")) b.disabled = !state.ready;
  $("desk").setAttribute("aria-busy", String(!!key));
}

function drawTransport() {
  const position = player.position;
  const seek = $("seek");
  seek.value = String(position);
  seek.setAttribute("aria-valuetext", timestamp(position) + " / " + timestamp(player.duration));
  $("time").textContent = timestamp(position);
  $("length").textContent = " / " + timestamp(player.duration);
  $("head").style.left = (100 * position) / Math.max(1 / RATE, player.duration) + "%";
  const name = player.playing ? "pause" : "play";
  const button = $("play");
  if (button.dataset.action !== name) {
    button.dataset.action = name;
    const glyph = button.querySelector("i");
    glyph.dataset.icon = name;
    glyph.innerHTML = icon(name);
  }
  button.setAttribute("aria-label", t(name));
  button.title = t(name);
  $("loop").setAttribute("aria-pressed", String(player.loop));
}

function drawSamples() {
  const group = $("samples");
  if (!group.children.length) {
    for (const [i, s] of packed.examples.entries()) {
      if (s.case) continue;
      const b = document.createElement("button");
      b.className = "sample";
      b.dataset.sample = i;
      const image = document.createElement("i");
      image.dataset.icon = s.noise;
      image.innerHTML = icon(s.noise);
      const label = document.createElement("span");
      label.append(document.createElement("b"), document.createElement("small"));
      b.append(image, label);
      b.onclick = () => selectExample(i);
      group.append(b);
    }
  }
  for (const [i, b] of Array.from(group.children).entries()) {
    const example = packed.examples[i];
    b.querySelector("b").textContent = t(example.noise);
    b.querySelector("small").textContent = example.snr_db + " " + t("clipUnit");
    b.setAttribute("aria-pressed", String(i === state.sample));
  }
  drawCases();
}

function drawCases() {
  const signed = (value, n) => (value > 0 ? "+" : "") + value.toFixed(n);
  const delta = (item) =>
    "Δ SI-SDR " + signed(item.si_sdr, 2) + " dB · Δ STOI " + signed(item.stoi, 4);
  const host = $("caseButtons");
  for (const [i, s] of packed.examples.entries()) {
    if (!s.case) continue;
    let b = host.querySelector('[data-sample="' + i + '"]');
    if (!b) {
      b = document.createElement("button");
      b.dataset.sample = i;
      b.innerHTML = '<b></b><small></small><span class="scores"></span><span class="jump"></span>';
      b.onclick = () => {
        state.model = "complex";
        $("mix").value = "100";
        state.mix = 1;
        selectExample(i);
        $("caseNote").focus({ preventScroll: true });
        $("caseNote").scrollIntoView({ block: "start" });
      };
      host.append(b);
    }
    b.querySelector("b").textContent =
      s.case.worst === "gain"
        ? t("vsGain")
        : lang === "zh"
          ? s.case.worst + " " + t("lowest")
          : t("lowest") + " " + s.case.worst;
    b.querySelector("small").textContent = s.id + " · " + t(s.noise);
    b.querySelector(".scores").textContent = delta(s.case);
    b.querySelector(".jump").textContent = t("loadCase") + " ↑";
    b.setAttribute("aria-pressed", String(state.sample === i));
  }
  $("exceptions").hidden = !host.children.length;
  const item = packed.examples[state.sample]?.case;
  $("caseNote").hidden = !item;
  $("caseDetails").textContent = item
    ? t(item.worst === "gain" ? "gainHint" : "caseHint") + " · " + delta(item)
    : "";
}

function drawClip() {
  drawSamples();
  const local = state.sample === null;
  const clip = state.clip;
  $("fileInfo").hidden = !local;
  if (!clip) return;
  if (local) {
    $("clip").textContent = clip.name;
    $("fileName").textContent = clip.name;
    $("fileStats").textContent =
      clip.rate / 1000 + " kHz · " + t(clip.channels === 2 ? "stereo" : "mono");
    $("clipInfo").textContent = "16 kHz";
  } else {
    const s = packed.examples[state.sample];
    $("clip").textContent = t(s.noise);
    $("clipInfo").textContent = s.id + " · 16 kHz";
  }
  $("context").textContent =
    t(local ? "custom" : "stats") + " " + t(canPlay ? "shortcuts" : "fileOnly");
  $("qualityLabel").textContent = t(local ? "gainChange" : "quality");
}

function metric(id, value, unit = "") {
  const node = $(id);
  node.textContent = value;
  if (unit) {
    const small = document.createElement("small");
    small.textContent = " " + unit;
    node.append(small);
  }
}

function rmsRatio(a, b) {
  let aa = 0,
    bb = 0;
  for (let i = 0; i < a.length; i++) {
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return bb > 1e-12 ? 10 * Math.log10(Math.max(1e-12, aa) / bb) : null;
}

function drawMix() {
  $("percent").textContent = Math.round(100 * state.mix) + "%";
  $("mix").style.setProperty("--wet", $("percent").textContent);
  if (!state.result) return;
  const { enhanced, field } = state.result;
  const { noisy, clean } = state.clip;
  const y = mixAudio(noisy, enhanced, state.mix);
  plot($("filtered"), field, state.mix);
  const change = clean ? siSdr(clean, y) - state.result.base : rmsRatio(y, noisy);
  metric(
    "quality",
    change === null ? "—" : (change > 0 ? "+" : "") + change.toFixed(2),
    change === null ? "" : "dB"
  );
  $("quality").classList.toggle("negative", Boolean(clean && change < 0));
}

function translate() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.title = "HopMask · " + t("title");
  document.body.dataset.drop = t("drop");
  $("lang").textContent = lang === "zh" ? "EN" : "中文";
  for (const n of all("[data-i]")) n.textContent = t(n.dataset.i);
  for (const n of all("[data-label]")) {
    n.setAttribute("aria-label", t(n.dataset.label));
    if (n.tagName === "BUTTON") n.title = t(n.dataset.label);
  }
  drawClip();
  drawTransport();
  setBusy(state.stage);
  inspector.refresh();
  renderStudy($, t, packed.study, packed.reference);
  recognition.refresh();
}

function audition(track) {
  if (state.stage || !state.result || (track === "clean" && !state.clip.clean)) return;
  state.track = track;
  player.setMix(track, state.mix);
  for (const b of all("[data-track]"))
    b.setAttribute("aria-pressed", String(b.dataset.track === track));
}

let worker;
function run(clip, sample, keep = false) {
  if (!state.ready || !clip) return;
  const id = ++state.request;
  metric("parameters", packed.models[state.model].parameters.toLocaleString("en-US"));
  const cached = keep && state.cache.get(state.model);
  if (cached) {
    showResult(cached);
    return;
  }
  if (keep) {
    state.autoResume = player.playing || state.autoResume;
    player.pause();
  } else {
    state.autoResume = false;
    state.cache.clear();
    state.clip = clip;
    state.sample = sample;
    state.track = "enhanced";
    player.setClip(clip.noisy, clip.clean);
    player.setMix(state.track, state.mix);
    $("seek").max = String(player.duration);
    drawTransport();
    drawClip();
  }
  state.result = null;
  inspector.clear(!keep);
  setBusy("running");
  for (const field of ["quality", "processing", "speed"]) metric(field, "—");
  worker.postMessage({
    kind: "run",
    model: state.model,
    weights: assets.weights[state.model],
    noisy: clip.noisy,
    id,
  });
}

function selectExample(i) {
  run(unpackPair(packed.examples[i].pcm), i);
}

function failFile(message) {
  notify(
    t(["rate", "truncated", "format", "large", "range"].includes(message) ? message : "fileError")
  );
  if (state.result) setBusy("");
  else selectExample(state.sample ?? 0);
}

async function loadFile(file) {
  if (!file || !state.ready || $("liveDialog").open) return;
  if (file.size > 32 * 1024 * 1024) {
    notify(t("large"));
    return;
  }
  const id = ++state.request;
  state.autoResume = false;
  player.pause();
  state.sourceName = file.name;
  setBusy("reading");
  try {
    const buffer = await file.arrayBuffer();
    if (id === state.request) worker.postMessage({ kind: "decode", id, buffer }, [buffer]);
  } catch {
    if (id === state.request) failFile("fileError");
  }
}
function engineFailed() {
  state.ready = false;
  state.autoResume = false;
  player.pause();
  setBusy("engineError");
}

function onMessage({ data }) {
  if (data.kind === "ready") {
    state.ready = true;
    selectExample(0);
    return;
  }
  if (data.kind === "error" && data.stage === "init") {
    engineFailed();
    return;
  }
  if (data.id !== state.request) return;
  if (data.kind === "error") {
    state.autoResume = false;
    if (data.stage === "decode") failFile(data.message);
    else setBusy("runError");
    return;
  }
  if (data.kind === "file") {
    run(
      { noisy: data.noisy, rate: data.rate, channels: data.channels, name: state.sourceName },
      null
    );
    return;
  }
  if (data.kind === "progress") {
    $("progress").value = data.fraction;
    return;
  }
  if (data.kind !== "result") return;
  const { noisy, clean } = state.clip;
  const result = {
    trace: data.trace,
    elapsed: data.elapsed,
    enhanced: data.enhanced,
    field: data.field,
    base: clean ? siSdr(clean, noisy) : null,
  };
  state.cache.set(state.model, result);
  showResult(result);
}

function showResult(result) {
  state.result = result;
  inspector.load(result.trace, state.model);
  player.select(state.model, result.enhanced);
  drawTransport();
  axes($, player.duration);
  plot($("original"), result.field, 0);
  drawMix();
  const elapsed = result.elapsed;
  metric("processing", elapsed > 0 ? elapsed.toFixed(1) : "<1", "ms");
  metric("speed", elapsed > 0 ? ((player.duration * 1000) / elapsed).toFixed(1) + "×" : "—");
  setBusy("");
  if (state.autoResume && !document.hidden && !player.playing) togglePlayback();
  state.autoResume = false;
}

function save() {
  if (!state.result || state.stage) return;
  const y = mixAudio(state.clip.noisy, state.result.enhanced, state.mix);
  const { buffer, clipped } = encodeWave(y);
  const url = URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
  const link = document.createElement("a");
  const prefix = state.sample !== null ? packed.examples[state.sample].id : "local";
  link.download = prefix + "-" + state.model + "-" + Math.round(100 * state.mix) + ".wav";
  link.href = url;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
  if (clipped) notify(clipped + " " + t("clipped"));
}

const tracks = all("[data-track]");
for (const b of tracks) b.onclick = () => audition(b.dataset.track);
for (const b of all("[data-model]")) {
  b.onclick = () => {
    if (state.model === b.dataset.model && state.stage !== "runError") return;
    state.model = b.dataset.model;
    run(state.clip, state.sample, true);
  };
}
for (const i of all("i[data-icon]")) i.innerHTML = icon(i.dataset.icon);
$("lang").onclick = () => {
  lang = lang === "en" ? "zh" : "en";
  translate();
};
$("group").onchange = () => renderStudy($, t, packed.study, packed.reference);
$("open").onclick = () => $("file").click();
$("file").onchange = () => {
  const file = $("file").files[0];
  $("file").value = "";
  loadFile(file);
};
$("back").onclick = () => selectExample(0);
$("save").onclick = save;
function togglePlayback() {
  player.toggle().catch(() => notify(t("audioError")));
}
$("play").onclick = togglePlayback;
$("loop").onclick = () => player.setLoop(!player.loop);
$("seek").oninput = () => player.seek(Number($("seek").value));
$("seek").onkeydown = (e) => {
  const step = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: -1, ArrowUp: 1 }[e.key];
  if (step) {
    e.preventDefault();
    player.seek(player.position + step * (e.shiftKey ? 1 : 0.1));
  }
};
let mixFrame;
$("mix").oninput = () => {
  state.mix = Number($("mix").value) / 100;
  player.setMix(state.track, state.mix);
  cancelAnimationFrame(mixFrame);
  mixFrame = requestAnimationFrame(drawMix);
};
window.addEventListener("keydown", (e) => {
  if ($("liveDialog").open || state.stage || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest("input,select,textarea,[contenteditable]")) return;
  if (e.code === "KeyK" || (e.code === "Space" && !e.target.closest("button,a"))) {
    e.preventDefault();
    $("play").click();
  }
  if (["1", "2", "3", "4"].includes(e.key)) tracks[Number(e.key) - 1].click();
});
window.addEventListener("resize", () => {
  if (state.result) axes($, player.duration);
});
window.addEventListener("pagehide", () => {
  state.autoResume = false;
  player.pause();
});
let drag = 0;
function dragging(event) {
  if (!event.dataTransfer?.types.includes("Files")) return false;
  event.preventDefault();
  return true;
}
window.addEventListener("dragenter", (e) => {
  if (dragging(e) && ++drag === 1 && !$("liveDialog").open) document.body.classList.add("drag");
});
window.addEventListener("dragover", dragging);
window.addEventListener("dragleave", (e) => {
  if (dragging(e) && --drag <= 0) {
    drag = 0;
    document.body.classList.remove("drag");
  }
});
window.addEventListener("drop", (e) => {
  e.preventDefault();
  drag = 0;
  document.body.classList.remove("drag");
  loadFile(e.dataTransfer?.files[0]);
});

installLive({
  $,
  t,
  player,
  processor: $("worklet-code").textContent,
  assets,
  current: () =>
    state.result ? { noisy: state.clip.noisy, model: state.model, mix: state.mix } : null,
  notify,
});
translate();
try {
  const url = URL.createObjectURL(
    new Blob([$("worker-code").textContent], { type: "text/javascript" })
  );
  worker = new Worker(url);
  URL.revokeObjectURL(url);
  worker.onmessage = onMessage;
  worker.onerror = engineFailed;
  worker.postMessage({ kind: "init", binary: assets.binary });
} catch {
  engineFailed();
}
