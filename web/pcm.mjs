// Local PCM file I/O. Import never invokes a codec or a network service.
import { RATE } from "./engine.mjs";

export function unpackPair(encoded) {
  const raw = atob(encoded);
  if (!raw.length || raw.length % 4) throw new Error("corrupt example");
  const noisy = new Float32Array(raw.length / 4);
  const clean = new Float32Array(noisy.length);
  function at(i) {
    return (((raw.charCodeAt(i) + 256 * raw.charCodeAt(i + 1)) << 16) >> 16) / 32768;
  }
  for (let i = 0; i < noisy.length; i++) {
    noisy[i] = at(i * 4);
    clean[i] = at(i * 4 + 2);
  }
  return { noisy, clean };
}

export function encodeWave(samples) {
  const buffer = new ArrayBuffer(44 + 2 * samples.length);
  const view = new DataView(buffer);
  function text(i, s) {
    for (let j = 0; j < s.length; j++) view.setUint8(i + j, s.charCodeAt(j));
  }
  text(0, "RIFF");
  view.setUint32(4, buffer.byteLength - 8, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true);
  view.setUint32(28, 2 * RATE, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, 2 * samples.length, true);
  let clipped = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (!Number.isFinite(s)) throw new RangeError("invalid PCM");
    const v = Math.round(32768 * s);
    if (v < -32768 || v > 32767) clipped++;
    view.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, v)), true);
  }
  return { buffer, clipped };
}

export function mixAudio(noisy, filtered, wet) {
  if (noisy.length !== filtered.length || !(wet >= 0 && wet <= 1))
    throw new RangeError("invalid mix");
  const result = new Float32Array(noisy.length);
  for (let i = 0; i < noisy.length; i++) result[i] = (1 - wet) * noisy[i] + wet * filtered[i];
  return result;
}

export function residual(noisy, output) {
  return Float32Array.from(noisy, (s, i) => s - output[i]);
}

export function siSdr(clean, estimate) {
  if (clean.length !== estimate.length || !clean.length) return null;
  let meanX = 0,
    meanY = 0;
  for (let i = 0; i < clean.length; i++) {
    meanX += clean[i];
    meanY += estimate[i];
  }
  meanX /= clean.length;
  meanY /= clean.length;
  let xx = 0,
    xy = 0;
  for (let i = 0; i < clean.length; i++) {
    const x = clean[i] - meanX;
    xx += x * x;
    xy += x * (estimate[i] - meanY);
  }
  if (xx < 1e-12) return null;
  const scale = xy / xx;
  let diff = 0;
  for (let i = 0; i < clean.length; i++) {
    const e = estimate[i] - meanY - scale * (clean[i] - meanX);
    diff += e * e;
  }
  return 10 * Math.log10(Math.max(1e-12, scale * scale * xx) / Math.max(1e-12, diff));
}
