// File preparation only. Streaming inference always runs on 16 kHz mono samples.
import { RATE } from "./engine.mjs";

export const MAX_BYTES = 32 * 1024 * 1024;
export const MAX_SECONDS = 60;

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

// Offline windowed-sinc resampling. Reuse a small polyphase table. The
// table contains every phase for common rates, including 44.1 and 48 kHz.
export function resample(x, rate) {
  if (rate === RATE) return x;
  if (!Number.isInteger(rate) || rate < 8000 || rate > 96000) throw new Error("rate");
  const ratio = rate / RATE;
  const cut = 0.94 / Math.max(1, ratio);
  const half = Math.ceil(24 * Math.max(1, ratio));
  const phases = Math.min(1024, RATE / gcd(RATE, rate));
  const filters = Array.from({ length: phases + 1 }, (_, k) => {
    const kernel = new Float64Array(2 * half);
    let sum = 0;
    for (let j = 0; j < kernel.length; j++) {
      const t = j - half + 1 - k / phases;
      const a = (Math.PI * t) / half;
      const u = Math.PI * t * cut;
      const w = 0.42 + 0.5 * Math.cos(a) + 0.08 * Math.cos(2 * a);
      const weight = cut * w * (u === 0 ? 1 : Math.sin(u) / u);
      kernel[j] = weight;
      sum += weight;
    }
    for (let j = 0; j < kernel.length; j++) kernel[j] /= sum;
    return kernel;
  });
  const y = new Float32Array(Math.ceil((x.length * RATE) / rate));
  for (let i = 0; i < y.length; i++) {
    const pos = Math.floor((i * rate) / RATE);
    const phase = Math.round((((i * rate) % RATE) * phases) / RATE);
    const kernel = filters[phase];
    const left = pos - half + 1;
    const end = Math.min(x.length - left, kernel.length);
    let v = 0;
    for (let j = Math.max(-left, 0); j < end; j++) v += kernel[j] * x[left + j];
    y[i] = v;
  }
  return y;
}

export function decodeWave(buffer) {
  if (buffer.byteLength > MAX_BYTES) throw new Error("large");
  const dv = new DataView(buffer);
  const u16 = (p) => dv.getUint16(p, true);
  const u32 = (p) => dv.getUint32(p, true);
  const tag = (p) =>
    String.fromCharCode(dv.getUint8(p), dv.getUint8(p + 1), dv.getUint8(p + 2), dv.getUint8(p + 3));
  if (dv.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("format");
  const end = u32(4) + 8;
  if (end > dv.byteLength) throw new Error("truncated");
  let fmt = null,
    payload = null;
  for (let p = 12; p + 8 <= end; ) {
    const name = tag(p);
    const bytes = u32(p + 4);
    const start = p + 8;
    p = start + bytes + (bytes % 2);
    if (p > end) throw new Error("truncated");
    if (name === "fmt ") {
      if (fmt || bytes < 16) throw new Error("format");
      let type = u16(start);
      const channels = u16(start + 2),
        rate = u32(start + 4);
      const step = u16(start + 12),
        bits = u16(start + 14);
      if (type === 65534) {
        if (
          bytes < 40 ||
          u16(start + 16) < 22 ||
          u16(start + 18) !== bits ||
          u32(start + 28) !== 0x00100000 ||
          u32(start + 32) !== 0xaa000080 ||
          u32(start + 36) !== 0x719b3800
        )
          throw new Error("format");
        type = u32(start + 24);
      }
      const pcm = type === 1 && [16, 24, 32].includes(bits);
      const float = type === 3 && bits === 32;
      if (
        !(pcm || float) ||
        ![1, 2].includes(channels) ||
        step !== (channels * bits) / 8 ||
        u32(start + 8) !== rate * step
      )
        throw new Error("format");
      if (rate < 8000 || rate > 96000) throw new Error("rate");
      fmt = { channels, rate, bits, float, step };
    }
    if (name === "data") {
      if (payload) throw new Error("format");
      payload = { start, bytes };
    }
  }
  if (!fmt || !payload || !payload.bytes || payload.bytes % fmt.step) throw new Error("format");
  const { channels, rate, bits, float, step } = fmt;
  const count = payload.bytes / step;
  if (count > MAX_SECONDS * rate) throw new Error("large");
  const x = new Float32Array(count);
  const read = (at) => {
    if (float) return dv.getFloat32(at, true);
    if (bits === 16) return dv.getInt16(at, true) / 32768;
    if (bits === 24) return (u16(at) + 65536 * dv.getInt8(at + 2)) / 8388608;
    return dv.getInt32(at, true) / 2147483648;
  };
  for (let i = 0; i < count; i++) {
    const at = payload.start + i * step;
    const a = read(at),
      b = channels === 2 ? read(at + bits / 8) : a;
    if (!(Math.abs(a) <= 4 && Math.abs(b) <= 4)) throw new Error("range");
    x[i] = 0.5 * (a + b);
  }
  return { noisy: resample(x, rate), rate, channels };
}
