// These values come from the live filter bank, before the inverse transform.
// They use different windows and centering from the two listening plots.
import { BIN_VALUES, BINS, FRAME_VALUES } from "./engine.mjs";

export function binIndex(frame, bin) {
  return frame * FRAME_VALUES + bin * BIN_VALUES;
}

function complexProduct([a, b], [c, d]) {
  const f = Math.fround;
  return [f(f(a * c) - f(b * d)), f(f(a * d) + f(b * c))];
}

export function readCell(trace, frame, bin) {
  if (
    !Number.isInteger(frame) ||
    frame < 0 ||
    frame >= trace.indices.length ||
    !Number.isInteger(bin) ||
    bin < 0 ||
    bin >= BINS
  ) {
    throw new RangeError("Outside the captured filter trace");
  }
  const offset = binIndex(frame, bin);
  const pair = (i) => Array.from(trace.frames.subarray(offset + i * 2, offset + i * 2 + 2));
  const taps = [0, 1, 2].map((i) => {
    const x = pair(i),
      h = pair(i + 3);
    const product = complexProduct(x, h);
    // The inverse of a real spectrum discards the imaginary endpoints.
    if (bin === 0 || bin === BINS - 1) product[1] = 0;
    return { x, h, product };
  });
  return { hop: trace.indices[frame], taps, output: pair(6) };
}

export function gainDb(input, output) {
  return input < 1e-7 ? null : 20 * Math.log10(output / input);
}

const lowColor = [28, 22, 72];
const sameColor = [133, 229, 201];
const highColor = [255, 151, 79];
const quietColor = [17, 20, 31];

export function gainMap(trace) {
  const width = trace.indices.length;
  const pixels = new Uint8ClampedArray(width * BINS * 4);
  let historical = null;
  let peak = -1,
    frame = 0,
    bin = 32;
  for (let i = 0; i < width; i++) {
    for (let k = 0; k < BINS; k++) {
      const j = binIndex(i, k);
      const a = trace.frames;
      const input = Math.hypot(a[j], a[j + 1]);
      const output = Math.hypot(a[j + 12], a[j + 13]);
      const db = gainDb(input, output);
      if (k >= 4 && k <= 128 && input > peak) {
        peak = input;
        frame = i;
        bin = k;
      }
      // Absolute magnitude of the sum of the two past-frame products.
      // A relative score would privilege nearly silent current inputs.
      const re =
        a[j + 2] * a[j + 8] - a[j + 3] * a[j + 9] + a[j + 4] * a[j + 10] - a[j + 5] * a[j + 11];
      const im =
        k === 0 || k === BINS - 1
          ? 0
          : a[j + 2] * a[j + 9] + a[j + 3] * a[j + 8] + a[j + 4] * a[j + 11] + a[j + 5] * a[j + 10];
      const power = re * re + im * im;
      if (power > (historical?.power ?? 0)) historical = { frame: i, bin: k, power };
      const index = ((BINS - k - 1) * width + i) * 4;
      const blend = Math.min(1, Math.abs(db) / (db > 0 ? 6 : 24));
      const edge = db > 0 ? highColor : lowColor;
      for (let c = 0; c < 3; c++) {
        pixels[index + c] =
          db === null ? quietColor[c] : (1 - blend) * sameColor[c] + blend * edge[c];
      }
      pixels[index + 3] = 255;
    }
  }
  return { pixels, width, frame, bin, historical };
}

export function locate(x, y, width) {
  const pick = (s, n) => Math.max(0, Math.min(n - 1, Math.floor(s * n)));
  return [pick(x, width), BINS - 1 - pick(y, BINS)];
}
