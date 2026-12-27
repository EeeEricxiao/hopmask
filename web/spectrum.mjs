// Display-only, centred Hann analysis. No display data enters the recurrent filter.
import { RATE } from "./engine.mjs";

const SIZE = 512;
const TOP = SIZE / 2;
const FLOOR_DB = -92;
const CEILING_DB = -20;

export function frequencyY(hz) {
  return 1 - Math.log1p(hz / 700) / Math.log1p(RATE / 2 / 700);
}

const windowed = Float64Array.from(
  { length: SIZE },
  (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE)
);
const cosine = Float64Array.from({ length: TOP }, (_, i) => Math.cos((-2 * Math.PI * i) / SIZE));
const sine = Float64Array.from({ length: TOP }, (_, i) => Math.sin((-2 * Math.PI * i) / SIZE));
const order = Uint16Array.from({ length: SIZE }, (_, i) => {
  let j = 0;
  for (let k = SIZE; k > 1; k >>= 1) {
    j = 2 * j + (i & 1);
    i >>= 1;
  }
  return j;
});

// Pack two real waveforms into one complex FFT. Read X and Y from the
// Hermitian and anti-Hermitian components of the result.
function frame(a, b, center, re, im) {
  for (let i = 0; i < SIZE; i++) {
    const t = center + i - TOP,
      k = order[i];
    const valid = t >= 0 && t < a.length;
    re[k] = valid ? a[t] * windowed[i] : 0;
    im[k] = valid ? b[t] * windowed[i] : 0;
  }
  for (let n = 2; n <= SIZE; n *= 2) {
    const step = SIZE / n;
    for (let x = 0; x < SIZE; x += n) {
      for (let j = 0; j < n / 2; j++) {
        const p = x + j,
          q = p + n / 2;
        const c = cosine[j * step],
          s = sine[j * step];
        const xr = re[q] * c - im[q] * s,
          xi = re[q] * s + im[q] * c;
        re[q] = re[p] - xr;
        im[q] = im[p] - xi;
        re[p] += xr;
        im[p] += xi;
      }
    }
  }
}

export function spectrum(a, b, width = 960, height = 160) {
  if (!a.length || a.length !== b.length) throw new Error("length mismatch");
  const re = new Float64Array(SIZE),
    im = new Float64Array(SIZE);
  const p = new Float64Array((TOP + 1) * 3);
  const basis = new Float32Array(width * height * 3);
  const rows = Array.from({ length: height }, (_, i) => {
    const hz = 700 * Math.expm1((1 - (i + 0.5) / height) * Math.log1p(RATE / 1400));
    const k = (hz * SIZE) / RATE;
    return [Math.floor(k) * 3, k - Math.floor(k)];
  });
  for (let i = 0; i < width; i++) {
    frame(a, b, Math.floor(((i + 0.5) * a.length) / width), re, im);
    for (let k = 0; k <= TOP; k++) {
      const neg = (SIZE - k) % SIZE;
      const w = (k === 0 || k === TOP ? 1 : 2) / SIZE;
      const ar = (re[k] + re[neg]) * w,
        ai = (im[k] - im[neg]) * w;
      const br = (im[k] + im[neg]) * w,
        bi = (re[neg] - re[k]) * w;
      // For mix m, power = (1-m)^2 P_a + 2m(1-m) Re(A*conj(B)) + m^2 P_b.
      p[k * 3] = ar * ar + ai * ai;
      p[k * 3 + 1] = ar * br + ai * bi;
      p[k * 3 + 2] = br * br + bi * bi;
    }
    for (let j = 0; j < height; j++) {
      const [start, t] = rows[j];
      const dest = (j * width + i) * 3;
      for (let c = 0; c < 3; c++) basis[dest + c] = (1 - t) * p[start + c] + t * p[start + c + 3];
    }
  }
  return { basis, width, height };
}

export function intensities(field, wet) {
  const { basis, width, height } = field;
  const out = new Uint8ClampedArray(width * height);
  const a = (1 - wet) ** 2,
    b = 2 * wet * (1 - wet),
    c = wet * wet;
  for (let i = 0; i < out.length; i++) {
    const p = a * basis[i * 3] + b * basis[i * 3 + 1] + c * basis[i * 3 + 2];
    const db = 10 * Math.log10(Math.max(1e-12, p));
    out[i] = (255 * (db - FLOOR_DB)) / (CEILING_DB - FLOOR_DB);
  }
  return out;
}
