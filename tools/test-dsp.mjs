import { strict as assert } from "node:assert";
import { RATE } from "../web/engine.mjs";
import { mixAudio, residual, siSdr, encodeWave, unpackPair } from "../web/pcm.mjs";
import { resample, decodeWave } from "../web/wave.mjs";
import { frequencyY, spectrum, intensities } from "../web/spectrum.mjs";

function tone(freq, rate, amplitude = 1) {
  return Float32Array.from(
    { length: rate },
    (_, i) => amplitude * Math.sin((2 * Math.PI * i * freq) / rate)
  );
}
function level(x) {
  const inner = x.slice(128, -128);
  return 10 * Math.log10((2 * inner.reduce((v, s) => v + s * s, 0)) / inner.length);
}

const x = tone(1000, RATE, 0.5),
  y = tone(2500, RATE, 0.25);
assert.deepEqual(mixAudio(x, y, 0), x);
assert.deepEqual(mixAudio(x, y, 1), y);
assert(
  Math.abs(
    siSdr(
      x,
      Float32Array.from(x, (v, i) => v + y[i])
    ) - 6.0206
  ) < 1e-4
);
assert.deepEqual(residual(x, x), new Float32Array(x.length));
assert.deepEqual(unpackPair("AEAAwA=="), {
  noisy: Float32Array.of(0.5),
  clean: Float32Array.of(-0.5),
});

for (const rate of [8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000]) {
  const pass = resample(tone(1000, rate), rate);
  assert.equal(pass.length, RATE);
  assert(Math.abs(level(pass)) < 0.002);
  if (rate >= 32000) assert(level(resample(tone(10000, rate), rate)) < -75);
}
const { buffer, clipped } = encodeWave(Float32Array.of(0.25, -0.5, -1, 1, 1.2));
assert.equal(clipped, 2);
assert.deepEqual(
  decodeWave(buffer).noisy,
  Float32Array.of(0.25, -0.5, -1, 32767 / 32768, 32767 / 32768)
);
assert.throws(() => decodeWave(buffer.slice(0, -1)), /truncated/);
for (const offset of [0, 8, 20, 22, 28, 32, 34, 36]) {
  const bad = buffer.slice();
  new Uint8Array(bad)[offset] ^= 1;
  assert.throws(() => decodeWave(bad));
}
const stereo = encodeWave(Float32Array.of(1, -1, 0.5, 0.25)).buffer;
const view = new DataView(stereo);
view.setUint16(22, 2, true);
view.setUint32(28, RATE * 4, true);
view.setUint16(32, 4, true);
assert.deepEqual(decodeWave(stereo).noisy, Float32Array.of(-1 / 65536, 0.375));

const field = spectrum(x, y, 16, 160);
const first = intensities(field, 0),
  second = intensities(field, 1);
const brightest = (data) =>
  Array.from({ length: 160 }, (_, i) => i).sort((a, b) => data[b * 16 + 8] - data[a * 16 + 8])[0];
assert(Math.abs(brightest(first) / 160 - frequencyY(1000)) < 0.02);
assert(Math.abs(brightest(second) / 160 - frequencyY(2500)) < 0.02);
const inverse = Float32Array.from(x, (s) => -s);
assert(intensities(spectrum(x, inverse, 30, 100), 0.5).every((v) => v === 0));
const mix = mixAudio(x, y, 0.37);
const direct = intensities(spectrum(mix, mix, 16, 160), 0);
const analytic = intensities(field, 0.37);
assert(direct.every((v, i) => Math.abs(v - analytic[i]) <= 1));
console.log("PCM, resampling, spectral bands, phase-aware display blend and SI-SDR passed.");
