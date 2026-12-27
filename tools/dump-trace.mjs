// Node bridge for the PyTorch check in tools/diagnostics.py.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { HopEngine, HOP, RATE, BINS, tracePlan } from "../web/engine.mjs";
import { readCell, gainMap, gainDb, locate } from "../web/trace.mjs";

const [wasm, weights] = process.argv.slice(2);
const engine = new HopEngine(readFileSync(wasm), readFileSync(weights));
const input = readFileSync(0);
const samples = new Float32Array(input.buffer, input.byteOffset, input.byteLength / 4);
for (const length of [0, 1, HOP, HOP + 1, HOP * 256, HOP * 257 - 1, 60 * RATE]) {
  const { indices, frames } = tracePlan(length);
  assert.equal(indices.length, Math.min(256, Math.ceil(length / HOP)));
  if (!length) continue;
  assert.equal(indices[0], 0);
  assert.equal(indices.at(-1), Math.ceil(length / HOP) - 1);
  assert(indices.every((v, i) => i === 0 || v > indices[i - 1]));
  assert(frames.byteLength < 4 * 1024 * 1024);
}
const plain = engine.enhance(samples);
const trace = tracePlan(samples.length);
const observed = engine.enhance(samples, undefined, trace);
assert.deepEqual(observed, plain);
const map = gainMap(trace);
assert.equal(map.pixels.length, map.width * BINS * 4);
assert.equal(gainDb(0, 0), null);
assert.equal(gainDb(1, 1), 0);
assert.equal(gainDb(1, 0), -Infinity);
assert.throws(() => readCell(trace, -1, 0), RangeError);
assert.throws(() => readCell(trace, 0, BINS), RangeError);
for (let frame = 0; frame < map.width; frame++) {
  for (let bin = 0; bin < BINS; bin++) {
    const coords = locate((frame + 0.5) / map.width, 1 - (bin + 0.5) / BINS, map.width);
    assert.equal(coords[0], frame);
    assert.equal(coords[1], bin);
    const { taps, output, hop } = readCell(trace, frame, bin);
    assert.equal(hop, trace.indices[frame]);
    for (const i of [0, 1]) {
      const sum = taps.reduce((value, tap) => Math.fround(value + tap.product[i]), 0);
      assert(sum === output[i]);
    }
  }
}
const memory = engine.api.memory.buffer;
engine.reset();
assert(engine.diagnostics.every((x) => x === 0));
assert.equal(engine.api.memory.buffer, memory);
for (const data of [Uint32Array.of(trace.indices.length), trace.indices, trace.frames]) {
  process.stdout.write(Buffer.from(data.buffer));
}
