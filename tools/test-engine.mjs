import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { HOP, HopEngine } from "../web/engine.mjs";
import { LiveAdapter } from "../web/live-dsp.mjs";

const [wasm, weights] = process.argv.slice(2);
const module = new WebAssembly.Module(readFileSync(wasm));
const blob = readFileSync(weights);
assert.deepEqual(WebAssembly.Module.imports(module), []);
const instance = new WebAssembly.Instance(module).exports;
assert.notEqual(instance.hm_process(), 0);
assert.notEqual(instance.hm_reset(), 0);
assert.notEqual(instance.hm_load(0), 0);
assert.notEqual(instance.hm_load(instance.hm_capacity() + 1), 0);
assert.throws(() => new HopEngine(module, new Uint8Array(instance.hm_capacity() + 1)), /Oversized/);
const damaged = Uint8Array.from(blob);
damaged[2634] ^= 0x01;
assert.throws(() => new HopEngine(module, damaged), /Invalid/);

const engine = new HopEngine(module, blob);
const memory = engine.api.memory.buffer;
const other = new HopEngine(module, blob);
const zeros = new Float32Array(1201);
assert.deepEqual(engine.enhance(zeros), zeros);
for (const n of [0, 1, 127, 128, 129, 255, 256, 257, 2048, 9301]) {
  const x = Float32Array.from(
    { length: n },
    (_, i) => 0.35 * Math.sin(0.017 * i) + 0.1 * Math.sin(0.005 * i * i)
  );
  const before = x.slice();
  const y = engine.enhance(x);
  assert.equal(y.length, n);
  assert.deepEqual(x, before);
  assert.deepEqual(y, engine.enhance(x));
  assert.deepEqual(y, other.enhance(x));
  assert(y.every(Number.isFinite));
}
engine.reset();
other.reset();
for (const invalid of [-17, Infinity, -Infinity, NaN]) {
  engine.block[HOP - 1] = invalid;
  assert.throws(() => engine.process(), RangeError);
}
for (let i = 0; i < 128; i++) {
  const input = Float32Array.from({ length: HOP }, (_, j) => Math.sin((HOP * i + j) * 0.234));
  engine.block.set(input);
  other.block.set(input);
  engine.process();
  other.process();
  assert.deepEqual(engine.block, other.block);
}
assert.equal(memory, engine.api.memory.buffer);
for (const wet of [0, 0.4, 1]) {
  const adapter = new LiveAdapter(engine, wet);
  const raw = Float32Array.from({ length: 6971 }, (_, i) => 0.4 * Math.cos(i * 0.086));
  const ref = other.enhance(raw);
  const input = new Float32Array(raw.length + 2 * HOP);
  input.set(raw);
  const out = new Float32Array(input.length);
  let p = 0;
  for (let j = 0; p < out.length; j++) {
    const n = [17, 43, 128, 96, 512, 1][j % 6];
    adapter.process(input.subarray(p, p + n), out.subarray(p, p + n));
    p += n;
  }
  assert(out.slice(0, 2 * HOP).every((v) => v === 0));
  assert(ref.every((y, i) => Math.abs(out[i + 2 * HOP] - ((1 - wet) * raw[i] + wet * y)) < 1e-6));
  assert.equal(adapter.levels().hops, Math.floor(input.length / HOP));
  assert.equal(adapter.levels().input, 0);
}
console.log("Live adapter dry, wet and blended alignment passed with variable block sizes.");
console.log("WASM buffers, weight integrity, reset, boundaries and independent instances passed.");
