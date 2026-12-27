import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { HOP, HopEngine } from "../web/engine.mjs";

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
console.log("WASM buffers, weight integrity, reset, boundaries and independent instances passed.");
