// Measure native allocator requests separately from WASM linear memory.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { HopEngine, HOP } from "../web/engine.mjs";

const [wasm, meter] = process.argv.slice(2);
const models = {
  complex: "src/hopmask/hopmask.hm",
  phase: "study/controls/phase-173.hm",
  magnitude: "study/controls/magnitude-173.hm",
};
const blob = readFileSync(wasm);
const hash = (data) => createHash("sha256").update(data).digest("hex");
const module = new WebAssembly.Module(blob);
const initial = new WebAssembly.Instance(module).exports.memory.buffer.byteLength;
const report = {
  platform: process.platform,
  arch: process.arch,
  node: process.version,
  wasm_sha256: hash(blob),
  linear_initial_bytes: initial,
  models: {},
};
for (const [name, path] of Object.entries(models)) {
  const native = JSON.parse(execFileSync(meter, [path], { encoding: "utf8" }));
  assert.equal(native.processing_allocations, 0);
  const bytes = readFileSync(path);
  const engine = new HopEngine(module, bytes);
  const memory = engine.api.memory.buffer;
  const input = Float32Array.from({ length: HOP }, (_, i) => 0.1 * Math.cos(0.075 * i));
  const hops = 2048;
  for (let i = 0; i < hops; i++) {
    engine.block.set(input);
    if (i % 2 === 0) engine.process();
    else assert.equal(engine.api.hm_process_traced(), 0);
    if ((i + 1) % 64 === 0) engine.reset();
    assert.equal(engine.api.memory.buffer, memory);
  }
  report.models[name] = {
    sha256: hash(bytes),
    file_bytes: bytes.length,
    native,
    wasm: { linear_loaded_bytes: memory.byteLength, hops, grew_after_load: false },
  };
}
console.log(JSON.stringify(report, null, 2));
