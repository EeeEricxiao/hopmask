// Node reference runner. Stdin and stdout are mono, little-endian float32.
import { readFileSync } from "node:fs";
import { HopEngine, HOP } from "../web/engine.mjs";

const [wasm, weights, mode] = process.argv.slice(2);
const module = new WebAssembly.Module(readFileSync(wasm));
const engine = new HopEngine(module, readFileSync(weights));
const input = readFileSync(0);
if (input.length % 4) throw new Error("incomplete float at EOF");
const x = new Float32Array(input.buffer, input.byteOffset, input.length / 4);
if (mode === "--timings") {
  if (!x.length || x.length % HOP) throw new Error("expected complete timing blocks");
  const times = new Float64Array(x.length / HOP);
  for (let i = 0; i < 1024; i++) {
    engine.block.set(x.subarray(0, HOP));
    engine.process();
  }
  engine.reset();
  for (let i = 0; i < times.length; i++) {
    const block = x.subarray(i * HOP, (i + 1) * HOP);
    const start = performance.now();
    engine.block.set(block);
    engine.process();
    times[i] = (performance.now() - start) * 1000;
  }
  process.stdout.write(JSON.stringify(Array.from(times)));
} else {
  const y = engine.enhance(x);
  process.stdout.write(Buffer.from(y.buffer));
}
