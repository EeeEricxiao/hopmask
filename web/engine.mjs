// The same adapter runs in a worker, an AudioWorklet processor and Node.
export const HOP = 128;
export const RATE = 16000;
export const BINS = 257;
export const BIN_VALUES = 14;
export const FRAME_VALUES = BINS * BIN_VALUES;

// Sample complete filter equations at up to 256 hops, at most 3.52 MiB
// per cached model. The flush is only a synthesis detail and is omitted.
export function tracePlan(length) {
  const hops = Math.ceil(length / HOP);
  const n = Math.min(hops, 256);
  const indices = Uint32Array.from({ length: n }, (_, i) =>
    n === 1 ? 0 : Math.round((i * (hops - 1)) / (n - 1))
  );
  return { indices, frames: new Float32Array(n * FRAME_VALUES) };
}

export class HopEngine {
  constructor(module, weights) {
    if (!(weights instanceof Uint8Array)) throw new TypeError("Expected weight bytes");
    const wasm = module instanceof WebAssembly.Module ? module : new WebAssembly.Module(module);
    this.api = new WebAssembly.Instance(wasm).exports;
    const api = this.api;
    if (weights.length > api.hm_capacity()) throw new Error("Oversized model");
    // Acquiring the weight buffer or loading the network may grow linear memory.
    const offset = api.hm_weights();
    new Uint8Array(api.memory.buffer, offset, weights.length).set(weights);
    if (api.hm_load(weights.length)) throw new Error("Invalid HopMask weights");
    this.block = new Float32Array(api.memory.buffer, api.hm_audio(), HOP);
    this.diagnostics = new Float32Array(api.memory.buffer, api.hm_trace(), FRAME_VALUES);
  }

  reset() {
    if (this.api.hm_reset()) throw new Error("Engine reset failed");
  }

  // In place, one hop of alignment delay. No allocation on the hot path.
  process() {
    if (this.api.hm_process()) throw new RangeError("Invalid PCM input");
  }

  enhance(samples, progress, trace) {
    this.reset();
    const n = samples.length;
    let frame = 0;
    const out = new Float32Array(n);
    const block = this.block;
    for (let p = 0; p < n + HOP; p += HOP) {
      const take = Math.max(0, Math.min(HOP, n - p));
      for (let j = 0; j < take; j++) block[j] = samples[p + j];
      block.fill(0, take);
      if (trace && p / HOP === trace.indices[frame]) {
        if (this.api.hm_process_traced()) throw new RangeError("Invalid PCM input");
        trace.frames.set(this.diagnostics, FRAME_VALUES * frame++);
      } else {
        this.process();
      }
      if (p) {
        const length = Math.min(HOP, n - p + HOP);
        for (let j = 0; j < length; j++) out[p - HOP + j] = block[j];
      }
      if (progress && p % (64 * HOP) === 0) progress(Math.min(p, n), n);
    }
    return out;
  }
}
