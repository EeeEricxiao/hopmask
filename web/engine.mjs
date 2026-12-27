// The same adapter runs in a worker, an AudioWorklet processor and Node.
export const HOP = 128;
export const RATE = 16000;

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
  }

  reset() {
    if (this.api.hm_reset()) throw new Error("Engine reset failed");
  }

  // In place, one hop of alignment delay. No allocation on the hot path.
  process() {
    if (this.api.hm_process()) throw new RangeError("Invalid PCM input");
  }

  enhance(samples, progress) {
    this.reset();
    const n = samples.length;
    const out = new Float32Array(n);
    const block = this.block;
    for (let p = 0; p < n + HOP; p += HOP) {
      const take = Math.max(0, Math.min(HOP, n - p));
      for (let j = 0; j < take; j++) block[j] = samples[p + j];
      block.fill(0, take);
      this.process();
      if (p) {
        const length = Math.min(HOP, n - p + HOP);
        for (let j = 0; j < length; j++) out[p - HOP + j] = block[j];
      }
      if (progress && p % (64 * HOP) === 0) progress(Math.min(p, n), n);
    }
    return out;
  }
}
