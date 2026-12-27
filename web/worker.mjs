import { HopEngine, RATE, tracePlan } from "./engine.mjs";
import { decodeWave } from "./wave.mjs";
import { spectrum } from "./spectrum.mjs";

// One worker per page, holding no file handles and no access to DOM state.
let wasm;
let engine;
let selected;
self.onmessage = ({ data }) => {
  const { id, kind } = data;
  try {
    if (kind === "init") {
      wasm = new WebAssembly.Module(data.binary);
      self.postMessage({ kind: "ready" });
      return;
    }
    if (kind === "decode") {
      const decoded = decodeWave(data.buffer);
      self.postMessage({ kind: "file", id, ...decoded }, [decoded.noisy.buffer]);
      return;
    }
    if (kind !== "run") throw new Error("request");
    if (!engine || data.model !== selected) {
      engine = new HopEngine(wasm, data.weights);
      selected = data.model;
    }
    const trace = tracePlan(data.noisy.length);
    const t0 = performance.now();
    const enhanced = engine.enhance(
      data.noisy,
      (done, n) => {
        if (n > RATE * 5) self.postMessage({ kind: "progress", id, fraction: done / n });
      },
      trace
    );
    const elapsed = performance.now() - t0;
    const field = spectrum(data.noisy, enhanced);
    self.postMessage({ kind: "result", id, enhanced, field, trace, elapsed }, [
      enhanced.buffer,
      field.basis.buffer,
      trace.indices.buffer,
      trace.frames.buffer,
    ]);
  } catch (error) {
    self.postMessage({ kind: "error", id, stage: kind, message: error.message });
  }
};
