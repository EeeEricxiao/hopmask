import { HopEngine, RATE } from "./engine.mjs";
import { LiveAdapter } from "./live-dsp.mjs";

class LiveFilter extends AudioWorkletProcessor {
  constructor({ processorOptions }) {
    super();
    if (sampleRate !== RATE) throw new Error("Expected 16 kHz AudioContext");
    const { module, weights, wet } = processorOptions;
    this.filter = new LiveAdapter(new HopEngine(module, weights), wet);
    this.port.onmessage = ({ data }) => {
      if (data.mix >= 0 && data.mix <= 1) this.filter.target = data.mix;
    };
  }

  process(inputs, outputs) {
    const out = outputs[0]?.[0];
    if (!out) return true;
    this.filter.process(inputs[0]?.[0], out);
    if (this.filter.count >= RATE / 10) this.port.postMessage(this.filter.levels());
    return true;
  }
}

registerProcessor("hopmask-live", LiveFilter);
