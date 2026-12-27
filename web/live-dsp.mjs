// Two blocks of alignment from input to output. One is the model alignment,
// the other lets us handle even non-128-sample render quanta without gaps.
import { HOP } from "./engine.mjs";

export class LiveAdapter {
  constructor(engine, wet = 1) {
    this.engine = engine;
    engine.reset();
    this.dry = new Float32Array(HOP);
    this.prior = new Float32Array(HOP);
    this.wet = new Float32Array(HOP);
    this.i = 0;
    this.mix = wet;
    this.target = wet;
    this.hops = 0;
    this.inputEnergy = 0;
    this.outputEnergy = 0;
    this.count = 0;
  }

  process(input, output) {
    const block = this.engine.block;
    for (let k = 0; k < output.length; k++) {
      const x = input ? input[k] : 0;
      this.mix += (this.target - this.mix) * 0.02;
      const y = (1 - this.mix) * this.dry[this.i] + this.mix * this.wet[this.i];
      output[k] = y;
      this.inputEnergy += x * x;
      this.outputEnergy += y * y;
      this.count++;
      block[this.i++] = x;
      if (this.i === HOP) {
        const temp = this.dry;
        this.dry = this.prior;
        this.prior = temp;
        this.prior.set(block);
        this.engine.process();
        if (this.hops > 0) this.wet.set(block);
        this.i = 0;
        this.hops++;
      }
    }
  }

  levels() {
    const n = Math.max(1, this.count);
    const message = {
      input: Math.sqrt(this.inputEnergy / n),
      output: Math.sqrt(this.outputEnergy / n),
      hops: this.hops,
    };
    this.count = this.inputEnergy = this.outputEnergy = 0;
    return message;
  }
}
