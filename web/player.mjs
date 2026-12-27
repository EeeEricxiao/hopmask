// Synchronous sources share a start time. Revisited models run as muted
// voices on the same clock, so A/B comparisons only change gains.
import { RATE } from "./engine.mjs";

export function gains(track, wet) {
  switch (track) {
    case "noisy":
      return [1, 0, 0];
    case "enhanced":
      return [1 - wet, wet, 0];
    case "removed":
      return [wet, -wet, 0];
    case "clean":
      return [0, 0, 1];
    default:
      throw new Error("Unknown track");
  }
}

export class Audition {
  constructor(redraw) {
    this.redraw = redraw;
    this.context = null;
    this.offset = 0;
    this.loop = false;
    this.nodes = [];
    this.track = "enhanced";
    this.wet = 1;
    this.epoch = 0;
    this.duration = 0;
  }

  setClip(noisy, clean) {
    this.pause();
    this.voices = new Map([["noisy", noisy]]);
    if (clean) this.voices.set("clean", clean);
    this.buffers = new Map();
    this.duration = noisy.length / RATE;
    this.offset = 0;
  }

  select(model, enhanced) {
    if (!this.voices.has(model)) {
      if (this.playing) throw new Error("Pause before adding a new voice");
      if (this.voices.get("noisy").length !== enhanced.length) throw new Error("Length mismatch");
      this.voices.set(model, enhanced);
    }
    this.model = model;
    this.setMix(this.track, this.wet);
  }

  scale(name, factors) {
    if (name === "noisy") return factors[0];
    if (name === "clean") return factors[2];
    return name === this.model ? factors[1] : 0;
  }

  get playing() {
    return this.nodes.length !== 0;
  }

  get position() {
    if (!this.playing) return this.offset;
    const p = this.context.currentTime - this.origin;
    return this.loop ? p % this.duration : Math.min(this.duration, p);
  }

  setMix(track, wet) {
    this.track = track;
    this.wet = wet;
    const factors = gains(track, wet);
    const now = this.context?.currentTime;
    this.nodes.forEach(({ name, level }) => {
      level.gain.setTargetAtTime(this.scale(name, factors), now, 0.004);
    });
  }

  setLoop(value) {
    if (this.playing) this.origin = this.context.currentTime - this.position;
    this.loop = value;
    for (const { source } of this.nodes) source.loop = value;
    this.redraw();
  }

  pause() {
    this.epoch++;
    cancelAnimationFrame(this.animation);
    if (!this.playing) return;
    this.offset = this.position;
    for (const { source, level } of this.nodes) {
      source.stop();
      source.disconnect();
      level.disconnect();
    }
    this.nodes = [];
    this.redraw();
  }

  seek(position) {
    const resume = this.playing;
    if (resume) this.pause();
    this.offset = Math.min(this.duration, Math.max(0, position));
    if (resume) this.start();
    this.redraw();
  }

  async toggle() {
    if (this.playing) {
      this.pause();
      return;
    }
    if (!this.voices) return;
    const epoch = ++this.epoch;
    if (!this.context) this.context = new AudioContext();
    await this.context.resume();
    if (epoch !== this.epoch) return;
    for (const [name, audio] of this.voices) {
      if (this.buffers.has(name)) continue;
      const buffer = this.context.createBuffer(1, audio.length, RATE);
      buffer.copyToChannel(audio, 0);
      this.buffers.set(name, buffer);
    }
    this.start();
  }

  start() {
    if (this.offset >= this.duration) this.offset = 0;
    const context = this.context;
    const scales = gains(this.track, this.wet);
    this.nodes = Array.from(this.buffers, ([name, buffer]) => {
      const source = context.createBufferSource();
      const level = context.createGain();
      source.buffer = buffer;
      source.loop = this.loop;
      level.gain.value = this.scale(name, scales);
      source.connect(level).connect(context.destination);
      return { name, source, level };
    });
    const now = context.currentTime;
    this.origin = now - this.offset;
    for (const { source } of this.nodes) source.start(now, this.offset);
    const tick = () => {
      if (!this.playing) return;
      if (!this.loop && this.position >= this.duration) {
        this.pause();
        this.offset = 0;
        this.redraw();
        return;
      }
      this.redraw();
      this.animation = requestAnimationFrame(tick);
    };
    tick();
  }
}
