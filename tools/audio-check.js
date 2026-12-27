// Run the bundled processor itself on a fixed OfflineAudioContext timeline.
async ({ wasm, weights, audio, wet }) => {
  const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const data = Float32Array.from(audio);
  const delay = 256;
  const n = Math.ceil((data.length + delay) / 128) * 128;
  const context = new OfflineAudioContext(1, n, 16000);
  const script = document.getElementById("worklet-code").textContent;
  const url = "data:application/javascript;charset=utf-8," + encodeURIComponent(script);
  await context.audioWorklet.addModule(url, { credentials: "omit" });
  const module = await WebAssembly.compile(bytes(wasm));
  const processor = new AudioWorkletNode(context, "hopmask-live", {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    channelCount: 1,
    channelCountMode: "explicit",
    processorOptions: { module, weights: bytes(weights), wet },
  });
  const source = context.createBufferSource();
  const clip = context.createBuffer(1, n, 16000);
  clip.copyToChannel(data, 0);
  source.buffer = clip;
  source.connect(processor).connect(context.destination);
  source.start();
  const output = await context.startRendering();
  return Array.from(output.getChannelData(0).slice(0, data.length + delay));
};
