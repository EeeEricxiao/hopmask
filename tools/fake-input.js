// Install before navigating. The test never asks a device for audio.
(() => {
  const records = {
    requests: 0,
    tracks: [],
    ready: false,
    deny: false,
    defer: false,
    runs: 0,
    starts: 0,
  };
  const send = Worker.prototype.postMessage;
  Worker.prototype.postMessage = function (message, ...args) {
    if (message.kind === "run") records.runs++;
    return send.call(this, message, ...args);
  };
  if (typeof AudioBufferSourceNode !== "undefined") {
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      records.starts++;
      return start.apply(this, args);
    };
  }
  const media = navigator.mediaDevices;
  if (!media) return;
  Object.defineProperty(media, "getUserMedia", {
    value: async () => {
      records.requests++;
      if (records.deny) throw new DOMException("Simulated refusal", "NotAllowedError");
      const context = new AudioContext();
      const source = context.createOscillator();
      const sink = context.createMediaStreamDestination();
      source.frequency.value = 365;
      source.connect(sink);
      source.start();
      const track = sink.stream.getAudioTracks()[0];
      records.tracks.push(track);
      const stop = track.stop.bind(track);
      track.stop = () => {
        stop();
        source.stop();
        context.close();
      };
      if (records.defer) {
        await new Promise((resolve) => {
          records.release = resolve;
        });
      }
      return sink.stream;
    },
  });
  records.ready = true;
  window.fakeInput = records;
})();
