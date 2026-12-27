// Install before navigating. The test never asks a device for audio.
(() => {
  const records = { requests: 0, tracks: [], ready: false };
  const media = navigator.mediaDevices;
  if (!media) return;
  Object.defineProperty(media, "getUserMedia", {
    value: async () => {
      records.requests++;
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
      return sink.stream;
    },
  });
  records.ready = true;
  window.fakeInput = records;
})();
