import { RATE } from "./engine.mjs";

// Microphone requests are made only in the explicit "Start mic" click path.
// Stop late-arriving streams too, including permission prompts dismissed after close.
export function installLive({ $, t, player, processor, assets, current, notify }) {
  let active = null;
  const dialog = $("liveDialog");

  function paint(session = null) {
    const ready = Boolean(session?.node);
    $("monitor").disabled = $("bypass").disabled = !ready;
    $("mic").disabled = $("loopClip").disabled = Boolean(session);
    $("stopLive").disabled = !session;
    $("bypass").setAttribute("aria-pressed", String(Boolean(session?.bypass)));
    $("monitor").setAttribute("aria-pressed", String(Boolean(session?.enabled)));
  }

  function stop(message = "liveIdle") {
    const session = active;
    active = null;
    if (session) {
      session.media?.getTracks().forEach((track) => track.stop());
      session.input?.disconnect();
      if (session.node) {
        session.node.port.onmessage = null;
        session.node.port.close();
        session.node.disconnect();
      }
      session.gate?.disconnect();
      if (session.context.state !== "closed") session.context.close().catch(() => {});
    }
    paint();
    $("meterInput").value = $("meterOutput").value = 0;
    $("liveStatus").textContent = t(message);
  }

  async function start(microphone) {
    if (active || !dialog.open) return;
    const source = current();
    if (!source?.noisy) return;
    let session;
    try {
      const context = new AudioContext({ sampleRate: RATE, latencyHint: "interactive" });
      session = { context, microphone, enabled: !microphone, bypass: false, wet: source.mix };
      active = session;
      paint(session);
      $("liveStatus").textContent = t("liveStarting");
      if (
        context.sampleRate !== RATE ||
        !context.audioWorklet ||
        (microphone && !navigator.mediaDevices?.getUserMedia)
      ) {
        stop("noLive");
        return;
      }
      await context.resume();
      if (active !== session) return;
      // A file: page has an opaque origin in Chromium. A blob:null worklet
      // cannot be loaded there. The module here contains bundled code only.
      const url = "data:application/javascript;charset=utf-8," + encodeURIComponent(processor);
      await context.audioWorklet.addModule(url, { credentials: "omit" });
      if (active !== session) return;
      const module = await WebAssembly.compile(assets.binary);
      if (active !== session) return;
      if (microphone) {
        const media = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          },
        });
        if (active !== session || !dialog.open || document.hidden) {
          media.getTracks().forEach((track) => track.stop());
          if (active === session) stop();
          return;
        }
        session.media = media;
        for (const track of media.getTracks()) {
          track.addEventListener(
            "ended",
            () => {
              if (active === session) stop();
            },
            { once: true }
          );
        }
        session.input = context.createMediaStreamSource(media);
      } else {
        const input = context.createBufferSource();
        // Populate first. A source may capture the audio buffer on assignment.
        const clip = context.createBuffer(1, source.noisy.length, RATE);
        clip.copyToChannel(source.noisy, 0);
        input.buffer = clip;
        input.loop = true;
        session.input = input;
      }
      const node = new AudioWorkletNode(context, "hopmask-live", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        channelCount: 1,
        channelCountMode: "explicit",
        processorOptions: { module, weights: assets.weights[source.model], wet: source.mix },
      });
      session.node = node;
      node.onprocessorerror = (event) => {
        console.warn("HopMask processor", event.message);
        if (active === session) stop("noLive");
      };
      const gate = context.createGain();
      session.gate = gate;
      gate.gain.value = session.enabled ? 1 : 0;
      session.input.connect(node).connect(gate).connect(context.destination);
      if (!microphone) session.input.start();
      node.port.onmessage = ({ data }) => {
        if (active !== session) return;
        const dbLevel = (rms) => Math.max(0, Math.min(1, 1 + Math.log10(rms + 1e-7) / 3));
        $("meterInput").value = dbLevel(data.input);
        $("meterOutput").value = dbLevel(data.output);
        $("liveStatus").textContent =
          t("liveRunning") + " · 16 kHz · " + data.hops + " " + t("blocks");
      };
      paint(session);
    } catch (error) {
      if (session && active !== session) return;
      if (!["NotAllowedError", "NotFoundError", "NotReadableError"].includes(error.name)) {
        console.warn("HopMask live", error.name, error.message);
      }
      stop(microphone ? "liveFail" : "noLive");
    }
  }

  $("live").onclick = () => {
    if (!current()?.noisy) {
      notify(t("loading"));
      return;
    }
    player.pause();
    stop();
    dialog.showModal();
  };
  $("liveClose").onclick = () => {
    stop();
    dialog.close();
  };
  $("loopClip").onclick = () => start(false);
  $("mic").onclick = () => start(true);
  $("stopLive").onclick = () => stop();
  $("bypass").onclick = () => {
    if (!active?.node) return;
    active.bypass = !active.bypass;
    active.node.port.postMessage({ mix: active.bypass ? 0 : active.wet });
    paint(active);
  };
  $("monitor").onclick = () => {
    if (!active?.gate) return;
    active.enabled = !active.enabled;
    active.gate.gain.setTargetAtTime(active.enabled ? 1 : 0, active.context.currentTime, 0.01);
    paint(active);
  };
  dialog.addEventListener("close", () => {
    if (!dialog.open) stop();
  });
  dialog.addEventListener("cancel", () => stop());
  window.addEventListener("pagehide", () => stop());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
}
