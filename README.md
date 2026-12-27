# HopMask

[![Verify](https://github.com/EeeEricxiao/hopmask/actions/workflows/verify.yml/badge.svg)](https://github.com/EeeEricxiao/hopmask/actions/workflows/verify.yml)
[![License](https://img.shields.io/badge/code%20%2B%20weights-MIT-146849)](LICENSE)
[简体中文](README.zh-CN.md) · [Open the audio lab](https://eeeericxiao.github.io/hopmask/) · [Download](https://github.com/EeeEricxiao/hopmask/releases/latest) · [Study design](study/protocol.md)

**Neural speech denoising in 8 ms hops.** A 349k-parameter recurrent network
learns how to combine the current spectrum with two earlier ones. Run it
in a browser, on a mono CLAP track, in a dependency-free Rust audio
pipeline or in PyTorch.
The trained weights, training code and sample-level checks are included.

[![Interactive speech enhancement lab with aligned input and output spectrograms](study/images/lab.png)](https://eeeericxiao.github.io/hopmask/)

## Hear the difference

1. [Open the lab](https://eeeericxiao.github.io/hopmask/) or
   [save the single HTML file](https://github.com/EeeEricxiao/hopmask/releases/latest/download/hopmask.html)
   for offline use. Choose a recording and press **K** to play.
2. Press **1–4** to hear the original, enhanced signal, removed component
   and clean reference. Switch filters without losing the playback position.
   Drag the mix slider to hear where noise reduction starts to remove speech.
3. Expand **Inside the filter**. Pick a cell or jump to the largest
   contribution from the two previous spectra. The vector sum uses the
   actual multipliers captured from WebAssembly.
4. Drop a WAV into the page and save an enhanced copy. Processing stays
   in your tab. Without a clean target the lab reports a level change.
   The live option uses a 16 kHz AudioWorklet. Microphone monitoring
   starts muted. Use headphones before enabling it.

![Per-bin phase rotations, learned coefficients and the complex output sum](study/images/inspection.png)

## What the model learns

Three independently fitted models share the same features, recurrent context,
crop schedule and training budget. They differ at the output projection.
The smallest control can only change amplitude. The next can rotate phase.
HopMask can also draw on two earlier spectra after compensating their
expected phase advance.

| Filter | Learned output per band | Parameters | Validation SI-SDR gain |
| --- | --- | ---: | ---: |
| Gain only | One real weight | 347,924 | +8.71 dB |
| Phase mask | One complex weight | 348,120 | +8.82 dB |
| HopMask | Three complex weights | 348,904 | +8.94 dB |

These are primary-seed **validation** results on the 770 recordings used
for checkpoint selection. The [study design](study/protocol.md) fixes the
primary seed, endpoint, selection rule and two repeat seeds. The separate
[RNNoise comparison](study/reference.md) documents the effect of giving
a 48 kHz system access to its native input bandwidth.

[Model equations and training loss](study/method.md) ·
[Reproduction guide](study/reproduce.md) ·
[Per-recording scores](study/scores)

## Put it into a project

### CLAP effect

Use the [plugin archive](plugin/README.md) for a mono voice track. The
host's generic view exposes **Denoise mix** and **Bypass**. The plugin
keeps the dry path aligned and the filter warm while bypassed. It reports
1,059 samples of latency at 44.1 kHz and 1,152 samples at 48 kHz. The wet
path is speech-band limited. See the [resampler design and measurements](study/plugin.md).

### Native executable

Download the CLI archive for your platform from the
[release page](https://github.com/EeeEricxiao/hopmask/releases/latest).
Extract it and run the bundled example.

```sh
./hopmask-native hopmask.hm sample-noisy.wav enhanced.wav
```

In PowerShell use `.\hopmask-native.exe`. The CLI accepts mono 16 kHz
PCM16 WAV and refuses to overwrite an existing file. A `--raw` pipe
accepts little-endian float32 samples. See the [CLI guide](rust/USAGE.md)
for the streaming contract. To build from source, run
`cargo build --manifest-path rust/Cargo.toml --release --locked`.

### Python

Install the wheel from the release or run `python -m pip install .` from a
clone using Python 3.10 or later. The wheel contains the primary weights.
No network access is needed at inference time.

```python
import torch
from hopmask import Stream, load_model

torch.set_num_threads(1)
model = load_model()
noisy = torch.randn(16_037, dtype=torch.float32) * 0.05

# A batch of complete recordings has shape [batch, samples].
offline = model.enhance(noisy[None])[0]

# A streaming host can use any packet length.
stream = Stream(model)
parts = [stream.push(packet) for packet in noisy.split(160)]
online = torch.cat([*parts, stream.finish()])
assert online.shape == noisy.shape
torch.testing.assert_close(online, offline, rtol=1e-4, atol=1e-5)
```

The synthetic input above checks the interface. For a recording, run
`hopmask input.wav enhanced.wav`. Use `--model path/to/weights.hm` to
choose a different fit.

### Rust library

Add `hopmask = { path = "path/to/hopmask/rust" }` to the dependencies of
a Rust project. Load a validated model once, then create independent
streams that share its weights.

```rust
use hopmask::{Model, HOP};

fn enhance(bytes: &[u8], audio: &[f32]) -> Result<Vec<f32>, hopmask::Error> {
    let model = Model::from_bytes(bytes)?;
    let mut stream = model.stream();
    let mut scratch = [0.0; 160 + HOP];
    let mut out = Vec::with_capacity(audio.len());
    for packet in audio.chunks(160) {
        let n = stream.push(packet, &mut scratch)?;
        out.extend_from_slice(&scratch[..n]);
    }
    let n = stream.finish(&mut scratch)?;
    out.extend_from_slice(&scratch[..n]);
    Ok(out)
}
```

For fixed-hop hosts use `Processor::process_hop`. Use `process_traced` to inspect
the coefficients and aligned spectra for all 257 bins. See the
[engine and file format](study/runtime.md).

## Deployment limits

- **Delay.** The fixed-hop model shifts output by 128 samples (8 ms). The
  first complete block needs 256 input samples. The browser live adapter
  emits with a 16 ms shift plus system and device latency.
- **Memory.** On Windows x64 the native primary model retains 1.34 MiB of
  shared heap storage. Each `Stream` occupies about 14 KiB. A separate
  [allocation probe](rust/examples/footprint.rs) checks the hot path.
- **State.** Keep the same state across packets from a recording. Reset
  between independent sources. [A 38-minute integration test](study/continuity.md)
  measures the cost of both mistakes.
- **Scope.** A 16 kHz mono speech model can suppress useful audio, including
  speech. Preserve your source. The lab accepts mono or stereo WAV up to
  60 seconds and 32 MiB at 8–96 kHz, converts to mono and exports at 16 kHz.
  Live input depends on the browser and requires a secure context.

## Credits and reuse

[MIT](LICENSE) covers the original code and trained weights. The five demo
pairs, including the sample in the native archive, are adapted from
[Cassia Valentini-Botinhao's VoiceBank + DEMAND corpus](https://doi.org/10.7488/ds/2117)
at the University of Edinburgh. Their [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
terms and changes are listed in [NOTICE.md](NOTICE.md). The full speech
archives and external RNNoise distribution are separate downloads.
