# Runtime guide

All engines share the [same signal-processing equations](method.md).
Model input is mono 16 kHz float32, conventionally in [−1, 1]. There is no
automatic gain control in the model. Output can exceed full scale. Limit or
clip deliberately when converting back to an integer format.

## State and buffers

The [Python example](../README.md#python) and [Rust example](../README.md#rust-library)
use the length-preserving adapter. Keep one stream for each source.

| Operation | Contract |
| --- | --- |
| `push` | Accept any number of input samples. Emit aligned full hops, retaining at most 255 pending samples. |
| `pending` | Number of samples that would be emitted by ending the stream now. |
| `finish` | Flush exactly that many, even for very short or empty recordings. A second call is an error. |
| `reset` | Discard pending output and clear state. Call before reuse, after draining the previous source if its tail matters. |

A Rust host can use `stream.output_len(incoming)` for a precise buffer size.
For callbacks up to `N` samples, a scratch buffer of `max(N + 128, 255)`
covers both push and finish. A failed push leaves the state unchanged.
The arbitrary-chunk APIs validate input type and range, rejecting nonfinite
values and magnitudes above 16. See [segments.rs](../rust/examples/segments.rs)
for a fixed scratch buffer with 10 ms packets.

The lower-level `Processor::process_hop` accepts exactly 128 samples. Its
first result covers negative time. A file host drops that result, sends a
final extra block of silence and removes padding. PyTorch's `model.step`
does this for one or more whole hops and returns the state explicitly.
Its batch order must remain fixed. It expects the caller to provide finite
normalized audio. `model.enhance` handles padding and alignment internally.

## What sits on the audio thread?

The native library has no crate dependencies. Model loading decodes the
parameters into output-lane tiles and precomputes FFT twiddles and windows.
A matrix tile holds 16 output rows. The inner loop applies one scalar input
to all lanes before advancing to the next input. This preserves the
accumulation order inside a dot product and allows SIMD code generation.
The GRU uses PyTorch gate order (reset, update, candidate), applying the reset
gate to the candidate's recurrent affine output, including its recurrent bias.

The [allocation measurement](runtime/memory.json) uses a separate test host
with a counting Rust global allocator. The shipping library does not install
an allocator. On Windows x64 with Rust 1.91.1 the main model measured

| Component | Bytes |
| --- | ---: |
| Portable file | 1,395,648 |
| Retained heap storage after loading, shared by streams | 1,409,048 |
| Inline `Processor` | 13,848 |
| Inline `Stream` including its processor | 14,376 |
| Optional per-hop inspection destination | 14,392 |
| One loaded WebAssembly linear memory | 4,653,056 |

The Rust test includes 1,024 fixed blocks, alternating regular and traced
calls, plus 1,024 packet sizes varying from 1 to 160, with restarts and
flushes. It recorded zero processing allocations for each of the three
models. Dropping all instances released the measured retained bytes.
No WebAssembly buffer grew during 2,048 calls per model in Node. These
are measurements for these builds. They exclude native stack scratch,
allocator bookkeeping, runtime overhead and the host's own audio buffers.
The WebAssembly reservation includes scratch, a model upload area and state.
It cannot be compared directly with native retained allocations.

## WebAssembly host contract

Use one instance per active source. Reuse a compiled `WebAssembly.Module`
across instances. The [JS adapter](../web/engine.mjs) demonstrates loading
and calling the standalone `wasm32-unknown-unknown` SIMD build. All pointers
below are byte offsets in exported `memory`. Reacquire typed array views
after requesting initial buffers and after loading a model.

| Export | Meaning |
| --- | --- |
| `hm_capacity()` | Maximum permitted byte length of a portable model |
| `hm_weights()` | Writable model staging buffer |
| `hm_load(n)` | Validate the first `n` bytes, select a fresh processor and clear the audio and trace buffers |
| `hm_reset()` | Clear audio, trace and per-stream state without reloading weights |
| `hm_audio()` | In-place input/output buffer of 128 float32 values |
| `hm_process()` | Advance one hop, replacing input with delayed output |
| `hm_process_traced()` | Same output and state transition, with one captured filter trace |
| `hm_trace()` | Read-only location of the most recently captured trace |

Status-returning operations use 0 for success. For loading, −1 means an
oversized input and −2 means malformed weights. Processing returns −1
before load and −2 for invalid input samples. Reset returns −1 before load.
Check every status. A rejected operation retains the previous valid state.
Never mutate the trace or write outside a staging buffer.

For bin `k`, read 14 consecutive floats starting at float index `14*k`.
Consecutive pairs represent real and imaginary components. Pairs 0–2 are
the current and two phase-aligned old spectra. Pairs 3–5 are the actual
bounded multipliers, with absent terms zeroed. Pair 6 is the sum after
enforcing real DC and Nyquist. A plain processing call does not refresh the
trace. Copy it before the next traced call or reset.

The [worklet adapter](../web/live-dsp.mjs) accepts different render quantum
lengths, following the [Web Audio processor contract](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process).
A two-hop dry path stays aligned during bypass. A 16 kHz context and a
secure origin are necessary for live use. Browser support for local file
origins and microphone permissions varies. File processing uses a worker
and also works in a browser without audio playback if WebAssembly SIMD
and workers are available.

## Portable parameter format, version 1

All words and floats are little-endian. Each decoder verifies bounds before
reading the payload. A file only selects one of three fixed network heads.

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | 8 bytes | ASCII `HOPMASK` followed by byte `0x01` |
| 8 | u32 | Sample rate 16,000 |
| 12 | u32 | Hop 128 |
| 16 | u32 | Real outputs per band `o` in {1, 2, 6} |
| 20 | u32 | Float count `347728 + 196 * o` |
| 24 | u32 | CRC-32 of the payload, as in `zlib.crc32` |
| 28 | u32 | Reserved, must be zero |
| 32 | f32 array | Contiguous row-major parameters |

No trailing bytes. All parameters must be finite, with absolute value at
most 256. The checksum detects accidental corruption. Use a trusted source
and the release's SHA-256 manifest for downloaded archives.

The exact serialization order is [`NAMES` in weights.py](../src/hopmask/weights.py).
For an affine layer with input size $d$ and output size $h$, store the
$h\times d$ matrix then its length-$h$ bias. For a GRU layer store the
$3h\times d$ input and $3h\times h$ recurrent matrices, then the corresponding
two length-$3h$ bias vectors.

1. Encoder affine 512 → 128, then length-128 layer norm weight and bias.
2. Two GRU layers, each 128 → 128.
3. Scatter affine 128 → 512.
4. Shared local GRU 56 → 48.
5. Two readout affines, 48 → 48 and 48 → $4o$.

## Numerical acceptance

Training and validation selection use single-precision FFTs. An early
deployment check on an alternating-sign tone exposed drift from tiny bins
near strong energy peaks. For portable inference PyTorch, Rust and
WebAssembly accumulate the transform in float64 and cast its output back to
float32. Weights, features, network and stream state remain float32.
The [validation precision audit](runtime/precision.csv) compares both modes
of the primary weights. Maximum absolute SI-SDR and SNR changes were each
below 0.00001 dB on those 770 recordings.

For each model the comparison covers all 770 validation recordings and
16 stress signals including silence, Nyquist, non-integral tails and an empty
stream. Every checked output has the expected sample count. Thresholds are
peak absolute error ≤ 0.0001 and per-signal RMS error ≤ 0.00001 against
PyTorch. Each model was checked on 36,573,729 samples.

| Raw data | Worst native peak | Worst native RMS | Worst WASM peak | Worst WASM RMS |
| --- | ---: | ---: | ---: | ---: |
| [HopMask](runtime/parity.csv) | 3.14e−6 | 5.85e−7 | 4.29e−6 | 7.08e−7 |
| [Phase](runtime/parity-phase.csv) | 2.20e−5 | 3.03e−6 | 2.06e−5 | 2.86e−6 |
| [Gain](runtime/parity-magnitude.csv) | 3.89e−6 | 1.11e−6 | 3.93e−6 | 1.01e−6 |

The [diagnostic check](../tools/diagnostics.py) also compares all complex
operands against PyTorch on a fixed noisy sweep. It recovers multipliers
by applying the learned filter to complex basis vectors, then separately
reconstructs the emitted WASM output exactly from the captured float32
products. For comparison across implementations, error on the unnormalized
spectrum is divided by the larger of one and the sum of the three input
magnitudes. This remains meaningful when large terms cancel to almost zero.

## Compute time per 8 ms hop

The model advances by 128 samples per call. On an Intel Core Ultra 9 275HX
under Windows x64 we ran four trials per engine with 1,024 warm-up hops
and 12,500 measured hops per trial. Each trial starts a new process, resets
the recurrent state after warm-up and replays the same 100 seconds of
validation input. The first engine alternates across trials. Median, p99
and maximum below are in microseconds over **50,000 calls** per row.

| Workload | Engine | Median | p99 | Maximum | Mean compute / hop period |
| --- | --- | ---: | ---: | ---: | ---: |
| No training job | Native Rust | 79.5 | 135.3 | 968.6 | 1.04% |
| No training job | Node + WASM | 129.2 | 219.0 | 1,150.1 | 1.68% |
| Concurrent GPU fit | Native Rust | 89.9 | 205.2 | 1,482.7 | 1.18% |
| Concurrent GPU fit | Node + WASM | 147.7 | 293.8 | 2,725.7 | 1.93% |

[Native timing code](../rust/examples/timings.rs) surrounds `process_hop`.
[Node timing code](../tools/wasm.mjs) includes copying input into the
WebAssembly buffer and calling the engine. The output remains in that buffer.
The builds use Rust 1.91.1 release mode and WebAssembly SIMD on Node 24.24.0.
Neither measurement includes device I/O, playback, startup, a real audio
callback or UI work. No measured call exceeded 8 ms. The maximum in a
finite run cannot bound future scheduling stalls. Model delay and
[host buffering](plugin.md#callback-budget) still apply.

[Reproduce](reproduce.md) · [Per-call times](runtime/timings.csv) ·
[Concurrent run](runtime/loaded/timings.csv) · [Both summaries](tables.md#timing-samples)
