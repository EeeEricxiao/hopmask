# External reference plan

Added while the second training seed was in progress, after fixing the
[primary design](protocol.md) and before computing any official test
scores. This is a supplementary systems comparison. It does not change
model selection, the primary endpoint or the prespecified controls.

## Which system?

Use [Xiph RNNoise v0.2](https://github.com/xiph/rnnoise/releases/tag/v0.2)
with its distributed default model. The release archive contains the C
sources and parameters. No retraining, model switching, VAD gating by the
host or parameter tuning. The original hybrid signal-processing and recurrent
design is described by [Valin (2018)](https://arxiv.org/abs/1709.08243).
The released version has evolved since that paper.

The local run uses the original C files from the RNNoise release archive,
MSVC 19.44 x64 with the SSE/SSE2 path and precise floating point. This
comparison concerns audio quality. No throughput comparison is intended.
Third-party code and parameters are obtained separately and are not
redistributed here.

The [adapter check](../experiments/check_rnnoise.py) also compiles the
[upstream demo](https://github.com/xiph/rnnoise/blob/v0.2/examples/rnnoise_demo.c)
as an independent executable. Its output matched the adapter after the
same truncation to signed PCM16 across **2,061,120 samples** from one
broadband probe and 16 evenly spaced validation recordings. This includes
the tail supplied by the host. The check accounts for the demo skipping
one output block. The study compensates the measured two blocks.

## Two input paths

Keep the targets, utterance boundaries, level and 16 kHz scoring pipeline
identical to the paired study. Evaluate both paths on all 824 noisy test files.

| Label | Signal given to the RNNoise adapter | Return path |
| --- | --- | --- |
| `native48` | Original noisy 48 kHz mono PCM16 converted to float32 | Filter at 48 kHz, downsample to 16 kHz |
| `shared16` | The same 16 kHz noisy float32 waveform as HopMask | Upsample to 48 kHz, filter, downsample to 16 kHz |

The first path preserves the baseline's native bandwidth. The second matches
the information available to the input model and adds a resampling round trip.
Use SciPy polyphase resampling with a Kaiser window (β = 8.6), as in corpus
preparation. Verify that downsampling the original noisy channel reproduces
the cached one sample for sample. Resampling is offline, outside the streaming
models. It has no role in reported per-hop compute.

## Alignment and scoring

1. Create fresh upstream state per utterance. Multiply normalized samples by
   32,768 before calling the floating-point API. Do not quantize its output.
2. Right-pad the last block to 480 samples and supply two more zero blocks.
   The [v0.2 implementation](https://github.com/xiph/rnnoise/blob/v0.2/src/denoise.c)
   uses previous analysis samples and a delayed spectrum. Remove a fixed
   960 samples at 48 kHz (20 ms), then trim to the original duration. The
   check uses the peak absolute cross-correlation on three deterministic
   broadband signals of lengths 48,000, 48,001 and 47,993. All gave lag 960.
   No speech reference or per-file delay search is used for alignment.
3. Divide by 32,768, resample and check length. Compute zero-mean SI-SDR,
   uncentred SNR and standard STOI with the same [metric code](../experiments/metrics.py).
4. Report paired changes for the primary HopMask fit relative to each path.
   Use the same fixed-speaker bootstrap as the main study. Report the two
   paths separately, including cases in which either one wins.

The models differ in training data, objectives, sampling rate, delay, signal
processing and intended deployment. The RNNoise training pipeline was not
audited for overlap with this corpus. Waveform metrics penalize phase and
spectral changes including intentional filtering. These measurements do not
rank general speech quality or listener preference. Only the retrained
internal controls directly test the choice of filter head.

## Reproduction

Use the [release tarball](https://github.com/xiph/rnnoise/releases/download/v0.2/rnnoise-0.2.tar.gz)
rather than the auto-generated source snapshot. The [build helper](../experiments/build_rnnoise.py)
checks SHA-256 `90fce4b00b9ff24c08dbfe31b82ffd43bae383d85c5535676d28b0a2b11c0d37`.
Compile from the repository root with a C compiler, using the x64 Native
Tools prompt on Windows. Use a new output directory.

```sh
python -m experiments.build_rnnoise rnnoise-0.2.tar.gz build/reference
python -m experiments.check_rnnoise build/reference --archives data
python -m experiments.rnnoise build/reference/librnnoise.so
python -m experiments.rnnoise build/reference/librnnoise.so --split test \
  --cache data/16k --archives data --output study/reference
python -m experiments.reference_report
```

On Windows use `build/reference/rnnoise.dll`. On macOS the shared library
is `build/reference/librnnoise.dylib`. Only load trusted local libraries.
The calibration command works without any speech data.
