# Reproducing the transcription experiment

[Study plan](transcription.md) · [Supplied scores](asr) · [Corpus](https://www.openslr.org/12)
· [Recognizer](https://huggingface.co/facebook/wav2vec2-base-960h)

## Check the numbers locally

With the study environment in [the main guide](reproduce.md), run

```sh
python -m experiments.asr_report --check
```

This recomputes all counts, ratios and reader-pair intervals without
accessing audio, transcripts, the internet or a recognizer. It verifies
reader assignments, case order, condition pairing, reference lengths,
edit counts and input digests for uniqueness. It cannot recover unreported
hypotheses. A new recognition run needs the external assets below.

## Run the systems again

The recognizer and its audio are optional dependencies. The
[model card](https://huggingface.co/facebook/wav2vec2-base-960h) specifies
16 kHz speech and LibriSpeech training. Keep this experiment separate from
training and the VoiceBank score calculation.

1. Build `hopmask-native` and the Xiph RNNoise v0.2 shared library as in
   [the reproduction guide](reproduce.md). Use the primary weights as
   shipped. Set `cli` and `rn` to your local binaries. The C library is
   loaded into the Python process, so use a trusted local build.
2. Use Python 3.12 with NumPy 2.4.6, SciPy 1.18.1 and PyTorch 2.11.0. Add
   `python -m pip install -e '.[asr]'`. The recorded run used SoundFile
   0.13.1, Transformers 4.57.6 and Safetensors 0.8.0.
3. The following optional download fetches only the 346,663,984-byte
   `test-clean.tar.gz` archive from OpenSLR, five small JSON files and a
   377,607,901-byte safetensors model from a fixed Hugging Face revision.
   A [mirror listed by OpenSLR](https://www.openslr.org/12) may also be
   used. Omit `--download` to verify local copies only.

```sh
corpus=data/librispeech/test-clean.tar.gz
model=data/wav2vec2-base-960h
python -m experiments.asr_assets "$corpus" "$model" --download
python -m experiments.asr_cases "$corpus" "$cli" "$rn" runs/asr-local --workers 3
python -m experiments.asr runs/asr-local "$model" runs/asr-results --device cuda
python -m experiments.asr_report --directory runs/asr-results
```

Use `--device cpu` when CUDA is unavailable. Keep at least 5 GB free for the
downloads and cache. `asr_cases` saves a private NPZ for each utterance with
the reference text and 21 float32 waveforms. Do not commit this cache.
The two expensive steps support `--resume` with matching inputs. Their
outputs are checkpointed every ten targets. All model and audio reads
after the explicit download are local. Only `manifest.json`, `edits.csv`
and `summary.json` are distributed.

## Implementation details

- `asr_cases` reads the verified archive sequentially. It never extracts
  paths from the tar file. Float64 preprocessing ends with a cast to
  little-endian float32. The intermittent masker alternates 40–360 ms
  active and 130–670 ms quiet intervals, drawn in integer milliseconds.
  A fair initial coin chooses the first state. The quiet amplitude is 0.04
  of active amplitude before smoothing and global RMS calibration.
- The CLI emits an aligned 16 kHz stream. The RNNoise path uses the
  same Kaiser window and alignment as the [shared-input reference](reference.md).
  WER evaluation checks the stored waveform digests and measured SNR.
  The input digest is over the raw little-endian float32 samples.
- The [recognizer wrapper](../experiments/asr.py) disables training-only
  SpecAugment during model construction. The source checkpoint omits the
  associated training mask vector. With augmentation disabled every model
  key must load. In a CPU comparison, the standard evaluation path and the
  strict path gave identical logits on three two-second synthetic inputs.
- Each batch contains the three systems for a single case, with no padding.
  Use the feature extractor's standard utterance normalization. CTC decoding
  collapses consecutive matching indices **before** removing blank tokens.
  A blank between two matching letters preserves the double letter. A vertical
  bar separates words. An unexpected nonblank special token contributes one
  question mark and increments `unknown`. No noise-specific normalization or
  decoding rules are applied.
- The edit alignment breaks cost ties in favor of substitution, then
  deletion, then insertion, with an exact match taken whenever possible.
  WER and CER are percentages. A row can exceed 100% because insertions
  are allowed. A negative change in WER means fewer errors per reference word.
- Binary-dependent digests and the last bits of resampling can differ across
  systems. Even tiny numerical changes near a logit tie can change a word.
  Recompute the statistics from the local CSV before comparing those results
  to the stored run. The supplied CSV is the basis for the published intervals.

See [NOTICE.md](../NOTICE.md) for dataset attribution. Neither the external
model weights nor LibriSpeech recordings are redistributed with HopMask.
