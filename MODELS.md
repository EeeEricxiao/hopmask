# HopMask weights

For a first recording use **`complex-173.hm`**. This is the default model
in the [browser](https://eeeericxiao.github.io/hopmask/), CLAP effect,
Python package and CLI examples. In the Python and CLI distributions the
same file is named `hopmask.hm`.

## Choose a filter

| Prefix | Parameters | What can change |
| --- | ---: | --- |
| `magnitude` | 347,924 | Amplitude of the current spectrum |
| `phase` | 348,120 | Amplitude and phase of the current spectrum |
| `complex` | 348,904 | Complex weights on the current and two preceding spectra |

Each suffix identifies an independent training run. Seed 173 is the
prespecified primary comparison. Seeds 419 and 853 measure fit variability.
The archive contains all nine independently fitted systems. No ensemble
or per-recording model selection is used. The two smaller heads share the
same phase-aware input features and recurrent context as the main model.

The [held-out results](https://github.com/EeeEricxiao/hopmask/blob/main/study/results.md)
put the phase mask first on mean SI-SDR at each seed. Try
`phase-173.hm` alongside the default for this use. The separate
recognition study evaluated only the original three-tap system and an
external baseline. It cannot rank the three learned heads for transcription.

## Run a recording

With the [native CLI](https://github.com/EeeEricxiao/hopmask/releases/latest)
on the search path, run

```sh
hopmask-native complex-173.hm noisy.wav enhanced.wav
```

With the Python package installed, use

```sh
hopmask noisy.wav enhanced.wav --model complex-173.hm
```

Input for these commands is mono 16 kHz PCM16 WAV. Use a new output
filename. To embed a filter, load the complete file with `Model::from_bytes`
in Rust or `hopmask.load_model(path)` in Python. One stream should cover
one continuous source. Reset between independent recordings. For portable
float32 streams see the [engine guide](https://github.com/EeeEricxiao/hopmask/blob/main/study/runtime.md).

## Intended use and limitations

The filters were trained for single-channel noise reduction on 26 English
speakers from [VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117).
Selection used two different speakers. The official evaluation includes
two further speakers. See the [study](https://github.com/EeeEricxiao/hopmask/tree/main/study)
for scores, error cases and a separate 40-reader recognition experiment.

The model has no description of a target voice. It can retain other talkers,
attenuate quiet consonants, change loudness or produce peaks outside the
PCM range. It is unsuitable for identifying a speaker or preserving an
evidentiary record. Keep the input and compare before relying on the output.
Speech quality and automatic recognition are distinct outcomes.

## Verify the archive

`index.json` lists each fit, validation-selected update, parameter count and
SHA-256 digest. `SHA256SUMS` covers the payload and documentation. Compare
the ZIP with the release digest first. In a repository checkout with the
study environment, run

```sh
python -m tools.package_models hopmask-0.1.0-models.zip --verify
```

This compares all digests with the
[published training traces](https://github.com/EeeEricxiao/hopmask/tree/main/study/runs)
and parses each fixed-format weight array. The archive includes no Python
pickles, source recordings, external models or optimizer state.

The nine HopMask weight files use the MIT license. See `LICENSE` and
`NOTICE.md` for attribution.
