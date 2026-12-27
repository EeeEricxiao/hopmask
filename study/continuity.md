# When should a streaming denoiser reset?

Keep one stream per source. Feed successive packets to the same stream.
Flush the tail at end of input. Start independent recordings with fresh
state, even if they use the same weights.

## An integration experiment

The experiment uses the primary model and **validation** audio to test two mistakes a
host application can make. A file batch might accidentally carry state from
one recording to another. A packet pipeline might treat each small packet
as a complete file. Both mistakes can preserve duration and sound plausible.

The 770 recordings contain 36,473,471 samples (37 min 59.59 s). The order is
one fixed permutation, seed 3989. Among 769 joins, 377 change speaker and
680 change noise label. There is no crossfade or level matching. Every
condition uses the same raw input values. Scores use the original clean
references and utterance boundaries even for the uninterrupted stream.

| State lifetime | Streams | Mean SI-SDR (dB) | Mean SNR (dB) | Median paired Δ SI-SDR (dB) | Loss >1 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unprocessed input | — | 6.018 | 6.025 | — | — |
| Whole recording | 770 | 14.957 | 15.167 | reference | — |
| Entire sequence | 1 | 13.883 | 14.150 | −0.234 | 197 |
| Entire sequence with hop-aligned joins | 1 | 13.875 | 14.140 | −0.210 | 195 |
| Up to 64 hops within a recording (512 ms) | 4,829 | 14.042 | 14.309 | −0.698 | 250 |
| Up to 12 hops within a recording (96 ms) | 24,134 | 11.678 | 12.073 | −2.912 | 754 |

The hop-aligned control right-pads each clip with 0–127 zero samples
(45,185 samples total) and excludes the padding from every metric. It tests
whether a shift of the analysis grid explains the dip. The two long runs
have similar means. The periodic restarts always occur at hop boundaries,
and the adapter flushes the last partial block of **every** stream.

## Where does the error land?

For the uninterrupted sequence, pooled squared error in the first 250 ms of
each recording was **5.91×** that of processing whole recordings separately.
For the remainder it was **1.37×**. The initial regions cover 8.44% of
the samples and account for 39.24% of the increase in squared error.
The sums include the first recording in the sequence. Pooling in linear
units avoids giving extreme local dB ratios in near-silence undue influence.

A single warm stream was 1.075 dB worse on average than independent clips.
The median difference was much smaller. Holding state helped 193 of 770
clips and hurt others, particularly at abrupt transitions. A reset clears the
recurrent history, the analysis window, the old spectra and the synthesis
tail. These measurements cannot isolate any one of those effects. They do
not estimate drift on a long recording from a single microphone.

## Reproduce

Prepare the corpus as described in the [experiment guide](reproduce.md).
From the repository root, with the study dependencies installed and the
default Cargo target directory, run

```sh
cargo build --manifest-path rust/Cargo.toml --release --locked --bins --example segments
python -m tools.continuity src/hopmask/hopmask.hm data/16k \
  rust/target/release/examples/segments rust/target/release/hopmask-native continuity.csv
```

The [Rust example](../rust/examples/segments.rs) pushes 160-sample chunks
(10 ms). For the single unpadded stream, the script additionally requires
bit-for-bit agreement with the raw CLI, which reads up to 1,024 samples
per call. Both paths use the same native engine.

The [per-recording CSV](runtime/continuity.csv) is in stream order. Column
prefixes are `input`, `reset`, `carry`, `aligned`, `restart_64` and
`restart_12`. Suffixes `_si_sdr` and `_snr` are dB values. The columns
`_onset_sse` and `_rest_sse` hold sums of squared waveform errors for the
first 4,000 samples and the rest. Divide sums across recordings by the
corresponding sums for `reset` to reproduce the ratios above.
