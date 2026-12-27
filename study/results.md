# Does a speech filter benefit from two extra spectra?

[Listen and inspect](https://eeeericxiao.github.io/hopmask/) ·
[All tables](tables.md) · [Run the study](reproduce.md) ·
[Download all nine models](https://github.com/EeeEricxiao/hopmask/releases/latest/download/hopmask-0.1.0-models.zip)

**The three-tap network uses its history, yet a simpler phase mask
generalizes better on this test.** Removing both delayed terms from the
trained network costs 1.556 dB. Giving a network the entire training
budget to learn with only one complex coefficient puts it 0.586 dB
ahead. Those two experiments answer different questions.

A second reversal appears when the output goes into an English speech
recognizer. The filter that reconstructs the waveform more closely
can produce more word errors. This page follows both reversals down
to individual recordings, readers and stream state.

## What changed between validation and test?

We varied the last projection and how its outputs filter the spectrum.
All three networks see the same phase features and have the same recurrent
memory, even the gain-only control. The [method](method.md) describes
the two recurrent paths and the 8 ms hop. The
[original design](https://github.com/EeeEricxiao/hopmask/blob/20aac08/study/protocol.md)
fixed the primary seed, comparison and selection rule before the nine full fits.

| Output | Validation gain | Test gain | Test SI-SDR | Test STOI |
| --- | ---: | ---: | ---: | ---: |
| No processing | 0.000 | 0.000 | 8.445 | 0.92106 |
| Real gain | +8.711 | +9.284 | 17.729 | 0.93827 |
| One complex weight | +8.823 | **+9.562** | **18.007** | 0.93754 |
| Three complex weights | **+8.939** | +8.975 | 17.421 | 0.93824 |

All numbers use seed 173. Gain is the mean per-recording change in
scale-invariant signal-to-distortion ratio (SI-SDR) in dB relative to
each partition's noisy input. Higher is better. STOI is a proxy for
intelligibility. We collected no human preference scores.

We trained on 26 speakers from
[VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117). Two other speakers
provided 770 recordings for checkpoint selection. The official test has
two further speakers, 824 recordings and five unseen noise conditions.
Multiple things change together, so this comparison cannot attribute the
reversal to a speaker, noise or SNR shift alone.

![Paired test differences by seed and acoustic condition](images/paired.svg)

The **primary contrast** was three taps minus gain only. It was
**−0.308 dB** with a 95% interval of **[−0.419, −0.204]**.
The three-tap model won on 444 of 824 clips and the median change was
+0.031 dB. A minority of large losses pulled the mean below zero.
At seeds 419 and 853 the means were −0.067 and −0.396 dB. The first
of those two intervals includes zero. Against the phase mask, the
three-tap model trailed by 0.586, 0.565 and 0.665 dB at the three seeds.

The [paired intervals](reproduce.md#statistical-unit) use 10,000
utterance resamples within the two fixed test speakers. The repeat fits
reuse the same recordings. The secondary comparisons are descriptive.
The sample cannot support population claims across speakers.

<details>
<summary>See all 360 checkpoint evaluations</summary>

![Validation trajectories and chosen checkpoints by training seed](images/training.svg)

Each run used 60,000 AdamW updates and the same crop order within a seed.
Every 1,500 steps, we scored moving-average weights by averaging validation
SI-SDR and ordinary SNR. The three-tap model led at the selected checkpoints
for each seed. The packaged [primary fit](runs/complex-173.json) comes
from step 48,000. All [run records](runs) include the model file digest.
The lab and plugin keep that original primary model as the default.

</details>

## Which examples are worth hearing?

Against the noisy input the primary filter gained **8.975 dB**
[8.678, 9.258] on average. It improved SI-SDR for 821 of the 824 clips
and STOI for 720. STOI fell by more than 0.01 on 23. Passing the clean
recordings through the filter yielded a mean SI-SDR of 43.585 dB
and STOI of 0.99903 against the originals.

The [listening lab](https://eeeericxiao.github.io/hopmask/) starts with
[five recordings chosen by metadata](examples.json). The three separate
error cases were selected **after** scoring. Try switching between the
enhanced signal and the removed component at the same playback position.

| Recording | Why it is here |
| --- | --- |
| `p257_376` | Largest loss against input in SI-SDR, −0.116 dB. |
| `p257_214` | STOI fell by 0.066 even though SI-SDR rose by 8.520 dB. |
| `p232_060` | The gain model reached 17.780 dB versus 6.318 dB for three taps. |

The [scores](scores) use floating-point signals. The lab works with
PCM16 copies, so recomputing a score there can change the last digits.

## What did the recognizer hear?

For a separate [recognition experiment](transcription.md), we used
400 utterances from 40 [LibriSpeech](https://www.openslr.org/12) readers.
We decoded each in seven conditions through three paths using a single
[frozen Wav2Vec2 model](transcription-run.md) and greedy CTC decoding.
The table gives mean word error rates (WER) across readers. Lower is better.

| Interference | Input | Three taps | RNNoise | Three taps minus input |
| --- | ---: | ---: | ---: | ---: |
| Pink and burst conditions together | 39.27% | 31.45% | 25.34% | −7.82 pp |
| Pink, 0 dB | 94.55% | 62.51% | 48.86% | −32.04 pp |
| Pink, +10 dB | 17.31% | 13.00% | 9.09% | −4.31 pp |
| Bursts, 0 dB | 33.54% | 36.51% | 32.22% | +2.97 pp |
| Bursts, +10 dB | 11.69% | 13.78% | 11.19% | +2.09 pp |
| Second reader, 0 dB | 97.68% | 96.63% | 98.20% | −1.04 pp |
| Second reader, +10 dB | 47.97% | 42.50% | 46.30% | −5.47 pp |
| Clean | 3.54% | 3.73% | 3.57% | +0.20 pp |

Differences use unrounded scores. The first row was the main recognition
comparison. HopMask reduced word errors relative to the input for 38 of
40 readers, with a paired 95% interval of [−8.96, −6.71] percentage points.
Across the same four conditions RNNoise had fewer word errors than
HopMask for **all 40 readers**, despite a 0.66 dB lower mean SI-SDR.
The intervals resample 20 reader pairs together to retain shared interference.

![Recognition and signal reconstruction effects for the same conditions](images/recognition.svg)

The [edit counts](asr/edits.csv) show how a pooled improvement can hide
a cost. Across the four nonspeech conditions HopMask cut deletions from
6,708 to 1,603. Substitutions rose from 4,517 to 7,004. At 0 dB with
bursts the 5.25 dB improvement in SI-SDR coincided with a **2.97 point
increase** in WER [1.15, 4.84]. A deployment that feeds a recognizer
needs evaluation with that recognizer and its actual backgrounds.

This experiment used one English recognizer on its own training domain
and controlled interference. It did not evaluate the gain or phase heads.
The [external comparison](reference.md) also runs RNNoise v0.2 on
VoiceBank using its original 48 kHz input and the shared 16 kHz path.
Those yield 13.256 and 13.235 dB SI-SDR respectively. Its training data,
objective and processing bandwidth differ from ours.

## Why investigate startup?

This section is **exploratory**. The original test results motivated both
follow-ups. No model selection or parameter update followed them.

On the 164 office recordings, three taps trailed gain only by 1.515 dB.
The gap on the remaining 660 recordings was 0.009 dB. We checked the
three primary exports on every recording through an independent Rust
stream. Recomputing SI-SDR from centered correlation and SNR from the
sample errors agreed with the original scores within 0.001 dB.
[Native results](runtime/test-native.csv) · [Diagnostic design](onset-plan.md)

For the office subset we partitioned the squared error normalized by
clean energy. In units of 10⁻⁴, the excess over gain only was about 86.
The excess below 125 Hz was about 85. In a separate time partition,
about 72 of the excess came in the first second. These marginal sums
cannot tell us the overlap of the two. They motivated a controlled test
of the history before a low-frequency input.

### Same samples, three histories

We added equal-RMS tones to 48 validation speech crops. For each trial
the **scored samples were identical**. Only the preceding input changed.
The filter started fresh, heard 1.024 s of digital silence or heard
1.024 s of the phase-continuous tone alone.

![Output SNR for each tone and filter after three different histories](images/onset.svg)

For the six tones below 125 Hz, hearing the tone first improved the
three-tap filter's first-half SNR by 2.60 dB relative to silence.
The change at 40 Hz alone was +14.13 dB, versus +0.04 dB at 120 Hz.
The mean obscures the frequency dependence. The [5,184 trials](runtime/onset.csv)
do not establish that the office recordings contained these tones.

### What can a stream remember about zeros?

After 128 zero hops, the output, window, spectral lags and overlap
buffer were exactly zero for every filter. Both GRUs held nonzero
states. We then reset selected GRUs at the end of the silent prefix
and measured first-half SNR again.

| Three-tap input | Keep both | Reset global | Reset local | Reset both |
| --- | ---: | ---: | ---: | ---: |
| 40–120 Hz tones | −0.39 | 4.16 | −0.33 | 2.40 |
| 160–4,000 Hz tones | −0.37 | −0.09 | −0.32 | −0.02 |
| Clean crop | 46.99 | 36.13 | 48.19 | 40.41 |

Resetting only the global GRU helped on the low tones and **increased
distortion on clean speech**. Resetting both restored the exact initial
state. A partially reset state may never occur naturally. These
[7,488 interventions](runtime/state.csv) isolate a dependence on stored
state and provide no basis for automatic resets during quiet speech.
[All heads and both time windows](tables.md#reset-at-the-end-of-the-silent-prefix)

## Using the result

- To compare reconstruction, try `phase-173.hm` alongside `complex-173.hm`.
  The browser includes both. The [model archive](../MODELS.md) includes all seeds.
- Keep state across packets of one source. Reset at known boundaries
  between independent recordings. See the [38-minute stream test](continuity.md).
- Budget for buffering and the slowest callbacks. On the measured laptop a
  native hop took 79.5 µs at the median and 135.3 µs at p99. The
  [CLAP adapter](plugin.md) at 48 kHz reports a 24 ms delay. In the
  32-frame run a callback came within 12 µs of its period.
  [Timing samples and tails](tables.md#timing-samples) · [Memory and alignment](runtime.md)
