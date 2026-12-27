# A post-hoc diagnostic of filter startup

This diagnostic follows the completed VoiceBank test and recognition study.
It was motivated by inspecting the **test** results. The configuration
below was written before running the new tone intervention. All previously
reported checkpoints, endpoints and scores stay fixed.

## Observation and check

Across the 164 office-noise recordings, the primary three-frame model lost
about 1.5 dB of SI-SDR relative to the gain-only control. To rule out a batch
or export error, process the 824 utterances through the independent Rust
stream, using 160 samples per packet with a final flush and reset per file.
Recompute SI-SDR via the squared centered correlation
$r^2$ as $10\log_{10}[r^2/(1-r^2)]$. Check every SI-SDR and SNR to 0.001 dB.
[Code](../tools/native_scores.py) · [Per-recording results](runtime/test-native.csv)

Let $e$ be the error signal and $s$ the clean signal. Compute two additive
partitions of $\sum e^2 / \sum s^2$ with the **same** denominator throughout.
Use [0, 250 ms), [250 ms, 1 s) and the remaining time, then separately
0–125, 125–500, 500–2,000, 2,000–4,000 and 4,000–8,000 Hz. Frequency bins
start at the lower boundary, with Nyquist assigned to the last band.
Use a one-sided DFT of the whole utterance without padding or taper and
double the energy of bins with a negative-frequency counterpart. Check
both partitions against the full error. Each utterance has equal weight.

Most of the *extra* normalized error for office noise appeared below 125 Hz.
It also concentrated in the first second. Those observations are marginal
breakdowns, so they cannot identify how much error was simultaneously early
and low in frequency. The energy ratio is scale dependent and differs from
the prespecified average of per-utterance log ratios.

## Intervention on separate inputs

If a low tone is already present before the speech, does the three-frame
filter adapt differently from the two controls?

- Take clean speech from the two **validation** speakers. For each speaker
  sort eligible IDs lexicographically and take a permutation with PCG64
  seed `[706, numeric_speaker_id]`. Keep the first 24. Eligible recordings
  have 32,768 samples available at offset 4,096, RMS at least 0.01 on that
  crop and peak no higher than 0.75 after rescaling the crop to RMS 0.05.
- Add a sinusoid at 0 dB using exactly the same RMS on the scored crop.
  Test 40, 50, 60, 80, 100, 120, 160, 250, 500, 1,000, 2,000 and 4,000 Hz.
  Generate a phase from PCG64 `[707, numeric_speaker_id, clip_index]`,
  uniform from 0 to $2\pi$, fixed across frequencies and systems.
- Use three histories. **Cold** starts at the first scored sample.
  **Silence** prepends 16,384 zeros. **Tone** prepends the same 16,384
  samples of phase-continuous interference, with no speech. Both histories
  add 128 complete hops and preserve the identical mixed suffix. Start a
  new stream in each case. Score only the suffix, with no clipping.
- Run the three primary filters through the Rust adapter. Compute ordinary
  SNR on the full 2.048 seconds, the first 1.024 seconds and the second
  1.024 seconds. Preserve all 5,184 rows. For the six frequencies below
  125 Hz report how hearing the tone in advance changes first-half SNR
  compared with the equal-length silence control, equally weighting clips
  and tones. Report all frequencies and the cold start for context.

These stimuli can isolate sensitivity to history in each fixed filter.
They cannot establish that the actual office recordings contain stationary
tones, or separate all the mechanisms in the learned recurrent state.
No adaptation, retraining or selection follows this test.

## Follow-up after the tone measurements

The silence condition gave surprisingly low SNR. A preliminary run of
128 zero hops through each PyTorch model produced exactly zero output,
history buffer, overlap and spectral lags, but nonzero global and local GRU
states. This motivates a **second, exploratory** intervention.

Repeat all 48 validation crops and all 12 frequencies, plus the clean
crops. Keep the same 128-hop digital-silence prefix. At the boundary
reset neither GRU, only the global GRU (both layers), only the shared
tile GRU, or both. Do this in PyTorch before the first scored input hop.
Retain the buffers and verify that resetting both recovers the original
cold state elementwise. Compare unmodified and double-reset scores with
the Rust silence and cold conditions on each tone, respectively. Report
SNR in the same windows, giving equal weight to each clip and tone, and
keep all 7,488 outcomes. Keep the separate clean condition out of the
tone averages.

A mixed hidden state may lie outside the trajectory the model normally
visits. Differences in these software interventions can locate a dependency
on a state variable. They cannot decompose the trained network into
independent causes. This does not test a voice activity detector or a
reset policy for continuous audio.
