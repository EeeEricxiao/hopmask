# Speech enhancement study design

Fixed after one 2,500-update pilot on the training and validation partitions,
before fitting the confirmatory models or computing official test-set scores.

## Main question

Does a compact neural filter that combines three complex spectra improve
reconstruction over independently learned amplitude and single-frame complex
masks with the same causal context?

| Variant | Coefficients per band | Spectrum support |
| --- | ---: | --- |
| `magnitude` | 1 | current, real-valued gain |
| `phase` | 2 | current, complex-valued gain |
| `complex` (HopMask) | 6 | current and two phase-aligned past spectra |

The controls have the same phase-aware **input** features, recurrent layers,
windowing, crops and update budget. Only the final projection and the mapping
from predictions to audio vary. Disabling learned taps at inference is a
separate sensitivity test. It cannot replace retraining.

## Split and fitting

- Use the 28-speaker training portion of [VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117).
  Hold out p226 and p287 for validation. Reserve the 824 utterances from p232
  and p257 and five unseen noise conditions for final evaluation.
- Keep one 16 kHz channel. Use the same resampling kernel on both signals.
  No test-time loudness normalization, trimming, oracle noise estimates or
  state carried between utterances.
- Fit the three variants for 60,000 AdamW updates each, batches of 32
  1.536 s crops. Score exponential moving average weights on all 770 validation
  utterances every 1,500 updates. Keep the earliest maximum of the mean
  of validation SI-SDR and SNR. Report all validation checkpoints.
- Use seed **173** for the primary comparison and distributed model. Repeat
  with **419** and **853** to measure fit variability. Keep the primary
  seed even when another seed scores higher. Pair crop schedules within seeds.
- Train without using the official test partition for model selection.
  Changes to this design, if needed, will be explicitly identified.

## Evaluation

Compute zero-mean scale-invariant SDR, uncentred scale-dependent SNR and
standard STOI for each test utterance. The primary endpoint is the mean paired
change in SI-SDR between HopMask and the gain-only control. Secondary
comparisons include the phase control, noisy input, noise and nominal SNR
strata, clean-input preservation, and individual degradations. Report STOI on
its native scale. An intelligibility proxy cannot establish listener preference.

Use a paired utterance bootstrap stratified by speaker for 95% percentile
intervals. The two test speakers are fixed. Intervals describe variation
across these recordings, with no claim of population-level inference across
speakers, recording devices or acoustic environments. Report additional
training seeds separately, without treating repeated predictions on the same
recording as new observations.

Keep processing delay separate from compute time. Report first full block
availability, sample alignment and hop timing, with hardware and build details.
Check the export against PyTorch on the same input, including truncated tails,
silence and nontrivial stream boundaries.
