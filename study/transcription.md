# Does enhancement help a recognizer?

A secondary, out-of-corpus experiment. This plan was fixed after inspecting
the archive layout, transcript alphabet and duration counts, during training
of the sixth of nine fits. No LibriSpeech recognition or enhancement scores
or VoiceBank test scores were used. The original [study design](protocol.md),
selection rule and primary seed are unchanged. No tuning on these recordings.

## Target and scope

Compare the **change in word error rate (WER)** when the frozen HopMask
front end precedes a fixed English CTC recognizer. The main comparison here
is HopMask minus unprocessed audio, pooled over both nonspeech maskers at
0 and +10 dB. Negative percentage points favor enhancement. Show all other
conditions and the external RNNoise system even when they disagree.

The recognizer was trained on LibriSpeech. Its task is in-domain. The
denoiser was trained on VoiceBank + DEMAND. Neither the recognizer's
waveforms nor transcripts are part of the denoiser's training procedure.
This exercise measures a single recognizer with controlled interference.
It cannot establish perceived quality, performance on real phone calls or
benefit for other languages and recognizers.

## Fixed stimuli

Use [OpenSLR 12](https://www.openslr.org/12) `test-clean.tar.gz`, the
16 kHz recordings prepared by Panayotov et al., ICASSP 2015. Match the
[official checksum](https://www.openslr.org/resources/12/md5sum.txt) and
verify SHA-256 `39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23`.
There are 2,620 recordings and 40 readers. Use ten utterances per reader,
sampled without replacement from the 3–12 second recordings (inclusive).
The smallest eligible pool has ten items. Keep the whole recording.

1. Sort reader IDs numerically, then permute them with NumPy PCG64 seed 6181.
   Adjacent readers form 20 disjoint pairs. For each reader permute their
   lexicographically sorted eligible IDs with an independent PCG64 stream
   seeded by `[6182, reader]`. Retain the first ten.
2. Convert mono PCM16 to float by dividing by 32,768. Subtract the mean.
   Normalize each target to RMS 0.05. Include a no-addition condition.
3. Create three unit-RMS backgrounds for each target. For **pink**, shape
   Gaussian noise from seed `[6183, reader, slot]` in the DFT domain with
   amplitude proportional to $1/\sqrt{\max(f,60)}$, with $f$ in Hz.
   For **bursts**, gate the *same* realization into irregular runs with a
   nonzero floor, then smooth the gate over 10 ms. Use an independent gate
   generator seeded by `[6184, reader, slot]`. For **speech**, use consecutive
   samples from a permutation of the paired reader's unselected recordings
   with seed `[6185, partner]`. Concatenate in that order, wrapping if
   necessary. No target segment serves as interference.
4. Center each background and set its full-utterance RMS relative to speech
   at 0 dB and +10 dB. These are global energy ratios including pauses. Use the
   same background for both levels. The input is float32 with no limiter.
   Score the original reader in the overlap condition. Equal-power speech is
   intentionally ambiguous, especially for an untargeted noise suppressor.

This gives 400 targets × 7 conditions × 3 systems = 8,400 transcriptions.
Archive no speech or transcript text. Publish stimulus IDs, order, sample
counts, mixture digests, reference counts and per-recording edit counts.

## Fixed systems

- The unprocessed waveform.
- The primary `complex-173` weights through the native CLI with delay
  compensation. No dry mix, previous state or adaptation.
- [RNNoise v0.2](reference.md) with the shared 16 kHz input converted to
  48 kHz, the verified 960-sample delay removed, then converted back to 16 kHz.

Start fresh for every waveform. Keep exactly the target sample count.
For ASR use [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)
with the distributed feature extractor and vocabulary. Use float32,
evaluation mode, unpadded inputs and greedy CTC decoding. Decode without
an external language model, prompt, lexicon or alternate hypotheses.
Compare uppercase space-separated words including internal apostrophes.
For character error rate (CER), remove spaces from both strings.

## Summaries and uncertainty

Count substitutions, deletions and insertions by unit-cost Levenshtein
alignment with deterministic ties. Report errors per reference word,
allowing values over 100%. Sum counts within each reader and group before
taking ratios. Report the arithmetic mean of the 40 reader WERs as the
main estimate, and corpus totals divided by corpus word count as a second
view. Also report CER and whole-utterance SI-SDR gain for additive
conditions. SI-SDR gain is undefined on the no-addition control.

For each paired contrast draw 20 reader pairs with replacement 10,000
times using PCG64 seed 6186. Reuse the same draws throughout. Both members
of each pair and all their conditions remain together, including reused
interference. Report percentile endpoints at 2.5% and 97.5%. This reflects
variation across these reader pairs conditional on the chosen utterances,
backgrounds, recognizer and fitted filters. Secondary intervals are
descriptive, with no adjustment for multiple comparisons.
