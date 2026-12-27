# Measurement tables

Rebuild with `python -m tools.tables` after regenerating the study summaries. [Results](results.md) · [Protocol](protocol.md) · [External baseline](reference.md) · [Transcription design](transcription.md) · [Callback method](plugin.md#callback-budget)

## VoiceBank + DEMAND

Each filter processed the same 824 complete utterances. SI-SDR, SNR and level use dB. The level column measures output power relative to the clean reference. The last column counts floating-point samples with absolute value above 1 before conversion to PCM16. Each system produced 33,152,737 samples.

### Paired test scores

| System | SI-SDR | Gain vs input | SNR | STOI | Level | Outside ±1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input | 8.445 | +0.000 | 8.446 | 0.92106 | +1.00 | 0 |
| Gain 173 | 17.729 | +9.284 | 17.813 | 0.93827 | -0.07 | 0 |
| Phase 173 | 18.007 | +9.562 | 18.090 | 0.93754 | -0.06 | 0 |
| HopMask 173 | 17.421 | +8.975 | 17.503 | 0.93824 | -0.04 | 0 |
| Gain 419 | 17.516 | +9.071 | 17.603 | 0.93817 | -0.06 | 0 |
| Phase 419 | 18.015 | +9.569 | 18.097 | 0.93857 | -0.06 | 0 |
| HopMask 419 | 17.449 | +9.004 | 17.532 | 0.93885 | -0.05 | 0 |
| Gain 853 | 17.855 | +9.410 | 17.939 | 0.93812 | -0.07 | 0 |
| Phase 853 | 18.124 | +9.679 | 18.207 | 0.93869 | -0.07 | 0 |
| HopMask 853 | 17.459 | +9.013 | 17.541 | 0.93781 | -0.05 | 0 |
| RNNoise at 48 kHz | 13.256 | +4.811 | 13.483 | 0.92025 | -0.23 | 0 |
| RNNoise via 16 kHz | 13.235 | +4.789 | 13.461 | 0.91729 | -0.20 | 0 |

### Paired differences

Each entry subtracts the named comparison from HopMask at the indicated seed. The win count is the number of strictly positive SI-SDR changes. Brackets give the 95% percentile interval over 10,000 paired utterance resamples within speaker. Repeat seeds reuse the same test set.

| Comparator | Seed | Δ SI-SDR | Wins | Δ SNR | Δ STOI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gain | 173 | -0.308 [-0.419, -0.204] | 444 | -0.310 [-0.421, -0.206] | -0.00004 [-0.00075, +0.00068] |
| Phase | 173 | -0.586 [-0.711, -0.467] | 353 | -0.587 [-0.711, -0.468] | +0.00070 [-0.00005, +0.00144] |
| Input | 173 | +8.975 [+8.678, +9.258] | 821 | +9.057 [+8.759, +9.340] | +0.01717 [+0.01557, +0.01873] |
| Gain | 419 | -0.067 [-0.169, +0.033] | 502 | -0.071 [-0.173, +0.029] | +0.00069 [-0.00007, +0.00149] |
| Phase | 419 | -0.565 [-0.686, -0.450] | 360 | -0.564 [-0.684, -0.450] | +0.00028 [-0.00050, +0.00107] |
| Input | 419 | +9.004 [+8.709, +9.295] | 822 | +9.087 [+8.792, +9.379] | +0.01779 [+0.01623, +0.01936] |
| Gain | 853 | -0.396 [-0.495, -0.299] | 424 | -0.398 [-0.497, -0.301] | -0.00031 [-0.00114, +0.00051] |
| Phase | 853 | -0.665 [-0.784, -0.552] | 325 | -0.665 [-0.784, -0.553] | -0.00088 [-0.00171, -0.00007] |
| Input | 853 | +9.013 [+8.730, +9.297] | 821 | +9.096 [+8.813, +9.380] | +0.01675 [+0.01519, +0.01831] |
| RNNoise at 48 kHz | 173 | +4.164 [+3.980, +4.343] | 757 | +4.020 [+3.835, +4.199] | +0.01799 [+0.01595, +0.02005] |
| RNNoise via 16 kHz | 173 | +4.186 [+4.000, +4.364] | 759 | +4.042 [+3.856, +4.220] | +0.02094 [+0.01881, +0.02312] |

### Inference intervention

Keep the primary checkpoint fixed and restrict its synthesis terms. The differences below measure the loss incurred by removing terms. The separately trained controls above can adapt to their output restrictions.

| Comparator | Seed | Δ SI-SDR | Wins | Δ SNR | Δ STOI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real gain only | 173 | +0.602 [+0.566, +0.638] | 688 | +0.656 [+0.619, +0.694] | +0.00099 [+0.00086, +0.00112] |
| Current complex term | 173 | +1.556 [+1.497, +1.614] | 790 | +1.636 [+1.572, +1.701] | +0.00239 [+0.00219, +0.00260] |
| Current and one past term | 173 | +0.613 [+0.584, +0.642] | 792 | +0.638 [+0.606, +0.670] | +0.00068 [+0.00060, +0.00077] |

### Strata at seed 173

Each row averages SI-SDR over one subset. Speakers, noise classes and nominal SNR bands partition the same utterances three different ways.

| Subset | N | Input | Gain | Phase | HopMask | Δ vs gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p232 | 393 | 8.451 | 18.365 | 18.697 | 18.213 | -0.152 |
| p257 | 431 | 8.440 | 17.149 | 17.378 | 16.698 | -0.451 |
| bus | 164 | 8.346 | 17.307 | 17.881 | 17.045 | -0.262 |
| cafe | 164 | 8.500 | 16.300 | 16.407 | 16.366 | +0.066 |
| living | 166 | 8.460 | 16.641 | 16.625 | 16.664 | +0.023 |
| office | 164 | 8.465 | 19.961 | 20.523 | 18.446 | -1.515 |
| psquare | 166 | 8.455 | 18.440 | 18.608 | 18.577 | +0.137 |
| 2.5 dB | 207 | 0.955 | 14.119 | 14.466 | 13.775 | -0.344 |
| 7.5 dB | 206 | 6.031 | 16.884 | 17.327 | 16.646 | -0.238 |
| 12.5 dB | 207 | 10.918 | 19.141 | 19.300 | 18.877 | -0.264 |
| 17.5 dB | 204 | 15.975 | 20.812 | 20.974 | 20.424 | -0.388 |

### Smallest SI-SDR changes against input

These ten recordings were selected **after** evaluation by sorting change from lowest to highest. The lab's [five main examples](examples.json) use a separate score-independent rule. Three extra cases show the largest losses in SI-SDR and STOI against the input and the largest SI-SDR loss against the gain-only control.

| Utterance | Noise | Nominal SNR | Input | HopMask | Δ dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| p257_376 | office | 17.5 | 16.728 | 16.612 | -0.116 |
| p232_350 | office | 17.5 | 15.368 | 15.284 | -0.084 |
| p232_331 | office | 7.5 | 5.880 | 5.807 | -0.072 |
| p257_304 | bus | 17.5 | 15.858 | 15.889 | +0.031 |
| p257_196 | office | 17.5 | 16.513 | 16.576 | +0.063 |
| p257_404 | bus | 17.5 | 15.220 | 15.287 | +0.066 |
| p257_144 | bus | 17.5 | 17.073 | 17.161 | +0.088 |
| p257_324 | bus | 17.5 | 16.630 | 16.741 | +0.111 |
| p257_306 | bus | 7.5 | 6.664 | 6.795 | +0.130 |
| p257_123 | bus | 17.5 | 15.704 | 15.884 | +0.180 |

### Clean input and checkpoint selection

Feed the clean test recordings to each filter and compare the output with that same clean input. The step was selected independently on 770 validation utterances. Each clean SI-SDR and SNR is an absolute score, so a higher value indicates less distortion.

| Filter | Seed | Step | SI-SDR | SNR | STOI | Level | Outside ±1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gain | 173 | 46,500 | 42.533 | 42.497 | 0.99905 | -0.00 | 0 |
| Phase | 173 | 46,500 | 42.495 | 42.468 | 0.99908 | -0.00 | 0 |
| HopMask | 173 | 48,000 | 43.585 | 43.530 | 0.99903 | +0.00 | 0 |
| Gain | 419 | 54,000 | 44.272 | 44.229 | 0.99890 | -0.00 | 0 |
| Phase | 419 | 43,500 | 42.692 | 42.661 | 0.99892 | -0.00 | 0 |
| HopMask | 419 | 54,000 | 44.182 | 44.132 | 0.99861 | +0.00 | 0 |
| Gain | 853 | 49,500 | 44.244 | 44.185 | 0.99909 | +0.00 | 0 |
| Phase | 853 | 42,000 | 42.271 | 42.235 | 0.99893 | -0.00 | 0 |
| HopMask | 853 | 43,500 | 42.549 | 42.505 | 0.99891 | -0.00 | 0 |

## LibriSpeech with controlled interference

Word error rate (WER) and character error rate (CER) are percentages. Compute each reader's rate over the selected conditions, then average readers equally. S, D and I count substitutions, deletions and insertions across all readers. The pooled WER weights by reference word count. The nonspeech group combines pink and burst conditions at both SNRs.

| Condition / system | WER | Pooled WER | CER | Words | S | D | I |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nonspeech / input | 39.27 | 39.37 | 30.10 | 28912 | 4517 | 6708 | 157 |
| nonspeech / hopmask | 31.45 | 31.13 | 18.42 | 28912 | 7004 | 1603 | 394 |
| nonspeech / rnnoise | 25.34 | 25.07 | 14.23 | 28912 | 5711 | 1182 | 356 |
| clean / input | 3.54 | 3.57 | 1.14 | 7228 | 216 | 22 | 20 |
| clean / hopmask | 3.73 | 3.71 | 1.21 | 7228 | 224 | 22 | 22 |
| clean / rnnoise | 3.57 | 3.60 | 1.16 | 7228 | 219 | 21 | 20 |
| pink-0 / input | 94.55 | 94.65 | 87.92 | 7228 | 1203 | 5634 | 4 |
| pink-0 / hopmask | 62.51 | 62.08 | 40.54 | 7228 | 3405 | 930 | 152 |
| pink-0 / rnnoise | 48.86 | 48.48 | 29.73 | 7228 | 2904 | 389 | 211 |
| pink-10 / input | 17.31 | 17.46 | 8.22 | 7228 | 1014 | 168 | 80 |
| pink-10 / hopmask | 13.00 | 12.81 | 6.11 | 7228 | 783 | 95 | 48 |
| pink-10 / rnnoise | 9.09 | 8.95 | 3.97 | 7228 | 544 | 59 | 44 |
| bursts-0 / input | 33.54 | 33.61 | 18.68 | 7228 | 1645 | 738 | 46 |
| bursts-0 / hopmask | 36.51 | 36.00 | 20.68 | 7228 | 2018 | 432 | 152 |
| bursts-0 / rnnoise | 32.22 | 31.86 | 18.16 | 7228 | 1618 | 616 | 69 |
| bursts-10 / input | 11.69 | 11.76 | 5.58 | 7228 | 655 | 168 | 27 |
| bursts-10 / hopmask | 13.78 | 13.64 | 6.34 | 7228 | 798 | 146 | 42 |
| bursts-10 / rnnoise | 11.19 | 11.00 | 5.06 | 7228 | 645 | 118 | 32 |
| speech-0 / input | 97.68 | 96.58 | 66.71 | 7228 | 4756 | 132 | 2093 |
| speech-0 / hopmask | 96.63 | 95.59 | 67.32 | 7228 | 4838 | 175 | 1896 |
| speech-0 / rnnoise | 98.20 | 97.15 | 67.80 | 7228 | 4821 | 146 | 2055 |
| speech-10 / input | 47.97 | 47.34 | 30.77 | 7228 | 1927 | 81 | 1414 |
| speech-10 / hopmask | 42.50 | 41.60 | 26.78 | 7228 | 1700 | 89 | 1218 |
| speech-10 / rnnoise | 46.30 | 45.21 | 28.80 | 7228 | 1841 | 105 | 1322 |

### Paired effects across readers

Subtract the named system from HopMask. Negative WER differences favor HopMask. Positive SI-SDR differences favor HopMask. Fewer, tied and more count readers by word edits. The 95% intervals resample 20 disjoint reader pairs. The input of a clean trial is its own reference, so no SI-SDR change is defined.

| Condition / comparator | Δ WER (pp) | Fewer | Tied | More | Δ SI-SDR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nonspeech / input | -7.82 [-8.96, -6.71] | 38 | 0 | 2 | +5.05 [+4.71, +5.39] |
| nonspeech / rnnoise | +6.11 [+5.35, +6.87] | 0 | 0 | 40 | +0.66 [+0.43, +0.88] |
| clean / input | +0.20 [-0.15, +0.52] | 11 | 15 | 14 | — |
| clean / rnnoise | +0.16 [-0.26, +0.57] | 13 | 11 | 16 | — |
| pink-0 / input | -32.04 [-35.04, -28.88] | 40 | 0 | 0 | +6.86 [+6.52, +7.20] |
| pink-0 / rnnoise | +13.65 [+11.32, +15.96] | 0 | 1 | 39 | +0.33 [+0.07, +0.59] |
| pink-10 / input | -4.31 [-7.03, -1.95] | 28 | 3 | 9 | +4.55 [+4.10, +4.98] |
| pink-10 / rnnoise | +3.90 [+2.87, +4.94] | 3 | 2 | 35 | +2.31 [+2.06, +2.52] |
| bursts-0 / input | +2.97 [+1.15, +4.84] | 10 | 2 | 28 | +5.25 [+5.00, +5.50] |
| bursts-0 / rnnoise | +4.29 [+2.99, +5.69] | 8 | 3 | 29 | -1.39 [-1.63, -1.16] |
| bursts-10 / input | +2.09 [+1.18, +3.06] | 10 | 5 | 25 | +3.53 [+3.10, +3.96] |
| bursts-10 / rnnoise | +2.59 [+1.68, +3.48] | 7 | 0 | 33 | +1.41 [+1.12, +1.68] |
| speech-0 / input | -1.04 [-3.11, +1.15] | 21 | 1 | 18 | -0.82 [-1.04, -0.65] |
| speech-0 / rnnoise | -1.57 [-3.19, +0.17] | 23 | 2 | 15 | -0.10 [-0.25, +0.05] |
| speech-10 / input | -5.47 [-7.54, -3.40] | 29 | 2 | 9 | +0.64 [+0.37, +0.90] |
| speech-10 / rnnoise | -3.80 [-5.11, -2.54] | 29 | 0 | 11 | +1.33 [+1.18, +1.48] |

## Post-hoc diagnostics

[Protocol and interpretation limits](onset-plan.md) · [Rust stream scores](runtime/test-native.csv) · [Tone trials](runtime/onset.csv)

### Error by time and frequency

Each entry is 10,000 times the mean of squared error energy divided by whole-recording clean energy. The first three and last five columns each add to the same total, up to rounding. The first three use elapsed milliseconds. The rest use Hz. Lower is better.

| Subset / filter | 0–250 | 250–1k | 1k+ | 0–125 | 125–500 | 500–2k | 2–4k | 4–8k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All / Gain | 22.16 | 100.43 | 131.16 | 139.61 | 69.03 | 38.44 | 4.65 | 2.03 |
| All / Phase | 19.08 | 90.80 | 126.92 | 125.82 | 67.06 | 37.21 | 4.62 | 2.10 |
| All / HopMask | 30.45 | 118.33 | 129.60 | 167.43 | 65.54 | 38.36 | 4.78 | 2.29 |
| bus / Gain | 43.93 | 155.03 | 88.10 | 260.99 | 15.30 | 8.63 | 1.31 | 0.83 |
| bus / Phase | 29.72 | 115.16 | 81.99 | 202.04 | 14.13 | 8.77 | 1.31 | 0.63 |
| bus / HopMask | 60.95 | 181.36 | 95.63 | 310.59 | 14.78 | 10.55 | 1.34 | 0.67 |
| cafe / Gain | 21.17 | 128.89 | 216.36 | 100.66 | 134.05 | 117.42 | 11.04 | 3.25 |
| cafe / Phase | 18.88 | 122.39 | 208.57 | 95.59 | 128.41 | 111.19 | 10.93 | 3.70 |
| cafe / HopMask | 28.30 | 126.10 | 204.02 | 101.96 | 126.74 | 113.90 | 11.55 | 4.28 |
| living / Gain | 15.62 | 110.06 | 176.46 | 108.40 | 149.50 | 35.33 | 5.19 | 3.72 |
| living / Phase | 17.18 | 120.96 | 175.17 | 122.26 | 147.57 | 34.36 | 5.19 | 3.94 |
| living / HopMask | 18.82 | 110.98 | 166.20 | 109.58 | 141.79 | 35.20 | 5.24 | 4.19 |
| office / Gain | 18.90 | 47.50 | 71.73 | 125.42 | 6.65 | 3.64 | 1.66 | 0.77 |
| office / Phase | 18.51 | 33.60 | 71.05 | 110.86 | 6.60 | 3.51 | 1.53 | 0.67 |
| office / HopMask | 31.74 | 106.87 | 85.95 | 210.19 | 6.99 | 4.89 | 1.73 | 0.76 |
| psquare / Gain | 11.38 | 61.05 | 102.96 | 103.42 | 39.02 | 27.34 | 4.05 | 1.56 |
| psquare / Phase | 11.25 | 61.89 | 97.60 | 98.71 | 37.99 | 28.34 | 4.15 | 1.55 |
| psquare / HopMask | 12.80 | 67.06 | 96.19 | 106.27 | 36.80 | 27.40 | 4.04 | 1.53 |

### Controlled tone histories

Early and late are the first and second 1.024 seconds. Each value is the mean SNR in dB over 48 clean validation crops with synthetic interference. The first two groups each average six tones. Δ subtracts the early silence score from the early tone score. Higher is better.

| Hz / filter | Early cold | Early silence | Early tone | Δ early | Late silence | Late tone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40–120 / HopMask | 2.40 | -0.39 | 2.21 | +2.60 | -0.88 | 3.08 |
| 40–120 / Phase | 3.29 | -0.26 | 2.70 | +2.96 | 1.35 | 6.79 |
| 40–120 / Gain | 3.49 | 0.32 | 3.09 | +2.77 | 6.22 | 8.58 |
| 160–4k / HopMask | -0.02 | -0.37 | -0.23 | +0.14 | -0.86 | 0.10 |
| 160–4k / Phase | 1.21 | -0.34 | 2.64 | +2.98 | -0.48 | 5.16 |
| 160–4k / Gain | 1.77 | -0.34 | 0.60 | +0.93 | -0.88 | 1.73 |
| 40 / HopMask | 7.66 | -0.38 | 13.75 | +14.13 | -0.88 | 15.30 |
| 40 / Phase | 8.90 | -0.37 | 2.95 | +3.32 | 3.67 | 17.20 |
| 40 / Gain | 6.49 | 0.90 | 3.85 | +2.95 | 15.47 | 17.44 |
| 50 / HopMask | 1.26 | -0.40 | 0.13 | +0.52 | -0.98 | 2.19 |
| 50 / Phase | 1.64 | -0.36 | 1.57 | +1.93 | 1.85 | 9.19 |
| 50 / Gain | 2.99 | 0.69 | 2.65 | +1.96 | 9.93 | 14.85 |
| 60 / HopMask | 2.34 | -0.44 | 0.22 | +0.66 | -0.71 | 2.56 |
| 60 / Phase | 2.61 | 0.14 | 2.32 | +2.18 | 5.31 | 8.92 |
| 60 / Gain | 4.47 | 1.09 | 3.76 | +2.68 | 10.46 | 12.37 |
| 80 / HopMask | 2.27 | -0.39 | -0.17 | +0.22 | -0.71 | 0.16 |
| 80 / Phase | 1.38 | -0.27 | 1.80 | +2.07 | -0.76 | 0.44 |
| 80 / Gain | 6.94 | 0.03 | 8.21 | +8.17 | 3.46 | 5.84 |
| 100 / HopMask | 1.14 | -0.36 | -0.34 | +0.02 | -1.02 | -0.84 |
| 100 / Phase | 4.70 | -0.34 | 6.56 | +6.89 | -0.95 | 4.07 |
| 100 / Gain | 0.31 | -0.42 | 0.18 | +0.59 | -0.99 | -0.10 |
| 120 / HopMask | -0.30 | -0.38 | -0.35 | +0.04 | -1.01 | -0.86 |
| 120 / Phase | 0.53 | -0.38 | 0.99 | +1.37 | -1.00 | 0.94 |
| 120 / Gain | -0.26 | -0.36 | -0.11 | +0.24 | -0.99 | 1.08 |
| 160 / HopMask | -0.37 | -0.39 | -0.39 | +0.01 | -1.02 | -0.90 |
| 160 / Phase | -0.11 | -0.37 | 0.53 | +0.90 | -1.02 | 4.90 |
| 160 / Gain | -0.18 | -0.38 | -0.01 | +0.37 | -1.01 | 3.09 |
| 250 / HopMask | 0.06 | -0.40 | 0.06 | +0.45 | -0.75 | 3.94 |
| 250 / Phase | -0.10 | -0.39 | 1.01 | +1.40 | -1.00 | 6.00 |
| 250 / Gain | -0.26 | -0.37 | -0.35 | +0.02 | -0.98 | 0.15 |
| 500 / HopMask | 0.86 | -0.35 | -0.08 | +0.26 | -0.51 | 0.25 |
| 500 / Phase | 2.34 | -0.29 | 2.22 | +2.51 | 1.09 | 8.82 |
| 500 / Gain | 4.98 | -0.39 | 1.08 | +1.46 | -0.99 | 6.87 |
| 1000 / HopMask | 0.00 | -0.29 | -0.21 | +0.08 | -0.87 | -0.73 |
| 1000 / Phase | 3.27 | -0.36 | 4.70 | +5.06 | -0.90 | 5.23 |
| 1000 / Gain | 5.99 | -0.29 | 3.15 | +3.44 | -0.52 | 1.65 |
| 2000 / HopMask | -0.34 | -0.35 | -0.32 | +0.03 | -0.98 | -0.98 |
| 2000 / Phase | 1.75 | -0.26 | 7.29 | +7.56 | -0.06 | 5.95 |
| 2000 / Gain | -0.19 | -0.29 | -0.21 | +0.09 | -0.89 | -0.73 |
| 4000 / HopMask | -0.35 | -0.41 | -0.40 | +0.01 | -1.02 | -1.01 |
| 4000 / Phase | 0.11 | -0.37 | 0.10 | +0.46 | -0.98 | 0.04 |
| 4000 / Gain | 0.27 | -0.31 | -0.09 | +0.23 | -0.90 | -0.63 |

### Reset at the end of the silent prefix

Mean SNR in dB from [all 7,488 state interventions](runtime/state.csv). The first four columns show the first 1.024 seconds and the next four columns show the second 1.024 seconds. G resets both global layers. L resets the local tile state. Both resets restore the cold state. Over 3,456 paired trials the largest absolute SNR difference against Rust was 0.000679 dB.

| Hz / filter | Early none | Early G | Early L | Early both | Late none | Late G | Late L | Late both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean / HopMask | 46.99 | 36.13 | 48.19 | 40.41 | 47.62 | 48.07 | 48.03 | 48.41 |
| Clean / Phase | 46.69 | 40.32 | 46.58 | 39.78 | 45.82 | 46.34 | 45.98 | 46.29 |
| Clean / Gain | 49.30 | 37.29 | 49.44 | 39.28 | 48.43 | 49.42 | 49.21 | 49.51 |
| 40–120 / HopMask | -0.39 | 4.16 | -0.33 | 2.40 | -0.88 | 3.70 | 0.72 | 3.23 |
| 40–120 / Phase | -0.26 | 4.15 | -0.13 | 3.29 | 1.35 | 6.16 | 2.78 | 6.15 |
| 40–120 / Gain | 0.32 | 7.51 | 0.81 | 3.49 | 6.22 | 8.17 | 7.37 | 8.37 |
| 160–4k / HopMask | -0.37 | -0.09 | -0.32 | -0.02 | -0.86 | -0.16 | -0.69 | 0.12 |
| 160–4k / Phase | -0.34 | 0.08 | -0.20 | 1.21 | -0.48 | 1.41 | 0.99 | 4.23 |
| 160–4k / Gain | -0.34 | 1.23 | -0.30 | 1.77 | -0.88 | 0.48 | -0.71 | 1.78 |

## Timing samples

Durations are in microseconds, on one Windows x64 laptop. The first measurement set below ran without concurrent model fitting. The other ran while a GPU fit was in progress. These are separate runs under ordinary OS scheduling. They do not isolate a causal effect of load.

### Model hop

| Run / engine or frames | Calls | Median | p99 | p99.9 | Maximum | Period | Over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No fit / native | 50,000 | 79.5 | 135.3 | 618.2 | 968.6 | 8000.0 | 0 |
| No fit / wasm | 50,000 | 129.2 | 219.0 | 698.5 | 1150.1 | 8000.0 | 0 |
| During fit / native | 50,000 | 89.9 | 205.2 | 610.6 | 1482.7 | 8000.0 | 0 |
| During fit / wasm | 50,000 | 147.7 | 293.8 | 768.4 | 2725.7 | 8000.0 | 0 |

### CLAP host callback

| Run / engine or frames | Calls | Median | p99 | p99.9 | Maximum | Period | Over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No fit / 16000 Hz / 128 | 10,000 | 78.9 | 132.5 | 282.6 | 705.9 | 8000.0 | 0 |
| No fit / 44100 Hz / 128 | 10,000 | 3.9 | 111.6 | 231.7 | 307.3 | 2902.5 | 0 |
| No fit / 48000 Hz / 32 | 10,000 | 0.6 | 84.7 | 111.9 | 655.1 | 666.7 | 0 |
| No fit / 48000 Hz / 64 | 10,000 | 1.2 | 94.3 | 171.0 | 666.8 | 1333.3 | 0 |
| No fit / 48000 Hz / 128 | 10,000 | 2.4 | 105.7 | 307.3 | 900.3 | 2666.7 | 0 |
| No fit / 48000 Hz / 256 | 10,000 | 80.4 | 118.0 | 614.9 | 872.8 | 5333.3 | 0 |
| No fit / 48000 Hz / 512 | 10,000 | 89.7 | 226.4 | 745.1 | 1009.0 | 10666.7 | 0 |
| No fit / 96000 Hz / 128 | 10,000 | 2.5 | 95.9 | 183.2 | 538.3 | 1333.3 | 0 |
| During fit / 16000 Hz / 128 | 10,000 | 82.6 | 147.5 | 237.3 | 672.6 | 8000.0 | 0 |
| During fit / 44100 Hz / 128 | 10,000 | 4.0 | 112.4 | 196.3 | 286.4 | 2902.5 | 0 |
| During fit / 48000 Hz / 32 | 10,000 | 0.6 | 93.5 | 133.2 | 295.1 | 666.7 | 0 |
| During fit / 48000 Hz / 64 | 10,000 | 1.2 | 103.7 | 185.0 | 681.0 | 1333.3 | 0 |
| During fit / 48000 Hz / 128 | 10,000 | 2.5 | 128.8 | 232.2 | 645.2 | 2666.7 | 0 |
| During fit / 48000 Hz / 256 | 10,000 | 81.3 | 138.6 | 272.9 | 839.1 | 5333.3 | 0 |
| During fit / 48000 Hz / 512 | 10,000 | 90.1 | 224.4 | 488.7 | 1488.8 | 10666.7 | 0 |
| During fit / 96000 Hz / 128 | 10,000 | 2.5 | 99.6 | 155.3 | 228.8 | 1333.3 | 0 |
