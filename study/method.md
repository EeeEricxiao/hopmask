# Inside HopMask

**Question.** A small recurrent network already has a memory of earlier
speech. Is there still a benefit to letting it combine the actual complex
spectra of preceding frames? Three models have the same context and training
budget. Their final projections give them different ways to synthesize audio.

- [Filter bank and features](../src/hopmask/filterbank.py)
- [Full-band and subband network](../src/hopmask/model.py)
- [Independent Rust implementation](../rust/src/filterbank.rs)
- [Prespecified comparison](protocol.md)

## 1. Causality, support and delay

Let $H=128$ samples at 16 kHz. Each call consumes block $m$ and analyzes
the most recent $4H$ samples with a 512-point real FFT. Frame $m$ begins
at $(m-3)H$. Its last input is $(m+1)H-1$. Negative indices contain zeros.
Only the last two hops of each inverse transform contribute to the waveform.

For $0\le j<H$ use $\theta_j=\pi(j+1/2)/(2H)$. The analysis window $a$
rises over three hops and falls over the last one.

$$
a[n] = \sin\!\left(\frac{\pi(n+1/2)}{6H}\right)
\quad (0\le n<3H), \qquad
a[3H+j] = \cos\theta_j
$$

The synthesis window $b$ is zero before sample $2H$. The remaining weights are

$$
b[2H+j] = \frac{\sin^2\theta_j}{a[2H+j]}, \qquad
b[3H+j] = \cos\theta_j .
$$

Write $v_m$ for the inverse transform of the filtered spectrum. The returned
block covers samples $(m-1)H$ through $mH-1$.

$$
y[(m-1)H+j] = b[2H+j]v_m[2H+j] + b[3H+j]v_{m-1}[3H+j]
$$

With the identity filter the contributions at every real sample sum to
$\sin^2\theta_j + \cos^2\theta_j = 1$. The asymmetric support lets the network
inspect 32 ms of context while retaining only two hops for synthesis.
A learned filter need not preserve energy.

| Input received | Fixed-hop result | File and chunked APIs |
| --- | --- | --- |
| Samples 0–127 | Startup, covers negative time | Emit nothing |
| Samples 128–255 | Output 0–127 | Emit 128 aligned samples |
| Samples 256–383 | Output 128–255 | Emit the next 128 samples |
| End of input | Complete a partial block, then process one zero block | Emit remaining samples and trim padding |

The output **index shift** is 8 ms. **First full block availability** requires
256 input samples, or 16 ms of captured audio, plus computation. Relative to
the first sample in a returned block the furthest input is 255 samples ahead.
This is causal at the block boundary. The browser worklet buffers another hop
for arbitrary render quanta and emits an uninterrupted stream with a
256-sample index shift. Audio hardware, browser scheduling and resampling add
their own latency. See [continuous-stream tests](continuity.md).

## 2. Phase-aware features

A real transform has 257 unique frequencies, spaced by 31.25 Hz. There are
128 analysis bands, with a wider pooling interval at higher frequencies.

| Bands | FFT bins used for features | Bins per band |
| --- | --- | ---: |
| 0–63 | 0–63 | 1 |
| 64–95 | 64–127 | 2 |
| 96–127 | 128–255 | 4 |

Bin 256 shares the final band's filter. It is omitted from input features.
Let $X_{m,k}$ be an unnormalized analysis coefficient. A sinusoid exactly on
bin $k$ advances by $e^{2\pi i kH/(4H)} = i^k$ per hop. Rotate the two
previous spectra into the current phase convention with exact sign and axis
swaps.

$$
Z_{0,k}=X_{m,k}, \qquad
Z_{1,k}=i^k X_{m-1,k}, \qquad
Z_{2,k}=(-1)^k X_{m-2,k}
$$

Define $P_{m,b}=10^{-10}+\mathrm{mean}_{k\in b}|Z_{0,k}|^2/256$.
The denominator 256 is the analysis window's squared norm.
Let $u_{m,b}=\tfrac12\ln P_{m,b}$ and compute $v$ by the same rule over all
256 feature bins. For the first frame the previous spectrum is zero and the
previous power is the floor. A bandwise coherence captures phase evolution.

$$
C_{m,b} =
\frac{\mathrm{mean}_{k\in b}(Z_{0,k}\overline{Z_{1,k}})}
{256\sqrt{P_{m,b}P_{m-1,b}}}
$$

The five inputs per band are

$$
\left[
(u+6)/4,\quad
(u-v)/3,\quad
\mathrm{clip}(u-u_{\mathrm{prev}},-4,4)/3,\quad
\Re C,\quad
\Im C
\right].
$$

No per-file normalization, clean reference or future noise estimate enters
the deployed model.

## 3. Two recurrent scales

The first four features of every band feed the global branch. The local
branch sees all five, including the signed imaginary coherence. One tile
owns four adjacent bands. It also reads two neighboring bands on each side
with zero padding at the edges. Each tile has its own recurrent state and
shares its weights with the other 31 tiles.

| Per-hop operation | Input → output | Dense MACs for the three-frame model |
| --- | --- | ---: |
| Global affine, layer norm, SiLU | 512 → 128 | 65,536 |
| Two stacked GRU layers | 128 → 128 → 128 | 196,608 |
| Context projection | 128 → 32 × 16 | 65,536 |
| Shared local GRU, evaluated on 32 tiles | 40 local + 16 global → 48 | 479,232 |
| Shared affine, SiLU, affine | 48 → 48 → 4 × 6 per tile | 110,592 |
| **Total** | **128 bands × 6 real outputs** | **917,504** |

There are 125 hops per second, or 114.688 million logical dense multiply-adds
per second. The count includes all three GRU gates and both matrix products.
It excludes biases, gates' pointwise arithmetic, nonlinearities, normalization,
filtering, transforms and any padded SIMD lanes. Sharing reduces parameter
storage. Applying the shared GRU 32 times still accounts for more than half
of the dense operations.

## 4. Complex synthesis

For the six predictions $r_0,\ldots,r_5$ of one band the multipliers are

$$
\begin{aligned}
h_0 &= 1.2\,\sigma(r_0)+0.5i\tanh(r_1) \\
h_1 &= 0.4\,(\tanh(r_2)+i\tanh(r_3)) \\
h_2 &= 0.4\,(\tanh(r_4)+i\tanh(r_5)) .
\end{aligned}
$$

Each bin in the band receives
$Y_{m,k}=h_0 Z_{0,k}+h_1 Z_{1,k}+h_2 Z_{2,k}$. Only the real component
at DC and Nyquist reaches synthesis. The multipliers are bounded but
their sum can amplify the input or rotate its phase. Turning the
mix slider down combines dry and enhanced **waveforms**. For a plotted
complex pair $X,Y$ and mix $w$ the displayed power includes the cross term

$$
(1-w)^2|X|^2 + w^2|Y|^2 + 2w(1-w)\Re(X\overline{Y}).
$$

The listening plots use centered Hann windows for display only.
The separate inspector reads up to 256 actual analysis hops, excluding the
terminal flush. It initially selects the largest input magnitude between
125 Hz and 4 kHz. “Peak contribution from past frames” finds the largest
$|h_1 Z_1+h_2 Z_2|$ among displayed cells. This is an illustrative extreme.
The signed weights and vectors describe synthesis before the mix slider.
A large coefficient alone cannot establish which sound the filter removed.

| Independently fitted model | Outputs per band | Active terms | Parameters |
| --- | ---: | --- | ---: |
| Gain only, `magnitude` | 1 | Real part of $h_0$ | 347,924 |
| Phase mask, `phase` | 2 | Complex $h_0$ | 348,120 |
| HopMask, `complex` | 6 | All three | 348,904 |

All three receive the same phase-aware features. In a second diagnostic,
`taps=0,1,2` on the full model keeps just the real gain, the current complex
weight or the current and previous complex weights. These are interventions on
a model trained to use all three terms.

## 5. Optimization

Training uses uniform sampling of utterances with replacement and a random
start within each utterance. Short clips get trailing zeros. Signal gain
is uniform in dB between −12 and +6. Scale the residual noise by a further
uniform −3 to +3 dB, dropping it entirely with probability 0.08. The crop
generator has a separate seed, so changing the final projection size cannot
change the augmentation schedule for a given fit seed.

The [objective](../experiments/objective.py) discards the first 12 hops of
a 192-hop training crop from the loss. Divide both signals by the clean RMS
with $10^{-5}$ added to the mean square. At each size 256, 512 and 1024,
use unit-norm periodic Hann windows with quarter-window hops and no centering.
For complex coefficient $S$ let $q=|S|^2+10^{-6}$, $A(S)=q^{0.15}$ and
$B(S)=S q^{-0.35}$. Average the following loss equally across the three
resolutions and then add the time-domain term once.

$$
\mathcal L_{\mathrm{spec}}
= \mathrm{mean}\big[(A(\hat S)-A(S))^2+
 0.3\,|B(\hat S)-B(S)|^2\big]
$$

$$
\mathcal L_{\mathrm{time}} =
0.025\,\mathrm{mean}_{\mathrm{batch}}
\ln\!\left(1+100\,\mathrm{mean}_{t}(\hat s_t-s_t)^2\right)
$$

Use AdamW with betas (0.9, 0.98), weight decay 0.01, gradient norm cap 2,
750 warmup steps to 0.002 and cosine decay to 0.0001. After step $t$ the
EMA moves a fraction $\max(0.007,2/(t+1))$ toward the new weights. The
[training loop](../experiments/train.py) evaluates the entire aligned
validation set, including every utterance's startup and tail.

## Related work

The design draws on the distinction between mask estimation and temporal
complex filtering in [DeepFilterNet](https://arxiv.org/abs/2110.05588)
and its [perceptually motivated extension](https://arxiv.org/abs/2305.08227), and on phase-aware
speech enhancement work such as [DCCRN](https://arxiv.org/abs/2008.00264).
HopMask has its own feature layout, window pair, neural network, training
implementation and deployment code. The study tests a specific filter choice
within this architecture.
