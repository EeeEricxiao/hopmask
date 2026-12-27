# From project audio to a 16 kHz model and back

[Install or compile the effect](../plugin/README.md) · [C host](../plugin/host.c) ·
[Engine](../plugin/src/engine.rs) · [Resampler](../plugin/src/resample.rs)

The audio thread consumes and returns exactly the host block length. A
separate Rust crate links to the same trained network as the CLI. The CLAP
binary embeds one copy of the primary weights, which it validates at
activation. There is no file or network access from the processor.

## Timing and bandwidth

Let $F$ be the host rate, $M=16000$ the model rate and $H=128$ the hop.
For conversion from $a$ to $b$, use an input-sample radius

$$
R(a,b) = \left\lceil 64a/\min(a,b) \right\rceil.
$$

For equal rates bypass the converter and take $R=0$. With
$D=R(F,M)$ and $U=R(M,F)$ the declared host delay in samples is

$$
L = D + \left\lceil (2H+U)F/M \right\rceil.
$$

For instance $F=44100$ gives $D=177$, $U=64$ and $L=1059$.
The first stage emits model sample $m$ once the input includes sample
$\lfloor mF/M\rfloor+D$. The model needs a complete hop and one more hop
before it can emit the first nonnegative block. For output sample $k$, the
last filtered model sample required is $j=\lfloor kM/F\rfloor+U$.
The block containing $j$ needs at most $j+2H$ model input samples.
By host input index $k+L$, that entire prefix has arrived. The dry ring
then supplies exactly sample $k$. Both paths start with $L$ zeros.

At each conversion the phase clock is a reduced rational ratio of rates
rounded to microhertz. It uses integer quotient and remainder, independent of
packet boundaries. The coefficient bank uses normalized Kaiser-windowed sinc
kernels with $\beta=10$ and cutoff $0.47\min(a,b)$ Hz. It stores all phases
up to 640. Larger denominators use linear interpolation between adjacent
kernels, preserving the original clock. The input range is bounded to
1–768 kHz for host interoperability. **Audio quality checks concentrate on
8–192 kHz**. Extreme rates only have engineering tests. No converter can
recover frequencies absent from a telephone recording.

After input ceases, exact zeros eventually replace the four analysis hops,
two previous spectra and synthesis carry. The recurrent state can persist,
but it multiplies zero spectra. The conservative host tail includes the
latency, FIR support, seven extra hops and two host samples for rounding.
A reset clears the processor and rings immediately.

## Sample checks

The independent C host loads the actual exported dynamic library via the
[CLAP 1.2.11](https://github.com/free-audio/clap/tree/1.2.11) headers.
It checks mono I/O, host latency notifications, in-place processing,
variable packets, resets, bypass, two automation transitions at non-block
offsets, short state reads and writes, and rejection of a truncated state.
The exported implementation uses [clap-sys 0.6.0](https://docs.rs/clap-sys/0.6.0/),
which declares CLAP 1.2.10.

The separate [SciPy check](../tools/check_plugin.py) places the native model
between two `resample_poly` calls. It constructs a single float64 FIR on the
conceptual upsampled grid and normalizes every phase to unity DC gain.
That implementation shares the model but avoids the plugin's ring buffers,
kernel table, phase counter and callback scheduler. The native model itself
is checked [against PyTorch](runtime.md#numerical-acceptance).

On Windows x64 the [72 comparisons](runtime/plugin.csv) cover a noisy
logarithmic sweep with silence and impulses plus five fixed validation
recordings, each at 12 rates. The recorded speech source is already 16 kHz.
This experiment checks integration, not generalization to other microphones.

| Matched samples | Worst absolute error | Worst per-signal RMS | At 16 kHz |
| ---: | ---: | ---: | ---: |
| 11,680,550 | 3.85e−6 or less | 4.24e−7 or less | Identical |

The standalone [CLAP validator](https://github.com/free-audio/clap-validator/releases/tag/0.4.1)
build `0.4.1-127-g152b982` passed 32 tests on the unpacked Windows build.
Twelve tests were skipped, including unsupported double-precision audio,
MIDI notes, configurable layouts and presets. No commercial host was involved.

## Callback budget

The [test allocator](../plugin/src/allocation.rs) counts heap calls made
through Rust's global allocator on one test thread. It observes start, 257
callbacks, a reset and stop at each of five rates, with an automation event
in every callback. Both debug and release builds recorded zero allocations
and zero frees during those regions. Activation allocates the model, history
and filter coefficients. Host callbacks and the OS have their own costs.

A separate measurement uses the C host, a deterministic synthetic signal,
1,024 warmups and 10,000 measured blocks per configuration. The timer
surrounds the whole `block` call including buffer setup and output checks.
It excludes library loading, device I/O, writing the timing file and time
between callbacks. The period is `frames / rate`. The maximum time and
overrun count matter because a short callback can trigger a full neural hop
even if its neighbors only resample. These back-to-back measurements on an
Intel Core Ultra 9 275HX under Windows x64 are not hard real-time guarantees.

Without concurrent training, none of the 80,000 calls exceeded its period.
The closest came at **32 frames / 48 kHz**, with only 11.6 µs to spare on
the longest call. For hosts doing other work, allow headroom. The median
at 128 frames can be misleading because many calls do not run the network.

| Rate | Frames | Median µs | p99 µs | Maximum µs | Period µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,000 | 128 | 78.9 | 132.5 | 705.9 | 8,000.0 |
| 44,100 | 128 | 3.9 | 111.6 | 307.3 | 2,902.5 |
| 48,000 | 32 | 0.6 | 84.7 | 655.1 | 666.7 |
| 48,000 | 128 | 2.4 | 105.7 | 900.3 | 2,666.7 |
| 48,000 | 512 | 89.7 | 226.4 | 1,009.0 | 10,666.7 |
| 96,000 | 128 | 2.5 | 95.9 | 538.3 | 1,333.3 |

[All eight settings in two runs](tables.md#clap-host-callback) ·
[Raw calls](runtime/callbacks.csv) · [During GPU training](runtime/loaded/callbacks.csv)

## Reproduce

Use the [build instructions](../plugin/README.md#build-and-verify). For a
Linux checkout with the validation cache the following commands recheck
the audio and collect a new set of wall times.

```sh
lib=plugin/target/release/libhopmask_clap.so
exe=rust/target/release/hopmask-native
mkdir -p runs/plugin
python -m tools.check_plugin ./host "$lib" "$exe" --valid data/16k --csv runs/plugin/plugin.csv
python -m tools.plugin_timings runs/plugin --run ./host "$lib"
```

Without the cache, omit `--valid data/16k` for the synthetic test. Use
`python -m tools.plugin_timings runs/plugin` to summarize the CSV again.
The regular workflow builds the effect and checks the unpacked archive on
each runner. The optional manual release check uses the external validator
with [pinned archive and executable digests](../tools/validator_fixture.py).
The Windows release ZIP contains the program directly. The Linux and macOS
ZIPs each contain a compressed tar archive whose name starts with
`clap-validator-0.3.2-127-g152b982`. The loader checks the distributed
bytes and reads only the expected program from the inner archive.
