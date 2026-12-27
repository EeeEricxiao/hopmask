# Reproduction guide

Pick the least expensive level that answers your question. Commands use a
clone or the unpacked source distribution and a POSIX shell. Both include
the control weights, measurement tables and offline lab. Paths are relative to the
repository root. Use a fresh environment and keep generated data under
`data/` and `runs/`.

| Goal | Speech download | Training | Tools |
| --- | --- | --- | --- |
| Listen or inspect a filter | None | None | [Browser lab](https://eeeericxiao.github.io/hopmask/) |
| Verify paired comparisons | None | None | Python with study dependencies |
| Audit bundled code and measurements | None | None | Python and Node |
| Recompute all test scores | Two test archives and logs, ~325 MB | None | Python, nine released filters |
| Compare native and browser outputs | None for stress inputs | None | Rust, Python, Node |
| Fit the complete study | All five archives, ~5.64 GB | 540,000 updates | PyTorch, CUDA recommended |

## Environment

The recorded fits used Python 3.12.14, NumPy 2.4.6, PyTorch 2.11.0 with
CUDA 12.8 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Corpus resampling
and external metrics used SciPy 1.18.1 and pystoi 0.4.1. The native and web
measurements used Rust 1.91.1 and Node 24.24.0 on Windows x64. See the
[workflow](../.github/workflows/verify.yml) for the compatibility tests.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.4.6 scipy==1.18.1 pystoi==0.4.1
python -m pip install -e '.[study,dev]'
python -m pytest -q
```

For CUDA training, select the compatible PyTorch build when installing
PyTorch. On Windows activate with `.venv\Scripts\Activate.ps1`. The
`hopmask` wheel alone includes the inference package and main model.
The experiments and audit commands run from the source tree. To check that
the source distribution contains the exact files from a clean checkout,
run `python -m build` followed by `python -m tools.check_source dist` there.

## 1. Recompute the statistics without downloading audio

```sh
python -m experiments.report --check
python -m experiments.reference_report --check
python -m experiments.asr_report --check
python -m tools.onset --check
python -m tools.state_probe --check
python -m tools.figures --check
python -m tools.tables --check
python -m tools.audit
```

The first three commands read the trial tables and recompute aggregates and
paired intervals. The [recognition guide](transcription-run.md) covers
the separate 40-reader study. Omit `--check` from a report, table or figure
command to regenerate that output. The full audit checks checkpoint selection,
shared settings, weight identities, sample coverage, timing quantiles,
the five metadata-only listening selections, three score-selected adverse cases
and the exact HTML bytes. It runs
Node to check the inline scripts. It reuses the recorded WASM bytes after
checking their digest. The workflow also builds a **new** WASM module from
source and runs its numerical and browser checks separately.

### Statistical unit

Each row describes a complete recording. Pair output and input by ID and
verify that speaker, noise, nominal SNR and length agree across all files.
There are 824 unique test IDs and exactly two speakers. Compute means over
utterances, so a short clip counts as much as a long one.

For scale-invariant SDR, remove both signal means and project output $y$
onto target $s$ with $p=(s^T y/s^T s)s$. Report
$10\log_{10}(\|p\|^2/\|y-p\|^2)$. For ordinary SNR use the original
uncentered waveforms and $10\log_{10}(\|s\|^2/\|y-s\|^2)$. Energy floors
are $10^{-12}$. STOI is the standard non-extended score on its native scale.
Level change compares output energy with **reference** energy in the CSV.
The web lab's local-file meter instead compares output to **input**, the
only signal available there. The out-of-range count uses $|y|>1$ before
PCM quantization.

Each bootstrap draw resamples 393 recordings from p232 and 431 from p257
with replacement. The same counts multiply all paired differences.
The percentile endpoints are 2.5% and 97.5% of 10,000 draws from NumPy's
default generator with seed 2731. These are conditional on the two speakers
and the fitted systems. The three fit seeds stay separate. The intervals
for secondary endpoints are descriptive and unadjusted for multiplicity.
For metric background see [Le Roux et al.](https://arxiv.org/abs/1811.02508)
and [Taal et al.](https://sps.ewi.tudelft.nl/pubs/Taal2011_1.pdf).

## 2. Recompute model scores from audio

Download `hopmask-0.1.0-models.zip` from the
[release](https://github.com/EeeEricxiao/hopmask/releases/latest) and extract
the nine `.hm` files directly into `runs/weights/`. Check the release
manifest and run `python -m tools.package_models hopmask-0.1.0-models.zip --verify`.
The three primary files are also in the repository. The
[model card](../MODELS.md) explains the names and filter choices.

```sh
python -m experiments.prepare data data/16k --only test --download
python -m experiments.evaluate data/16k runs/weights study/runs runs/recheck/scores \
  --device cpu --threads 2 --workers 4
python -m experiments.report --directory runs/recheck
```

`evaluate` verifies the portable file digests against the training traces
before scoring. It produces 22 tables for the noisy input, nine models on
noisy audio, the same nine models on clean input and three interventions
on the primary model. `--only input complex-173` is useful for a quick
two-condition check. The report requires the full table set. Small
differences can arise from FFT and recurrent kernels across devices.
Use the recorded tables for exact statistical reproduction.

The [external reference protocol](reference.md) gives the optional RNNoise
build and two additional conditions. To put those results next to a fresh
run, use `--output runs/recheck/reference` for the evaluation and
`--directory runs/recheck` for the supplementary report.

## 3. Prepare and train

The corpus is [VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117),
28-speaker variant. Source archives and checksums are in
[assets.json](../experiments/assets.json). Without `--download` the
preparation program requires the named files to be present already. It
checks archive lengths, published MD5 digests, unique IDs, log coverage,
speaker disjointness and matched waveform lengths. It reads members from
ZIPs without unpacking archive-supplied paths to disk.

```sh
python -m experiments.prepare data data/16k --download
```

Each cache consists of a JSON index and a contiguous file of little-endian
float32 noisy/clean pairs. Downsampling uses the same 1:3 polyphase Kaiser
kernel (β = 8.6) on both channels. The three caches total about 4.59 GB.
Use at least 12 GB of working space for archives, caches and checkpoints.

| Split | Speakers | Utterances | Samples per channel | Hours |
| --- | --- | ---: | ---: | ---: |
| Train | 26 | 10,802 | 504,464,620 | 8.758 |
| Validation | p226, p287 | 770 | 36,473,471 | 0.633 |
| Test | p232, p257 | 824 | 33,152,737 | 0.576 |

The first training crop sampler seed is the fit seed plus one. Each update
draws 32 crops of 192 hops (24,576 samples). Reference training keeps a
float16 copy of the prepared training samples on the GPU and computes
features, weights and loss in float32. The CUDA run allows TF32 for matrix
multiplication and cuDNN and uses fused AdamW. The recorded setup fixes
the data and pseudorandom crop schedule. Floating-point kernels can vary
across GPUs and versions, so an independently trained file may have a
different digest.

```sh
for seed in 173 419 853; do
  for model in complex phase magnitude; do
    python -m experiments.train data/16k "runs/fit/$model-$seed" \
      --architecture "$model" --device cuda --seed "$seed" || exit 1
  done
done
python -m experiments.collect runs/fit runs/refit/weights runs/refit/runs
python -m experiments.evaluate data/16k runs/refit/weights runs/refit/runs runs/refit/scores
python -m experiments.report --directory runs/refit
```

The trainer refuses an existing run unless `--resume` is supplied. Resume
restores model, EMA, optimizer, crop generator and best snapshot from the
last complete validation checkpoint. Settings and corpus digests must match.
Updates after that checkpoint are replayed. Only load trusted local PyTorch
checkpoints. Releases distribute portable parameter arrays.

The [protocol](protocol.md) specifies selection. Each [run trace](runs)
contains 40 validation passes, 241 logged updates including step 1, the
configuration, selected step and exported file digest. For the official
weights with a complete local cache, check the data identities and
recreate all eight listening pairs with

```sh
python -m tools.audit --weights runs/weights --cache data/16k
python -m tools.package_models runs/weights --out dist
```

## 4. Build and exercise both portable engines

```sh
rustup toolchain install 1.91.1 --profile minimal --component clippy,rustfmt \
  --target wasm32-unknown-unknown
export RUSTUP_TOOLCHAIN=1.91.1
cargo test --locked --manifest-path rust/Cargo.toml
cargo build --locked --release --manifest-path rust/Cargo.toml --bins --examples
RUSTFLAGS="-Ctarget-feature=+simd128" cargo build --locked --release \
  --manifest-path rust/Cargo.toml --lib --target wasm32-unknown-unknown
bin=rust/target/release
wasm=rust/target/wasm32-unknown-unknown/release/hopmask.wasm
model=src/hopmask/hopmask.hm

python -m tools.native_io "$bin/hopmask-native" "$model"
node tools/test-dsp.mjs
node tools/test-engine.mjs "$wasm" "$model"
node tools/footprint.mjs "$wasm" "$bin/examples/footprint"
python -m tools.diagnostics "$wasm" "$model" study/controls/*.hm
for w in "$model" study/controls/*.hm; do
  python -m tools.parity "$w" "$bin/hopmask-native" "$wasm"
done

python -m tools.build_web "$wasm" --output build/lab.html
python -m playwright install chromium
python -m tools.browser build/lab.html
```

The five top-row examples use only the [prespecified metadata rule](examples.json).
Two separate post-hoc examples under the results table minimize the primary
model's change from input in SI-SDR and STOI, respectively, with ties broken
by utterance ID. A third minimizes the change in SI-SDR against the
gain-only control. The case labels show the original floating-point test
scores. Recomputing the SI-SDR gain in the lab uses the PCM16 copies.

The web builder normally reuses the published PCM examples. Supply
`--cache data/16k` to regenerate them. The browser harness uses a local file
with the browser offline, installs a synthetic input, checks resource
release even for delayed permission responses, and compares rendered
audio with PyTorch at three mix settings. It does not open a real microphone.
Run `--engine firefox` for the second full engine. `--engine webkit --file-only`
covers file processing and display when the test runtime lacks Web Audio.

For a full runtime check add `--valid data/16k --csv runs/parity.csv` to the
primary parity command. Timing requires the validation data. Use a CPU label
that describes the test machine.

```sh
python -m tools.precision "$model" data/16k runs/precision.csv
python -m tools.benchmark data/16k "$model" "$bin/examples/timings" "$wasm" \
  runs/timing --cpu "CPU model"
python -m tools.continuity "$model" data/16k "$bin/examples/segments" \
  "$bin/hopmask-native" runs/continuity.csv
```

The benchmark warms up 1,024 hops, resets state and processes a contiguous
100 seconds of validation audio. Four measured repetitions alternate
the execution order of the native and Node WASM processes. Per-hop
wall times exclude model load and file I/O. The Node measurement includes
copying the input into WASM memory and the host call. See the
[runtime guide](runtime.md) and [stream-boundary stress test](continuity.md).

The [CLAP effect](../plugin/README.md) has its own build, C host and
[host-rate tests](plugin.md). These use the same primary weights and Rust
engine. The effect and CLAP headers are optional for every command above.

## 5. Repeat the exploratory diagnostics

Complete sections 2 and 4 and prepare the validation split from the training
archives. Run the following in a fresh checkout if you want to preserve the
published CSVs. These commands regenerate them in place. The final command
requires the preceding tone observations for its cross-engine checks.

```sh
python -m tools.native_scores data/16k "$bin/examples/segments" study/runtime/test-native.csv --jobs 3
python -m tools.onset --cache data/16k --segments "$bin/examples/segments" --jobs 3
python -m tools.state_probe --cache data/16k
```

The [diagnostic design](onset-plan.md) separates the observation on test
data, the synthetic mixture experiment and the subsequent GRU intervention.
Both the Rust executable and the PyTorch path use the three seed-173
exports in the repository. Last digits may vary with CPU and math library.
