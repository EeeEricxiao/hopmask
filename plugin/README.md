# HopMask for CLAP

A mono speech effect for hosts that load [CLAP](https://cleveraudio.org/)
plugins. The recurrent model runs locally on the CPU. The only controls are
**Denoise mix** and **Bypass**. Use the generic parameter view in your host.
No account, GPU, sample files or separate model directory are needed.

## Install

1. From the [releases](https://github.com/EeeEricxiao/hopmask/releases/latest),
   select the **clap** ZIP for your operating system and architecture.
   The command-line program is a separate download.
2. Extract `HopMask.clap` and copy it into one of the host's plugin directories.
   On macOS copy the complete bundle, including its `Contents` directory.

   | System | [Default per-user location](https://github.com/free-audio/clap/blob/1.2.11/include/clap/entry.h) |
   | --- | --- |
   | Windows | `%LOCALAPPDATA%\Programs\Common\CLAP\` |
   | Linux | `~/.clap/` |
   | macOS | `~/Library/Audio/Plug-Ins/CLAP/` |

3. Rescan plugins. Add **HopMask** to a mono speech track and start with a
   dry recording you can keep. Try 70% mix, then compare 100% wet against bypass.
   Automate the mix to bring back consonants or ambience when needed.

The builds have no publisher signature or Apple notarization. Your OS may
block them. Building locally is an option. Automated tests cover a small
C host and the actual exported plugin interface. Compatibility with a
particular commercial workstation or audio interface is unverified.

## What to expect

- The wet path runs at 16 kHz. At higher project rates it rolls off above
  about 7 kHz. The dry path retains the original bandwidth. Use for voice,
  where this trade-off is acceptable. This model may also remove quiet speech.
- Input and output are mono float32. Leave headroom for peaks. There is no
  limiter. Non-finite input and values smaller than `1e-18` in absolute value
  become zero. Input magnitude is capped at 16.
- The plugin reports its delay to the host. Dry and wet paths have equal
  latency. The host may add its own buffering and device delay.

  | Project rate | Reported samples | Delay |
  | ---: | ---: | ---: |
  | 8,000 Hz | 256 | 32.00 ms |
  | 16,000 Hz | 256 | 16.00 ms |
  | 44,100 Hz | 1,059 | 24.01 ms |
  | 48,000 Hz | 1,152 | 24.00 ms |
  | 96,000 Hz | 2,304 | 24.00 ms |

- Host automation applies at event offsets with a 5 ms full-scale ramp.
  The plugin's own bypass keeps the recurrent state warm and preserves delay.
  It continues consuming CPU. Host-level hard bypass may behave differently.
- A host reset clears audio history. Saving a project stores both controls,
  never the audio or recurrent state. The effect uses the primary seed 173,
  three-tap complex model.

## Build and verify

From the repository root with Rust 1.91.1 and Python 3.12, run

```sh
cargo test --locked --release --manifest-path plugin/Cargo.toml
cargo build --locked --release --manifest-path plugin/Cargo.toml
```

For the archive check, obtain the [CLAP 1.2.11 headers](https://github.com/free-audio/clap/tree/1.2.11)
and compile the independent host. On Linux use

```sh
cc -O2 -std=c11 -I/path/to/clap/include plugin/host.c -ldl -lm -o host
python -m tools.package_plugin plugin/target/release/libhopmask_clap.so --host ./host
```

On macOS use the same commands without `-ldl` and replace `.so` with `.dylib`.
On Windows use an x64 Visual Studio Developer shell, set
`RUSTFLAGS=-Ctarget-feature=+crt-static` before the release build, then run

```powershell
cl /nologo /O2 /std:c11 /MT /I"C:\path\to\clap\include" plugin\host.c /Fehost.exe
python -m tools.package_plugin plugin\target\release\hopmask_clap.dll --host host.exe
```

The packaging command opens the extracted result and tests resets, latency,
partial state streams, in-place audio and automation. Pass `--native PATH`
to add a SciPy comparison against `hopmask-native`, or `--validator PATH`
to run [clap-validator](https://github.com/free-audio/clap-validator).
See the [measurements and resampling design](https://github.com/EeeEricxiao/hopmask/blob/main/study/plugin.md).

## Attribution

HopMask and its weights are MIT licensed. The release contains the MIT
notices for [CLAP](https://github.com/free-audio/clap) and
[clap-sys](https://github.com/micahrj/clap-sys) by Micah Johnston and Robbert
van der Helm in `licenses/`. The plugin contains no speech recordings.
