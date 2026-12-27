# HopMask for the command line

The executable and three learned filters are included. No Python, network
connection, GPU or model download is needed. Extract the whole archive
before running the commands. Use the folder containing this file.

On Linux and macOS

```sh
./hopmask-native hopmask.hm sample-noisy.wav enhanced.wav
```

In PowerShell on Windows

```powershell
.\hopmask-native.exe hopmask.hm sample-noisy.wav enhanced.wav
```

Compare the new file with `sample-noisy.wav` and `sample-clean.wav`. Only the
noisy recording goes into the model. Each invocation starts a fresh stream.
Use a new output filename on every run. The program refuses to overwrite
files. The binary is unsigned. Verify the download against the release
checksums before executing it.

| File | Spectrum support |
| --- | --- |
| `hopmask.hm` | Current and two previous frames, complex weights |
| `phase.hm` | Current frame, complex weight |
| `magnitude.hm` | Current frame, real gain |

Files must be mono WAV, 16 kHz, signed 16-bit PCM. The output has the
same sample count. The program reports samples clipped during conversion
to PCM16. Keep original recordings for comparisons. Enhancement can remove
speech and introduce artifacts.

For a continuous raw stream, supply little-endian float32 mono audio at
16,000 Hz on stdin. One full-scale unit corresponds to 32,768 PCM counts.
The stream accepts finite samples in [−16, 16]. The output is float32 and
is not clipped. This example is for a shell with binary redirection.

```sh
./hopmask-native hopmask.hm --raw < recording.f32 > enhanced.f32
```

Close stdin to flush the final 128–255 buffered samples, or the entire tail
if the signal was shorter. A raw output pipe has no header. Keep the process
alive across packets of the same recording. Use a separate process or Rust
stream for each source.

## 中文速查

解压后，在本文件所在目录运行对应系统的命令。示例输入是 `sample-noisy.wav`，
干净参考 `sample-clean.wav` 只用于试听。默认的 `hopmask.hm` 使用三帧复数滤波，
也可以换成 `phase.hm` 或 `magnitude.hm`。自备录音需要是单声道 16 kHz PCM16
WAV。每次请选择全新的输出文件名。输出长度与输入相同，程序会提示限幅的采样数。
模型可能误删语音或引入失真，请保留原文件。程序未经代码签名，运行前请核对发布页的校验值。

## Attribution

The sample pair `@RECORDING@` is adapted from Cassia Valentini-Botinhao
(2017), University of Edinburgh, [VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both signals
were resampled from 48 kHz to 16 kHz and quantized to mono PCM16.
The original code and model weights are MIT-licensed. See `LICENSE` and
`NOTICE.md`. [Project and source](https://github.com/EeeEricxiao/hopmask)
