# HopMask

[English](README.md) · [在线试听](https://eeeericxiao.github.io/hopmask/?lang=zh) · [下载离线版和命令行程序](https://github.com/EeeEricxiao/hopmask/releases/latest) · [实验方案](study/protocol.md)

**每 8 毫秒处理一帧语音。** 一个约 35 万参数的循环神经网络，同时使用当前和前两帧的复数频谱。你可以听效果，查看每个频点的计算过程，也可以把同一组权重接入 Rust、WebAssembly 或 PyTorch。

[![HopMask 输入和输出频谱及三个模型的试听界面](study/images/lab-zh.png)](https://eeeericxiao.github.io/hopmask/?lang=zh)

## 先听，再看模型做了什么

- 选择一段示例，按 **K** 播放或暂停。按 **1、2、3、4** 分别听原声、降噪结果、移除的部分、干净参考。
- 点击不同的模型，听同一位置的差别。如果移除的部分能听见清楚的说话声，可以适当调低降噪强度。
- 展开「查看滤波过程」，选一个时频点。点击「跳到历史帧贡献最大处」，可以看到过去两帧在这段录音中贡献最强的位置。这是特意选择的极值。
- 也可以拖入自己的 WAV。文件只在本页处理。没有干净参考时，页面显示电平变化，不能据此判断音质好坏。实时麦克风监听默认静音，请先戴好耳机。

![频点上的复数向量、相位对齐和三帧加权结果](study/images/inspection-zh.png)

## 为什么比较三种模型？

循环网络已经记住了部分历史信息。如果再让它直接读取过去的复数频谱，能带来多少改善？三个对照使用相同的相位特征、循环层、采样顺序和训练预算，分别从头训练。差别在最终投影层和合成方式。

| 模型 | 每个频带的输出 | 参数量 | 验证集 SI-SDR 增益 |
| --- | --- | ---: | ---: |
| 仅调增益 | 1 个实数 | 347,924 | +8.71 dB |
| 单帧相位掩码 | 1 个复数 | 348,120 | +8.82 dB |
| HopMask | 3 个复数 | 348,904 | +8.94 dB |

上表为主种子在 770 条**验证录音**上的结果，这些录音用于选择检查点。[主实验方案](study/protocol.md)预先固定了主种子、比较对象、评测指标和两个复现实验。[外部基线](study/reference.md)单独比较 RNNoise 原始 48 kHz 输入和共用 16 kHz 输入，方便判断采样带宽的影响。

[模型结构与公式](study/method.md) · [复现实验](study/reproduce.md) · [逐条评测记录](study/scores) · [部署接口](study/runtime.md)

## 怎样运行？

**浏览器。** [在线版](https://eeeericxiao.github.io/hopmask/?lang=zh)和[单文件离线版](https://github.com/EeeEricxiao/hopmask/releases/latest/download/hopmask.html)使用同一个 WebAssembly 引擎。支持 8–96 kHz 单声道或双声道 WAV，最长 60 秒且不超过 32 MiB。输出为 16 kHz 单声道 PCM16。

**CLAP 音频插件。** 选择文件名含 `clap` 的[插件包](plugin/README.md)，在支持 CLAP 的宿主里添加到单声道人声音轨。可用 `Denoise mix` 调整降噪比例，`Bypass` 旁路时模型继续更新。插件会对齐两路信号，48 kHz 下报告 1,152 个采样点的延迟，约 24 毫秒。处理后的人声带宽受 16 kHz 模型限制。详见[波形与回调实测](study/plugin.md)。

**命令行。** 下载与你的操作系统匹配的 CLI 压缩包，解压后在所在目录打开终端。以下为 Windows PowerShell 示例。

```powershell
.\hopmask-native.exe hopmask.hm sample-noisy.wav enhanced.wav
```

Linux 和 macOS 使用 `./hopmask-native`。命令行输入需要是 16 kHz 单声道 PCM16 WAV，输出文件名不能已存在。`--raw` 模式可以接收连续的小端 float32 音频流。模型可能误删语音或引入失真，请保留原录音。

**Python。** 安装发布页的 wheel，或在源码目录运行 `python -m pip install .`。主模型已经随包提供。

```python
import torch
from hopmask import Stream, load_model

torch.set_num_threads(1)
model = load_model()
noisy = torch.randn(16_037, dtype=torch.float32) * 0.05

# 整段处理，输入维度为批次和采样点
offline = model.enhance(noisy[None])[0]

# 每次收到 160 个采样点，最后一包允许不足 160 个
stream = Stream(model)
parts = [stream.push(packet) for packet in noisy.split(160)]
online = torch.cat([*parts, stream.finish()])
assert online.shape == noisy.shape
torch.testing.assert_close(online, offline, rtol=1e-4, atol=1e-5)
```

示例用随机信号检查分块一致性。实际录音可以直接运行 `hopmask input.wav enhanced.wav`。Rust 集成参见[可编译示例](README.md#rust-library)。

## 部署时容易误解的三个数字

- **8 毫秒**是模型帧移和输出索引偏移。首次收到 256 个采样点后才有完整的首个输出块。浏览器实时适配器的输出偏移为 16 毫秒，系统与设备还会增加额外延迟。
- **约 14 KiB** 是 Windows x64 原生引擎里每路流的状态大小。三帧模型的共享堆内存约 1.34 MiB，额外的音频缓存和界面内存另算。
- **约 38 分钟**的[连续输入实验](study/continuity.md)显示，跨独立录音保留状态和在同一句话里频繁清空状态都会影响结果。建议同一音源的连续数据包共用一个流，独立录音各自初始化。

## 授权

原创代码、界面和训练权重采用 [MIT](LICENSE)。页面里的五对试听样本来自 [Cassia Valentini-Botinhao 发布的 VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用，重采样与量化方式见 [NOTICE.md](NOTICE.md)。完整语料和外部 RNNoise 模型单独获取。
