# R1 与 R4 同源 PCM 主机回放

独立非商业研究。R1 采用 R1-F32.md 基线。R4 采用 NPU_IFORD_R4.md 两份主机 QDQ 模型，复用 integration/iford/pcm_ctc.h 的 C 前端与解码、npu_ptq.replay 的历史状态和两帧分块。每次比较核对模型、参考事件与语料散列。未执行 IFORD compact.img、设备负载或 QIVW。主机 QDQ 与板端量化推理结果可能不同。

## 复测

使用已准备的 build 语料与模型，D 指向独立临时目录及其 host-f32 基线。主机 Python 3.8.10、NumPy 1.24.4、ONNX Runtime 1.16.3。该版本低于原始 PTQ 记录的 1.19.2。若环境不含运行库，可在独立虚拟环境安装对应版本。本轮安装到临时目录，未修改仓库依赖。

```sh
rtk gcc -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared -Isrc -Iinclude -Iintegration/iford -Ibuild/npu-r5-pcm/generated integration/pcr02/r4_host.c src/frontend.c -lm -o "$D/r4_host.so"
rtk python3 -B tools/codex_assets/pcr02_r4_pair.py --root build --bridge "$D/r4_host.so" --replay "$D/host-f32/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r4_pair.py --root build --bridge "$D/r4_host.so" --replay "$D/host-f32/pcr02_replay" --transfer
rtk python3 -B tools/codex_assets/pcr02_r4_pair.py --root build --bridge "$D/r4_host.so" --replay "$D/host-f32/pcr02_replay" --near-offsets
rtk python3 -B tools/codex_assets/pcr02_r4_pair.py --root build --bridge "$D/r4_host.so" --replay "$D/host-f32/pcr02_replay" --stress
```

- r4_host.so SHA-256 为 8647e6f08652a747ac07b1b0b95a687500ac88d23cd4a654c28ce82ee28eeeb1，R1 为 9ef36f8b10c69f79f6563ac8eb9322c55497b80a543564dec312f339ca2c28f3。
- R5 pair.pcm5 的 26 路音频经本次前端计算，按二帧对齐后与 fe.bin 的 365056 字节完全相同，SHA-256 为 2151e5392fd8df0e0a193e7fc88f734af59de377aee7757898dece6b600c9761。两份 R4 各 12 条开发原声的事件帧和词号复现原始 events.json。
- --dry-run 仅检查源分组和程序文件，不执行推理，也不校验长流压缩包。实跑 --stress 时再校验。Python PCR02 测试 41/41。

## 七组模拟场景

沿用 R1-SCENES.md。核对源 WAV 与 PCM 后，20 条原声中 12 条属于 R4 训练集，8 条为已经观察过的开发集。场景按原声划分，训练来源的派生音频单列。每种场景复用同一组源，正例只在事件恰好一次且词正确时算命中。原声本身三路均为 10/10，负例 0/10。以下仅统计七组派生音频。

| 来源 | 路径 | 你好小窝 | 小窝小窝 | 负例触发 | 相对 R1 新增 / 损失 |
|---|---|---:|---:|---:|---:|
| 开发 | R1 | 11/14 | 11/14 | 0/28 | — |
| 开发 | R4 1212 | 9/14 | 13/14 | 0/28 | 4 / 4 |
| 开发 | R4 2026 | 5/14 | 12/14 | 0/28 | 3 / 8 |
| 训练 | R1 | 18/21 | 19/21 | 0/42 | — |
| 训练 | R4 1212 | 11/21 | 18/21 | 0/42 | 1 / 9 |
| 训练 | R4 2026 | 7/21 | 21/21 | 1/42 | 2 / 11 |

开发来源 far_motor 只有 4 个正例，R1、1212、2026 分别命中 2、3、2 个。mid_media_v2 依次 4、2、1 个，rear_playback 依次 3、1、1 个。没有充分依据用 1212 全面替代 R1。

## 其他合成器与近音词

36 条 Spark、各 6 条 Cosy 和 VoxCPM、6 条近音，共 54 条，与 R4 三个划分均无完全相同的 PCM。未证明说话人或生成器独立。沿用原标称标签，未剔除发音存疑的样本。

| 输入 | R1 命中 | R4 1212 命中 | R4 2026 命中 | 负例触发 R1 / 1212 / 2026 |
|---|---:|---:|---:|---:|
| 原始结尾 | 10/32 | 21/32 | 20/32 | 0 / 0 / 2，各 22 条 |
| 末尾补 250 ms 静音 | 27/32 | 21/32 | 20/32 | 0 / 0 / 2，各 22 条 |

结尾补零改变了 R1 的可用上下文，比较时应保留两种条件。R4 2026 的负例触发都来自同一组六条近音。实际持续监听仍需未剪切连续录音。

## 近音偏移

沿用 R1-PATHS.md 的六条近音，每条前补 600 到 629 ms、后补 250 ms。R4 的 20 ms 特征步长和双帧推理几何与 R1 不同，30 个偏移只用于同源比较。两条“你好小吴”的零基索引为 1、5。索引 1 上 R1、1212、2026 依次触发 2、18、5 次，其中 2026 有 3 次触发 K2，其他均为 K1。索引 5 上仅 R1 触发 3 次 K1。其余四条均未触发。不能把重复偏移当成 180 个独立样本。

## 真人近音负例连续回放

HI-MIA-CW 的既有开发子集，7006 条、15 名说话人、161688053 个采样点，约 2.81 小时。每人按清单顺序直接拼接，同一人内部不复位。R1 零事件，R4 1212 出现 1 次 K1，R4 2026 出现 2 次 K2。按事件对应输入终点计，三次均未落在拼接后 500 ms 内。未排除更早上下文影响。该结果不能换算成自然环境每小时误唤醒率。

在这些条件下保留 R1 研究基线，R4 1212 的 K2 优势需要在更广泛的真人语音和负例上复核。未取得 QIVW 独立实例的实测参考，不支持替代验收。
