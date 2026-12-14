# 慢速语音增强与“窝”分类行适配

非商业主机实验。保留 Z。冻结 FSMN 主干和其余分类行，仅拟合“窝”一行的 140 个权重及偏置。放慢其他录音参与训练后，独立片段有少量收益，连续流出现一次新增跨段事件。没有生成部署权重或改变业务模型。

## 数据边界

[既有 varied 包](R1-FOLD.md)已经用过慢速正例 43，对应 qwen3-train 索引 9。它不能用作未见样本。以下互斥只针对本轮新增的训练。机器复核只用于分组，不能代替真人听审。所有源为合成音频。

| 名称 | CTC 正例 | 拟合视图 | 原音约束 |
|---|---|---:|---:|
| clean | 1、5、17、21 | 4 条原音 | 8 |
| slow | 同 clean，增加各自 80%、90% 语速 | 12 | 8 |
| seen | 同 slow，额外包含 9 的三种速度 | 15 | 9 |

clean 和 slow 排除 43 所属音色。约束集用相应 K2 原音和同训练集 2、6、18、22 的“窝小窝”原音，保持帧级分布。训练尾部加 500 ms 零值。输出层在主机实验程序中按 FP32 替换“窝”行，原 K1 后缀选择生效时不替换。按[分类头实验](R1-ADAPT.md)的 40 步 CTC 优化流程，使用 KL 约束，冻结“小”的梯度。PyTorch 2.4.1+cpu 单线程确定性计算。训练帧和权重仅在内存中使用。普通回放程序和 SDK 没有实验入口。

## 片段配对

每次使用原权重行做回放控制，要求和普通二进制的完整事件、送入期回调及首末峰一致。排除 train 和 scene-derived 后，对 46 条正例分别以原速和 80% 速度回放，另有 36 条原速负例。每条前补 0、10、20 ms，尾补 500 ms。另测 43 原音的 0 至 29 ms 偏移。每个解码配置共 414 个独立输入。下表为 Z，K1 和 K2 行只计唯一且正确的回调。

| 观察 | 原参数 | clean | slow | seen |
|---|---:|---:|---:|---:|
| K2 机器接受，原速 /48 | 47 | 48 | 48 | 48 |
| K2 机器接受，80% /48 | 39 | 39 | 40 | 38 |
| K2 机器拒绝，原速 /21 | 17 | 18 | 18 | 18 |
| K2 机器拒绝，80% /21 | 9 | 9 | 9 | 9 |
| K1 两种速度 /138 | 106 | 106 | 106 | 106 |
| 负例有事件 /108 | 0 | 0 | 0 | 0 |
| 43 原音 /30 | 0 | 0 | 0 | 0 |

使用 [S 解码](R1-K2-SLOW.md)复测，以上各组计数只有 seen 对 43 变为 3/30，前补 6、19、25 ms 时命中。这是对训练录音的重测。两次拟合得到相同的三个 FP32 行摘要。slow 对 Z 的三次新增命中分别来自 development64 索引 4 放慢至 80% 前补 10 ms、cosy 索引 4 原速和 voxcpm 索引 1 原速，后两条前补均为零。只有第一项相对 clean 有增益。seen 在 cosy 索引 1 放慢至 80% 无前补时新增一次漏检。

## Z 的额外验证

- [逐采样近音](R1-WU-PAUSE.md)的 1920 条输入在 slow 和原参数下回调完全相同。原开头索引 1 的 4 次和置零开头索引 5 的 11 次风险均保留。
- 8 种顺序各拼接 130 条开发录音，包含训练源。沿用 [soak](R1-SOAK.md) 峰边界计分，采用送入期事件。原参数和 slow 的 K1 都命中 248/280，K2 从 232/280 到 241/280，逐目标新增 10 次、损失 1 次。额外事件从 14 到 15 次。
- 顺序 0 的正例 57 对应片段 107，前一段为 cosy 3，当前为 voxcpm 4，均未通过机器复核。当前片段起点 2760446，基线事件首峰依赖位置 2768880，slow 移至 2759280，提前跨过起点 1166 个采样。回调输入位置从 2781440 移至 2771840。计分同时体现为漏掉一个标注和一个额外事件，不能直接定性为自然误唤醒。
- 截取同一流从 2704152 向下对齐 1920 点到 2830729 点，两版复现。把前一段 [2738712,2760446) 等长置零，两版都在 2781440 回调。把当前段 [2760446,2783486) 置零则两版都无事件。仅把后一段 [2783486,2830729) 置零不改变结果。以上均为原流绝对采样点。跨段风险仍需自然连续语音验证。

## 复跑

在 [Z](R1-LIVE-SOAK.md) 或 S 的独立主机 Release 构建目录开启 `-DPCR02_R1_SECONDARY_STUDY=ON`，分别取该目录的 pcr02_replay 和 r1_secondary_study。MODEL 为该次构建使用的 varied.r1hq8。--streams 与 --near-words 是 Z 上的附加验证。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo_fit.py --root build --baseline "$OUT/pcr02_replay" --study "$OUT/r1_secondary_study" --model "$MODEL" --ffmpeg /usr/bin/ffmpeg
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo_fit.py --root build --baseline "$OUT/pcr02_replay" --study "$OUT/r1_secondary_study" --model "$MODEL" --ffmpeg /usr/bin/ffmpeg --near-words
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo_fit.py --root build --baseline "$OUT/pcr02_replay" --study "$OUT/r1_secondary_study" --model "$MODEL" --ffmpeg /usr/bin/ffmpeg --streams
```

| 对象 | SHA256 |
|---|---|
| Z 实验程序 | `5a9045d04bee6c691e576534e00fda7d585620866d788c8bc81ef4a7402dc4c7` |
| S 实验程序 | `b0fcfb2e04b4b3dc9d0d01ae8b213ee3092601c07859a981bb7d4ffb5932f0a0` |
| clean 分类行 | `95a3bf6335919c9a475a541af3bfb240ae07df799629a5614e76dae2a0fd2eb3` |
| slow 分类行 | `8e74f4f6cc24c556d7dde4e4a32e554bd4f607b4cb7e85ee097d6c4ce8ffd2d3` |
| seen 分类行 | `bb12d75204ff4e4a5962e469a4a5c33521f3645ee56dab54df27628830f81383` |
| 414 条评估输入摘要 | `77413f333888140feaef1d57df02b49f46df00018bf0b68c0c73fd78b38a7722` |

未上板、未使用独立 QIVW 结果、未获得商用资格。
