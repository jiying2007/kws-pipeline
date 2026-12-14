# R1 双词输出层适配实验

限非商业主机研究。保留 [noon69](R1-WU-MAX.md) 的原始权重和解码。独立程序 r1_head_study 在计算近音竞争前仅对“小、窝”两行各加 140 维线性残差与一个偏置，共 282 个参数。模型标识只指向冻结的基础包，实验身份还需记录残差摘要。研究程序的 --features 会输出隐藏向量，只用于本地合成数据管道，禁止存入日志或归档。--adapt 读取两个 141 维小端 double 行，之后读取 PCM。截断、非有限或绝对值大于 16 的参数均拒绝。普通回放程序和 SDK 不链接实验入口。

## 复现

使用已准备的 R1 block4 SDK、现有开发集和 CPU 版 PyTorch 2.4.1、NumPy。SDK 和 OUT 分别指向 SDK 根和独立构建目录。下列命令在仓库根运行。

```sh
rtk proxy cmake -S integration/pcr02 -B "$OUT" -DPCR02_R1_SDK="$SDK" -DCMAKE_BUILD_TYPE=Release -DPCR02_R1_BODY_F32=ON -DPCR02_R1_COMPACT=ON -DPCR02_R1_COMPETITOR=ON -DPCR02_R1_DISJOINT=ON -DPCR02_R1_DOT16=ON -DPCR02_R1_F32_LANES=ON -DPCR02_R1_FAST_BOUND=ON -DPCR02_R1_FAST_REPEAT=ON -DPCR02_R1_I16=ON -DPCR02_R1_K1_GAP=ON -DPCR02_R1_K2_GAP=ON -DPCR02_R1_MEL=ON -DPCR02_R1_ONLINE_HEAD=ON -DPCR02_R1_PHASE_TEST=ON -DPCR02_R1_REPEAT_REPAIR=ON -DPCR02_R1_TRACE=ON -DPCR02_R1_VIEW=ON -DPCR02_R1_WU_GUARD=ON -DPCR02_R1_SPLIT_PAIR=ON -DPCR02_R1_K2_PAIR_LIMIT=ON -DPCR02_R1_WU_PAIR=ON -DPCR02_R1_K2_AMBIGUOUS=ON -DPCR02_R1_K2_CONSUME=ON -DPCR02_R1_K2_ECHO=ON -DPCR02_R1_K2_RAPID=ON -DPCR02_R1_WEAK_TRANSITION=ON -DPCR02_R1_HAO_COMPETITOR=ON -DPCR02_R1_WU_NOON=ON -DPCR02_R1_HEAD_STUDY=ON
rtk proxy cmake --build "$OUT" -j3
rtk proxy ctest --test-dir "$OUT" --output-on-failure
rtk proxy python3 -B tools/codex_assets/pcr02_r1_adapt.py --root build --model build/r1-input-3656b28/model-int8.r1hq8 --baseline "$OUT/pcr02_replay" --probe "$OUT/r1_head_study"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_adapt.py --root build --model build/r1-input-3656b28/model-int8.r1hq8 --baseline "$OUT/pcr02_replay" --probe "$OUT/r1_head_study" --cross --step 10
```

- 基础包 SHA-256 为 63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4。普通程序 34d4ead874a8cd496014c5c75b9fd59778f8ed8a0fc1ef65e13fc64cbe3a6014 与原基线一致。实验程序 7ddc8724bed7a69e6b40795457df3a4d3a4fdfbfc49005c17ef6cbfc918f803b。
- 使用 qwen3-train 中通过 ASR 筛选的 19 条合成开发音频，按你好小窝、小窝小窝、窝小窝、你好你好分别为 4、5、4、6 条。增强组每条另加[反射与反射加电机声](R1-MOTOR.md)，种子为 76000 加清单零基序号，共 57 条。两组独立从零开始。评估音频均核对未与训练原音重复。标签未经真人确认。
- 对照 C 端的 5 个保留分数和其余类别最大值，双精度误差超过 1e-8 就停止。其余 2596 类在训练时用 logsumexp 合并以保持归一化分母，目标不含这些类。单线程全批次 CTC，损失按目标长度归一再平均，另加 0.05 倍每帧两行残差平方和的均值。Adam 学习率 0.002，β 为 0.9 和 0.999，ε 为 1e-8，固定 40 步。无评估集选轮。回放使用完整 C 解码器，零残差逐例在首个偏移核对事件输出。
- 干净训练 CTC 由 0.27018 降至 0.04777，残差 SHA-256 为 61a340642f6254629b091f3dd46441bb943bfe20d664d35576c08664062c4daa。增强训练由 0.93035 降至 0.60469，残差为 15d032c966490a3705777cfa3b373d8d01d02fc145a85a5571170cdaaa449c18。未保存训练参数。两组训练输入不同，训练损失不用于模型排序。

## 配对结果

**两种适配都不启用。** 三次独立拟合（全偏移、单偏移、交叉房间）均复现两份参数摘要。增强版在部分模拟远场有收益，但未见音色的小窝小窝没有净增益，不补静音时两个词各丢一次。干净训练还引入负例触发。

按[场景配对](R1-SCENES.md)的 20 条合成源和对应 far_motor，每次独立重置，前补 600 至 629 ms，尾补 250 ms。一次且仅一次正确事件算命中。见过指训练含同一合成音色，未见指另外两个音色，不代表真人留出。下表为命中次数。

| 条件 | 次数 | 原版 | 干净训练 | 增强训练 |
|---|---:|---:|---:|---:|
| 干净 你好小窝 | 150 | 146 | 146 | 146 |
| 干净 小窝小窝 | 150 | 144 | 150 | 149 |
| 远场 你好小窝 见过 | 90 | 59 | 59 | 59 |
| 远场 你好小窝 未见 | 60 | 59 | 57 | 59 |
| 远场 小窝小窝 见过 | 90 | 8 | 13 | 21 |
| 远场 小窝小窝 未见 | 60 | 30 | 30 | 30 |

增强版远场小窝小窝增加 15 次，丢失 2 次。未见音色远场你好小窝增加和丢失各一次。每版干净及远场近音负例各 300 次均无触发。另测 36 条开发负例，其中 10 条与干净组重复，因此 76 个用例实际有 66 条不同 PCM。ASR 接受的 16 条共 480 次，干净训练新增 13 次触发，原版和增强版各 0 次。ASR 未接受的 20 条共 600 次均无触发，单列为压力测试。偏移次数不能换算为独立样本或每小时误唤醒。

## 交叉场景和无补静音检查

沿用五条小窝小窝和五种房间种子，交叉生成反射加电机声，偏移 0、10、20 ms。75 次中原版和干净训练各命中 39 次，增强版命中 44 次。增强版在索引 0、6、10 分别增加 2、2、1 次，其余不变。这批音频与前表同源。

[QIVW 对照协议](QIVW-PAIR.md)仅运行自研侧，64 条不补首尾静音。原版、干净训练、增强训练按顺序在你好小窝命中 12、12、11 次，在小窝小窝命中 8、7、7 次，每词各 19 条。26 条干扰各版均未触发。没有独立 QIVW 实例结果，不推断厂商表现或实机等效性。保留原模型，后续训练应纳入片段边界、近音和更多独立音色，另以真人和长时负音频验收。
