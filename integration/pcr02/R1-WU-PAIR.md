# R1 近音误触发与双竞争类实验

仅限非商业研究。当前保留原始 WU_GUARD。新增 PCR02_R1_WU_PAIR 默认关闭，要求原始规则开启。未调整 K2、重复音节间隔和训练权重。

## 原因和设计

按 R1 vocabulary.json 核对分类索引。原规则只在非关键词最高分为午（1164）或屋（1479）且落后窝（2093）不超过 4 时拒绝 K1。新增主机 PEAK_TRACE 行 R1_WU 按午、吴（1229）、屋顺序输出三个分数，用与完整分类头相同的双精度 par4 次序。AUDIT 与 PEAK_TRACE 同开时逐帧按位核对。

- near-words 5 的 9、10、11 ms 偏移触发 K1。最高竞争类均为我（1600），遮住了午和屋。窝领先午 0.2222 至 0.6682，领先屋 0.3378 至 0.5136。实际吴类落后超过 5。
- near-words 1 的 13、14 ms 偏移也触发 K1，但上述三类均落后超过 20。无法用同一小分差规则拦截。
- 基线的 898 次 K1 正例提议中，任一近音类落后不超过 4 会标记 15 次，同时要求午和屋都落后不超过 1 则标记 0 次。分差没有概率含义。

实验保留原拒绝条件。新增条件仅针对 K1 最终窝峰，若午和屋的较低分与窝相差不超过 1 则拒绝，恢复原冷却截止时间，保持峰已消费。仅在窝胜过空白且与最高竞争类分差在 0 至 1 之间时需要补算两行。紧凑布局增加一个 double 保存较低分，其他帧写入无效哨兵。完整回调直接用两行原始分数。Linux 主机两种所有权下的 SDK 与流对象 calloc 申请总量为 234000 字节，较原紧凑版增加 8 字节。

## 复测

按 [R1-COMPACT.md](R1-COMPACT.md) 构建 pack31。peak34 在此基础开启 PCR02_R1_PEAK_TRACE，用于主机诊断。pair34 在 pack31 基础上仅增加 PCR02_R1_WU_PAIR=ON，不开启 PEAK_TRACE，保持 REPEAT_SIX 关闭。D 为独立构建目录的父目录。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_wu.py --root build --replay "$D/peak34/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_wu.py --root build --replay "$D/pack31/pcr02_replay" --near-gains "$D/pair34/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_duplicate.py --root build --baseline "$D/pack31/pcr02_replay" --candidate "$D/pair34/pcr02_replay" --phases
rtk python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$D/pack31/pcr02_replay" --replay "$D/pair34/pcr02_replay" --shuffle 12
rtk python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$D/pair34/pcr02_replay"
```

流工具另去掉 --shuffle 12，或改为 --repeat-pairs。相位测试前补 600 至 629 ms、后补 250 ms 静音，每条 30 次。

| 条件 | 基线 | 候选 |
|---|---:|---:|
| 你好小窝命中 | 898/1050 | 898/1050 |
| 小窝小窝命中 | 867/1050 | 867/1050 |
| 60 条负例触发 | 5/1800 | 2/1800 |
| 5 条常规流命中，额外事件 | 55/62，3 | 55/62，3 |
| 12 种排列命中，额外事件 | 701/840，20 | 701/840，20 |
| 3 种重复间隔命中，额外事件 | 336/420，5 | 336/420，5 |

全部 3900 次相位回放中仅 near-words 5 的三次输出变化。20 条连续流逐条事件摘要一致。6 条近音按四分之一、二分之一、原幅和两倍幅度各 180 次，基线触发 0、1、5、1，候选 0、1、2、1。两倍幅度有 104 个采样点削顶。候选在 15 人分组拼接的 7006 条 HI-MIA-CW 真人近音负例上零事件，约 2.81 小时。

紧凑与非紧凑审计版对 180 个原幅近音条件各核对 16530 帧，事件和边界与候选一致。五个曾触发的偏移另经 ASan/UBSan 审计。关闭开关、候选、两种审计布局和 sanitizer 审计各 8/8，Python 64/64。候选主机 SHA-256 为 a1d210a27dfe1d2fa3083c9871e71186a39553eee83acf399f16d607689a25eb。ARM 交叉构建为 49d86a3a4cdf5100250e2642b64d681b7b86c7c2e250db9ef0b7299f2b82890d，未上板。

仅有一条参与调参的合成录音受益，无法认定自然误唤醒率改善。当前仓库未找到原始训练所需 checkpoint-99399e8c75808d4b4f74b15d.zip。已见的 phonetic-negative-equivalence-v1 配置涵盖你好亚、你好米、你好咪和你好，未提供新的你好小吴独立听审集。本实验没有训练、访问厂商会话或改动设备。
