# 接缝读音与负例复核

仅限非商业研究。[R](R1-K2-RECOVERY.md) 的三条开发负例流共有 22 处额外事件。21 次 K2 的首个“小”前 4 至 8 帧内都有 1600 或 2093 峰。沿用 [A132](R1-LEADING-WO.md) 的首对间距限制，在 R 上增加 `-DPCR02_R1_K2_LEADING_WO=ON -DPCR02_R1_K2_LEADING_FIRST_ONLY=ON` 得到 RA。两版均采用 K1_LIMIT=16。规则只作用于精确 K2，首对间隔至少 11 帧且比末对至少多 3 帧时拒绝。保留默认关闭，原因是下述读音风险。

## 完整流与局部归因

每条流由同样的 60 条开发负例构造 3600 个有序接缝，两个正控制均通过。所有减少的事件都是 K2，按词号和末峰位置比较无新增事件。

| 排列种子 | R 额外事件 | RA 额外事件 |
|---|---:|---:|
| 默认 | 9 | 5 |
| 61 | 6 | 4 |
| 6301 | 7 | 4 |
| 147，新增排列 | 6 | 5 |

前三条流以 R 的末峰依赖点向下对齐 1920 点，保留前 96000 点、后 64000 点。22 个局部窗口逐一复现原词号与末峰，RA 留下 13 次，无移位新增。窗口摘要为 `8fd65cce044290892d0c148bda8237341477a41859700963eaaab77339f216a7`。

- 首末峰输入依赖涉及单段的有 5 次，两段 11 次，三段 6 次。位置是输入依赖终点，不能据此推断发音起止。
- 逐一保留所涉单段，其余样本置零，保持总长和时钟相位。45 次 R 回放均无事件。即使首末峰在同一段内，也不能据此认定单段即可触发。
- [本地独立转写](R1-PARTIAL.md)使用两个窗口，一个从首峰前 1 秒到末峰后 300 ms，另一个从首峰所在段的前一段开头到末峰所在段结尾。仅比对字面是否含对应完整唤醒词，不把自动转写作为人工标注。两个窗口分别有 4 次包含目标，合并去重有 5 次。原负例计数全部保留。

## 读音风险

在五个有字面命中的局部窗口前补 0 至 29 ms 静音，每个偏移独立启动，计整窗 K2 事件。

| R 原末峰采样点 | R | RA |
|---|---:|---:|
| 41739600 | 11 | 10 |
| 48028560 | 7 | 3 |
| 54094320 | 17 | 17 |
| 86280240 | 19 | 19 |
| 88148400 | 29 | 29 |

原始时钟下，48028560 是 9 次被抑制事件中唯一字面命中者，两个转写窗口对它的结果不同。改变偏移后，41739600 也出现抑制。需人工复核这些接缝及独立真人连说。事件减少不能折算为自然环境误唤醒率降低。

## 回归

- 48 种混合排列的匹配及额外事件无变化。414 个独立输入的回调均相同。
- 6 条负例前缀与 35 条 K2、3 种时钟相位组合，原速、中部停顿及变速各 630 组，分别命中 550、294、481 组，两版完整事件一致。比较相邻 CMakeCache，仅上述两项开关变化。
- RA 在主机与 ARM QEMU 使用整块及分片输入，22 个接缝窗口和 14 个既有输入的回调词号与交付位置一致。主机 CTest 13 项、PCR02 Python 356 项通过。没有 RA 实板、业务运行或 QIVW 同源对照。

## 复现

从 R 的主机 TRACE 及 ARM 配置分别构建 RA。第一条命令另加 --pair-seed 61、6301、147 分别复测其他排列。局部工具核对固定事件，不覆盖窗口以外的新增事件。最后一条另加 --next-orders 或 --ffmpeg /usr/bin/ffmpeg。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$R" --replay "$RA" --negative-pairs
rtk proxy python3 -B tools/codex_assets/pcr02_r1_join_audit.py --root build --baseline "$R" --candidate "$RA" --asr --phases
rtk proxy python3 -B tools/codex_assets/pcr02_r1_leading.py --root build --baseline "$R" --candidate "$RA" --tempo --check-build --ffmpeg /usr/bin/ffmpeg
rtk proxy python3 -B tools/codex_assets/pcr02_r1_weak_repeat.py --root build --baseline "$R" --candidate "$RA"
```

主机 RA SHA256 为 `2ad99f75762336f076dc7e7f5e3501994e2c79f404f55b7bfe7bb58d58f18b74`。ARM RA SHA256 为 `ff3f7e549ce64f3f551dfc1645aafb456e09ea853355e1a2d477f6c4b7488b4e`。
