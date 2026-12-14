# R1 小窝小窝中间短峰实验

非商业隔离研究。使用 [DOT16](R1-DOT16.md) 主机与 ARM 参数，在新目录增加 -DPCR02_R1_SPLIT_PAIR=ON。默认关闭，要求 REPEAT_REPAIR 和 K2_GAP 均开启。关闭后重新构建的主机回放程序与 dot43 SHA-256 相同。ARM 回放程序的 GNU size text 相比 arm43 增加 192 字节，data 和 bss 不变。未替换设备或业务 SDK。

## 解码规则

在既有五峰历史中，只接受两对精确的“小窝”之间出现一个多余“小”或“我”的情况。两对内部峰间距分别不超过 10 帧，两对之间最多 5 帧。若多余峰为“我”，再要求它距前一个“窝”最多 2 帧、距后一个“小”最多 3 帧。峰间距按 30 ms 一帧计，不等于静音长度。复用原冷却和已消费标记，不放宽末音匹配，不引入额外推理。阈值根据此次开发回放观察选择。

原始开发索引 56、62 有“小窝小小窝”或“小窝我小窝”漏检。模型也可能在真实多音节短语中产生这些序列，需专门补录“小窝我小窝”等负例。原先的慢语速 43 号正例缺末峰或跨长停顿，此规则未解决。

## 复测

KWS 仓库根执行。D 下 dot43、split59 和 arm59 为基线、主机候选与交叉编译候选。Q 和 ROOTFS 同 [ARM 模拟](R1-ARM-EMU.md)。主机开启 TRACE，ARM 关闭 TRACE，启用 NEON。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_duplicate.py --root build --baseline "$D/dot43/pcr02_replay" --candidate "$D/split59/pcr02_replay" --phases
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo.py --root build --replay "$D/split59/pcr02_replay" --ffmpeg /usr/bin/ffmpeg
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$D/dot43/pcr02_replay" --replay "$D/split59/pcr02_replay" --negative-pairs
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$D/dot43/pcr02_replay" --candidate "$D/split59/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_arm_replay.py --root build --host "$D/split59/pcr02_replay" --arm "$D/arm59/pcr02_replay" --qemu-arm "$Q" --rootfs "$ROOTFS" --cpu max --split-baseline "$D/dot43/pcr02_replay"
```

流工具另去掉 --negative-pairs 或替换为 --shuffle 12、--repeat-pairs。ARM 对照去掉 --split-baseline 及其参数复测连续 130 条。主机候选 SHA-256 为 9ae59ca7f6d449ed8b9c968864ced78fb55a65a5ff4f862352b7a03abd83c0e6，ARM 候选为 fd4ce353afbb82c35ac01cf6f7997f0a7bb27e242237e5740f49b87cf6d003ae。

## 结果

| 条件 | 基线命中 | 候选命中 | 基线 / 候选额外事件或负例触发 |
|---|---:|---:|---:|
| K2 前补 0、10、20 ms，后补 280 ms | 90/105 | 94/105 | 1/180、1/180 |
| K2 前补 600 至 629 ms，后补 250 ms | 867/1050 | 876/1050 | 5/1800、5/1800 |
| 五条常规流 | 55/62 | 55/62 | 3、3 |
| 12 条打乱流 | 701/840 | 706/840 | 20、20 |
| 三条重复流 | 336/420 | 338/420 | 5、4 |
| 近音穿插 70 条正例 | 63/70 | 63/70 | 0、0 |

30 相位新增命中来自 development64 的 35 和 62，均为此前机器复核接受的样本。K1 维持 898/1050，无新增串词或多次事件。三相位与 30 相位合计 13 次新增命中只涉及 3 条不同录音，不能按独立用户计算。ARM 模拟逐一复现 13 次，模型、词包、输出事件及回调位置与主机候选相同。130 条连续输入时两端各 62 个事件，K1 和 K2 各 31。

沿用 [变速实验](R1-BUILD53.md) 逐组核对输入摘要。等速滤镜组 K2 从 89 提高至 93，110% 从 87 提高至 89，其余四个变速组未变。七组 K1、负例触发次数及负例索引未变。七种场景的 300 个输入统计不变。按 [末音拼接实验](R1-RESIDUAL.md) 生成 720 次压力输入，均未改变词号序列，包括 near-words 5 作为后半段的 180 次中已有 63 次 K2 触发。

15 人 7006 条 HI-MIA-CW 近音负例按人拼接与整流无复位两种条件均为零事件。同一批约 2.81 小时素材只计一次。穿插正例和纯负流的事件与边界摘要均未变。主机候选两条流各采样 90 次，RSS 均为 3580 KiB。不能据此推断设备内存或自然环境每小时误唤醒。

## 负例相邻组合

按欧拉回路排列 60 条不同开发负例，共 3601 段，覆盖包括自连的全部 3600 种有序相邻组合，每对一次。前置 K2、K1 各一个阳性控制，各接一秒零值。全流 93297540 个采样，两版均命中两个控制，另有 K1 10 次、K2 23 次。输出事件摘要均为 87d72e79176a272cb6a6118978622cade984561224eadf25a695b3a4611589a4。

对候选按 R1_BOUNDS 的首末峰帧 f 计算依赖终点 720+480f，按采样归入原片段。K1 的 8 次落在 near-words 1，2 次落在 near-words 5，两条均为“你好小吴”。K2 有 10 次两端在同一段、9 次跨一道边界、4 次跨两道边界。依赖终点包含模型上下文，不能当成真实发音起止。拼接可能实际形成唤醒词，不能认定这 33 次都是自然误唤醒。

主机启用、关闭及启用后 C 代码 ASan/UBSan 三版 CTest 各 11/11。ARM 模拟执行 r1_repair_test 通过，含完整分数与打包分数。关闭 K2_GAP 后强行开启候选会被配置检查拒绝。PCR02 Python 115/115。保留实验开关关闭，待独立真人快语速、多音节近音、真实上下文与 QIVW 对照。
