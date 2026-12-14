# 待定事件的一帧容差试验

非商业独立研究，未启用为默认策略。[前一轮](R1-PENDING-NATIVE.md) 的 B 为本轮基线。打开 PCR02_R1_PENDING_PHASE 得到本轮候选。候选仅在 PCR02_R1_PENDING 下使用。

## 结果与取舍

- [7 个特选窗口](R1-PENDING-NATIVE.md)各前补 0 到 110 ms 静音，步长 10 ms。主机按目标首末峰判定，命中 60 → 68 / 84。115、889 各由 8 增至 12。602 保持 8，正常回调分别提前 40 ms 和 80 ms 各 4 次。231 仍为 0。189、609、1029 各保持 12。这些是参与设计的窗口，不能估计总体效果。
- 六组混合输入共 6300 窗口，主机两版各命中 4708，额外事件各 53。首末峰和词号无增删。2356 次正常同峰 K1 中，3 次提前 40 ms，2 次提前 80 ms，7 次延后 280 ms，其余不变。累计增加 1680 ms 输入进度。干净组命中 886，额外 0。连续双词命中 2156，额外 16。这两组正常同峰 K1 无时间变化。
- 先保留关闭状态。局部错词改善伴随正常唤醒延迟回归。应分别验证短间隔准入和等待期限对延迟的贡献。没有新的长录误唤醒、真人、设备或 QIVW 数据。

## 判据与诊断

首次“小窝”仅间隔一帧时直接放行 K1。允许“好”到“小”间隔 6 帧且“你”到“好”至少 12 帧时进入等待，保留其余条件。首次“小窝”间隔 2 或 3 帧时后续两个期限由 9、14 调为 10、15 帧。周边条件及 K2 过滤保持原样。单测覆盖完整及压缩打分的边界、超期、事件依赖和交付进度。

依照上轮的 PEAK_TRACE 提取方法，231 的第 71 至 108 帧中，按 0、10、20 ms 偏移排序，“小”的最高相对分数为 −5.25、−4.91、−3.91，“窝”为 −6.79、−6.72、−5.09。相对分数是目标音节分数减该帧最高分。即使分别取最大值也都落后，故未强制补出第一组。602 偏移 10 ms 的第 142 帧中，“窝”落后 2571 约 0.6，需评估相邻非首选峰，但仅此一条不足以放宽全局替换规则。

## 复核方法

沿用[待定事件](R1-PENDING.md)的构建配置和 [ARM 驱动](R1-ARM-EMU.md) 的 source88 副本。主机均开 TRACE。ARM 候选关 TRACE。以下 BASE、CAND 为两版主机程序。offset 依次取 0 至 5，再分别换成 --clean、--consecutive。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_delay.py --root build --replay "$BASE" --candidate "$CAND" --offset 0
```

主机相位复测使用 pcr02_pending_native.cases 返回的 pcm、target，按下列方法对两版分别执行。ARM 独立驱动只对候选的 0、160、320 点执行 native。每次校验整个窗口的所有回调。21 次均与对应主机一致。模拟结果无法证明板端性能。

```python
from tools.codex_assets import pcr02_pending_native as p

for i, pcm, cut, target in p.cases(root):
    for shift in range(0, 1920, 160):
        audio = bytes(2*shift) + pcm
        proc, events = p.delivery(program, audio)
        peaks = [(w, a-shift, b-shift) for w, a, b in
                 p.bounds(proc, [w for w, _ in events])]
        print(i, shift, p.hits(peaks, [target]), events)
        if program == candidate and shift < 480:
            p.native(driver, audio, events)
```

主机基线 SHA256 为 `19c72dc0c5058516ce704cdaa9834c42152751f3a6e5980463dbe95ddad8b27a`。候选为 `12bc3c23802415bacca27696166bf76b7ab87ca07b63961349864e6760c9192b`。ARM 驱动为 `267f5f5bd782b664218c7ea80ebeaf609eb94c70ab6bbe16a9dfea1efed04b4f`。ARM 最终重建的静态库与驱动安装输入的 9 个成员逐字节一致，归档文件时间戳不同。关闭新开关重建的主机程序与旧基线二进制摘要不同，84 个条件的事件块、目标峰和命中一致。新开关开启、关闭各通过 13 项主机 CTest，开启时通过 12 项 ARM 模拟测试。
