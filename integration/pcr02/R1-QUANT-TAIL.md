# PCM 单采样变化与末音判决

非商业研究。保留[组合版](R1-ZERO4-BUILD.md)为对照。实验选项 PCR02_R1_QUANT_FLOOR 默认关闭。它缓解了数字静音敏感性，但增加了其他起点的漏检，暂不采用。没有修改设备、生产工程、在用音频或模型权重。

## 索引 61 的反事实对照

development_clips 全局序号从零开始。61 是 K1，长 10880 个采样，机器复核为拒绝。按[后续输入实验](R1-TAIL.md)追加的负例来自索引 79。截取的前 280 ms 不能保证有语音。每次独立重置，保持后续长度 4480 个采样。只把补零中第 201 个采样改成 +1 或 −1，基线就从无事件变为 K1。ARM 基线模拟业务驱动核对了全零、两种单点和原负例前缀共四种输入。该差异无需后一句提供可辨识音节。不能由此推断原负例里是否有发音，也不能把这一条当作人工确认的正确触发。

打开 PEAK_TRACE，用 pcr02_r1_residual.inspect 查看第 28 帧，前三个峰保持 14、18、23。下表为窝（2093）减我（1600）的模型分数差。基线跟踪构建沿用 PARTIAL 之前的原行选择，另用带 PARTIAL 的普通回放确认各组事件。

| 后续输入 | 基线分差 | 实验分差 |
| --- | ---: | ---: |
| 全零 | −1.259 | 0.378 |
| 一个 +1 | 0.155 | 0.378 |
| 负例 79 开头 | 0.258 | 0.278 |

原特征计算取 log(max(能量, FLT_EPSILON))。实验按独立白色舍入误差方差 1/12、预加重系数 0.97、Povey 窗平方和及相邻乘积和近似每个频点的期望功率，忽略去均值修正。按真实 Mel 权重求和后取对数，作为各频带下限。每流额外保存 80 个 double，合计 640 字节。仅在压缩事件路径生效。完整分数观察和重复检查的原始 PCM 保持不变。独立测试按每个单位脉冲的复响应及稠密权重核对全部频带。

## 结果与限制

- 对 130 条开发输入分别追加全零和正负单点。基线索引 34、47、56 的交付提前一块，61 改变是否触发。实验版在此固定位置没有差异。
- 对 61 从偏移 0 至 792 采样每隔 8 点试一次，正负各 100 次。基线两种极性各触发 36 次，实验各 100 次。在原片段前再补 0 到 29 ms，基线全零与正单点分别命中 14、22 次，其中 10 个起点结果不同。实验两组都是 26 次且命中起点相同。改接 42 段负例开头，基线 20 次、实验 26 次。重复试验不增加独立样本数。
- 逐段不补尾均为 46/70。静音、负例开头、80 ms 后接负例三组从 63、64、63 变为 64、64、64。130 段连续回放 63 变 64，实验主机与 ARM 仿真各 K1 32 次、K2 32 次。增加的事件首峰输入位置在索引 124 开始后 6784 点，末峰依赖延伸到文件结束后 3658 点。保留至少 8 秒前文并对齐 1920 点，去掉后文仍触发，去掉前文或目标则不触发。这里的去掉均指等长置零。
- 145 条素材各 30 个起点。机器复核接受组 K1 从 386 到 388，新增 4 丢失 2，K2 从 764 到 763，新增 6 丢失 7。远场 K1 从 118 到 117，新增 1 丢失 2。机器拒绝组的正标签新增 70 次、丢失 2 次，不能据此声称准确率提高。负例 2100 次及另测近音 180 次均无触发。K2 房间组合 750 次从 440 到 445。
- 主机两组近音负例分别为 9337 条约 3.84 小时及 7006 条约 2.81 小时，实验均零事件。与已记录的 PARTIAL 基线相比，longpair 三条流 PCM 及事件摘要均相同，干净混合的首末峰摘要变了。干净 K1、K2 为 75/75、72/75，远场 60/75、38/75，均无额外事件。不能外推真人长时误唤醒率或板端表现。

## 复现

B 为 ZERO4 组合的主机对照，H 和 A 为相应主机与 ARM 构建增加 -DPCR02_R1_QUANT_FLOOR=ON。N 是原组合版 ARM 模拟驱动，库目录来自同一隔离安装。Q、R 为 QEMU 和目标根文件系统。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_quant_tail.py --root build --baseline "$B" --candidate "$H" --native "$N" --qemu-arm "$Q" --rootfs "$R" --arm-lib "$STAGE/lib"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tail.py --root build --replay "$H"
rtk proxy python3 -B tools/codex_assets/pcr02_arm_replay.py --root build --host "$H" --arm "$A" --qemu-arm "$Q" --rootfs "$R" --cpu max
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$B" --candidate "$H" --folded
rtk proxy python3 -B tools/codex_assets/pcr02_r1_longpair.py --root build --replay "$H"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$H" --details
```

inner 命令另分别追加 --near、--cross。主机实验 SHA256 为 44696159ad838331e62435a84e80b21a326e5565c78865412540676b0da4b0b7，ARM 实验为 1e783c355f23a38493079011a5c357af2ce650c8660f5e684cd4e12ffe724921。主机 CTest 与 ASan/UBSan 各 13 项、ARM 仿真 mel、reuse、f32、repair、policy、partial 六项、Python PCR02 回归 186 项通过。缺依赖配置被拒绝。关闭开关后回放摘要与原组合版一致。实验版未进入完整业务构建或设备。
