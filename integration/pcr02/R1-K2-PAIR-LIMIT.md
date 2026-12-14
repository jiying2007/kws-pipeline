# R1 小窝小窝组内峰间隔

非商业研究。基线 split59 采用[中间短峰实验](R1-SPLIT-PAIR.md)配置。pair61 新增 -DPCR02_R1_K2_PAIR_LIMIT=ON。joint61 同时加 -DPCR02_R1_WU_PAIR=ON，关闭[相邻弱峰实验](R1-WEAK-TRANSITION.md)的 WEAK_TRANSITION。两项均默认关闭。使用不同构建目录，不更换模型、业务 SDK 或设备文件。

## 动机与实现

原有 K2_GAP 控制的是前一个“窝”到下一个“小”的间隔。默认顺序负例连续拼接产生 23 个额外 K2。逐条回放发现 11 个首对“小”到“窝”相隔 21 至 50 帧。检查开发变速数据中包含四个精确峰且输出 K2 的路径，观察到两组内部间距分别可达 15 和 14 帧。实验将每对上限取为 16 帧，即峰起点间隔 480 ms。阈值有开发集偏差，待独立慢速真人复核。

新选项要求 K2_GAP。精确匹配拒绝时恢复原冷却时间，保留尾部可复用的“小窝”。竞争类替换以及重复“窝”修复也检查两个间隔。SPLIT_PAIR 原本各限 10 帧。无额外模型推理、缓存和等待。测试覆盖前后两对、16 与 17 帧、冷却、拒绝后连续重试、完整及打包分数、快速重复。

## 复现

沿用基线文档的 DOT16 主机和 ARM 构建参数。主机启用 TRACE，ARM 使用 NEON。D 是这些目录的父目录。以下命令分别在省略 --pair-seed 61 和保留该参数的情况下运行。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --negative-pairs --pair-seed 61 --replay "$D/split59/pcr02_replay" --replay "$D/pair61/pcr02_replay" --replay "$D/joint61/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_duplicate.py --root build --baseline "$D/split59/pcr02_replay" --candidate "$D/pair61/pcr02_replay" --phases
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo.py --root build --replay "$D/pair61/pcr02_replay" --ffmpeg /usr/bin/ffmpeg
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$D/split59/pcr02_replay" --candidate "$D/pair61/pcr02_replay"
```

相位与变速另测 joint61。种子是 32 位无符号整数。按种子大端四字节、源和目标各一字节拼接后做 SHA-256，按摘要改变每个顶点的出边顺序，再生成欧拉回路。两种顺序的起点、终点和所有 3600 条有向边相同，保留两个阳性控制。原始音频不翻转。两种顺序使用同一批 60 条负例，拼接可能形成唤醒词，不能合计为独立现场时长。

默认顺序下还用 ARM 模拟器复核 23 个局部窗口。按基线每个额外 K2 的 end_sample 取从 end_sample 减 67440 到 end_sample 加 16000 的半开采样区间，局部目标终点 67440，保持 480 采样帧对齐。三端均传 --delivery，检查模型与词包身份、输入结束标志、事件及回调。基线主机复现 23 个目标，pair61 主机与 ARM 均保留 12 个，逐窗口输出一致。

## 结果

| 观测 | split59 | pair61 | joint61 |
|---|---:|---:|---:|
| 默认顺序额外 K1、K2 | 10、23 | 10、12 | 8、12 |
| 种子 61 额外 K1、K2 | 10、22 | 10、9 | 6、9 |
| 30 相位 K1、K2，各 1050 次 | 898、876 | 898、876 | 898、876 |
| 30 相位负例，各 1800 次 | 5 | 5 | 2 |
| 90% 语速 K1，各 105 次 | 80 | 80 | 80 |

两种顺序三版均命中两个阳性控制。两种候选的七组变速输入摘要和逐条正例命中次数与基线一致。joint61 恢复上一轮 90% 语速 train 8 前补 10 ms 的 K1，主机和 ARM 模拟回调均为 26240。30 相位只拦下 near-words 5 的三次，near-words 1 两次仍触发。原始三相位负例从 1 降至 0，另外六个滤镜组负例次数不变。两版候选均在 130 条连续输入中与 ARM 模拟对齐 62 个事件及回调。

pair61 另测常规、12 条打乱、三条重复流分别命中 55/62、706/840、338/420，额外事件 3、20、4。七场景 300 输入分组统计与基线一致。ARM 模拟保留 13 个 K2 恢复样本。15 人 7006 条 HI-MIA-CW 整流无复位约 2.81 小时零事件，穿插正例命中 63/70，无额外事件，两流事件与边界摘要不变。混合流主机 CPU 时间 95.41 秒，基线 96.29 秒，存在并发负载，不能判定加速。候选混合流与纯负流 RSS 观测为 3592 和 3620 KiB。这部分长流数据仅针对 pair61。

pair61、关闭新选项、pair61 启用 ASan/UBSan、joint61 主机 CTest 各 11/11。关闭后 ELF 文件哈希与基线不同，反汇编静态符号编号有变化，objdump 的 .text、.rodata、.data 内容一致。关闭 K2_GAP 开启 K2_PAIR_LIMIT 配置失败符合预期。PCR02 Python 116/116。pair61 ARM 模拟执行策略及修复测试通过，GNU size 的 text 比 arm59 增加 112 字节，data 与 bss 不变。

| 回放程序 | SHA-256 |
|---|---|
| pair61 主机 | b81bc2e5b9f9aae906a921d6216ef4b03927c64880565e64b258c0d5343f27fa |
| pair61 ARM | 762187bc7ec6b4aea0f2f9de293793da7938a6acc950c2b35f4656757a294c1d |
| joint61 主机 | fcfb0949b42eb67dbcd6e090d05d6c4e3152e3362993d39b3fc0d275d5955642 |
| joint61 ARM | c767b9a7f6fc68f03b47139d037f12db883822a832eda43a522d46aedcbfcd3a |

保留研究开关关闭。仍需独立真人复核，尤其是慢速、两对速度差异大、两次单独“小窝”及近音干扰。未执行设备验证、QIVW 独立对照或商业验收。
