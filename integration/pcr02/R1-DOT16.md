# R1 分类头 16 列整数点积

仅供独立非商业研究。默认关闭 PCR02_R1_DOT16。沿用 [R1-LANES](R1-LANES.md) 的 lane42 配置，加开 DOT16 得到 dot43。要求 ONLINE_HEAD 和 I16。以同一版本 SDK 派生私有分类头，替换 integer_dot，权重、分数上界、精确复算、解码和交付策略不变。主机开启 TRACE，额外分别开启 AUDIT、PROFILE、PEAK_TRACE。ARM 启用 NEON，关闭 TRACE 和诊断选项。

## 内核和验证

140 列拆成 8 组 16 列和 12 列尾部。即使取有符号最小值，绝对值和上界为 587202560，所有局部和均可用 int32_t 表示。SSE2 通过符号扩展和 pmaddwd 累加，尾部从第 124 列开始读 16 字节再右移。NEON 用四路 vmlal.s16，最后四项取从第 132 列开始的八个权重的高半部。列号从零开始，两端均不要求额外填充。已在生成的目标文件确认上述向量指令。

- 主机与 ARM 模拟各做 6400 次 int64 参考对照，含极值组合、逐列脉冲、伪随机和不同地址偏移。主机 Release、审计、分阶段、轨迹、ASan/UBSan 审计各 11/11。关闭 ONLINE_HEAD 时配置拒绝 DOT16。PCR02 Python 用例 89/89。
- 130 段连续拼接共 3412692 个采样点。7109 帧逐帧计算完整 2601 类参考，核对保留分数、最强竞争类及总胜者。无数值回退，每帧平均精确复算 7.36 个竞争行，最多 21 个。与 peak34 对比，14343 条选定轨迹和交付记录逐字节相同，SHA-256 为 948485884471ff268818ea4fc5c062b3731060360b017e6a0816737eb03bcf21。没有导出全词表分数。
- 按 [ARM 模拟步骤](R1-ARM-EMU.md) 使用 GCC 11.1 和 QEMU cortex-a15，10 项自检成功。ARM 回放 SHA-256 为 eadf04b0cfdc42274d491d9727d504aa067e4ae2f491134ed691a9b9c45e1a4b。与 off34 的事件、交付块均一致，双词各 31 次。相对 arm42 的 text 增加 48 字节，data、bss 不变。未测真机 CPU 或 RSS。
- 复用 source41 隔离业务库与新 SDK 重链测试驱动，SHA-256 为 56e4c366bb22a7d5f986d76f9266f8aa999370f707d93ff602d7f3d615951add。模拟节拍回放双词各 5 次，两次模拟切换均无延迟帧穿透。同步阻塞回收 25 帧、漏掉 K2。异步测试队列峰值 28 帧，双词命中。溢出测试拒收 4 帧，KWS 仍收到全部 202240 字节。未重链整套业务，未连接设备。

## 主机复测

从仓库根运行，D 指向构建目录的父目录。audit43 在 dot43 上开启 AUDIT。

```sh
rtk proxy taskset -c 3 python3 -B tools/codex_assets/pcr02_r1_online.py --root build --base "$D/lane42/pcr02_replay" --online "$D/dot43/pcr02_replay" --audit "$D/audit43/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_qivw_pair.py --root build --candidate-only --replay "$D/dot43/pcr02_replay"
rtk proxy taskset -c 6-9 python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$D/lane42/pcr02_replay" --candidate "$D/dot43/pcr02_replay"
```

固定逻辑核，两组 ABBA，各四次。进程 CPU 时间中位数从 2950.27 ms 降至 1665.49 ms，降低 43.55%。换用 grid39 基线时从 6404.87 ms 降至 1879.38 ms，累计降低 70.66%，包含 Mel 与主体变更。另一次分阶段 ABBA 的分类头墙钟耗时从约 2.04 s 降至 0.57 s。未固定频率或独占主机，不能外推至 Cortex-A32。

## 独立与连续输入

[独立重置协议](QIVW-PAIR.md) 的 64 条开发片段不补尾静音。两版你好小窝均命中 12/19，小窝小窝均命中 8/19，干扰均为 0/26 触发。新增 by_label 分组及程序摘要前后检查。未使用厂商引擎，vendor_comparison 为 false。

按 [连续近音协议](R1-SOAK.md) 进行一次四进程并发回放，模型、词包、事件和边界摘要在两版间一致。

| 输入 | lane42 CPU | dot43 CPU | dot43 每秒采样的 RSS | 结果 |
| --- | ---: | ---: | ---: | --- |
| 15 人 7006 条近音负例，约 2.81 小时 | 152.22 s | 89.06 s | 3616 KiB | 0 触发 |
| 同一序列穿插合成双词各 35 条 | 153.76 s | 89.77 s | 3564 KiB | 33 + 30 命中，无额外触发 |

候选两组分别采样 90 和 91 次，RSS 采样值各自稳定。漏检编号仍为 7、12、25、43、63、68、69。连续拼接、独立重置使用的样本与上下文不同，不能直接比较。上述数据无法估计自然环境误唤醒率、真人召回或与 QIVW 的差距。
