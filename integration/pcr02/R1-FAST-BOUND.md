# R1 逐行误差上界计算

仅限非商业独立研究。在 [逐行筛选](R1-ONLINE-HEAD.md) 上增加默认关闭的 PCR02_R1_FAST_BOUND。保留模型、精算顺序、解码规则、完整帧回调和每帧 delta 的 nextafter。

## 等价范围

- 分类头已校验 scale 为正，误差项非负且额外加上至少 1e-6。仅对通过有限性检查的正误差，将 binary64 编码用 memcpy 复制到 uint64_t 后加一，得到相邻的更大值。编译要求 IEEE 754 和一致的浮点与整数端序，保留 SDK 的舍入、非规格数和字节序检查。
- 令 sum 为已舍入的近似分数加误差。对有限 sum 和当前精算最大值 best，nextafter(sum, +∞) ≤ best 等价于 sum < best。相等时必须精算。初始 best 为负无穷时仍精算第一行。sum 非有限、达到 DBL_MAX 或下界可能溢出时回退全量扫描。保证筛选数值语义，不承诺 libm 的 errno 或浮点异常标志一致。
- r1_bound_test 用正负零、次正规数、最小正规数、极值及 20 万个确定性位模式中的有限值对比 libm，覆盖相等和相邻分数。另保留 131 组分类头对照与逐帧全量审计。

## 复现

按 R1-ONLINE-HEAD.md 构建 online29 作为基线。相同参数另建 fast30，增加 -DPCR02_R1_FAST_BOUND=ON。再建 audit30，同时打开 FAST_BOUND 和 AUDIT。每个目录独立构建并执行 CTest 及 pcr02_replay --self-test。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_online.py --root build --base "$D/online29/pcr02_replay" --online "$D/fast30/pcr02_replay" --audit "$D/audit30/pcr02_replay"
```

ARM 使用相同文档中的 NEON 参数。交叉编译产物 pcr02_replay SHA-256 为 b630ab2ddfc856e00c9bf43c1911a30ebe63dba9eaeb2672f27f77bad8e192e3。objdump -d 显示 nextafter 调用点从 3 个减至 1 个，正常路径每帧省去 2596 × 2 次调用。r1d_state_bytes 仍为 254408 字节。未测本版板端 CPU、RSS 或调度尾延时。

## 主机结果

两轮各按 ABBAABBA 交替测量进程 CPU 时间，另跑一次全量审计。开发集 130 段拼接为 3412692 个采样点，PCM SHA-256 为 e239817c18d0b217974bce70bbf5d3357698b91257e26cf8545bf4746604b842。每轮核对模型、词包、62 个事件及峰值边界一致，事件 SHA-256 为 8f9eee364d571d71b3dbf3334658938d48fcdc074c55cb31525cf333fd3c8174。每轮审计 7109 帧，无数值回退，精算行数平均 7.36，最高 21。

| 轮次 | 基线 CPU 毫秒 | 候选 CPU 毫秒 | 中位数降幅 |
|---|---|---|---|
| 1 | 6321.27, 6454.76, 5991.95, 5909.44 | 5965.71, 6043.00, 5686.22, 5700.03 | 5.26% |
| 2 | 5979.09, 6243.53, 5945.68, 5890.76 | 5702.60, 5849.03, 5650.01, 5679.27 | 4.55% |

关闭 FAST_BOUND 的对照构建 7/7，开启后的 Release、审计、ASan/UBSan 审计各 8/8，均通过回放自检。缺少 ONLINE_HEAD 时配置按预期拒绝。上述短时开发集用于数值回归，无法估计自然场景误唤醒率或真人召回率。未调用 QIVW。
