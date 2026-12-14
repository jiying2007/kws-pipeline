# PCR02 双唤醒词 R4 隔离回放

R4 保留 [R3](NPU_CTC_R3.md) 的推理 ABI 和固定 CTC 解码器。新增训练波形混合、IFORD 回放程序和可交叉验证的主机回放。所有结论限已观察的合成弱标签开发集。业务程序、R1 入口和现有模型保持原状。

## 噪声和近音

30 条训练波形各生成白噪声、7 点均值滤波噪声各 15 和 25 dB 共四份视图。每步每条样本以 1/2 概率用原声，其余均匀抽取四份视图。归一化统计和弱时间提示只取训练原声。开发样本为每词 3 条正例、共 6 条近音负例。连续负流用六条负例间隔一秒静音拼接，共 597 帧。回放按 20 ms 一帧、两帧一块，13 条流共 1413 有效帧、713 块，流间清空状态，丢弃每条流末尾的补齐帧。

| 主机 QDQ | 原声严格命中 /6 | 前补 510 ms /6 | 0.95 倍 /6 | 1.05 倍 /6 | 白噪声 20 dB /6 | 原声连续负流事件数 |
|---|---:|---:|---:|---:|---:|---:|
| R4 1212 | 6 | 5 | 6 | 6 | 5 | 0 |
| R4 2026 | 6 | 6 | 5 | 6 | 6 | 0 |
| R4 2346 | 3 | 4 | 5 | 5 | 3 | 0 |
| R4 3407 | 5 | 6 | 5 | 6 | 5 | 1 |

另用 10 组白噪声复核。随机种子为 8100 + 100 × 组号 + 流序号，两项从零开始。每次先按整条流的能量调到 20 dB，再裁剪波形。表中前两列统计恰好一次且词正确的回放次数，负列统计事件总数。见 build/npu-r4-board/sweep.json 的逐条结果。

| 主机 QDQ | 你好小窝 /30 | 小窝小窝 /30 | 你好你好 | 窝小窝 | 连续负流 |
|---|---:|---:|---:|---:|---:|
| R3 3407 | 20 | 30 | 0 | 6 | 0 |
| R4 1212 | 28 | 30 | 0 | 0 | 0 |
| R4 2026 | 28 | 30 | 0 | 0 | 0 |

R3 的 6 次误触都来自同一个“窝小窝”，在第 41 帧触发第二词。R4 1212 仍漏掉种子 8100 和 8500，2026 漏掉 8504 和 9007。复用同一批音频，不能把 60 次回放当作 60 个独立样本。候选选择使用了开发结果，尚无真人独立集、长时 FAR 或实际环境中的混响、电视、远场和双讲证据。

## IFORD S02 模拟结果

每列按六条正例在开发集的原始顺序列出从零开始的事件帧，词号依次为 1、2、1、2、1、2。加噪使用 730 加流序号。三份模型在两种输入下均无负例事件和连续负流事件。

| 模型 | 原声 | 20 dB 白噪声 |
|---|---|---|
| R3 3407 | 55、64、46、62、35、54 | 55、64、漏检、62、35、55 |
| R4 1212 | 55、64、46、62、35、55 | 55、63、47、62、35、55 |
| R4 2026 | 54、64、47、63、35、55 | 54、64、47、65、35、55 |

优先以 1212 联调，它已通过 C 回放交叉验证。其主机 QDQ 在固定白噪声下只命中 5/6，IFORD 离线模型命中 6/6。两条量化路径须独立评估。2026 保留作对照，两者的十组噪声漏检位置不同。1212 的 C 程序与独立 Python 模拟在加噪流上输出的 7130 个 FP32 logits 字节一致，SHA-256 为 4d2b142ee030b62c6b7f765017194340c04597d241aab65687ae6afdc6873b55。

## 制品与复现

| 制品 | SHA-256 |
|---|---|
| R3 3407 compact.img | f76d8a55972b12f7f0bde959f113c4b59008c49c038c5162ae338a6d08b8156d |
| R4 1212 compact.img | 108f624c0d7ae9ab94eca2296aaeef1c17814f6f381f5b2775fce4de0d600d95 |
| R4 2026 compact.img | 61d1ee50f372acf4f75eae04264595e29583e731fac4aac3fdc3ef2465f945b9 |
| ARM ctc_replay | 4caf4d1a07b01cd909fc1ab3dd5805ad979b33cab3d741b97d6c97e573dbcf59 |
| 原声 full.bin | 1f26fb2db58c94dfcf9812813503b4b11f9f9026d4fa3a6782b0b5fd78a706e4 |
| 20 dB noise.bin | b0cfc2ec2e07ff33292589e8a7ceea8c4a35413852aad634669d3cfe7592dcce |

按 R3 的训练命令增加 --train-noise，保留 --width 1 --augment --hints --steps 150。四个种子分别使用新目录。沿用 R3 的 dense 量化、events、stress、S02 构建与 npu_r3_verify.py。下列示例读取已有模型，输出文件名必须未占用。模拟器与 SIL 需要 R3 的本地 S02 环境，先创建 build/replay 目录。

```sh
rtk python3 -B tools/codex_assets/npu_noise_sweep.py --data build/data-publish/kws-data-20260930 --run build/npu-r3-hint-3407 --run build/npu-r4-noise-1212 --run build/npu-r4-noise-2026 --output build/replay/sweep.json
rtk python3 -B tools/codex_assets/npu_board.py --data build/data-publish/kws-data-20260930 --input build/replay/full.bin --smoke build/replay/smoke.bin
rtk python3 -B tools/codex_assets/npu_board.py --data build/data-publish/kws-data-20260930 --input build/replay/noise.bin --variant white_20dB
rtk python3 -B tools/codex_assets/npu_board.py --data build/data-publish/kws-data-20260930 --input build/replay/noise.bin --variant white_20dB --simulate --build build/npu-r4-s02-1212 --report build/replay/sim.json
```

## 构建和测试

首轮 ARM Build ID 为 dc73ff0738f6d793b93376490e84d393295094d8。以下路径参数分别指向本地 SigmaStar GCC 11.1、project/release/include、匹配设备的两份 cam wrapper 库目录及匹配设备的 MI 库目录。构建前比对设备与本地 libmi_ipu、libmi_sys、libmi_common、libcam_fs_wrapper、libcam_os_wrapper 的 SHA-256。本次发现镜像目录的两个 cam 库与设备不同，使用设备同版库单独链接。不要替换设备库。

```sh
rtk "$ARM_GCC" -std=c11 -O2 -Wall -Wextra -Werror -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard -isystem "$INC" -isystem "$INC/ipu/iford" integration/iford/ctc_replay.c -L"$CAM" -L"$MI" -Wl,-rpath-link,"$MI" -lmi_ipu -lmi_sys -Wl,--no-as-needed -lmi_common -lcam_fs_wrapper -lcam_os_wrapper -lpthread -ldl -lrt -o build/replay/ctc_replay-guard
rtk gcc -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter -fsanitize=address,undefined -no-pie -isystem "$INC" -isystem "$INC/ipu/iford" tests/iford_replay_stub.c -o build/replay/stub
rtk build/replay/stub
rtk gcc -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter -DSIL_VIRTUAL_TIME -fPIC -shared -isystem "$INC" -isystem "$INC/ipu/iford" tests/iford_replay_stub.c -o build/replay/stub.so
rtk python3 -B tools/codex_assets/npu_replay_sil.py --input build/replay/noise.bin --model build/npu-r4-s02-1212/compact.img --reference build/replay/sim.json --stub build/replay/stub.so --report build/replay/sil.json
rtk python3 -B -m unittest discover -s tests -p 'test_npu*.py'
```

主机测试桩验证状态传递、复位、变量区上限、建通道失败、错误维度、申请输入或输出失败、缓存刷新失败、调用失败、非有限输出和归还失败。SIL 直接调用 C 入口，将推理委托给厂商离线模拟器。主机模拟曾在第 4 块落后 192865 μs，触发超时退出。因此仅在 SIL 测试桩使用虚拟时间，比较逐块 logits 字节摘要，禁用该结果的性能解读。

## 保护版真机回归 8K03Oy

现场确认上一轮业务切换来自现场操作。重新预检 IFORD SSC029A-S01B 后，五个运行库散列仍与构建时一致，业务程序与上一轮不同。当前 /proc/312/exe 的 SHA-256 在测试前后均为 0e180cdeea14a27c44db9f619f3d98256070654df2c33405ec9e8238b9356161。本节六轮均使用保护版 ctc_replay-guard，独立回放进程与现有业务并发，三个模型依次运行。先用不存在的业务 PID 验证退出码 2 且无输出，再使用真实业务 PID 312，四块冒烟退出码 0，回传 288 字节。首轮历史记录另存，不合并统计。

| 模型与输入 | 严格命中 | Invoke P50/P95/P99 ms | 计划起点至完成 P99/最大 ms | 处理段 CPU | 峰值 RSS KiB |
|---|---:|---|---|---:|---:|
| 3407 原声 | 6/6 | 0.65/3.05/16.21 | 17.37/31.23 | 1.83% | 1432 |
| 3407 加噪 | 5/6 | 0.75/3.88/17.39 | 19.64/30.08 | 1.81% | 1476 |
| 1212 原声 | 6/6 | 0.51/2.10/15.17 | 16.33/25.28 | 1.62% | 1476 |
| 1212 加噪 | 6/6 | 0.51/1.70/15.17 | 16.70/22.70 | 1.67% | 1352 |
| 2026 原声 | 6/6 | 0.51/1.81/15.08 | 16.19/24.71 | 1.74% | 1348 |
| 2026 加噪 | 6/6 | 0.51/1.56/17.28 | 18.45/28.39 | 1.68% | 1352 |

每轮 713 块，合计 4278 块，40 ms 超期 0 次。每轮 6 条近音负例无触发，597 帧连续负流无事件。各轮 7130 个 FP32 logits 的字节摘要与同条件模拟结果一致，事件帧与词号逐条匹配上方 IFORD 表格。R3 加噪漏检一条“你好小窝”，两份 R4 都在第 47 帧触发。继续优先评估 1212，保留 2026 交叉对照。两者在该批样本命中相同，1212 加噪时计划至完成最大耗时较短，2026 的峰值 RSS 较低。各条件只跑一轮，未控制其他业务负载，不能据此认定稳定性能差异。

六轮各采样三次，通道数均为 1 → 2 → 1。通道 0 始终归业务，进程启动时间字段为 60571 ticks，用户态加内核态 CPU 计数持续上升。驱动复位计数为零，结束后未残留回放通道。所有输出均重新核对散列，已清理本次 28 个临时文件和空目录。仅证明这些窗口内的进程活动和 IPU 通道共存。没有验证摄像帧率、YOLO 任务吞吐、连续录音、功耗、整机长稳或真人泛化。CPU 占比不含新增 procfs 检查，计划起点至完成的延迟包含该检查。

从仓库根目录使用 R3 主机环境执行下列只读复核。verification.json 汇总快照，每轮 .bin、.sha256、.json 和 -report.json 分别保存回传、制品散列、采样及评分。

```sh
rtk python3 -B tools/codex_assets/npu_hil_verify.py --folder build/npu-r4-board/hil-8K03Oy --dry-run
```

## 首轮真机回放 7PUoMa 与保护版修订

2026-12-12 ADB 恢复后，在 ARMv7 IFORD SSC029A-S01B 上完成 R3 四块冒烟和下表回放。五个动态库散列与构建时相符。启动后 62.41 秒业务 PID 为 790，IPU 启用 1/48 通道，可用内存 61616 KiB。烟测报告模型 147520 字节，变量区需求 106496 字节，四块输出 288 字节。未更改业务文件或重启设备，回传校验后已清理独立目录。

| 模型与输入 | 严格命中 | Invoke P50/P95/P99 ms | 计划起点至完成 P99/最大 ms | 处理段 CPU | 峰值 RSS KiB | 通道数前/中/后 |
|---|---:|---|---|---:|---:|---|
| R3 3407 原声 | 6/6 | 0.50/1.69/16.07 | 17.29/27.48 | 1.71% | 1416 | 2/3/1 |
| R4 1212 原声 | 6/6 | 0.60/2.57/16.64 | 17.48/26.53 | 1.87% | 1480 | 1/3/2 |
| R4 2026 原声 | 6/6 | 0.54/2.05/18.37 | 20.25/33.99 | 1.70% | 1480 | 2/2/1 |
| R3 3407 加噪，业务状态异常 | 5/6 | 0.46/1.22/3.28 | 8.87/21.77 | 1.61% | 1432 | 1/2/节点消失 |

四轮各 713 块均无超过 40 ms 的记录，逐块 logits 字节摘要和逐流事件均与同条件 S02 模拟相符。每轮六条近音负例及连续负流均无触发。三轮原声采样中，通道 0 始终归业务 PID 790，驱动复位计数为零。本次通道的 current_buf_size 为 0x43d80，回放后消失。其他客户端的 0xb380 占用可与历史峰值 0x43d80 同时出现，核验时使用当前占用及 PID。并发负载未锁定，不能据此排序模型性能或证明业务帧率无影响。

R3 加噪轮在 uptime 228.28 秒开始前业务为 790，238.46 秒 pidof 返回 2055 和 790，通道 0 仍归 790。258.42 秒只剩 2138，mi_ipu0 消失。后续节点恢复，2138 的父进程是 prog_daemon，通道 0 归 2138。系统运行时间连续。未从本轮筛查的内核日志定位原因，不能将切换归因于回放，也不能排除影响。原执行器未在块间监测业务变化，该轮输出仅用于算法对照。停止了后续 R4 加噪轮。

修订版 ctc_replay-guard 的 SHA-256 为 55d9fd54167e701022fbb8e6d3f62f1aec0cda323361d9357f5bac9525475234，Build ID 为 6e4b3789454419085963eb388356155b39f1b798。表中实测使用前一版 ctc_replay，原始源码在 npu-r4-iford-capture.tar.gz 中。修订版按上方命令构建，回放时在输出路径之后追加预检得到的业务 PID。程序持有原进程的 /proc/PID/stat，每块推理前及结束时核查进程名和状态。该检查不能检测旧进程仍活着时同时出现的第二个 PID，不能替代外部核查。主机测试模拟业务退出并验证停止和资源归还。后续保护版真机复测见 8K03Oy。

本次复核命令如下。缺失回放或发现业务状态异常时返回非零，保留失败记录。

```sh
rtk python3 -B tools/codex_assets/npu_hil_verify.py --folder build/npu-r4-board/hil-7PUoMa --dry-run
```

先检查设备身份、业务 PID 稳定性、可用内存、临时空间、驱动和通道占用。仅在授权设备新建独立 /tmp 目录，核对输入、程序和模型散列。先用 R3 和 smoke.bin 运行四块，确认退出码、输出 288 字节、业务进程和 IPU 通道恢复，再逐一运行完整回放。出现断连、资源异常、业务 PID 变化、超时或驱动错误即停。禁止重启服务或覆盖现有文件。独立程序的参数依次为模型、输入、全新输出文件。只取回本次输出并核对散列，保留本次运行日志和进程前后检查结果。主机评分示例使用原声。

```sh
rtk python3 -B tools/codex_assets/npu_board.py --data build/data-publish/kws-data-20260930 --input build/replay/full.bin --trace build/replay/result.bin --build build/npu-r4-s02-1212 --report build/replay/trace.json --runner build/replay/ctc_replay-guard --capture build/replay/capture.sha256 --reference build/npu-r4-board/sim-1212-full.json
```

每次使用独立目录，将当次特征文件在设备上命名为 input.bin。capture.sha256 依次保存同一目录下 ctc_replay、compact.img、input.bin、result.bin 的四行设备 sha256sum 输出。前三项在运行前核对，第四项在成功退出后取得。原声与加噪的块数相同，必须核对输入和输出散列。加噪时同时指定 --variant white_20dB、noise.bin 和对应的 sim-1212-noise.json。评分工具核对四项散列，再检查模拟报告的模型、输入、条件、块数、各流身份与顺序。comparison.logits_equal 对比所有块的原始 logits，changed_streams 列出事件帧或词号有变化的流序号。capture 为 null 的结果只用于诊断。散列清单不能独立证明执行来源或业务并发安全，需同时核对设备身份、运行日志和运行前后资源快照。

输入是小端 KWC4、块数和每块的 32 位复位标记及 64 个 FP32 特征。每块输出四个 64 位纳秒计数及 10 个 FP32 logits。计数依次为 Invoke、含缓冲区操作的处理耗时、计划起点到处理完成、处理段进程 CPU 时间。周期 40 ms，落后超过 160 ms 退出。历史状态占 65024 字节，输入和输出队列深度各 1。CPU 占比以处理段 CPU 时间除以计划周期，未计板端音频前端、解码、文件写入和其他业务。原始结果无模型身份字段，必须结合外部制品散列和执行记录归因。
