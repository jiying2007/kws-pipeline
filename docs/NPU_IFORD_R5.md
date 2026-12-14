# PCR02 R5 同源 PCM 旁路回放

本次把 [R4](NPU_IFORD_R4.md) 的 1212 推理前后处理移到 ARM 侧。独立进程按采样时钟回放预先准备的 PCM，向自己的 trace 输出候选事件。未接入业务麦克风、共享 reader、唤醒回调或音频转发，也没有替换业务程序。R1 F32 保持原有库和策略，仅用于非商业研究，见 [R1](../integration/pcr02/R1.md)。

## 同源对照

使用已观察的 12 条合成开发录音和六条负例间隔一秒拼接的连续流。第二组按 R4 固定种子加入 20 dB 白噪声，舍入并限幅为 PCM16LE。共 26 段、57.04 秒、912640 个样本。两路使用相同输入文件，按流序号和段内采样位置对齐。R1 在主机独立执行非定时和定时回放，事件及位置完全一致。首轮与板端同时运行，两端时钟独立。分帧实验复用该 R1 参考。随后经授权另做了同板两路同钟并发回放，见下节。

| 路径 | 原声你好小窝 | 原声小窝小窝 | 加噪你好小窝 | 加噪小窝小窝 | 两组合计近音事件 | 两组合计连续流事件 |
|---|---:|---:|---:|---:|---:|---:|
| 主机 R1 F32 | 3/3 | 3/3 | 3/3 | 2/3 | 0 | 0 |
| 板端 R5 1212 | 3/3 | 3/3 | 3/3 | 3/3 | 0 | 0 |

R1 漏检第 21 段（从零起）的加噪“小窝小窝”，R5 在采样位置 18000 报告词 2。三轮 R5 的全部事件位置和词号与 R4 模拟参考相符。R1 end_sample 表示模型输入依赖，R5 使用 400 + 帧序号 × 320。两者都不等于声学词尾或用户实际感知延迟。数据复用不能支撑真人唤醒率或误唤醒率结论。

## 同板并发，事件一致，实时性未通过

两个独立低优先级进程使用相同输入和同一 CLOCK_MONOTONIC 起点 2451332711772 ns，按同一组采样边界回放 57.04 秒。两路均完整处理 1426 块，退出码均为 0。R1 事件与主机参考逐条一致，NPU 事件与 R4 模拟参考逐条一致。下表为同一轮数据。

| 路径 | 计划至完成 P50 / P95 / P99 / 最大 ms | 超过 40 ms | 最长连续超期 | 处理段单核占比 | 峰值 RSS KiB |
|---|---|---:|---:|---:|---:|
| NPU 分帧 | 5.37 / 24.46 / 40.43 / 56.65 | 16/1426 | 1 | 2.57% | 1580 |
| R1 F32 预热后 | 17.88 / 45.73 / 95.20 / 155.37 | 102/1426 | 17 | 21.72% | 3576 |

首次双路冒烟使用未预热 R1，业务 PID 312。R1 首块处理墙钟 240.89 ms、CPU 34.18 ms，下一块触发 160 ms 积压保护。R1 返回 1，NPU 仍完成 4 块。改为在共同起点前送入 720 点静音，并在流 0 复位。重做预检后，预热版冒烟和完整回放均完成。两次现场业务制品不同，不能把恢复全部归因于预热。预热未计入表中 CPU。

并发期间业务 PID 2697，启动时间 240800 ticks，程序 SHA-256 为 6a5f704653bd6f0ea4305730d5cf8080285e5b43b88dadb522dccc771f434639。业务占通道 1，分帧进程占通道 2，另有客户端使用通道 0。结束时仅剩通道 1，驱动复位计数为零。结束采样 uptime 2513.12 秒时仍为 2697。临时文件清理完成时已读到 PID 3727，其程序散列恢复为 0e180cdeea14a27c44db9f619f3d98256070654df2c33405ec9e8238b9356161，后续恢复为一个业务通道。未确定切换原因，不能推断对业务无影响。两轮现场制品和其他负载均有变化，不能将超期全部归因于双路竞争。

本轮 ARM R1 预热版 SHA-256 为 27d5fcf8b54e35529ee04fd407eeab25c478c4290b1a3b7ff26bc718bd486d1f。回放后增加了对预热期回调的显式忽略，重建 SHA-256 为 967f091de20e60e93fe328cc8f2ed819a963495d18004109c2f58f956a9408ec，仅复核主机冒烟和交叉编译。证据见 paired.json、paired-device.json、postcheck.json 和 pair-warm-*.trace。双路目前只适合隔离诊断，不建议常驻。

```sh
rtk python3 -B tools/codex_assets/npu_pcm.py --data build/data-publish/kws-data-20260930 --dir build/npu-r5-pcm --ipu build/npu-r5-pcm/pair-warm-ipu.trace --r1 build/npu-r5-pcm/pair-warm-r1.trace --dry-run
```

## 单独 NPU 旁路与业务并发

| ARM 程序 | 计划至完成 P50 / P95 / P99 / 最大 ms | 超过 40 ms | 处理段单核占比 | 峰值 RSS KiB |
|---|---|---:|---:|---:|
| 一次计算两帧 | 1.89 / 5.27 / 25.23 / 42.74 | 1/1426 | 2.57% | 1576 |
| 分帧第一次 | 1.80 / 6.34 / 24.39 / 39.54 | 0/1426 | 2.62% | 1640 |
| 分帧第二次 | 1.78 / 6.30 / 21.92 / 38.85 | 0/1426 | 2.58% | 1684 |

首轮超期出现在第 10 段采样位置 7760。该块 Invoke 用时 27.13 ms，处理段墙钟 38.50 ms、CPU 1.35 ms，含调度等待的完成时间 42.74 ms。无法仅凭差值归因于具体业务。分帧版在第一帧收齐时先计算其特征，保持两帧推理边界，降低末端集中计算量。两轮分帧 P95 均较高，最坏余量仅 0.46 ms，优先继续测试分帧版，保留基线。统计从该块最后一个采样点的计划时刻开始，包含进程保护检查和调度延迟，早算时间单列。CPU 占比累计两次处理段 CPU 时间除以音频时长，不包含文件读取、等待、进程检查或所有诊断写入。

业务 PID 312，启动时间 60571 ticks，三轮通道均为 1 → 2 → 1，通道 0 属于业务，驱动复位计数为零。业务执行文件前后散列一致。三轮均使用 nice 10 的独立临时进程。结果回传并核对散列后已清理设备临时目录。未测持续采集、业务吞吐影响、功耗或长稳。

## 实现与复核

- PCM5 格式为小端标记 PCM5、uint32 段数、逐段 uint32 样本数和裸单声道 16 kHz int16 PCM。首块最多 720 个样本，之后每块最多 640。400 样本窗、320 样本步长，使用 src/frontend.c。每段重置前端、历史与解码器。末尾不足一窗不增加特征帧。奇数尾帧在明确段尾补一帧零特征，仅解码有效帧。
- 在线 CTC 按最大概率折叠连续重复，blank 可分隔重复 token。匹配 1234 或 3434，逐 token 概率至少 0.5，跨度小于 150 帧，每词冷却 50 帧。仅输出事件，不调用业务接口。
- T 为单调时钟起点，E 为流、词号和采样位置，B 为流、末采样位置、Invoke、末段墙钟、计划至完成、末段 CPU，A 为早算的墙钟和 CPU，D 为累计有效帧。计时均为 ns。R1 与 NPU 有各自的输入句柄、状态与输出文件，任一路返回非零均须单独报告。程序拒绝覆盖已有输出。
- 主机前端与 PyTorch 1426 块最大绝对误差 0.00004995，两种调度的主机特征字节一致。C 测试覆盖重置、冷却、重复、低置信度与过期。故障试验中无效 PID 阻止特征进程启动，独立 R1 四块照常完成。另测截断、多余数据和输出冲突。R4 共享头抽取后，保护版重建 SHA-256 与原制品一致。

从仓库根目录使用 R4 的主机环境和 SDK 路径。R1_HOST 指向既有 host-f32 构建目录，R1_ARM 指向已核对的 ARM SDK lib 目录。新建空目录 build/r5-replica，再执行以下命令。

```sh
rtk python3 -B tools/gen_parameter_limits.py configs/parameter-contract.json build/r5-replica/generated
rtk gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc -Iinclude -Ibuild/r5-replica/generated integration/iford/pcm_replay.c -DR5_FEATURES src/frontend.c -lm -o build/r5-replica/features
rtk gcc -std=c11 -O2 -Wall -Wextra -Werror integration/iford/pcm_replay.c -DR5_R1 -Iintegration/pcr02 "$R1_HOST/libpcr02_wake.a" "$R1_HOST/r1/libkws_pipeline.a" -lm -o build/r5-replica/host_r1
rtk "$ARM_GCC" -std=c11 -O2 -Wall -Wextra -Werror -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard -isystem "$INC" -isystem "$INC/ipu/iford" -Isrc -Iinclude -Ibuild/r5-replica/generated -DR5_EARLY integration/iford/pcm_replay.c src/frontend.c -lm -L"$CAM" -L"$MI" -Wl,-rpath-link,"$MI" -lmi_ipu -lmi_sys -Wl,--no-as-needed -lmi_common -lcam_fs_wrapper -lcam_os_wrapper -lpthread -ldl -lrt -o build/r5-replica/pcm_early
rtk "$ARM_GCC" -std=c11 -O2 -Wall -Wextra -Werror -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard integration/iford/pcm_replay.c -DR5_R1 -Iintegration/pcr02 "$R1_ARM/libpcr02_wake.a" "$R1_ARM/libkws_pipeline.a" -lm -o build/r5-replica/pcm_r1
rtk python3 -B tools/codex_assets/npu_pcm.py --data build/data-publish/kws-data-20260930 --dir build/r5-replica --prepare
rtk gcc -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -no-pie -Iintegration/iford -Isrc -Iinclude -Ibuild/r5-replica/generated tests/iford_pcm_test.c src/frontend.c -lm -o build/r5-replica/pcm_test
rtk build/r5-replica/pcm_test
rtk python3 -B -m unittest discover -s tests -p 'test_npu*.py'
```

去掉 -DR5_EARLY 得到双帧基线。回放参数依次为模型路径（R1 传短横线）、PCM5、全新输出、业务 PID、单调时钟起点 ns。程序的 --epoch 返回两秒后的起点。主机 R1 可传 0 0 进行非定时回放。真实设备沿用 R4 临时隔离和健康检查，先 smoke.pcm5 再 pair.pcm5。若在同一设备运行两路必须传同一非零起点并使用 --r1 核对。下方单路评分使用 --host-paced，仅按段和采样位置对齐。

```sh
rtk python3 -B tools/codex_assets/npu_pcm.py --data build/data-publish/kws-data-20260930 --dir build/npu-r5-pcm --ipu build/npu-r5-pcm/repeat.trace --host-paced build/npu-r5-pcm/paced.trace --dry-run
```

## 制品身份

| 文件 | SHA-256 |
|---|---|
| R4 1212 compact.img | 108f624c0d7ae9ab94eca2296aaeef1c17814f6f381f5b2775fce4de0d600d95 |
| PCM5 | b2d1888c43d3ed9591b7ed4d33da70e40f5daba9da7715c7f383e5a88636c87c |
| pcm_ipu | c18f429e2610d66345d07befcff46349f3952735a0bfdd5b63fb930c348d410d |
| pcm_early | 76e52bbf5b6ff39e83ad1d4e4412aeaade756f67e4f9a5cc0ad324b8cb1d3503 |
| R1 模型 | 63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4 |

原始快照和设备散列在 build/npu-r5-pcm/board.json。R1 模型、静态库和链接 R1 的可执行文件不进入研究包。
