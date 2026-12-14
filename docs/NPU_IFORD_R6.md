# PCR02 R6 有界 PCM 旁路与 IFORD 场景对照

**保留 R1，1212 继续隔离研究。** 两轮同板并发均与 [R5](NPU_IFORD_R5.md) 各自参考的全部词号和段内结束采样点一致。第二轮仍有超期。两个 IFORD 候选在播放干扰下漏检，2026 出现额外事件。未接入业务 reader、麦克风、回调或转发链路，未更改设备程序或发布。

## 入口和失效规则

- integration/iford/observer.c 提供单生产者、单消费者队列。默认关闭，生产者串行调用 enable、cut、send 和 finish。开启时最多缓存四帧，每帧至多 3072 字节。生产端不等待空槽，不持有 FrameView，不做推理。适配器 frame_observer.hpp 复用 PCR02 的序号、采集时间戳和单声道 16 kHz S16LE 校验。元数据解析开销未在设备上测量。
- 序号不连续、时间戳回退或间隔超出上帧期望时长的 0.5 至 1.5 倍、非法载荷、队满、切换和关闭都会使旧代失效。队满丢弃本帧，旧帧由消费者排空。显式 EOF 只在末尾补齐单个特征帧，解码只计有效帧。断流不补音。消费下一代前清空前端、CTC 和 IPU 历史。
- observer_replay.c 在独立进程中用线程定时投递，消费者独占模型通道。到期时间取共同单调时钟加累计样本时间。首包 400 点，随后 320 点，末包可截短。原始 FrameView 适配没有提供这个单调时间字段，实际接入还需要单独验证时间映射。事件只写诊断 trace，写前核代。保护版增加事件前业务存活与 160 ms 积压检查。未来异步业务分发需携带代号并在接收端复核。
- 主机使用实际 FramePool 对象和生成的 AudioFrameMeta 测试四槽溢出、帧复制、错误格式、时间跳变和关闭。C 测试在模拟推理期间插入序号跳变、关闭、超时，确认无跨段事件。两个测试程序使用 ASan/UBSan，预编译依赖未重新插桩。NPU Python 回归 28 项通过。

## 同钟结果

IFORD SSC029A-S01B，业务 PID 592，启动 4628608 ticks，程序散列见 capture.json。写入前已观察到早先 PID 3270 变化，重新预检后才开始。回放进程 nice 10。两轮各 26 段、57.04 秒、2852 包，比较 1426 个 R5 双帧块。每块从最后样本计划到达至处理完成计时，含调度与排队。CPU 按进程 CPU 时间除以音频时长折算单核，NPU 含投递线程。R1 预热在计时外。

| 轮次 | 路径 | P50 / P95 / P99 / 最大 ms | 超 40 ms | CPU | 峰值 RSS KiB |
|---|---|---|---:|---:|---:|
| pair | 1212 | 3.26 / 9.91 / 27.37 / 37.94 | 0 | 6.23% | 1820 |
| pair | R1 | 12.01 / 23.25 / 29.30 / 37.43 | 0 | 22.30% | 3268 |
| guard | 1212 | 7.70 / 18.37 / 28.60 / 45.88 | 3 | 6.32% | 1668 |
| guard | R1 | 13.88 / 22.33 / 31.07 / 74.05 | 2 | 22.29% | 3600 |

两轮队列峰值分别为 1 和 2，投递函数最大墙钟 4.63 和 4.26 ms。保护版超期块位于零起算的 (14,19280)、(15,5840)、(15,21840)，IPU 调用分别占 31.70、37.89、23.75 ms。另有半块 (15,22160) 延迟 44.61 ms，未计入双帧分母。R1 两个超期块在第 5 段连续出现。R5 并发时 NPU 和 R1 分别超期 16、102 块，业务程序散列不同。两轮 R6 也有波动，无法据此确认排队机制带来的因果改善。两轮 1212 原声和白噪声分别严格命中 6/6、6/6，R1 为 6/6、5/6，负例与拼接流均无事件。

## 场景结果

仅取已审核合成来源中开发集的 8 条，五种条件复用同一组来源。排除 12 条训练来源。反射组用 30、60、120 ms 三个延迟副本，直达和副本权重依次为 0.50、0.25、0.15、0.10，保留原长度，未做等响度对照。其他场景复用已校验的衍生清单。衍生标签沿用来源，未经重新听审。每组两词各 2 条正例和 4 条近音负例。表内依次为严格单次正确的你好小窝条数、小窝小窝条数、负例事件数。

| 场景 | 板端 1212 | 板端 2026 | 主机 R1 |
|---|---|---|---|
| 原声 | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 2 / 0 |
| 三次反射 | 1 / 2 / 0 | 1 / 2 / 0 | 2 / 1 / 0 |
| far_motor | 1 / 1 / 0 | 0 / 2 / 1 | 1 / 1 / 0 |
| rear_playback | 0 / 1 / 0 | 0 / 1 / 0 | 1 / 2 / 0 |
| mid_media_v2 | 0 / 2 / 0 | 0 / 2 / 0 | 2 / 2 / 0 |

2026 第 8 段先报词 1 再报词 2，严格计失败。第 20 段负例在 13520 点报词 2。两模型第 35 段都在 6160 点报词 2，缺少词边界标注，不能认定是有效提前。每个候选单独在板上回放 66.85 秒，1681 块均未超 40 ms。场景 R1 在主机离线计算。结果不能外推到真人、长时误唤醒率或现场双讲。下一步优先补独立播放干扰来源、词边界标注和同负载长测。

## 复核

依赖 R5 的参数头、链接目录、基线 trace 与研究环境。下列构建命令生成保护版。初版 observer 只用于 pair 和 scene，保护版用于 guard 和 second。16 个设备文件逐一与主机核对 SHA-256 后清理专用目录。设备采样中业务通道 0 和回放通道 1 共存，结束仅见业务通道，采样复位计数为 0，未验证业务音质。

```sh
rtk "$ARM_GCC" -std=c11 -O2 -Wall -Wextra -Werror -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard -isystem "$PROJECT"/release/include -isystem "$PROJECT"/release/include/ipu/iford  -Isrc -Iinclude -Ibuild/npu-r5-pcm/generated integration/iford/observer.c integration/iford/observer_replay.c src/frontend.c -lm -Lbuild/npu-r4-board/link-only -L"$PROJECT"/image/output/miservice/config/lib -Wl,-rpath-link,"$PROJECT"/image/output/miservice/config/lib -lmi_ipu -lmi_sys -Wl,--no-as-needed -lmi_common -lcam_fs_wrapper -lcam_os_wrapper -lpthread -ldl -lrt -o build/npu-r6-observer/observer-guard
rtk gcc -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -no-pie -Iintegration/iford -Isrc -Iinclude -Ibuild/npu-r5-pcm/generated tests/iford_observer_test.c integration/iford/observer.c src/frontend.c -lm -lpthread -o build/npu-r6-observer/sil && rtk build/npu-r6-observer/sil
rtk python3 -B -m unittest discover -s tests -p 'test_npu*.py'
rtk python3 -B tools/codex_assets/npu_observer.py --check --pair --dry-run
rtk python3 -B tools/codex_assets/npu_observer.py --check --guard --dry-run
rtk python3 -B tools/codex_assets/npu_observer.py --check --dry-run
rtk python3 -B tools/codex_assets/npu_observer.py --check --second --dry-run
```

在空目录可用 --dir 指定输出位置，不带 --check 生成场景 PCM5，追加 --pair 生成 R5 对照 PCM5。主机 R1 通过 R5 host_r1 的参数 `- scene.pcm5 scene-r1.trace 0 0` 生成场景参考。设备运行需单独核验业务 PID、程序及模型散列。原始 PCM、设备库和权重不在证据包内。
