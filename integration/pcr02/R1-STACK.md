# R1 原地 FFT 与 FSMN 栈优化

非商业独立研究。以 [noon69](R1-WU-MAX.md) 为基线，关闭 NOISE_FLOOR，保留 40 ms 输入、模型、解码和业务订阅协议。没有修改设备、原业务仓或发行包。跨仓结论仍需复核。

## 两个独立选项

- PCR02_R1_INPLACE_FFT 依赖 MEL。直接使用每个流独有的实部与虚部数组，每帧先清零虚部，仅对实部执行位反转置换。保留蝶形顺序、双精度、hypot 和功率计算。省去两组 512 点双精度栈数组及其往返复制。
- PCR02_R1_REUSE_BODY 依赖 I16。在固定摘要的网络源码中复用临时向量。首层读完 400 维输入后，前 250 个元素存放隐层，随后 128 个存放投影。140 维首层输出在记忆层循环中已无读取，借前 128 个元素保存记忆层输出。最后一层再写 140 维输出。跨帧缓存、权重、输入与外部输出均独立。两个开关默认关闭，缺失对应依赖时配置均被拒绝。

## 复现与实测

沿用 [Mel 构建与逐帧核对](R1-MEL.md)，在 noon69 的主机和 ARM Release 参数中分别追加 -fstack-usage 到 CMAKE_C_FLAGS。另建两个选项同时开启的版本，主机另外建立 AUDIT 版以及 ASan、UBSan 联合检查版。下列 D 为各构建目录的父目录，Q 与 ROOTFS 见 [ARM 模拟](R1-ARM-EMU.md)。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_online.py --root build --base "$D/h73off/pcr02_replay" --online "$D/h73reuse/pcr02_replay" --audit "$D/h73reuseaudit/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_arm_replay.py --root build --host "$D/h73off/pcr02_replay" --arm "$D/a73reuse/pcr02_replay" --qemu-arm "$Q" --rootfs "$ROOTFS" --cpu cortex-a15
```

取 r1/CMakeFiles/fsmn_sdk_static.dir/__/ 下 pcr02_mel.c.su 与 pcr02_network.c.su 中的静态栈帧。原版 FFT 由 r1_mel_frame 调用，候选内联 FFT。下表单位为字节。

| 区域 | 主机基线 | 主机候选 | ARM 基线 | ARM 候选 |
|---|---:|---:|---:|---:|
| r1_mel_frame 与嵌套 FFT | 736 + 8272 | 752 | 720 + 8264 | 760 |
| pcr02_step.part.0 | 9488 | 4544 | 9424 | 4472 |
| r1_body_f32 | 1680 | 1680 | 1696 | 1696 |

前端和网络分时执行，不能累加两处节省。未计全部调用链、库函数、线程调度或中断。不能据此缩减线程栈配置或推断 RSS。ARM 回放 GNU size 的 text 减少 216 字节，data 和 bss 保持 428 和 8024 字节。

两轮主机交替运行，候选与基线进程 CPU 时间中位数之比为 0.99394、0.96742。没有独占核心或锁频，不能外推实机加速。按 [40 ms 采集模型](R1-PACED.md)，同步回调所在输入块末端距模型依赖终点 5、15、25、35 ms 分别有 19、12、14、17 个事件。主机基线、候选和ASan/UBSan 版的词号、首末依赖点与回调样本位置逐项一致。分块等待未变，无法据此计算真实词尾至业务响应的墙钟时延。

## 验证范围

- 仅开原地 FFT 时，主机与 ARM 模拟各用 6825384 字节开发流对照稠密前端 21327 帧，逐帧比较输出、跟踪值和两个工作数组，每帧先向虚部写入非零数据。另有 1001 帧合成自检。
- 双开时，r1_reuse_test 单独编译固定原始核心，逐帧核对 128 组确定性输入的 7601 个跟踪值、2601 个输出及 5632 个缓存值，中途复位。该项验证稠密路径。事件路径另由分类头审计核对 7109 帧。主机普通、审计、ASan 与 UBSan 联合版各 12/12，ARM 模拟 11/11，Python 139/139。
- 130 段开发音频拼接，ARM 候选对主机基线的事件顺序和回调位置相同，两个词各 31 次。用 sdk73 私有安装副本按[采集隔离实验](R1-DISPATCH.md)重链 source70 ARM 测试驱动。四组输入均逐字节转发 202240 字节，零强制回收，两个词均命中。两次模拟切换未放过延迟采集帧。未重建完整应用，未测真人、独立 QIVW 或板端资源。

关闭新开关后主机与 ARM 回放哈希分别与 noon69 相同。本轮候选 SHA-256 如下。

- 主机回放 337ec7276dc6854fb01de2cb3d8dc49d66437c161848e67e49c9ab66cef6a4c8
- ARM 回放 5f6afc55a71da50745d857e7790f5a36006e08f23469788959f82482930220d0
- ARM 隔离驱动 a69396fd713b27d581039cf94891f1f30d90b6682656c99571c18fdd6ed2eb26
