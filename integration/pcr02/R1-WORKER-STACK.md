# 唤醒工作线程栈写入范围

非商业独立研究。用 [source70](R1-NOON-BUILD.md) 私有快照的 native_wakeup.inc 生成单独测试文件，仅替换工作线程的启动与回收方式。保留帧队列、暂停、音频转发、模型调用和事件分发。没有更改在用程序、线程栈配置或原业务源码。使用测试回调，未接网络或设备，跨仓结论仍需复核。

## 测量方法

Linux 上分配 512 KiB 匿名映射，两端各留一页不可访问区域。设置线程栈前填充 0xa5，重启后改用 0x5a。线程退出且成功 join 后，从低地址向上找第一个内容变化的字节，报告该地址至栈顶的距离。另核对线程入口局部变量地址在映射的上半区。针对向低地址增长的栈。写入范围包含线程运行库及 TLS 等影响，未写入的保留空间和与填充值相同的写入可能漏计。不能据此设定安全栈大小或估算 RSS。

第一版私有匿名映射自检失败。主机跟踪到退出时 MADV_DONTNEED 释放 499712 字节，破坏了填充值。改用无文件的 MAP_SHARED 匿名映射后重新测量，不向其他进程传递映射。校准程序分别执行空函数和写满 65536 字节局部数组的函数两轮。主机空函数 5928、4448 字节，深调用均为 69952 字节。ARM 用户态模拟空函数 5208、4820 字节，深调用均为 70320 字节。

## 回放

按 [Host 驱动](R1-NATIVE-HOST.md) 开启 PCR02_NATIVE_HOST 和 PCR02_WORKER_STACK，关闭 PCR02_INPUT_TOKEN 和 PCR02_R1_TRACE。基线使用 noon69，复用版增加 [INPLACE_FFT 和 REUSE_BODY](R1-STACK.md)。第三组只在复用版测试文件中再开启 PCR02_FIXED_HIT，用两个固定字符串代替 snprintf，严格检查词号、槽位、词串及 -1 分值，不适用于带分数引擎。ARM 采用 [模拟驱动命令](R1-ARM-EMU.md)，分别链接原版和复用版 SDK，make 追加 WORKER_STACK=1，第三组另加 FIXED_HIT=1。ARM 校准单独用同工具链编译 worker_stack_test.cpp，使用 -std=c++17 -O2 -pthread 及相同 Cortex-A32 选项。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$BASE/pcr02_replay" --native "$HOST/pcr02_native_host" --worker-stack
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$BASE/pcr02_replay" --native "$ARM/adapter" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib" --worker-stack
```

BASE 使用主机 noon69。工具逐块等待转发完成，核对原始 PCM、词序、回调块和消息。禁用组使用前 20 条开发录音，静音组使用同长度零值，每组 1118720 字节，均无事件。重启组重复前 20 条，完整停启工作线程，两段各 10 次。连续组拼接 130 段共 6825384 字节，62 次事件，PCM 摘要 e239817c18d0b217974bce70bbf5d3357698b91257e26cf8545bf4746604b842。各场景单独启动测试进程。下表为字节数。

| 测试驱动 | 禁用 | 静音 | 重启前、后 | 连续 | 驱动 SHA-256 |
|---|---:|---:|---:|---:|---|
| 主机基线 | 9960 | 20624 | 20624、20624 | 20624 | 2a9103743b2571d2637fc99ee144ced07c679db5d2adc4ee089af8e3661e6c29 |
| 主机复用 | 9960 | 15680 | 15680、15680 | 15680 | b625463162dc1f6396f64a202f43803015ed880571f5f849bbfffff2bab293c8 |
| 主机复用与固定消息 | 9960 | 15680 | 15680、15680 | 15680 | 2aa6c4065412fbd4bec6f99fe38737208f609d8f41f8c4f41d6d9887acecfab1 |
| ARM 基线 | 16724 | 20220 | 20220、20220 | 20220 | b0ece11c9732b9874334e3beb8e8e2f758560683baf92b00f4f69a764ffb5a18 |
| ARM 复用 | 16724 | 16668 | 16668、15268 | 16668 | 6d43ccc3c8566afa469fea580faf69cefa216009cd282c093abeb39841c78913 |
| ARM 复用与固定消息 | 16724 | 16668 | 16668、15268 | 16668 | cbded8027329be0129eecd57d5af306c282a12151e5d0fb8348fdbd85d791c67 |

关闭 TRACE 后，复用方案的连续组主机减少 4944 字节，ARM 模拟减少 3552 字节。ARM 禁用组比复用版连续组多 56 字节，两次启动也有差异，不能将整条线程的观测值全部归因于网络计算。主机额外开启 TRACE 后三组连续回放均为 21304 字节，诊断输出掩盖了推理栈差异。固定回调消息没有额外改善。ARM 三版另取前 20 条回放，10 个事件输出逐字节一致。保留原格式化方式。

主机结构测试基线 17/17，两版候选各 18/18，Python PCR02 回归 140/140。测量选项默认关闭。未获得板端线程栈峰值、CPU、实机真人录音或独立 QIVW 对照。
