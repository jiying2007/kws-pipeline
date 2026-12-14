# 短时重复检测的滑动比较

仅供独立非商业研究。沿用 [PARTIAL](R1-PARTIAL.md) 主机 C 和 [ZERO4](R1-ZERO4.md) ARM J。两个实验构建只加 PCR02_R1_ROLL_SIGNS=ON。默认关闭，要求 PARTIAL。未修改模型、词表和相关性阈值。

## 开销与一致性

K2 候选的延迟扫描从 120 到 350 ms。每个延迟原来需计算间隔 8 ms 的 15 个大小关系。从 128 ms 开始，将同余的前一组右移一位，再补一个最旧的比较结果。每个 back 单独初始化八项历史。历史不足时进入原来的整数毫秒路径，此后更长延迟也不再使用滑动结果。完整一次扫描的参考比较从 3465 次变为 343 次，不含近期符号计算、相关性验证和提前退出。

- 测试在随机环形历史的全部 128 个对齐位置、231 种延迟上逐位对照直接算法，共 29568 项。原有整数、分数延迟和复位测试保留。
- 主机普通、关闭、ASan/UBSan 各 13 项通过，ARM QEMU max 的 r1_partial_test 通过。不启用 PARTIAL 时配置拒绝启用新开关。关闭时主机回放摘要恢复至原基线。
- 主机 4350 次开发回放和 900 次数字尾段重复回放的事件与首末峰一致。重复组两版仍有 189 次触发，不能将全部计为误唤醒。

## 计时与体积

用 r1_partial_test --bench 对固定随机输入运行每批 128 次检测。按基线、实验、实验、基线、实验、基线、基线、实验依次运行，取每个进程两行 filtered=1 的 mean_ns，每版共八个均值。下表取八个均值的中位数。

| 平台 | 原版 µs | 实验 µs | 降幅 |
| --- | ---: | ---: | ---: |
| 主机 | 86.931 | 49.848 | 42.7% |
| ARM 模拟 | 426.984 | 328.938 | 23.0% |

ARM size 的 text 从 2080466 增至 2080586 字节，data 和 bss 保持 428 和 8024 字节。Release 追加 -fstack-usage 后回放摘要相同，pcr02_partial 静态栈帧从 208 增至 224 字节。没有增加持久流状态。

用 pcr02_r1_blocks.chain 构造 2211840 字节输入，SHA256 为 `db08b6e0afcf77f0b26df1598758288b528bab9beca28dcf260bd424cfe4b579`。按 ZERO4 的 --delivery 和 pcr02_arm_replay.compare 方法，主机和 ARM 两版的 16 次 K2 事件字节与交付位置一致。每轮 1728 个完整块均无墙钟超时。ARM 模拟基线、实验、实验、基线依次消耗 18.702、18.498、18.500、18.297 CPU 秒，均值差不足 0.01%。主机单轮为 0.630 和 0.653 秒。检测只在部分候选上执行，整段回放未观察到稳定收益。未锁频，未以模拟耗时外推板端。

## 复现

B 和 H 分别为主机基线和实验回放，ARM 使用 AArch32 工具链及匹配 rootfs。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$B" --candidate "$H" --folded
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$B" --candidate "$H" --folded --repeat-tail
rtk proxy "$HOST_DIR/r1_partial_test" --bench
rtk proxy "$Q" -cpu max -L "$ROOTFS" "$ARM_DIR/r1_partial_test" --bench
```

- 主机实验 SHA256 为 `43285687dc1dd2a2e38be0e637551d0b8736b224cd4a5a0842f4e011bfa0d78e`
- ARM 实验 SHA256 为 `961af29e9e75bf0728e813613573f5d5a18d8cbc492e4c1bf6675ef79f1b6056`

## 独立设备观察

通过既有 ADB 文件传输只读获取 uptime、loadavg、meminfo 和 stat，没有启动板端 shell 或回放。两个运行时长读数相差 123.66 秒，MemAvailable 从 53244 到 53232 KiB，一分钟负载从 21.93 到 22.19。单独两次 stat 的 CPU 前八项增量中，扣除 idle 和 iowait 后占 31.4%。负载均值和 CPU 时间占比含义不同。读数针对在用系统，不能归因于 KWS，也没有证据表明此前的 shell 回收问题已解决。
