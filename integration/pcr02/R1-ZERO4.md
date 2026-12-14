# 跳过全零的四项输入组

非商业离线研究。沿用[逐块耗时](R1-BLOCKS.md)的 A、B、C、Q、R 配置，MLA 保持关闭。PCR02_R1_ZERO4 默认关闭，要求 SDK、I16、NEON、BODY_F32、F32_LANES。只改事件路径，模型及前端摘要与 A 相同。没有修改在用业务。

## 算法与核对

每帧有四个 250→128 投影和一个 250→140 投影。加载器已检查权重有限，输入转换为 float 前仍检查范围。将前 248 项按原来的 NEON 通道分成 62 组，忽略符号位后四项全零才跳过。其余组按原顺序共用一个偏移表，最后两项照旧标量处理。该优化不适用于未校验的权重。测试覆盖正负零、交替整组、最后一个向量和标量余项。

Z 与 A 相比添加 `-DPCR02_R1_ZERO4=ON`。检查版 V 在 Z 上关 PROFILE 并打开 PCR02_R1_ZERO4_CHECK，逐行执行完整 NEON 累加，逐字节检查输出，失败退出。V 的时间不能用于性能比较。A0 和 Z0 分别为 A 和 Z 关闭 PROFILE 的构建。J 在 Z0 上另加 PCR02_R1_REUSE_BODY 和 PCR02_R1_INPLACE_FFT。构建时对 A0、Z0、J 的 Release CFLAGS 追加 -fstack-usage。

```sh
for exe in "$A" "$Z" "$Z" "$A"
do
  rtk proxy python3 -B tools/codex_assets/pcr02_r1_blocks.py --root build --reference "$C" --prior "$B" --profile "$exe" --qemu "$Q" --rootfs "$R"
done
rtk proxy python3 -B tools/codex_assets/pcr02_r1_blocks.py --root build --reference "$C" --zero4-check "$V" --development --qemu "$Q" --rootfs "$R"
rtk proxy python3 -B tools/codex_assets/pcr02_arm_replay.py --root build --host "$C" --arm "$J" --qemu-arm "$Q" --rootfs "$R" --cpu max
```

开发流 130 段无重置，7109 帧，每帧检查 652 行，共 4635068 行一致。五层按顺序跳过 82546、122372、146684、169691、27921 组，每层分母为 7109 × 62。按各层输出宽度折算，少算 282537776 个乘积，占这五层 24.38%，占所有主体仿射乘积 10.40%。这两个比例均不代表实际加速比。

## QEMU max 回放

重复链各轮 1728 个完整输入块，均与主机 C 的 16 次事件及交付位置一致。下表为 560 个双帧普通块的耗时，单位 ms。

| 顺序 | 主体平均墙钟 | 线程 CPU P50 | 线程 CPU P99 |
| --- | ---: | ---: | ---: |
| A | 9.02 | 14.21 | 16.36 |
| Z | 7.96 | 13.31 | 14.18 |
| Z | 8.11 | 13.37 | 16.72 |
| A | 9.75 | 14.81 | 19.04 |

另用 pcr02_r1_blocks.chain(Path("build")) 构造同一 2211840 字节 PCM，逐次以标准输入送入 QEMU max 下的回放程序，参数仅用 --delivery。用 compare 对照主机 C，读取 bytes 行中的 cpu_ns。Z0、A0、A0、Z0 顺序分别为 18.229、19.650、19.033、16.094 秒。Z0 两轮合计低 11.27%。四轮各 1728 块都无墙钟超限。未锁频，重复结果有波动，不能外推到板端、其他音频或长时实时性。

## 与栈优化组合

[栈复用](R1-STACK.md)原有回归写死原包和头文件。现在复用测试使用构建选定的包和固定摘要，两份状态都经当前加载器校验，再与独立编译的原始 dense step 比对 128 帧逐层输出、缓存和重置。派生包测试送入原包时返回 3，未放宽 SHA256 校验。

| ARM 静态指标 | A0 | Z0 | J |
| --- | ---: | ---: | ---: |
| r1_body_f32 栈帧 | 1696 | 1768 | 1768 |
| pcr02_step.part.0 栈帧 | 9432 | 9432 | 4488 |
| r1_mel_frame 和嵌套 FFT 栈帧 | 720 + 8264 | 720 + 8264 | 760 |
| text 字节 | 2080458 | 2080626 | 2080466 |

data 均为 428 字节，bss 均为 8024 字节。两个不同阶段的栈节省不能相加，静态栈帧无法代表线程高水位或设备 RSS。

- A0 SHA256 `12ce107b64d62fb555e6f4becb7c7a6e96eaaf8459cb4cccf53b6d27dfe9b30d`
- Z0 SHA256 `714a0d9cd88908660a0f61a51972f1d5844d0b91d46ffec074f5e7bf114dcf3f`
- J SHA256 `60ef4ef30b7feda28a24c1d880834bf2a116da65535cd4e160ad619ba3be3852`

J 对主机 C 的开发流逐条核对事件及交付位置，K1 为 31 次，K2 为 32 次。交付摘要 8101f9bab62e37d493aa70c47ba03b0ee6ca28a3ab157bec11d4d9519ca97b0b。J 通过 ARM 仿真 reuse、f32、repair、policy、partial 五项测试。主机开启两项栈优化、不启用 ARM 跳零，普通及 ASan/UBSan 构建各通过 13 项，另测原包 reuse 通过。Python PCR02 回归 180 项通过。尚无最新组合版的业务构建、设备测量或独立 QIVW 对照，保留默认关闭。
