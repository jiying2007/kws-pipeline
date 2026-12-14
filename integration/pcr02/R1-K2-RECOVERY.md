# K2 重复与跨段修复

仅限非商业研究。在 [C](R1-K2-CONTEXT.md) 上开启以下三个默认关闭的开关得到候选 R。保持同一模型和前端。原 48 种顺序恢复 5 次 K2，减少 1 次额外事件。开发录音中仍有误触发，保留 Z 业务研究基线。

## 原因与边界

沿用 C 的局部窗口。目标起点先向下对齐 1920 点，再保留前文 96000 点。目标后至多保留 32000 点，业务测试截到最后一个完整的 640 点块。帧号从零起算。

| 顺序与目标 | 回放证据 | 改动 |
|---|---|---|
| 30/46 | 前一 K2 末峰 205，下一组为 229、234、238、251、254。两个末峰相隔 49 帧，重复修复原需 50 帧 | PCR02_R1_K2_REPEAT_RAPID 允许两次可信“窝”和末峰竞争较弱的重复修复沿用精确 K2 的 30 帧下限，新起点须晚至少 10 帧 |
| 33/68 | 第 220 帧“窝”领先空白约 0.48，221 帧转强。224 和 226 帧有两个“小”，相对 220 间隔达到 6 帧 | PCR02_R1_K2_SPLIT_ONSET 仅在弱起点随后转强且额外音节为“小”时允许 6 帧 |
| 44/37 | 204 帧“窝”仅领先非指令类别约 0.99，219 帧为候选“小”。原先在 222 帧跨段触发 | PCR02_R1_K2_ALT_CONTEXT 将 12 帧间隔检查扩展到第二个“小”为备选类别的修复。保留后缀，改为 219 至 231 帧触发 |

第 33 组另一次 K2 在 243 至 265 帧，恢复目标后仍保留。未把这次额外事件算作消除。三项同时测试，未对各项独立归因总体收益。

## 回放结果

| 试验 | C | R |
|---|---:|---:|
| 48 种顺序 K1 | 1452/1680 | 1452/1680 |
| 48 种顺序 K2 | 1458/1680 | 1463/1680 |
| 48 种顺序额外事件 | 75 | 74 |
| 连续 K2 后段命中 | 1068/1225 | 1081/1225 |
| 连续 K2 两段均命中 | 991/1225 | 1004/1225 |
| K2 后接 K1 的后段命中 | 1104/1225 | 1104/1225 |
| K2 后接负例的额外事件 | 7/2100 | 7/2100 |

- 新增匹配在 18/57、19/11、30/46、33/68、44/37，无原匹配丢失。414 个独立输入的词号和回调位置相同。4550 组两段拼接仅 13 组变化，集中在 5 个不同后段，双 K2 拼接仍有一次额外事件。
- 60 条开发负例的全部 3600 种有序连接，默认、种子 61 和 6301 各有 9、6、7 次额外事件。每种均命中两个正控制，C 与 R 的事件摘要一致。此项与真人近音长流的音频来源不同。
- 7006 条真人近音负例拼接约 2.807 小时，两个版本均零事件。混合流各词均为 33/35，首末峰和回调一致。R 在两条主机流的完整块 CPU 超期为零，负例与混合流的 RSS 采样为 3468 和 3540 KiB。不可外推实板性能或自然环境误唤醒率。
- ARM 模拟与主机在 14 个输入的整块及分片回放一致。将 ARM SDK 安装到独立前缀，用 [Z 隔离副本](R1-ZERO-NATIVE.md) 的静态业务库及 stage-r1-clean 按 r1_arm_adapter.mk 重链测试驱动。8 个窗口共 27 次回调，核对音频送入量、事件数、两词槽位和回调块。C 命中 3 个目标，R 命中 8 个。未重建完整业务主程序，未启动设备业务或独立 QIVW，跨仓结果 NEEDS_REVIEW。
- 主机开关开启及关闭各 13 项 CTest 通过，关闭的回放程序与 C 摘要一致。Python PCR02 回归 351 项通过。

## 复现

主机保留 TRACE。沿用 C 配置追加 `-DPCR02_R1_K2_REPEAT_RAPID=ON -DPCR02_R1_K2_SPLIT_ONSET=ON -DPCR02_R1_K2_ALT_CONTEXT=ON`。第一条另加 --next-orders 和 --ffmpeg /usr/bin/ffmpeg 分别复测后 24 种顺序及单段。最后一条另加 --pair-seed 61 或 --pair-seed 6301。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_weak_repeat.py --root build --baseline "$C" --candidate "$R"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_weak_repeat.py --root build --baseline "$C" --candidate "$R" --adapter "$DRIVER" --qemu-arm "$QEMU" --rootfs "$ROOTFS" --arm-lib "$LIB"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_rapid.py --root build --baseline "$C" --candidate "$R"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$C" --candidate "$R" --feed-only --reviews
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$C" --replay "$R" --negative-pairs
```

| 程序 | SHA256 |
|---|---|
| 主机 R | `a112908873c61d30f2cd699f6ae35d07dda6e45d8ad61a36a61c57e1cf1bc0a6` |
| ARM R | `557524ac230e8e6a797ff0b68a0ff13cbeb2a055d8dd510a3fd10bd1ed6748fc` |
| ARM 业务测试驱动 | `9e336d6898724e7c981642382f10fd6264d3454cbcca48d079a0d1260b54bd9b` |
