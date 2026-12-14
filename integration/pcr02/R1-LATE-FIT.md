# 完整房间增强与匹配负例约束训练

本轮候选不替换[研究基线 D](R1-FIRST-WU.md)。只供非商业研究。未访问设备或运行 QIVW。

## 方法

沿用[多场景分类头](R1-FOLD.md)的 19 条自动接受的合成训练原音，冻结主干。重建 76 个训练输入后，基线残差摘要与原值相同。每条再加入三个完整房间的渲染，4 m、−90°、RT60 参数 0.7 秒，电机噪声 5 dB。种子 912201 至 912203 各有 19 个反射，其中延迟至少 50 ms 的分别有 19、18、17 个。保留全部反射，不使用测试时分离的分量。

在 133 个输入上拟合“小”和“窝”两行及偏置，保留原始录音的教师约束。另用“窝小窝”和“你好你好”的原音、补静音及相同三房间共 50 个输入、4773 帧，按[负例约束](R1-NEGATIVE-GUARD.md)限制相对基线的分数移动。训练负例分数变化的均方根从 0.2711 降至 0.0889，此量不代表触发率。合入后的 INT8 包与基线等长，无新运行时分支。

两次独立拟合报告与模型逐字节一致。单线程 PyTorch 2.4.1+cpu。训练与下述双词房间评估按原音隔离，合成音色可能重叠，使用过的开发素材不能视为盲测。

| 对象 | SHA256 |
|---|---|
| 95 条训练渲染集合 | ced5b2296eb27fc7b10b63ae547f4710b71a89971648d6b1e64b967e9bd2d5b7 |
| 约束后残差 | cc0b776aa888a55e1722159ed564de5d80c66e86cc04edf38801b7b68a903621 |
| 派生 FP32 | d9e3ebf20022575b67e4ce8d3e85b55ade7b2215eef6858e61f5c671840984e9 |
| 模型包 1960140 字节 | bdb62446dfa948874438d688f702b7e00005148dd1688ba5bda7962712865603 |
| 主机 TRACE | 1b7b19afebaa3ec1edf3b92753593e7d28babb248da73bc544d6ecd8c32240dc |
| ARM TRACE | e00a8deb024f0f8e60f7b89fd5dfefb629769a54e2e94c4d422d6aa445999029 |

## 验证

- 9337 条 HI-MIA-CW 开发近音连续流 3.838 小时，候选零触发，主机 CPU 累计 126.17 秒，匿名内存采样 172 KiB。两条混合流均无额外事件，干净 K1、K2 为 75、72 /75，远场为 60、43 /75。两版三条流的 PCM 与漏检索引均一致，混合流事件和边界摘要有变，不能声称时序完全相同。
- 62 条扩展原音按两种场景种子和六个偏移复核。自动接受组 K1 两种模式均保持 66/84。K2 独立复位 32 → 31 /144，新增 1、损失 2。分批连续 32 → 29 /144，损失 3。接受组负例均为 0/96，拼接与裁剪均为 0/1200。自动拒绝组不计入收益。
- ARM 仿真与主机同一候选串联 130 条开发音频，63 个事件及回调位置一致。两版 ARM 的 text、data、bss 均为 2084322、432、8024 字节。未验证设备 CPU、内存及业务运行。

### 六个新房间

种子 922201 至 922206，每条原音每个房间分别使用 0、5、10、15、20、25 ms 偏移，另加一轮 1 至 6 个采样点的偏移（按房间顺序）。只取自动接受组，共 41 条、2952 个配对窗口。正例要求恰有一个正确词号，负例统计有触发的窗口。渲染摘要为 `fd0d2d9f0f8d0c8a13540853815f917e92031f333666f069c0616b39233b1094`。

| 组 | 原场景来源 D → 候选 | 扩展来源 D → 候选 |
|---|---:|---:|
| K1 | 121 → 121 /144 | 384 → 384 /504 |
| K2 | 261 → 260 /288 | 386 → 373 /864 |
| 负例 | 0 → 0 /576 | 20 → 20 /576 |

K2 合计 647 → 633 /1152，损失 14 次，无新增。负例 20 个触发窗口及其边界均未变。暂不采用此参数。此次训练同时改变了样本和约束，尚不能把退化归因于其中一项。下一步应在同一评测上拆分约束前后的效果，并分别核对两行参数的贡献。

## 复现

按 R1-FOLD 准备 PROBE 和私有输出目录 PRIVATE。D 为基线主机程序。沿用 D 的主机和 ARM 构建参数，指定 `-DPCR02_R1_LATE_FIT=ON -DPCR02_R1_VARIED_MODEL:FILEPATH="$PRIVATE/late.r1hq8"` 并使用独立构建目录。C、A 指向新主机和 ARM 回放程序。Q、R 沿用 R1-ARM-EMU。三个新增或扩展的工具均可在非仓库目录用绝对路径执行 --help 和 --dry-run。

```sh
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_late_fit --root build --probe "$PROBE" --output "$PRIVATE/late.r1hq8"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_k2_rooms --root build --baseline "$D" --candidate "$C" --late-fit
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$D" --study "$C" --late-fit
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_longpair --root build --replay "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_arm_replay --root build --host "$C" --arm "$A" --qemu-arm "$Q" --rootfs "$R" --cpu max
```

开关关闭并使用原 varied 包时，主机回放 SHA256 与 D 相同。开启新开关却传入原 varied 包时，配置因模型 SHA256 不匹配而拒绝。主机两种配置各通过 13 项 CTest，PCR02 Python 测试 267 项通过。
