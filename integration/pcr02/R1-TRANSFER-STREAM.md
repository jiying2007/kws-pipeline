# 双词连续流与同相位单段对照

沿用[候选 N](R1-CONSTRAINED.md)，仅非商业独立研究。主机 N 程序 SHA256 `4a12f3c53fb0287f29db8a17e93b08cca9c16dc1777ede6002c1808184670488`。不更改设备或运行中业务。

## 主机长流

按[上一轮长流方法](R1-RESTORED.md)重新运行 R、N。两侧均按 640 点送入，不额外刷新尾部。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$R" --candidate "$N" --feed-only --reviews
```

| N 输入 | 样本点 | 事件 | CPU 秒 | RSS KiB 首/低/高/末 | 采样次数 |
|---|---:|---:|---:|---|---:|
| 15 人 7006 段真人负样本拼接 | 161688053 | 0 | 90.49 | 3532/3532/3532/3532 | 90 |
| 同组插入 70 个合成目标词 | 163547898 | 66 | 91.75 | 3588/3588/3588/3588 | 91 |

完整块 CPU 超时均为零。混合流 K1、K2 各命中 33/35，无额外回调，漏检索引 12、25、43、68。机器复核接受的子集分别为 13/13、26/27。与 R 比较，第 29 次回调为 K1，N 在 70122880 点送达，比 R 早 640 点。混合流的事件和边界摘要均不同，严格一致性检查退出码 1。不能据此估算实板开销或自然环境误唤醒率。

## 定向对照

上述长流不含 transfer 两条新漏检的房间版本。为此另取 P 与 N 存在分歧的 5 个 K1 正例和 T 曾新增触发的 3 个近音，复用 35 条 K2 合成源。每条流连续输入五组 K2、近音、K1。共七条直接拼接流，另生成七条仅在每个 K1 前补 0 至 479 点零使起点为 480 整倍数的流。每次补零也会影响后续输入位置。此为压力测试，包含拟合样本与重复录音。

令 TRANSFER 为 transferRooms162，DIRECT 和 ALIGNED 使用新路径。生成的 manifest.jsonl 和 plan.jsonl 可供独立厂商实例对照，未取得厂商结果。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --output "$DIRECT"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --output "$ALIGNED" --aligned
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --replay "$N" --variant N
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --replay "$N" --variant N --aligned
```

将程序与 variant 成对替换为 R、P 可复测基线。两组计划 SHA256 依次为 `b7c745a4c52183fa8f1eb5976456d5ca3c8c735abd4ae8840101fd9871fbf303` 和 `22c14310447515ae22b51bde93efbc19dd410674a838ef8b9bdef93d7d5feafd`。按 field_pair.match_stream 分配回调，列中每个词各有 35 次机会。

| 输入 | 程序 | K1 | K2 | 窗外回调 |
|---|---|---:|---:|---:|
| 直接 | R | 22 | 31 | 15 |
| 直接 | P | 21 | 31 | 10 |
| 直接 | N | 22 | 31 | 10 |
| 对齐 | R | 28 | 33 | 10 |
| 对齐 | P | 14 | 33 | 7 |
| 对齐 | N | 21 | 33 | 7 |

N 的两个退化正例 d3113c1dd72e、e988b4a037ac 在直接拼接时分别命中 6/7、7/7，对齐后均为 0/7。另三个正例对齐后均为 7/7。近音 89e8a098491a 在两组各触发 4 次。

将 K1 和近音区间单独取出，前补原起点对 1920 取模的零，保留 480 点帧移和 640 点回调块的相位。近音区间含对齐时的补零。N 的 70 个 K1 窗口和 70 个近音窗口在连续与单段中的触发与否分别完全一致。17 次额外 K1 的首末峰均落在近音区间。该样本中无需前序语音也能复现这些错误，不足以排除其他输入的状态影响。保留 R、P，优先评估跨相位声学特征的稳定性。

ARM QEMU max 复用 driver163，按清单分别送入完整流，核对转发字节数、词号、槽位与回调块。直接拼接 63 次和对齐 61 次回调均与主机一致。Python PCR02 测试通过 402 项、跳过 4 项。设备 ADB 拒绝连接，未实板运行，仍缺真人双词、独立 QIVW 对照、商用授权及产品验收。
