# K1 末音恢复与近音阈值对照

仅限非商业研究，保留 R 基线和现行业务。沿用[投影候选 P](R1-PROJECTED.md)。T 在 P 的四个约束之外，依次恢复三个房间正例在 R 的 K1 末峰处的“窝”分类分数。每次沿此前约束的正交补修正，最后舍入到 FP32。J 与 T 使用同一行，只打开 PCR02_R1_WU_MARGIN，联合近音判定阈值由 1 提到 1.5。两者的事件标识相同，复测要同时记录程序摘要。

## 复现

变量定义和隔离构建方式沿用 P。PROJECTION 是上轮生成的 projection 房间组，T_ROW 和 TRANSFER 使用新路径。T 和 J 分别指向独立的主机回放程序。构建时将 PCR02_R1_PROTECTED_WO 指向 T_ROW。权重和音频保留在私有工作区。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_projected.py --root build --fresh "$FRESH" --eighth "$E_ROW" --study "$STUDY" --restore-from "$PROJECTION" --output "$T_ROW"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_projected.py --root build --fresh "$FRESH" --eighth "$E_ROW" --study "$STUDY" --restore-from "$PROJECTION" --verify-replay "$T"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --subset transfer --feed-only --output "$TRANSFER"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_onset_pair.py --root build --baseline "$R" --candidate "$T" --fine --restored
rtk proxy python3 -B tools/codex_assets/pcr02_r1_margin.py --root build --baseline "$R" --candidate "$T" --ffmpeg /usr/bin/ffmpeg --restored
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$R" --candidate "$T" --feed-only --reviews
```

- 行 SHA256 `70b268c3d0ac02585e2d97957e546df7fb18d7d58eb899ca0ef6de3309b97225`，事件标识 `016b7bca32fe2ca1da07250da67f06b25ea9887f73870435305f0da2c0b6abf6`。T 的 399 个主机回放核验通过。
- transfer 计划 SHA256 `292145b2c9a3db209539bad5a84b46e815058da9a42221b0beacfb0a28681593`。24 个新房间种子复用七条合成源音频，不能衡量新说话人的表现。fresh 和 projection 都参与拟合。按 P 的方法逐窗回放。

每格为正例命中数和近音触发数，按窗口计。

| 条件 | 正例 / 近音 | R | P | T |
|---|---|---|---|---|
| fresh | 720 / 288 | 611 / 30 | 611 / 27 | 611 / 27 |
| depth | 360 / 144 | 316 / 15 | 317 / 15 | 317 / 15 |
| projection | 720 / 288 | 642 / 35 | 639 / 32 | 642 / 31 |
| transfer | 1440 / 576 | 1207 / 58 | 1205 / 52 | 1205 / 55 |

T 恢复了 projection 的三个拟合正例。但在 transfer 中，T 和 P 同样丢掉 R 命中的 6c1b98c37a48、bfffcce3a7a1、df51e170e2a0，增加 e988b4a037ac。相对 P，T 还多触发 6dd0a360c019、89e8a098491a、de87abc0a4f4。保留 P 和 R 对照，暂不提升 T。

## 定向反例

T 与 R 的 8640 个配对窗口中，近音 113 从 6 次触发降为 0，117 从 0 增为 2。61 多命中 70 次，43、72 分别少 7 和 2 次，这三条均未通过机器复核。通过复核的慢速 73 仍然 960 个窗口全漏。

117 是“你好小吴”。前补 145 和 9745 点是同一录音的同一相位，T 在 26240 和 35840 点回调 K1。145 点时 R 的“窝”减“午”约 0.721，“窝”减“屋”约 0.475。P 增加约 0.237，T 增加约 0.294，使较大的分差约为 1.015，越过联合判定阈值。J 在 113、117 各前补 0 至 479 和 9600 至 10079 点，末尾补 8000 点，1920 窗口均无触发。

对 J 重跑上述 margin 命令，将候选替换为 J。1596 个变速配对的变化清单与 T 相同。相对 R 增加 10 次 K1 命中，41 次回调提前 640 点，近音仍触发 9 次。

## 连续流与业务验证

T 主机拼接 15 名说话人的 7006 段负样本，约 2.81 小时零事件。混合流约 2.84 小时，两词各命中 33 次，无额外事件，漏掉索引 12、25、43、68。相对 R 有两次 K1 回调提前 640 点，事件和边界摘要变化，严格一致性检查返回 1。两条流分别耗用 142.35 和 145.02 秒 CPU，完整块 CPU 超时均为 0。144 和 146 次 RSS 采样汇总分别为 3508 和 3520 KiB。以上为主机结果，不能外推板端性能或自然环境误唤醒率。

T 和 J 主机 CTest 各 13 项通过。回放程序 SHA256 如下。

| 候选 | 主机 | ARM |
|---|---|---|
| T | `9f4bddddac9ad0b12baa9b53dfb2ad3d8b281301b3149923d4c5b83f2943b99e` | `6c588f42a028660d5c8c8cd5fa74c3b29561537e547cc397500b15dfd95af803` |
| J | `418a4724f3f9be70cb99e2d78b7aa9b9ee0a0cd5d14388459fa61b96ec3702c0` | `d8c55b2d682ecff03370694f388ce549f1a9caa8f66bf68f74164b8adf90a893` |

复用 source158nt 业务对象重链 T，三个未剥离 ARM 程序通过链接审计。未全量重编业务。

| 程序 | Build ID | SHA256 |
|---|---|---|
| prog_pcr02 | `3a0d4f68e7d64e6ce5ab1cfdb680d804e78dbaf9` | `744eff7ea30b4a9802f60399c0363f1014e41cc426922b87a6dcf0fc4daed898` |
| prog_product_test | `34f20ccf66670a87bc1dcfb2606d802ed39a25e8` | `3fb0302eb4bed2e865a85ea114a26b4919585d207fecccca3cd4d2b3b4fa95c8` |
| prog_tool | `01c48e21e6bd006917154d897eb69afce03d3923` | `f71cf40eeffac3226c2b20cdf8ba9cf65afa95d40ddab75ec26e2bfd1ed8bcc1` |

ARM QEMU max 业务驱动与主机逐窗核对词号和回调块。98 个未补尾近音窗口中 T 有两次触发，J 为零。projection 的三个正例和三个近音对照均为正例命中、近音未触发。transfer 的 11 个差异窗口在 J 上与 T 触发情况一致，三次新增近音触发仍存在。J 未做全量连续流与房间回归。

设备 ADB 列表为空，指定设备拒绝连接。未启动完整业务或厂商会话，未部署。仍需稳定实板独立回放、真人双词、自然环境长录、独立 QIVW 参考及商用授权和产品验收。
