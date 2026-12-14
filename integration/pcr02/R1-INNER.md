# 远场 K2 的首个“窝”被其他类盖过

非商业独立研究。保留[16 帧主机候选](R1-JOINS.md)为对照，新增默认关闭的 PCR02_R1_K2_INNER。远场连续流的小窝小窝从 19/75 到 21/75，两次恢复均来自同一合成源。交叉房间未见增益，不启用为默认。未访问设备、运行厂商引擎或发布制品。

## 判定与反例

[场景清单](R1-SCENES.md)索引 0 在起始静音 600 ms 时依次出现“小、点、小、窝”。首个“窝”落后“点”约 1.88 分，领先空白约 10.45 分。两组内部间隔均为 8 帧。索引 6 则有缺失第二个“小”的情况。只处理前一种，分差是网络原始输出差值，不是概率。

- 沿用 K2_AMBIGUOUS、COMPETITOR 和既有冷却。最后四个峰要求第一和第三峰为“小”，最后为“窝”且领先最强非关键词类严格超过 4。第二峰第一名为四个关键词字以外的非空白类。“窝”必须是保留字中的最高次选，落后胜者不超过 2 且领先空白至少 2。只检查保留字与最大竞争类，未计算全部类别的第二名。
- 两个“小”到各自后续峰的间隔都在 4 至 10 帧内，两段相差至多 2 帧。初版中间间隔沿用 20 帧。按 30 ms 每帧计算，不增加等待帧。
- 初版在人工拼接压力组新增 7 次触发，第二峰均为“屋”。修订版不允许用“窝”替换“午、吴、屋”，中间间隔至多 12 帧。两项同时修改，不单独归因。无专门匹配“点”的判断。

## 复现

沿用 [R1-JOINS](R1-JOINS.md) 两份 16 帧构建，仅 INNER 增加 `-DPCR02_R1_K2_INNER=ON`。MID 和 INNER 指向对应主机 pcr02_replay。每次片段回放前补 600 至 629 ms，尾补 250 ms。配对检查模型、词包、输入和事件首末依赖位置。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$MID" --candidate "$INNER"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$MID" --candidate "$INNER" --cross
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$MID" --candidate "$INNER" --splice
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$MID" --candidate "$INNER" --trim
rtk proxy python3 -B tools/codex_assets/pcr02_r1_longpair.py --root build --replay "$INNER"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$INNER" --details
```

| 回放组 | 次数 | 16 帧 | 修订版 |
|---|---:|---:|---:|
| 开发 K2，ASR 接受 | 810 | 721 | 728 |
| 开发 K2，ASR 未接受 | 240 | 155 | 155 |
| 开发 K1，全部 | 1050 | 898 | 898 |
| 开发负例触发 | 1800 | 0 | 0 |
| 远场 K1 | 150 | 118 | 118 |
| 远场负例触发 | 300 | 0 | 0 |
| 远场 K2，原录音与房间配对 | 150 | 38 | 46 |
| 远场 K2，其他房间种子交叉 | 600 | 339 | 339 |

主矩阵仅 development64 索引 56、62 分别新增 1、6 次。交叉矩阵仅原配对索引 0 新增 8 次。四个矩阵按命令顺序的输入集合 SHA-256 为 c23ca4525ac599795dd5c46792229234bd21766e1f6eee661f54029d1f4f6208、d7989d7781b902b92fad920f4ecbe4f44505f717662d2bbf9433ac804ccfa362、cbdd3f118f85402d49fb6399e24331919de16a709577c879301256c4307b2724、9f7ee6313ab7583563d9c0cee8f6a27ac1a386aec033adf27d5b4149b4535349。

人工压力组取 ASR 接受的两条“你好小吴”和五条 K2，各自在中间三分之一找最低能量的 20 ms 窗中心，拼接前者后半与后者后半。切点未经人工对齐，不能假设恰好切出目标音节。直接拼接、间隔 90 ms、两侧各裁 30 ms、各裁 60 ms 分别 300 次，原版与修订版触发分别为 3、1、2、3 次，事件词号和边界均无变化。初版前两组分别触发 9、2 次。保留已有触发风险，不能将这些合成接缝当作独立真人负例。

## 长流与制品

[长流三组](R1-LONGPAIR.md) PCM 与 16 帧对照一致。9337 条近音连续拼接无触发，干净混合流 K1 和 K2 各为 75/75、70/75。远场 K1 仍 60/75，K2 恢复插入序号 10、60，达到 21/75，三组均无额外事件。主机加速进程 CPU 129.39、132.55、133.81 秒，采样 RSS 3520、3644、3592 KiB，完整块 CPU 与墙钟超时均为零。另 15 人 7006 条近音按人重置，10105.50 秒无事件。测试协议不同，不合并为自然误唤醒率。

关闭时主机二进制与 16 帧版一致。开启、关闭、ASan 加 UBSan 各 11 项 CTest 通过。关闭 K2_AMBIGUOUS 时配置被拒绝。ARM 沿用 Cortex-A32 硬浮点 NEON 版，关闭 TRACE，按[用户态模拟](R1-ARM-EMU.md)的 max 模式执行策略和修复测试，并回放 15 次新增命中。主机和 ARM 的事件标准输出逐字节一致。索引 56 偏移 26 ms，62 偏移 15 至 19 和 22 ms，远场 0 偏移 0、8 至 10、26 至 29 ms。模拟耗时不能推算设备 CPU 或延迟。

| 程序 | SHA-256 |
|---|---|
| 16 帧主机 | 4c5e3628239fd52f3f855fefdcd3b22dedc613a87c18b3fca3c3f78126c36b2a |
| 初版主机，已否决 | e628ceb198756438f406f36fbd9c3003cdcedfdc0bc3416173f6888e03d98d07 |
| 修订版主机 | 2381f978d029b704882498e0158f77489886c06c160eeefbb337d98d2b699ace |
| 修订版 ARM | ad86d0a8937495e1837b4b68046fd541c5d63fad0c758398f7b07f100cc6ceae |

后续仍需真人近音替换、慢速双词和多房间验证。当前实验证据不支持生产启用。
