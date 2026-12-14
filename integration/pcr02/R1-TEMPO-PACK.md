# “窝”分类行部分更新与独立研究包

仅供非商业研究。保留 Z。Q 使用 [slow 行](R1-TEMPO-FIT.md)与 Z 原始 FP32 行之间 3/4 的差值更新权重和偏置。仍使用 Z 的间隔与原 K1 后缀策略。Q 消除了上一轮顺序 0 的跨段反例，但在另一顺序和一条慢速独立片段出现新增漏检，不能替换业务。

## 选择与复测

原顺序 0 局部窗口中，把更新比例从 0 到 1 每次增加 1/8。0 至 7/8 都在窗口采样点 78080 回调，完整更新提前到 68480。选 6/8 是本轮工程试值，未作最优性声明。顺序 8 至 15 是相同开发语音的新排列，仍包含训练源。两个集合都采用原来的声学峰和片段边界计分。

| 顺序 | K1 两版相同 | K2 从 Z 到 Q | 逐目标增加 / 损失 | 额外事件从 Z 到 Q |
|---|---:|---:|---:|---:|
| 0 至 7 | 248/280 | 232 → 241 /280 | 9 / 0 | 14 → 14 |
| 8 至 15 | 244/280 | 243 → 245 /280 | 3 / 1 | 12 → 11 |

- 新漏检位于顺序 10，正例 23，片段 48，development64 索引 8，机器复核接受。取起点 1221147 向下对齐 1920 后再保留 96000 点前文，结束点 1251867 后保留 32000 点。Q 漏掉 Z 在 1246720 的 K2 回调。把前一段 [1195547,1221147) 等长置零，两版都在 1246720 回调。仅置零更早一条或目标之后音频均未恢复。
- 414 条配对输入中 Q 新增 3 次 K2 命中并损失 1 次。新增为 development64 的 4 放慢到 80% 前补 10 ms、voxcpm 的 1 和 cosy 的 4 原速零偏移。损失为 cosy 的 1 放慢到 80% 零偏移。43 原音仍为 0/30。1920 条逐采样近音的事件和回调没有变化，原来的 15 次风险仍在。
- [长流](R1-LIVE-SOAK.md)严格相等检查返回 1，报告 Replay mismatch。两版模型摘要不同，前端相同。2.807 小时真人近音拼接均零事件。混合流均 66/70，无额外事件，漏检编号 12、25、43、68 相同。混合流事件与峰摘要不同，按零基回调序号 9 的 K2 延后 640 点，48、65 的 K2 各提前 640 点，其余交付不变。640 点相当于一个 40 ms 输入块。不能视为等价替换。
- Q 主机与内存中研究行在 414 条输入的完整输出、首末峰与送入期交付一致。ARM QEMU 与 Q 主机在前述四个独立得失样本、43 零偏移、顺序 0 局部窗口、顺序 10 漏检窗口及其仅留目标的等长静音对照共 8 条上词号和交付点一致，整块和分片均核对。没有实机或独立 QIVW 结果。

## 复现

按上一轮构建 Z 和 Z 的 r1_secondary_study。MODEL 指向原 varied 包，PRIVATE 为新的受限临时目录。只允许创建新文件。基础 FP32 源先恢复 varied 的两条精确行与偏置并核对摘要，再重算“窝”的量化行、比例、精确行和偏置。训练、包和源均核对固定摘要。保持默认关闭。Q 在 Z 构建参数上使用 `-DPCR02_R1_TEMPO_FIT=ON -DPCR02_R1_VARIED_MODEL:FILEPATH="$PRIVATE/study.r1hq8"`，关闭 SECONDARY_STUDY。主机开启 TRACE。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo_fit.py --root build --baseline "$Z" --study "$STUDY" --model "$MODEL" --ffmpeg /usr/bin/ffmpeg --slow-eighths 6 --streams
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo_pack.py --root build --model "$MODEL" --study "$STUDY" --ffmpeg /usr/bin/ffmpeg --output "$PRIVATE/study.r1hq8"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo_pack.py --root build --model "$MODEL" --study "$STUDY" --ffmpeg /usr/bin/ffmpeg --output "$PRIVATE/repeat.r1hq8" --verify-replay "$Q"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$Z" --candidate "$Q" --feed-only --reviews
```

首条加 --next-orders 对照后八种顺序，去掉 --streams 测独立片段，改成 --near-words 测逐采样近音。最后一条保留严格相等要求，预期报告上述差异。

| 对象 | SHA256 |
|---|---|
| Q 私有包，两次重建相同 | `a2fc9e28f17649f6174b94c71ca68edb2bda019032f9857d2045e6923ec539da` |
| Q FP32 源 | `94224eac53be0d8ec6fd8c2986b07ca4f8753a4d701bbc58f6d1cf7e2531b224` |
| Q 主机 | `b903c6062948d04a708377872043ee9fbce8a985fa175afe51c400053aa88d84` |
| Q ARM | `163387ba2434e77247664d9ca92003caf2fa116faa2220e67b08ff5d3978d5ed` |
| 关闭选项，与 Z 相同 | `990f425c85e339cd4486fb5a48b1cb41ff835649823d85084b7fa2b34044555d` |
