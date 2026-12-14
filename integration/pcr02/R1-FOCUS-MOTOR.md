# K2 定向电机声训练

保留 varied 研究基线。集中训练远场电机声后，音色隔离评估中 K2 电机声仅多命中一次，全量训练的近音对照新增 19 次误触发。未导出权重或更改运行配置。仅限 R1 非商业研究。

## 方法

复用[音色隔离训练](R1-VOICE.md)的原始模型、训练清单、四组音色划分、解码器和 40 步残差 CTC。19 条合成原音中只对 5 条“小窝小窝”的两个增强版本改变房间与噪声条件。保持种子和样本量，两个场景分别为 3.8 m、−75°、RT60 0.65 s、6 dB 和 4.2 m、−105°、RT60 0.75 s、5 dB，均用电机声。多项声学因素一起变化，无法单独归因于反射。每折排除同音色训练样本，检查原音和渲染 PCM 重叠。focused 的 base 指 varied，varied 的 base 指原始模型。

按上文链接准备 OUT 及 CPU PyTorch 2.4.1 环境，分别运行以下命令。MODEL 指向原始 model.r1hq8，SHA256 为 `63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4`。

```sh
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_voice --root build --model "$MODEL" --baseline "$OUT/pcr02_replay" --probe "$OUT/r1_head_study" --focus-motor --replica 0
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_voice --root build --model "$MODEL" --baseline "$OUT/pcr02_replay" --probe "$OUT/r1_head_study" --focus-motor --replica 1
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_voice --root build --model "$MODEL" --baseline "$OUT/pcr02_replay" --probe "$OUT/r1_head_study" --focus-motor --full-controls
```

## 音色隔离评估

两轮各折权重哈希一致。每个场景每词 5 条合成原音，每条 4 次渲染、3 个偏移，共 60 次。括号内为新增和丢失的单次正确事件数。

| 场景 | K1 varied → focused | K2 varied → focused |
|---|---|---|
| 电机 | 39 → 40 (+1/−0) | 40 → 41 (+1/−0) |
| 风扇 | 59 → 60 (+1/−0) | 55 → 55 (+0/−0) |
| 媒体 | 35 → 34 (+1/−2) | 39 → 41 (+2/−0) |
| 白噪声 | 4 → 6 (+2/−0) | 2 → 1 (+0/−1) |
| 总计 | 137 → 140 | 136 → 138 |

电机 K2 分轮为 17 → 17 和 23 → 24。两组场景负例均为 0/480。去重后的干净正例均为 10/10，补静音后 30/30，干净负例均无触发。

## 全量拟合回归

19 条原音共 76 个输入。varied 残差 SHA256 为 `bf9af1381282a9c658408e443aa17e7462ab684ee6f51a5a9902cd68e9c5fc61`，与折叠工具固定值一致。focused 为 `8dfe355305ef9ad7eda6fc8babdd1392868cc56ddba6079caab08a4a76300899`。两者均与两轮中的全量折一致。

原始 64 条对照两组均为 K1 12/19、K2 8/19、负例 0/26。20 条拼接近音的 30 个偏移从 0/600 变为 8/600，裁剪拼接从 0/600 变为 11/600。偏移共享原音，不能折算为每小时误唤醒。后续候选先检查这些近音，再考虑折叠和连续流复测。

以上均为主机分类头实验，未在 strict107 连续流解码器、真人语料、QIVW 或设备上验证。
