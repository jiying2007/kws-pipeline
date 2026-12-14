# PCR02 双唤醒词召回实验

仅限非商业研究。以 R1-BODY.md 的四行跳零版本为基线，保持 DISJOINT 和 K1_GAP。在独立构建目录加入以下两个默认关闭的选项，无需改模型权重。

- PCR02_R1_REPEAT_REPAIR=ON 允许“小窝窝小窝”，连续两次“窝”的峰间隔最多 5 帧。
- PCR02_R1_COMPETITOR=ON 仅允许第一个或第三个峰有一次替换。第二和第四峰须直接命中。候选取其余关键词 token 中分数最高者，必须超过 blank 且与最佳值相差不超过 4。该差值不是概率。中间两峰间隔最多 20 帧。

两种规则独立，单次事件不叠加，跨度均不超过 40 帧。先执行原解码，沿用冷却时间。保留原有 confidence=-1。主机连续流打开 PCR02_R1_TRACE，ARM 关闭 TRACE、AUDIT 和 PROFILE。按 R1-I16.md 开启 NEON。包内三个程序仅隔离重链，不用于安装。

## 复测

在仓库根目录运行，D 指向含主机基线和候选构建目录的实验目录。脚本依赖本地开发样本及其清单，制品包不含语音。

```sh
python3 -B tools/codex_assets/pcr02_r1_recall.py --root build --baseline "$D/host-sparse/pcr02_replay" --candidate "$D/host-anchor/pcr02_replay"
python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$D/host-anchor/pcr02_replay"
python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$D/host-anchor/pcr02_replay"
```

130 条不同 PCM 包含合成、训练和场景派生样本。70 条正例与 60 条负例每种条件各回放一次。补零仅用于诊断边界效应。

| 前后补零 ms | 基线命中 | 候选命中 | 基线及候选负例触发 |
|---|---:|---:|---:|
| 0 / 0 | 40 | 46 | 各 1 |
| 0 / 250 | 55 | 63 | 各 1 |
| 250 / 250 | 52 | 60 | 各 1 |

每种条件均无基线正确转为错误的样本。允许任意峰替换的早期版本使 6 条近音词中误触发从 1 增至 2，单独禁止末峰替换仍未解决。限制两个偶数峰后消除新增误触发，仍有一条“你好小吴”被原解码直接识别为目标。该组参与调参。

按 R1-CTC.md 的输入依赖区间，五条拼接流由 44/62、额外 7 次变为 52/62、额外 6 次。候选的 6 次额外事件均跨拼接边界。Qwen20 三遍重复流由 23/30 到 30/30。其余四条合计 22/32。不能换算为真实用户召回率。

板端三遍重复流使用早期宽松版本，104.88 秒音频消耗 23.83 秒 CPU，峰值 RSS 3576 KiB，2622 块中 26 块超过 40 ms，最长 151 ms。收紧后主机该流事件摘要相同，板端性能和事件需重新实测。尚无 QIVW 实际对照和自然环境长录验收。
