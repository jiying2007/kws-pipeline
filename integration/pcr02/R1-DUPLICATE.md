# R1 重复“窝”间隔与连续流漏检

非商业独立研究。使用 [R1-SOAK](R1-SOAK.md) 的混合素材，保持正例和相位不变，截取前方至少 6 秒与后方 1 秒原声。每个片段单独复位，不将局部结果标为整条长流实测。

## 七个漏检样本

编号为混合流中正例的零基顺序。机器复核结果来自既有合成数据 ASR 清单，无法代替独立听审。所有样本均保留在分母中。列出的峰只包含首个依赖点落在正例开始后到结束后 300 ms 之间的非空白贪心峰，连续相同峰合并。

| 编号 | 组内索引 | 机器复核 | 目标 | 峰序列与观察 |
|---|---|---|---|---|
| 7 | development64 8 | 接受 | K2 | 小窝窝小窝窝，前两个窝相隔 6 帧，原规则只修复至 5 帧 |
| 12 | development64 24 | 拒绝 | K1 | 小窝，缺前一对音节 |
| 25 | development64 44 | 拒绝 | K2 | 窝小，缺首尾 |
| 43 | train 9 | 接受 | K2 | 小窝小，前两个峰到第三峰已跨 49 帧，缺末峰 |
| 63 | voxcpm 1 | 拒绝 | K2 | 小、2494、小，缺末峰 |
| 68 | cosy 3 | 拒绝 | K1 | 你好窝窝，好到后续竞争峰相隔 23 帧，超过替代路径 20 帧限制 |
| 69 | cosy 4 | 接受 | K2 | 小窝小、1479，末峰领先窝约 0.447，保留末音必须精确匹配的约束 |

K1 为你好小窝，K2 为小窝小窝。新增默认关闭的 PCR02_R1_REPEAT_SIX，仅在启用 REPEAT_REPAIR 时可选。仅把“小窝窝小窝”中重复窝的允许间隔从 5 帧扩大到 6 帧（150 到 180 ms），保留总跨度、两对间隔、末音、冷却和跨事件消费规则。没有改权重或扩大末音替换。

## 复测

按 [R1-COMPACT](R1-COMPACT.md) 构建 pack31。peak33 在此基础开启 PCR02_R1_PEAK_TRACE 用于逐帧检查。six33 在 pack31 基础上仅开启 PCR02_R1_REPEAT_SIX。两版均保留 TRACE，主机独立目录构建。D 指构建目录的父目录。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_duplicate.py --root build --baseline "$D/peak33/pcr02_replay" --candidate "$D/six33/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_duplicate.py --root build --baseline "$D/peak33/pcr02_replay" --candidate "$D/six33/pcr02_replay" --phases
rtk python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$D/pack31/pcr02_replay" --replay "$D/six33/pcr02_replay" --shuffle 12
rtk python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --replay "$D/pack31/pcr02_replay" --replay "$D/six33/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$D/six33/pcr02_replay"
```

流对照另去掉 --shuffle 12，或改用 --repeat-pairs。相位实验逐条前补 600 至 629 ms 静音，尾补 250 ms。每条测试 30 次，不能按独立说话人计数。

## 结果与决策

| 条件 | 5 帧命中 | 6 帧命中 | 其他事件 |
|---|---:|---:|---|
| 局部原声，70 条 | 63 | 64 | 两版均 0 |
| 5 条常规流，62 次目标 | 55 | 55 | 各 3 次 |
| 12 种乱序，840 次目标 | 701 | 704 | 各 20 次，位置相同 |
| 3 种重复间隔，420 次目标 | 336 | 336 | 各 5 次 |
| K1 相位，1050 次 | 898 | 898 | 无新增错词或重复 |
| K2 相位，1050 次 | 867 | 872 | 无新增错词或重复 |

- 乱序第 2、6、7 组三次新增命中均来自 development64 8。相位的五次新增命中来自同一音频，偏移为 3 至 7 ms。局部原声只恢复编号 7。正例未发现由命中转为漏检的情况。
- 60 条负例共 1800 次相位回放，两版均触发 5 次，事件输出相同。7 种模拟场景各项汇总一致，far_motor 的 K2 仍仅 2/5。HI-MIA-CW 7006 条真人近音负例按 15 名说话人分别拼接，6 帧候选在约 2.81 小时内零事件。非自然长录，不能代替场景误唤醒率。
- 6 帧候选主机 Release 及 ASan/UBSan 审计各通过 8/8。重复间隔 5、6、7 帧均在完整与紧凑分数布局下测试。缺少 REPEAT_REPAIR 的组合被拒绝。Python 回归 61/61。ARM 交叉构建回放程序 SHA-256 为 5ef57da5cf9c29940c317e6675c7e38bea46b6f8461a22b3ac74f20554a43089，未上板。

**维持 5 帧默认值。** 所有增益集中在一个参与诊断的合成来源。下一步优先独立的重复音节样本和“你好小吴”等近音负例，避免用本次调参输入证明泛化。无独立厂商实测或产品验收结论。
