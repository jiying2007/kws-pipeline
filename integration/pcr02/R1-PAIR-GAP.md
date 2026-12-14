# R1 替换峰间隔回归

独立非商业研究。沿用 R1-F32.md 的主机及 ARM 参数。选项 PCR02_R1_PAIR_GAP 默认关闭，需要 PCR02_R1_COMPETITOR。只限制使用次选词元时该峰到本组第二个字的距离，最多 15 帧即 450 ms。超限跳过该候选，保留历史，不施加冷却。两个词均适用。原始精确匹配、重复峰修复和中间两字的间隔策略未变。该阈值是实验选择，未在独立集上定标。

## 复测

- host-pair 打开 PAIR_GAP，host-pairlevel 同时打开 LEVEL。host-tracelevel 仅在上轮 host-level 上加 PEAK_TRACE。主机均保留 TRACE。
- 主机 host-pair 程序 SHA-256 为 f679635ccc9ad8164833d41c3dc3710234baabc6c8680e7dac98eac2c44e5ed3，host-pairlevel 为 92ab58e5f6b78b2fc71ea1c63b9b0938926c2cec1a2809e16030229629014115。
- 两开关关闭时重建主机程序 SHA-256 与 R1-GAIN.md 原始基线一致。ARM 两开关打开时交叉构建 SHA-256 为 6fec310e820d5fec53639e457f9db3ce91b7652162ffa0a13a11ba3a007d8b3d。未上板或改变业务。
- CTest 基线 6/6、单开间隔限制 6/6、与增益同开 7/7。覆盖双词、首峰或第三峰替换、15/16 帧边界、精确峰不受限、拒绝后无冷却。Python 22/22 通过。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_context.py --root build/himia-hardneg-20260928 --group 1 --clip 134 --replay "$D/host-tracelevel/pcr02_replay" --replay "$D/host-pair/pcr02_replay" --replay "$D/host-pairlevel/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_stress.py --details --root build/himia-hardneg-20260928 --replay "$D/host-pairlevel/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_stream.py --levels --root build --replay "$D/host-pair/pcr02_replay" --replay "$D/host-pairlevel/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_gain.py --details --root build --replay "$D/host-pairlevel/pcr02_replay"
```

## 反例

保留上一条并对齐时，原增益版峰帧为 20、24、29、51。第三峰最高分为“样”(1813)，次选“小”(1462)低 2.312181，仅比 blank 高 0.094508。保留前三条时差值分别为 0.767251 和 1.111783。两次末两峰都相隔 22 帧，原有中间两字限制只检查第二至第三峰的 5 帧。新规则在两种上下文均阻止了跨界替换。模型输出不能作为真实转写。

增益加间隔限制在 HI-MIA-CW 留出组 15 人、7006 条、10105.503 秒按人拼接回放中 0 次触发。上轮仅开增益触发 1 次，原基线此前 0 次。此处已使用该反例设计规则，不再作为未见测试集，不估算自然每小时误唤醒率。

## 回归代价

对照 R1-LEVEL.md 的相同程序基线和输入。开关增益各 16 条连续流，每条 70 个标称目标，启用间隔限制前后共 32 对输出事件 SHA-256 逐对相同。无增益时共匹配 927/1120，未匹配事件 37。开增益时共匹配 930/1120，未匹配事件 38。原始音频、顺序和幅度重复使用。增益版逐条 240 条音频、四种幅度和三个偏移的 2880 项分类与上轮完全一致，仍有 3 次合成近音误触发。

本次仅修复已知增益版跨界反例，不能证明其他慢语速正例无损。保留候选，两个选项均默认关闭。仍需新的真人慢速正例、自然负例长录、独立 QIVW 输出和板端验收。
