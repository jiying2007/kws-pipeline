# 同房间参数的 K1 正例和近音负例对照

仅用于本地非商业研究。复用[房间反射实验](R1-HUA-GAP.md)的 P 与 H，既有 HUA_GAP 保持默认关闭。没有改权重、阈值或设备业务。

## 七次剩余误触

种子 3693694071 来自 near-words 索引 1（全局 113）的 trial 3。前补 600 到 625 ms，每 5 ms 一次，尾补 250 ms。纯房间响应六次全部误触，叠加电机时只在 615 ms 误触。每次首选峰均为你、好、小、窝，从首峰到末峰间隔 14 或 15 帧。末峰词外最高分类行分别是 2382（走）、2018（的）、2018、2018、2494（问）、2382 和 1600（我）。窝领先约 0.53 至 3.26。词表以 tests/fixtures/d1-fulltext/fsmn-official-tokens.txt 的行标签编号减一对齐。这些是模型竞争项，不能视为真实转写。

## 对照设计

复用 [probe 的音色分组](R1-PROBE.md)，五条“你好小窝”和两条“你好小吴”通过机器复核。Vivian、Dylan 各两正一负，Serena 仅一条正例。复核未通过的 24、72、76、115 未入组。每条都使用相同的两个已知房间种子和另外 12 个固定种子。后者以 matched-room-v1 和单字节编号 0 到 11 拼接，取 SHA256 前四字节大端值。声源距离、方位、混响、代理噪声和前后补齐见上一轮。房间反射参数相同，噪声按各自信号调整。新种子组复用了同一批合成音色和录音，仅检验房间参数变化。

| 分组 | 基线正例命中 | H 正例命中 | 基线近音触发 | H 近音触发 |
| --- | ---: | ---: | ---: | ---: |
| 已知种子 | 92/120 | 92/120 | 13/48 | 7/48 |
| 新种子 | 611/720 | 611/720 | 35/288 | 30/288 |

新种子减少的 5 次都来自同一条 Dylan 负例的房间加电机条件。种子 1460041096 从 3 降至 1，2377652274 从 3 降至 0。Vivian 在新种子下仍为 17/144。H 保留的事件没有首末峰变化。

在 H 保留的事件上离线检查假设。若将上述四个竞争字分差不超过 4 的命中全部拒绝，已知组可再拦 7 次，同时误拒 11 次正例。新种子组可再拦 12 次，同时误拒 25 次正例，全部涉及 Vivian。仅按词外分差不超过 4 拒绝则在新组涉及 29 次负例和 63 次正例。这些是假设会影响的已有事件，不包含实际拒绝后的连续解码状态。暂不扩大拦截范围。

## 本地复现和无标签对照计划

P 为带 PEAK_TRACE 的基线，H 为 HUA_GAP 实验程序。两者均启用 TRACE。D 是本机独立输出父目录，子目录须未使用。选择 anchor 或 fresh 分开执行。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_matched_rooms.py --root build --replay "$P" --candidate "$H"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --subset fresh --output "$D/fresh92"
rtk proxy python3 -B tools/codex_assets/pcr02_field_pair.py --root "$D/fresh92/audio" --manifest "$D/fresh92/manifest.jsonl" --delivery --candidate-only --replay "$H"
```

两种新工具的 --dry-run 都不渲染。每个包下 audio 中的 WAV 已包含前后静音，文件名为 PCM 摘要。按 plan.jsonl 的 delivery-v2 协议逐条重置，按 640 点分块，末块使用真实长度，不再补齐。plan 不含标签或源文件路径，manifest.jsonl 含本地开发标签。仅在具备独立授权结果时将 --candidate-only 改为 --reference "$REFERENCE"。禁止使用在用业务会话。参考协议见 [delivery-v2 对照](R1-FIELD.md)。

- 已知组 168 条，plan SHA256 为 `13a39ab7a79a5f0824f1538eacbe8da900d1ca9de851632246b78381c7888552`
- 新组 1008 条，plan SHA256 为 `5e472184791aacf825ebd86d6318edadeb426b7f1fbd6f68c3e12dcc9903f5bb`
- 未补静音的模拟音频按种子、全局索引、房间响应和加电机的顺序拼接各自的二进制摘要，再取 SHA256 为 `48d91e12fd8fb8d09f637b1999e249f7a356464bb0b48e79ad1269b2c6b917cb`

## 验证范围

两包逐行核对计划与 WAV，使用不带 PEAK_TRACE 的主机基线及 H 通过 field_pair 的 --delivery 重新回放全部 1176 条，计数与上表一致。vendor_comparison 均为 false。对 336 个负例中基线触发的 48 条，分别以 ARM QEMU max 运行基线和 H，逐条核对模型、词包、事件字节和回调位置，均与相应主机一致。H 消除 11 次，保留 37 次。未做 ARM 全量回放或实机验证。

Python PCR02 共 196 项，195 项通过，可选 PyTorch 研究测试跳过。没有 QIVW 结果、真人或产品验收证据。包只存于本地构建目录，禁止将原始音频纳入知识归档。
