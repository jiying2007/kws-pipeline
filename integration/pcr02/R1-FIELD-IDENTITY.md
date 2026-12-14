# 双词开发盲测与身份核验

限本地非商业研究。使用[现场工具](R1-FIELD.md)和独立 QIVW 的 v3 协议。此轮实际回放只有自研候选，未运行厂商引擎。开发语料包含合成及训练源，不能代替真人验收。

## 准备输入

PACKDIR 为未使用的本地私有目录。以下生成 35 条 K1、35 条 K2、60 条负例，按 PCM 摘要命名，逐条复位。原始输入共 3412692 个采样点，包括 45 个非整块结尾。逐条核对输入摘要、长度和标签与开发源一致。现场工具输出的计划与包内 plan.jsonl 逐字节一致。该计划只含协议、厂商库及资源摘要、PCM 摘要和样本数。manifest.jsonl 含本地标签，需与盲测计划分开保管。未外发音频或计划。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --output "$PACKDIR" --subset dual130 --feed-only --dry-run
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --output "$PACKDIR" --subset dual130 --feed-only
rtk proxy python3 -B tools/codex_assets/pcr02_field_pair.py --root "$PACKDIR/audio" --manifest "$PACKDIR/manifest.jsonl" --delivery --feed-only --dry-run
rtk proxy python3 -B tools/codex_assets/pcr02_field_pair.py --root "$PACKDIR/audio" --manifest "$PACKDIR/manifest.jsonl" --delivery --feed-only --candidate-only --replay "$R" --expect-model a2fc9e28f17649f6174b94c71ca68edb2bda019032f9857d2045e6923ec539da --expect-pack 49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49
```

最后一条使用 [R](R1-K2-RECOVERY.md) 或 [RA](R1-JOIN-AUDIT.md) 的主机程序。两者模型及词包一致，解码策略通过 replay_sha256 区分。实际获得独立实例结果后，将 --candidate-only 换为 --reference "$REFERENCE"。禁止使用在用会话，参考必须逐文件记录完整处理及零事件。

## 证据绑定

- 实际推理逐条校验程序报告的模型及词包摘要。默认以第一条为准。可同时指定两个预期摘要，首条起即执行校验。实测错误模型被拒。dry-run 和 plan 不启动引擎，不接受这两个参数。
- cohort_sha256 对按 PCM 摘要排序的记录计算，覆盖类别、标签、采样数、留出集说话人分组和可选词尾位置。分组按首次出现分配编号，不含代号或路径。仅覆盖实际参评部分，不能证明分组声明真实。
- candidate_events_sha256 绑定逐文件词号序列，以及启用交付模式时的回调样本位置。导入参考后另记录规范化后的 reference_events_sha256 及厂商库、资源摘要。事件摘要不含协议，比较报告时须同时核对 protocol、样本组及制品身份。报告不输出单条 PCM 摘要。
- 原始组 cohort_sha256 为 `6b7be45d935af88ed223b5a2bfb0f25d9807c1fb1333fa0315a4f0e0e78d65f1`，计划 SHA256 为 `dd03e37ec38687807cf7ad9b8488b07ec365ae72dfabc75dc2c29ca1066c9fdf`。

## 文件边界实验

在新目录分别追加参数 --tail-ms 240 和 --tail-ms 1000 生成独立诊断组。静音写入开发 WAV 后重新计算摘要和长度，送入时没有补齐或结束冲刷。不得混用三组参考，补静音的结果不能计入原始组。

| 输入与程序 | K1 命中 | K2 命中 | 负例触发 |
|---|---:|---:|---:|
| 原始 Z | 26/35 | 20/35 | 0/60 |
| 原始 R、RA | 26/35 | 21/35 | 0/60 |
| 尾部 240 ms 静音 R | 32/35 | 33/35 | 0/60 |
| 尾部 1000 ms 静音 R | 32/35 | 33/35 | 0/60 |

R 原始组按 v2 和 v3 得到同一份词号与回调位置摘要，RA 的 v3 亦相同。R 两个静音组按原录音逐条比较词号、首末峰及回调位置，130 条无差异。以一秒静音复测，新增 18 次命中的末峰输入依赖均在原文件结束之后，回调比原文件末端晚 20 至 240 ms。额外取开发负例中至少 1 秒者，以原序索引对可用负例数取余，接上该负例前一秒，R 为 33/35 和 33/35，60 条负例仍零事件。以上均未人工标注真实发音终点，不能推断产品时延，也不能据此设置业务补零策略。

[模拟房间](R1-MATCHED-ROOMS.md) fresh 组按仅送入模式运行 R 及 RA，1008 条事件摘要一致。正例命中 611/720，“你好小吴”负例触发 30/288。anchor 组另按原有分组留出 96 条，R 命中 63/72，负例触发 7/24。房间及输入偏移复用了少量音色，不能按独立真人统计。

PCR02 Python 回归 361 项通过。参考导入仅做合成协议单元测试。没有真人现场、实板或实际独立 QIVW 对照结果。
