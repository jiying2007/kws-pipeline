# 带时间标注的双词连续录音对照

[回调输入时钟与末峰依赖](R1-DELIVERY-CLOCK.md)拆分六次跨段 K1 的末峰位置、解码等待及分块延迟。

仅限独立非商业研究。沿用[现场录音协议](R1-FIELD.md)的 v3 送入期模式。每个 WAV 是一条完整会话，按 640 点输入，末块使用真实长度，不做尾部刷新。自研和独立 QIVW 均按回调时已送入样本数对齐，不需要厂商声学帧时间。禁止复用业务会话。

## 混合录音清单

本地 JSONL 示例，替换 PCM 摘要和时间标注。

```json
{"wav":"a.wav","pcm_sha256":"<64 hex>","kind":"human_stream","targets":[[1,16000,32000],[2,40000,64000]]}
```

每个目标为词号、起点、排他终点，单位是 16 kHz 采样点。按时间排序，禁止重叠，至少一个目标。1 为你好小窝，2 为小窝小窝。human_stream 仅用于已授权且标注完整的真人录音，研发拼接使用 development_stream。两类分开统计。纯负例沿用 natural_negative。混合模式不接收单片词尾或说话人切分参数。类别、独立留出和标注真实性由提供方核实。报告的 cohort_sha256 包含时间标注，盲测计划不包含类别、文件路径或目标。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --mixed --delivery --feed-only --plan
rtk proxy python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --mixed --delivery --feed-only --dry-run
rtk proxy python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --mixed --delivery --feed-only --candidate-only --replay "$R" --expect-model "$MODEL" --expect-pack "$PACK"
```

独立测试完成后用 `--reference "$REFERENCE"` 替换 --candidate-only。完整导入校验沿用 v3。按词统计双方共同命中、独有命中、共同漏检和共同命中回调差中位数。未提供参考时不输出厂商统计。

## 评分边界

每个目标的回调窗口左开右闭，右端取词尾加 4800 点、下一目标起点及文件长度的最小值。clipped 统计未得到完整 300 ms 宽限的目标。第一次同词命中后，同词再触发记 duplicate，异词记 wrong_word，窗口外记 outside。每次回调只计一次。overlap_callbacks 另计当前窗口内且仍落在前一目标宽限期的回调，按词号与前一、当前目标的关系分 previous_only、current_only、both、neither。该项与主计数有交集，不能相加。回调偏移相对标注终点，负值表示提前，不代表实际墙钟延迟。连续流不能从回调单独证明发音来源。

双词正确单次召回使用 `single_hits`、`single_misses` 和 `single_pairs`。同一目标窗口只允许一个与标注词相同的回调。窗口内先错词后命中、命中后错词或同词重复均计为单次未达标。窗口外回调继续按 `outside` 单独统计。`hits`、`pairs` 与交付时钟字段沿用历史定义，用于回调延迟和既有报告对照。

## 双词开发集复测

用[研究基准 R](R1-SILENT-FLOOR.md) 和原序 130 条开发片段生成两份独立本地包。下例把 0 换成 300 并指定新目录即可复现第二份。每条片段后均添加指定毫秒数的零，包括末条。回放用 D 下的 audio 和 manifest.jsonl。标注取正例片段范围，含片内静音，不是人工词尾。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --subset dual130 --feed-only --join-ms 0 --output "$D"
```

| 间隔 | 回调 K1 | 回调 K2 | 回调窗口错词 | 首末峰规则 K1 | 首末峰规则 K2 |
|---|---:|---:|---:|---:|---:|
| 0 ms | 25/35 | 33/35 | 6 | 31/35 | 32/35 |
| 300 ms | 30/35 | 33/35 | 0 | 30/35 | 32/35 |

直接拼接时有 42 个目标宽限不足。六次错词均为 previous_only。按 R1_BOUNDS 首峰依赖落在目标内、末峰依赖不晚于其结束后 300 ms 的独立规则检查，首峰属于目标 16、18、24、28、32、34（从零起算）。K1 回调在片段结束后 80、120、160、60、140、20 ms 送达，均进入下一 K2。另一次 K2 首峰属于 68，回调在其结束后 792.75 ms 落入 69。间隔 300 ms 时目标 67 的 K2 回调匹配，但首峰不在任何正例内。两套规则均保留，不能由回调命中提高推断识别能力改善。

八个差异窗口各从首峰所属目标起点（无归属时用回调目标）向下对齐 1920 点，保留前 96000 点，截到该回调。主机与 ARM QEMU max 的整块及拆分送入词号和回调采样点一致，末条事件复现原流位置。未做整段实板或独立 QIVW 验证。

两份无标签计划与打包计划逐份摘要一致，分别为 `91aab74ca910f8044cccecf39c9f0f9b88571580b5db4e3741ab1b28a1f50da2`、`311daae169342b60dd2fc114ec2be75d0001e7b86f96d3ada7a2580cc1e65511`。两轮主机回放的事件摘要各自一致。随机种子 152 的 10000 组窗口与直接枚举核对一致。PCR02 Python 回归 375 项，371 通过、4 跳过。
