# 负例源盘点：HI-MIA-CW 原始包（2026-12-18，192.168.1.41）

此前 `plan/data-inventory-20261217.md` 只统计了第 57 轮衍生的 `negative-float.json` / `negative-qdq.json`（15 条流、约 2.8 h），未定位原始音频。本次定位并量化原始包。

## 实测

`plan/inventory_himia_bundle.py` 在 41 上直接读 `build/himia-hardneg-20260928/source-bundles/himia-cw-data.tgz`：

| 项 | 值 |
|---|---:|
| 包 SHA256 | `5de169ac1931a0eab46546c477965edad23069f0a2c0c4eb14e798814f83c91a` |
| 包字节 | 550,623,081 |
| wav 数 | 16,343 |
| 解压后 PCM 字节 | 766,197,538 |
| 负例时长（16 kHz mono s16le） | 6.651 h |
| 说话人 | 35（0001–0035，每人约 466 条） |
| 语速 | fast 5,446 / normal 5,443 / slow 5,454 |

来源标注：`source_id = openslr-120-himia-cw`，`usage_class = research-openslr120-cc-by-sa-4.0`（CC BY-SA 4.0，仅研究用途）。

## 隔离判定

- `holdout-references.jsonl`：7,006 行，全部落在原始包内（`holdout_only = 0`），即此前只把 7,006 / 16,343 条划为 holdout，约 2.8 h。
- 训练 provenance（`reweighted600.kwm.provenance.json`）：259 条训练录音，`corpus_sha256 = f804d313...`，与原始包 16,343 个 recording **零重叠**（`overlap_with_bundle = 0`）。
- 结论：原始包未污染训练；未进 holdout 的 9,337 条（约 3.8 h）可作**独立负例**，与 DEV-REAL 正例说话人不重叠即可入库。

## 对 FAR 门槛的影响

- 全包 6.651 h：0 误触 one-sided 95% FAR 上界 = `2.996 / 6.651 = 0.450 /h`。
- 目标 FAR ≤ 0.10/h 需 ≥ 29.96 h（0 误触）或 47.44 h（1 误触）。
- 即使全包 + 现有 2.8 h 全用上仍差约 4.5 倍。**这条源不能单独放行**，但可把 DEV 曲线的最低可验证 FAR 从 0.173 h 的 17.3/h 降到 0.45/h，是有意义的独立负例基线。

## 下一步

1. 从原始包取未进 holdout 的 9,337 条 + holdout 7,006 条，共 16,343 条，生成 `DEV-NEG` manifest（`split=dev`，`source_id=openslr-120-himia-cw`，`speaker_id=himia-<id>`），用 `plan/build_manifest.py` + `eval/manifest_check.py` 校验。
2. 用 IFORD 56 / 44B 在 `DEV-NEG` 上重跑检测，产出 `references.jsonl` / `detections.jsonl`，进 `eval/iteration_report.py curve` 得到真正独立的 FRR@FAR 曲线。
3. 继续扩负例到 ≥30 h（0 误触）或 ≥47 h（允许 1 次误触）；可用 HI-MIA 其余子集或其他开源负例，须重新做 zero-overlap 检查。
4. SEALED 负例单独留 ≥24 h，用 `plan/sealed_gate.py` 一次放行。

脚本复现（41 上）：`python3 plan/inventory_himia_bundle.py`，输出 `kws-himia-negative-inventory-v1` JSON。
