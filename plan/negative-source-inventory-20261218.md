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

## 隔离判定（已修正）

- `speaker-split.json` 把 35 名说话人分成 `train_speakers` 20 人、`holdout_speakers` 15 人。
- 训练 provenance（`reweighted600.kwm.provenance.json`，259 条）按 manifest 来源统计：`train.tsv` 128、`train.jsonl` 12、`real-hardneg-accepted.jsonl` 119；`real-hardneg-accepted.jsonl` 的 119 条来自 20 名 `train_speakers`（如 himia-0001/0002/0003/0006/0009）。
- 因此 **20 名 train speakers 的音频已进训练**，按新协议的 `speaker_id` 不得跨 split 规则，这 20 人的全部录音都不可作独立负例。
- 早期"与原始包零重叠"只比了 recording 名（训练用哈希文件名），漏掉说话人层面，结论作废。
- `holdout-references.jsonl`：7,006 行，speaker 全在 15 名 holdout 内，约 2.8 h。这是唯一可作独立负例的子集。
- 结论：**独立负例 = 15 holdout speakers / 7,006 条 / 约 2.8 h**，不是全包 6.65 h。

## 对 FAR 门槛的影响

- 可用独立负例约 2.8 h：0 误触 one-sided 95% FAR 上界 ≈ `2.996 / 2.8 ≈ 1.07 /h`；与 gate57 负例流的观测口径一致。
- 目标 FAR ≤ 0.10/h 需 ≥ 29.96 h（0 误触）或 47.44 h（1 误触）。
- 缺口约 10.7 倍。**这条源不能单独放行**；但它是干净的 holdout 负例基线，可接进 harness 做独立 FRR@FAR 曲线。

## 已验证：全包 manifest 构建（41 实测，非放行数据）

- 解包到 `/vsdata/leiwenjun/work/audio_process/_scratch/himia-neg-raw-20261218`（**不要解到 `/tmp`**：根分区 `/` 已 100% 满，首次解到 `/tmp` 失败，清理后移到 `/vsdata`）；16,343 / 16,343 wav 完整。
- `plan/build_himia_negative_manifest.py` 生成 metadata，再过 `plan/build_manifest.py --allow-absolute`：`rows=16343`、`valid=true`、0 errors、0 warnings；16,343 条 `pcm_sha256` 全部 64 hex；实测总时长 6.645 h。
- **注意**：这份全包 manifest 只验证构建链路，不能直接当独立负例——含 20 名已进训练的说话人。放行用 manifest 必须按 `speaker-split.json` 的 15 名 holdout speakers 过滤。

## 下一步

1. 按 15 名 holdout speakers 过滤 manifest（7,006 条 / 2.8 h），在 41 上跑 IFORD 56 / 44B 检测（`iford_negative57.py` 同款路径），输出 `references.jsonl` / `detections.jsonl` 进 `eval/iteration_report.py curve`，得独立 FRR@FAR 曲线。
2. 扩负例到 ≥30 h（0 误触）或 ≥47 h（1 误触）**：当前干净源仅 2.8 h，缺 ~10.7 倍；需接入未进训练的新负例源（新数据集或未标 train 的说话人），并重新做说话人级 zero-overlap 检查。
2. 用 IFORD 56 / 44B 在 `DEV-NEG` 上重跑检测，产出 `references.jsonl` / `detections.jsonl`，进 `eval/iteration_report.py curve` 得到真正独立的 FRR@FAR 曲线。
3. 继续扩负例到 ≥30 h（0 误触）或 ≥47 h（允许 1 次误触）；可用 HI-MIA 其余子集或其他开源负例，须重新做 zero-overlap 检查。
4. SEALED 负例单独留 ≥24 h，用 `plan/sealed_gate.py` 一次放行。

脚本复现（41 上）：`python3 plan/inventory_himia_bundle.py`，输出 `kws-himia-negative-inventory-v1` JSON。
