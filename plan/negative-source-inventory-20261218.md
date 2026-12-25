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

## 独立负例检测实测（41，2026-12-18）

- 41 上重跑 `tools/codex_assets/iford_negative57.py --root <scratch> --phase float`：15 流、5 个模型（old / joint1212 / joint2346 / margin1212 / margin2346）**全部 [0,0] 误触**；与 `build/iford-gate57/negative-float.json` 逐字节一致（`identical_to_existing=true`，SHA256 `cd69be761c9bc7c3…`）。这是真正独立的 holdout 负例，无训练污染。
- 实际曝光：`sum(samples)/16000/3600 = 2.8071 h`（`samples` 已是 int16 采样点数，不能再除以 2），与名义 2.8 h 一致；拼接流覆盖全部 holdout 片段。`clips=7006` 是片段数，不是时长。
- 口径纠错：曾写成 `samples/2/16000/3600 = 1.4035 h`（多除一次 2），导致 FAR 上界被高估一倍、缺口被夸大。已按 `iford_negative57.py` 的 `samples=len(raw)//2`（raw 是字节）确认正确口径。

## 对 FAR 门槛的影响

- 独立负例实际 2.8071 h、0 误触：one-sided 95% FAR 上界 = `2.996 / 2.8071 = 1.07 /h`。
- 目标 FAR ≤ 0.10/h 需 ≥ 29.96 h（0 误触）或 47.44 h（1 误触）。
- **缺口 10.7 倍**。这条源验证了"0 误触"的观测，但统计上不足以放行 0.1/h；必须扩独立负例曝光。

## 已验证：全包 manifest 构建（41 实测，非放行数据）

- 解包到 `/vsdata/leiwenjun/work/audio_process/_scratch/himia-neg-raw-20261218`（**不要解到 `/tmp`**：根分区 `/` 已 100% 满，首次解到 `/tmp` 失败，清理后移到 `/vsdata`）；16,343 / 16,343 wav 完整。
- `plan/build_himia_negative_manifest.py` 生成 metadata，再过 `plan/build_manifest.py --allow-absolute`：`rows=16343`、`valid=true`、0 errors、0 warnings；16,343 条 `pcm_sha256` 全部 64 hex；实测总时长 6.645 h。
- **注意**：这份全包 manifest 只验证构建链路，不能直接当独立负例——含 20 名已进训练的说话人。放行用 manifest 必须按 `speaker-split.json` 的 15 名 holdout speakers 过滤。

## 独立负例逐事件分数（41，2026-12-18）

`plan/export_negative57_events.py` 重跑同一 15 流但保留 `candidates()` 的逐事件置信度（不再只存 replay 后 count），输出 `kws-negative57-events-v1`：

| 模型 | 候选事件数 | 置信度范围 | ≥0.65 | ≥0.60 | ≥0.55 | ≥0.50 | ≥0.45 |
|---|---:|---:|---:|---:|---:|---:|---:|
| old | 11 | 0.419–0.648 | 0 | 2 | 3 | 5 | 8 |
| joint1212 | 6 | 0.478–0.630 | 0 | 2 | 3 | 3 | 6 |
| margin1212 | 5 | 0.480–0.619 | 0 | 2 | 3 | 3 | 5 |

- 默认 replay 阈值（50/70）下全部为 0 误触，与 `negative-float.json` 一致。
- 但阈值降到 0.60 就有 2 个原始事件 → 说明 0 误触只在默认高阈值成立；这是第一份真正独立的 FAR-阈值关系，此前开发回放的 150–167/h 是污染数据。
- 原始事件数是保守上界（未应用 replay 的 30 帧 cooldown）；精确口径要把事件进 harness 并按 `replay()` 复算。

## 下一步

1. 扩负例到 ≥30 h（0 误触）或 ≥47 h（1 误触）：当前干净源实际 2.8071 h，缺 10.7 倍；需接入未进训练的新负例源（新数据集或未标 train 的说话人），重新做说话人级 zero-overlap 检查。
2. 用 IFORD 56 / 44B 在扩量后的 `DEV-NEG` 上跑检测，产出 `references.jsonl` / `detections.jsonl` 进 `eval/iteration_report.py curve`，得独立 FRR@FAR 曲线（当前 0 误触点 FAR 上界 1.07/h，不足以放行）。
4. SEALED 负例单独留 ≥24 h，用 `plan/sealed_gate.py` 一次放行。

脚本复现（41 上）：`python3 plan/inventory_himia_bundle.py`，输出 `kws-himia-negative-inventory-v1` JSON。
