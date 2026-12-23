# 真实重训正例源缺口盘点（2026-12-23）

## 结论
当前唯一剩余非工程阻塞：**无任何 v2 人工评审回执**。
旧方案 5 模型在独立 AISHELL sealed 上全 `NO_OPERATING_POINT` 已确认必须重训；
重训链路（训练器、venv、manifest 工具、四门验收）全部就绪，但产品准入
（`reviewed-real-v1`）不可由合成/fixture 数据满足。

## 准入契约（tools/speech_label_admission.py）
- `REAL_MODE = "reviewed-real-v1"`，`REVIEW_CLASS = "speech-like-audio-review-v2"`
- 必需字段：`source_id`、`reviewer_id`、`source_family_id`、`intended_text`、
  `file_sha256`、`pcm_sha256`、`review_revision`（≥1，首版须显式 `supersedes_review_sha256: null`）、
  `review_origin == "human"`、`allowed_purpose == "ctc-training-only"`、
  `transcript_policy == "xiaowo-four-syllable-transcript-v1"`、
  `verdict in {accepted,rejected,uncertain}`、`acoustic_complete`/`speech_present` 布尔、
  `actual_text` 与 `actual_tokens` 一致（accepted 时）
- 模块自述："receipts are supplied, never generated" —— 不可程序化伪造人工听审回执。

## 41 实测盘点
| 资产 | 评审类 | 规模 | 可用于 REAL_MODE |
|---|---|---|---|
| `qwen3-reviewed-v1/audio-review.jsonl` | `...-v1` | 20 行 | 否（v1，且缺 pcm_sha256 等 v2 字段） |
| `qwen3-stage2-audio-review.jsonl` | `...-v1` | 20 行 | 否 |
| `build/review-packs/*.zip` | v1 review.html/index.json | 128 / 20 音频 | 否 |
| `kws-pipeline-plan` 全仓 `speech-like-audio-review-v2` | 仅 docs/tools/tests 定义 | 14 文件，**0 数据回执** | 否 |

## 解锁条件（需用户提供）
1. 每条约 4 音节中文语音音频归档（含 `你好小窝` / `小窝小窝` / confusable / negative / background）。
2. 由人工听审产出的 v2 回执 JSONL（含上述必需字段，真实 `reviewer_id` 与 `review_origin=human`）。
3. 训练正例规模门槛：`gates.json` `min_positive_per_keyword = 600`（每关键词 ≥600 条）。

## 到位后自动链路
```
reviewed 音频 + v2 回执
  → training_data_audit (READY)
  → train_ctc.py REAL_MODE 训练
  → export_positive_events / export_negative_events
  → joint_operating_point + negative57_far_curve
  → retrain_acceptance.py 四门全过（joint / isolation / split / sealed_far）
  → promote
```
