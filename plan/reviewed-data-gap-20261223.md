# 真实重训训练标签源缺口盘点（2026-12-23）

## 结论
当前唯一剩余非工程阻塞：**无任何 REAL_MODE 训练标签回执**。
旧方案 5 模型在独立 AISHELL sealed 上全 `NO_OPERATING_POINT` 已确认必须重训；
重训链路（训练器、venv、manifest 工具、四门验收）全部就绪，但产品准入
（`tools/source_lineage_admission.validate_admission(mode=REAL_MODE)`）不接受
合成/fixture 数据。

## 两条合法标签权威（二选一即可进训练）
`validate_admission` 在 REAL_MODE 下按 `has_machine_consensus(admission)` 分支，
明确支持两条路径：

| 路径 | 权威模块 | 回执类 | 边界 |
|---|---|---|---|
| A. 人工 v2 听审 | `tools/speech_label_admission.py` | `speech-like-audio-review-v2` | 唯一可作评估/资格金标 |
| B. 三家 ASR 共识 | `tools/speech_asr_consensus.py` | `speech-three-asr-consensus-v1/v2` | **训练专用**，`qualification_allowed=false`、`evaluation_gold_allowed=false`、`split_role=train` |

两者共同要求：`source_id`/`file_sha256`/`pcm_sha256`/`source_family_id` 谱系绑定、
`allowed_purpose=ctc-training-only`、`actual_text`↔`actual_tokens` 一致、
canonical keyword 目标；路径 A 另需 `review_origin=human`、`review_revision` 链、
`acoustic_complete`/`speech_present`；路径 B 另需三家独立 provider/model/family
的冻结 recognizer policy（无热词/提示）+ 三家一致完整转写 + 源认证。
模块自述："receipts are supplied, never generated" —— 不可程序化伪造人工听审或 ASR 原始输出。

## 41 实测盘点
| 资产 | 类别 | 规模 | 可用于 REAL_MODE |
|---|---|---|---|
| `qwen3-reviewed-v1/audio-review.jsonl` | `...-v1` | 20 行 | 否（v1，且缺 pcm_sha256 等 v2 字段） |
| `qwen3-stage2-audio-review.jsonl` | `...-v1` | 20 行 | 否 |
| `build/review-packs/*.zip` | v1 review.html/index.json | 128 / 20 音频 | 否 |
| 全仓 `speech-like-audio-review-v2` | 仅 docs/tools/tests 定义 | 14 文件，**0 数据回执** | 否 |
| 冻结三 ASR recognizer policy | — | **0 份** | 否 |
| 三家 ASR consensus 记录 | — | **0 条** | 否 |
| ASR 运行时素材 | sherpa-onnx zipformer / qwen3-asr / whisper 候选 | 有，未冻结成 policy | 需冻结 + 源认证 |

## 解锁条件（需用户提供其一）
1. **路径 A**：人工听审产出的 v2 回执 JSONL + 对应音频归档（真实 `reviewer_id`、`review_origin=human`）。
2. **路径 B**：冻结的三家独立 ASR policy（各自 `model_sha256` + 解码配置哈希）+ 三家完整转写输出 + 源认证，产出 `VERIFIED_SOURCE_TRAIN_LABEL` 共识记录。
3. 任一路径均须满足 `gates.json` `min_positive_per_keyword = 600`（关键词 1、2 各 ≥600）。

## 可执行预检
```bash
python3 plan/training_label_source_preflight.py \
    --reviews <v2-review.jsonl> --consensus <consensus.jsonl> \
    --gates plan/gates.json --out <preflight.json>
```
逐条调用权威 validator（`latest_review` / `validate_consensus_record`），按
keyword 统计 accepted 正例并对照门禁；空输入诚实 FAIL，不空转报绿。

## 到位后自动链路
```
REAL_MODE 回执（A 或 B）
  → training_data_audit (READY)
  → train_ctc.py 训练
  → export_positive_events / export_negative_events
  → joint_operating_point + negative57_far_curve
  → retrain_acceptance.py 四门全过（joint / isolation / split / sealed_far）
  → promote
```
