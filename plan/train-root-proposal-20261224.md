# 真实重训解锁提案：production train root 评审（2026-12-24）

## 1. 唯一剩余硬阻塞

`tools/asr_source_resolver.py::_SOURCE_ROOTS` 目前只有 2 个 `source_screen_only` 根，
**没有 `allowed_role="train"` 的 production train root**：

- `speech_asr_consensus.admission_from_consensus()` 在没有 `verification_context` 时
  只返回 `PENDING_EXTERNAL_VERIFICATION`（`ctc_training_allowed=false`）；
- `validate_consensus_admission(for_training=True)` 要求 `ctc_training_allowed=true`；
- 解析器注释明示：*"There are no production train roots today. Adding one requires a
  reviewed code change after its actual source, rights and capture provenance are
  checked."*

结论：这是刻意的安全门禁，不能也不应程序化绕过；需要人工审查源/权利/采集谱系后
提交一次 control-plane 代码变更。

## 2. 两条合法训练标签路径（二选一，41 实测回执均为 0）

| 路径 | 回执 | 边界 |
|---|---|---|
| A 人工 v2 听审 | `speech-like-audio-review-v2` | 可作评估/资格金标 |
| B 三家 ASR 共识 | `speech-three-asr-consensus-v1/v2` | 训练专用；`qualification_allowed=false`、`evaluation_gold_allowed=false` |

## 3. 路径 B 基础设施（已就绪，未冻结 policy）

- 三家 native adapter（`tools/asr_native_contracts.py`）：
  `qwen3-asr-transformers-greedy` / `sensevoice-full-input-greedy-ctc` /
  `openai-whisper-decode-short` —— family 互异，config 冻结且无 prompt/hotwords。
- 批处理：`tools/active_asr_batch.py`（`MODELS=("qwen06","sensevoice","whisper")`）+
  `tools/active_asr_selective.py`（two audio-only primaries + predeclared selective Whisper）。
- 资产：qwen3-asr 模型在 `build/qwen3-asr-20260928/model`；sherpa zipformer 在
  `build/asr-standard-20260928`；Whisper small 需 `setup_asr_runtime.py` 按
  `research/qwen6_asr/model-locks.json` 下载。

## 4. 待人工审查的变更（建议）

文件 `tools/asr_source_resolver.py`，在 `_SOURCE_ROOTS` 新增一项：

```python
_SourceRoot(
    "<root-id>",
    "<trust_root_commit 40hex>",
    "<provenance.json 相对路径>",
    "<provenance_sha256>",
    "train",
    CAPTURE_CONTRACT,  # explicit-complete-asr-capture-v1
)
```

`provenance.json` 必含（`resolve_source_context` 逐项校验）：

- `repository = "jiying2007/kws-pipeline"`；
- `run_id`（int ≥ 1）与 `executed_head_sha`（40 hex）；
- `archives`：保留的源/权利/模型/配置/采集归档，按 `archive + member` 精确寻址；
- bindings：`source_policy` → `retained-asr-source-policy-v1`，须
  `allowed_roles=["train"]`、`human_gold=false`、`source_provenance` 与记录一致；
- 三家 recognizer policy v2：`provider_id/model_id/model_family` 互异，
  `native_decode_config` 由真实 runtime 解析（不可纸面伪造），
  `frozen_before_recognition=true`、`target_conditioning_allowed=false`；
- 每条记录：`source_provenance.synthetic`（bool）→ `synthetic-speech` 或
  `recorded-speech`，`source_role="train"`，`license_id` + `rights_evidence_sha256`；
- `human_review_history` / `human_observation_history` 与保留字节一致。

## 5. 解锁后自动链路（一键编排，全部已验证可用）

`plan/run_retrain_chain.py` 串联下面 7 步，任一步失败即诚实停止并落 `chain-summary.json`；
自动把第 6 步的 `model_sha256` 转发给第 7 步的 `--expected-model-sha256`，
杜绝误用冻结 gate57 旧报告串档。该脚本**不创建标签、不绕过 train root、不 promote**。

```bash
python3 plan/run_retrain_chain.py \
  --labeled <labeled.jsonl> --train-audio-base <train-wavs> \
  --tokens keywords/tokens.example.txt --keywords keywords.tsv \
  --sealed-manifest <sealed-manifest.jsonl> --sealed-wav-root <wav-flat> \
  --runtime <build>/kws_raw_stream --out-dir <run-out> \
  [--reviews <v2.jsonl> | --consensus <consensus.jsonl>] \
  [--evidence-dir <KWS_ASR_EVIDENCE_DIR>] \
  --joint-report <joint.json> --isolation-report <isolation.json> \
  --split-report <split.json> --record <record.json>
```

分步等价链路（各步判定均由归属模块负责）：

1. `plan/training_label_source_preflight.py` → READY（每关键词 ≥600 正例；
   路径 B 还须 `--evidence-dir` / `KWS_ASR_EVIDENCE_DIR` 且 live resolver
   解析到已评审 train root，否则诚实 `PENDING_EXTERNAL_VERIFICATION`）
2. `plan/build_train_manifest.py` → `plan/training_data_audit.py` → `verdict=READY`
3. `training/train_ctc.py`（CPU torch 2.4.1，venv `_scratch/venv-kws-diag`）
4. `training/export_model.py` → `model.kwm`（KWSP 产品包）
5. `plan/run_ctc_c_far_chain.py`（C runtime 一键链：AISHELL 179.38h sealed 全量，
   导出 `export_ctc_c_events.py` → `negative57_far_curve.py` → `sealed_far_gate.py`；
   校验 curve 的 `source_events_sha256` 与 `model_sha256` 双重绑定）
   —— 注意：`plan/run_sealed_far_chain.py` 仅适用于冻结的 gate57 ONNX 模型，
   重训的 5-token CTC 模型必须走 C runtime 链，两者置信度语义不同。
6. `plan/retrain_acceptance.py` 四门全绿（joint / isolation / split / sealed_far），
   并必须传 `--expected-model ctc_c_runtime --expected-model-sha256 <sha256(model.kwm)>`
   做候选模型身份绑定。

## 6. 本轮非阻塞侧已完成

- 四门全绿 CLI 演练（41）：4 门齐备 → `valid=true` / RC=0；
  撤 `sealed_far` → `valid=false`（`sealed far report missing`）/ RC=1。
- 磁盘：删除 AISHELL 下载缓存 tarball（`data_aishell.trmal.tgz` 15G +
  残片 26M），`/vsdata` 105G → 120G（97%）；解压产物 141925 wav 与全部
  manifest/report 保留。
