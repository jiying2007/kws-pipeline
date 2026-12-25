# production train root 审查结论（2026-12-25）

## 1. 授权与结论

用户已拍板：**路径 B（三家 ASR 共识）+ 批准按 `plan/train-root-proposal-20261224.md` 评审并新增 production train root**。

按提案第 4 节要求，对 41
（`192.168.1.41:/vsdata/leiwenjun/work/audio_process`）实际源、权利与采集谱系做只读审查后，
**结论：不可新增 train root（`PENDING_EXTERNAL_VERIFICATION` 维持）**。
理由不是工程未就绪，而是无任何可审查的真实证据可写入 `_SOURCE_ROOTS`；
纸面构造 provenance 或把 `source_screen_only` 重标为 `train` 等于伪造安全门禁，
且 `tools/asr_source_resolver.py::_resolve` 明确拒绝角色重标
（`"retained source role cannot be relabeled"`）。

## 2. 审查范围与实测结果

| 检查项 | 范围 | 实测 |
|---|---|---|
| 路径 B 共识回执 | `kws-pipeline` + `kws-pipeline-plan` 14239 个 `.json/.jsonl` | `speech-three-asr-consensus`: **0**；`VERIFIED_SOURCE_TRAIN_LABEL`: **0**；`ctc-training-only`: **0** |
| train source policy | 同上 | `retained-asr-source-policy-v1`: **0**；`allowed_roles` 仅 4 处，全属 English KWS V7 计划，与中文唤醒词无关 |
| provenance.json | 全仓 9 个 | 全部 `source_screen_only`；`research/source-screen32-whisper-v1` 4 个均为 `whisper-screen-failed-*-retention-v1`（`attempts=0`，安装阶段 wheel 403）；唯一 `archives=3` 的 `run-38018029787` 亦为 screen-only |
| 冻结三家 recognizer policy v2 | 全盘文件名 `*consensus*/*review-v2*` | 仅代码/测试/`build/npu-r8/consensus.json`，**0 份**训练准入 policy |
| 三家 ASR 运行时 | `build/` + `research/qwen6_asr/model-locks.json` | qwen3-asr 模型在 `build/qwen3-asr-20260928/model`；sherpa zipformer 在 `build/asr-standard-20260928`；Whisper `small.pt` 未落地；SenseVoice 独立模型目录未见 |

## 3. 契约边界（为何不能程序化补齐）

- `tools/asr_source_resolver.py` 文件头：*"There are no production train roots today.
  Adding one requires a reviewed code change after its actual source, rights and
  capture provenance are checked."* `_resolve` 逐项校验 provenance 的
  `executed_head_sha`/`run_id`、`archives` 的 `archive+member` 精确字节哈希、
  `source_policy.allowed_roles=["train"]`、`human_gold=false`、三家 recognizer policy
  v2 与 `human_review_history` / `human_observation_history` 保留字节一致。
- `tools/asr_native_contracts.py` 文件头：*"They do not load models, create
  observations, authenticate captures, or grant training admission. ... Effective
  summaries must be measured from the resolved runtime/config/tokenizer, not
  synthesized from this validator."*
- `tools/speech_asr_consensus.py::admission_from_consensus()` 在无
  `verification_context` 时固定返回 `PENDING_EXTERNAL_VERIFICATION`
  （`ctc_training_allowed=false`）。
- `plan/reviewed-data-gap-20261223.md` 已记录：*"receipts are supplied, never
  generated"*。

## 4. 解锁所需的具体输入（按优先级）

1. **真实源/权利/采集谱系归档**：含唤醒词的目标音频及其 `license_id` +
   `rights_evidence_sha256`、`source_id`/`file_sha256`/`pcm_sha256`/
   `source_family_id` 谱系；归档与 `provenance.json` 精确到 `archive+member` 字节哈希。
   - 不能复用 AISHELL-1（已固定为 sealed，训练会破坏隔离门禁）。
   - 不能复用 `source_screen32` 现有 provenance（明确 `source_screen_only`）。
2. **冻结三家独立 recognizer policy v2**：`qwen3-asr-transformers-greedy` /
   `sensevoice-full-input-greedy-ctc` / `openai-whisper-decode-short`，
   `provider_id`/`model_id`/`model_family` 互异，`native_decode_config` 与
   effective summary 由真实 runtime 实测，无 prompt/hotwords。
   - 需先补齐 Whisper `small.pt`（`research/qwen6_asr/model-locks.json`）
     与 SenseVoice 模型资产。
3. **三家真实完整转写一致输出** → `speech-three-asr-consensus-v1/v2` 记录，
   每关键词（`你好小窝` / `小窝小窝`）≥600 正例。
4. 上述齐备后，才在 `tools/asr_source_resolver.py::_SOURCE_ROOTS` 提交一次
   reviewed code change，并跑：
   `training_label_source_preflight.py → run_retrain_chain.py` 四门全绿才 promote。

## 5. 已完成且不受阻塞的部分

- main `19f3035`：迭代基础、C runtime 一键 sealed FAR 链、四门候选模型绑定、
  解锁后一键重训编排；129 tests OK；main CI 12/12；aiot22 8 项契约全绿。
- 一键链 `plan/run_retrain_chain.py` 已就绪，自动把 sealed FAR 链的
  `model_sha256` 转发为四门验收的 `--expected-model-sha256`。
