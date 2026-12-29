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

- main `e911d14`：迭代基础、C runtime 一键 sealed FAR 链、四门候选模型绑定、
  解锁后一键重训编排；129 tests OK；main CI 12/12；aiot22 8 项契约全绿。
- 一键链 `plan/run_retrain_chain.py` 已就绪，自动把 sealed FAR 链的
  `model_sha256` 转发为四门验收的 `--expected-model-sha256`；新增
  `--evidence-dir`，并闭环 preflight 路径 B 的 live train-root 门禁
  （结构合法但无 train root 的共识不再误报 READY）。132 tests OK。

## 6. 补充盘点：41 本地未跟踪 pilot 资产（12-25 追加）

41 仓库另有 25 项未跟踪/未提交本地文件，构成一条独立的「小窝双词科研语料试验」
工作流。逐项核查后**同样不可作 train root 或路径 A/B 回执**：

| 资产 | 实测 | 不可准入原因 |
|---|---|---|
| `configs/research/xiaowo-corpus-pilot-v1.json` + `docs/XIAOWO_CORPUS_PILOT.md` | 288 计划单元；实际 16 条 screen32 双路/四路筛查；`purpose: noncommercial-research` | 用途非产品训练；16 条全待人工听审；三家一致仅 5/16 |
| `research/source-screen32-v1/evidence/run-38018029787/generation/tts` | 32 个生成 WAV；`build/xiaowo-corpus-cpu-v1/xiaowo-corpus-v1-retained.json` 与 `xiaowo-qwen17-batch4-receipt.json` 在；`build/private-pilot/` 不存在 | provenance 为 `source_screen_only`；生成文本与 ASR 分歧（如 `screen32-004`「小吴小吴」、`006`「小窝小窝」待复听） |
| `docs/PCR02_PAIRED_HUMAN_CAPTURE.md` + `tools/codex_assets/pcr02_paired_capture.py` | 12 人 × 2 会话 × 6 短语 × 2 遍 = 288 条采集任务计划；`/restricted/pcr02/wav` 未落地 | 仅有采集表；工具明示「结构验证不证明实际说话人身份、实际路由、授权真实性或人工标签质量」 |
| `docs/XIAOWO_ACCENT_RECALL.md` | 146 条成对板端事件重算；真人口音正例召回 `NOT_MEASURED` | 无真人标签 |
| 全部 `audio-review.jsonl` | `software-closure-.../scene-train` 6 条 + `qwen3-reviewed-v1` 20 条 + `qwen3-stage2` 20 条 = 46 条 | 全部 `speech-like-audio-review-v1`；`speech-like-audio-review-v2` **0 条** |

因此，即使计入 41 上全部未跟踪 pilot 产物，路径 A 与路径 B 的合法回执数仍为 0，
且不存在 `allowed_role="train"` 的 provenance 或权利证据。审查结论不变。

### 6.1 路径 B 规模化的实际前置条件（基于 41 现状）
1. 将 `purpose` 从 `noncommercial-research` 升级为经授权的产品训练用途，并给出
   对应 TTS 模型/音色/生成数据的 `license_id` + `rights_evidence_sha256` 归档。
2. 把 16 条 pilot 扩到每关键词 ≥600 正例（合计 ≥1200 条目标词音频 + 负例），
   保留逐条 `wav_sha256`/`pcm_sha256`/`frame_count`/生成条件/音色来源。
3. 补齐 Whisper `small.pt`（`research/qwen6_asr/model-locks.json`）与 SenseVoice
   模型，冻结三家 recognizer policy v2 并由真实 runtime 实测 effective summary。
4. 用 `tools/codex_assets/xiaowo_corpus_pilot.py audit` + `tools/active_asr_selective.py`
   取得三家一致完整转写；分歧条目进待复听，不得计为共识。
5. 以上述真实归档生成 `provenance.json`，经人工审查后新增 `_SOURCE_ROOTS` train root。
