# W1：生成意图正例、未标记语音一致性、程序非语音

本目录实现独立的 `W1-positive-intent-unlabeled-consistency-v1` 研究臂。它训练真实的两个 43,876 参数候选模型，导出真实 C11 参数包，实际回放四个留源声型。语音证据保持 `UNKNOWN`；本臂不签发 machine-silver、E1-B、G5 或产品资格。这里没有估计未标记类先验，不能称为风险无偏的 nnPU 方法。

原 `exploration/source_evidence.py`、`snapshot.py`、`train.py` 和正式 G5 验证器保持不变。新 manifest 为 `kws-weak-intent-trained-model-v1`；正式 scored binding 验证器应拒绝此 schema。低层 `en_v7_kws_scored_init/feed` 是公开研究 API，本目录的 C11 harness 用它执行完整声学前向和 scored 状态机，不制造正式资格绑定。

## 固定设计

| 项目 | 规则 |
| --- | --- |
| 语音母本 | 两家族，各 4 TRAIN + 2 HOLDOUT 物理声型根；全 12 根和排除名册传递去重 |
| 条件 | 每根 MERO、VOSEN、MIRO、NERO、MEMO、BOSEN_S、BOSEN_Z、VOZEN、OPEN_HEY、OPEN_PLAIN、HEY、PARTIAL 各一次 |
| 总数 | 96 TRAIN + 48 HOLDOUT，完整 144 行固定名册 |
| 部分词 | 各家族各角色中 MERO/VOSEN partial-family 数相等 |
| 拟合 | MERO 75001、VOSEN 75002；两个独立模型/优化器，各 2048 更新 |
| 预算 | 本臂 2 fits/4096 更新，同时计入原全局 16 fits/32768 更新；不得新建空账本清零 |
| 权重选择 | 固定最终 2048；192/512/1024 仅留训练检查点，不按 HOLDOUT 选权重 |
| 参数 | AdamW lr=0.00012、weight_decay=0.001、clip=5、单 CPU 线程、确定性训练 |
| 前端 | 原 PCM16/16k/FFT512/Hann400/hop160/40-Mel，归一化仅由 TRAIN 算出 |
| 工作点 | 预登记完整序列 score≥0、completion margin≥0、窗口 3–160 帧、cooldown=16000 samples；不从 HOLDOUT 选点 |
| 失败 | 无自动重试；一旦 fit 分配便消耗全额更新预留；失败保留原始日志 |

每步轮转一个 TRAIN 声型，从本候选意图取弱正例，从其他 11 个语音条件轮转取未标记语音，并独立产生程序非语音。损失为：

```text
0.5 × (weak-positive CTC/margin loss + procedural-nonspeech blank/margin loss)
+ 0.05 × two-view softmax consistency
```

未标记语音仅做保持时轴的轻增益和独立程序噪声双视图；一致性为对称 stop-gradient 的 softmax 均方差。它不调用 CTC/blank 监督，不产生伪负标签。另一候选词同样属于未标记语音。本候选意图是弱正例，不是声学真值。最需警惕的失败是模型只学到 speech-vs-noise，故留源报告必须展示全部 12 个生成意图条件。

## 1. 准备、审核并冻结真实来源设计

所有 `{path, sha256}` 路径相对 `--root`，文件须存在、非链接且真实摘要相符。`source_exclusions` 必须引用真实旧祖先证据，不能省略后默认新声型。原生 speaker map 可为 FastPitch 的 `VCTK_pNNN → SID` JSON，或 Paddle 的 `pNNN SID` 文本。

设计骨架（此片段不构成可执行完整名册；`p900` 是虚构示例声型）：

```json
{
  "schema": "kws-weak-intent-design-v1",
  "study_id": "w1-new-source-study",
  "source_exclusions": {"path": "source-exclusions.json", "sha256": "ACTUAL_FILE_SHA256"},
  "generation_output_directory": "w1-native-attempts",
  "runtimes": [{
    "engine_family": "ACTUAL_ENGINE_FAMILY",
    "acoustic_model": {"path": "assets/model", "sha256": "ACTUAL_FILE_SHA256"},
    "vocoder_model": {"path": "assets/vocoder", "sha256": "ACTUAL_FILE_SHA256"},
    "runner": {"path": "source_runner.py", "sha256": "ACTUAL_FILE_SHA256"},
    "assets": [{"path": "pcm_conversion.py", "sha256": "ACTUAL_FILE_SHA256"}]
  }],
  "sources": [{
    "source_id": "engine-p900", "engine_family": "ACTUAL_ENGINE_FAMILY", "role": "train",
    "ancestor_ids": ["vctk-speaker:p900"], "speaker_key": "p900", "native_sid": 0,
    "speaker_map": {"path": "original_speakers.json", "sha256": "ACTUAL_FILE_SHA256"}
  }],
  "rows": [{
    "row_id": "engine-p900-MERO", "source_id": "engine-p900", "condition_id": "MERO",
    "generation_intent": "MERO", "native_input_ids": [1, 2, 3], "seed": 123
  }]
}
```

真实 native IDs/SID 必须从已固定原生词表和 speaker map 得到，示例数字不可当作实际请求。完整设计须有 2 runtimes、12 sources、144 rows。`PARTIAL` 行另含 `partial_family`。

排除文件 schema 为 `kws-weak-intent-excluded-ancestors-v1`，含非空 `ancestor_ids` 和 `input_manifests: [{path,sha256}]`。验证器重读原始祖先字段、旧 VCTK 清单与保守排除清单，并检查本批没有复用。

全局预算审计 schema 为 `kws-dualwakeword-global-budget-audit-v1`，必须有 `ledger_absolute_path`、`global_max_fits:16`、`global_max_updates:32768`、明确的 `historical_target_fits`/`historical_target_updates`/`implementation_fixture_updates`，以及真实历史文件 `evidence`。已有旧目标拟合通过审计计入余额，不隐式归零。新 fit 台账共享 `.allocation-lock` 并留下 `fit-*.json`。

```bash
python research/english_kws_v7/weak_intent/protocol.py freeze \
  --design DESIGN.json --root /ABS/WORKSPACE \
  --ledger /ABS/WORKSPACE/continuation-20261209/global-training-ledger \
  --budget-audit /ABS/WORKSPACE/continuation-20261209/GLOBAL-TRAINING-BUDGET-AUDIT.json \
  --budget-audit-sha256 "$BUDGET_AUDIT_SHA256" --output PROTOCOL.json
```

生成目录必须尚不存在或为空。冻结结果绑定代码、来源设计、模型/runner/配置资产、全局账本与初始预算审计。首条原生生成前固定其输出文件 SHA。冻结后修改代码/设计需新前瞻身份，不能把已生成结果改写成使用新规则的前瞻证据。

## 2. 原生回执与语料接口

语料 schema 为 `kws-weak-intent-corpus-v1`，包含固定 `protocol_sha256` 和全部 144 行。每行：

```json
{
  "row_id": "engine-p900-MERO", "source_id": "engine-p900", "role": "train",
  "engine_family": "ACTUAL_ENGINE_FAMILY", "ancestor_ids": ["vctk-speaker:p900"],
  "condition_id": "MERO", "generation_intent": "MERO",
  "evidence_status": {"MERO": "UNKNOWN", "VOSEN": "UNKNOWN"},
  "outcome": "returned",
  "generation": {"path": "attempt/returned.json", "sha256": "ACTUAL_FILE_SHA256"},
  "wav": {"path": "attempt/audio.wav", "sha256": "ACTUAL_FILE_SHA256"},
  "pcm_sha256": "ACTUAL_PCM_SHA256", "pcm_samples": 32000
}
```

原生每次尝试必须有 `request.json`、`started.json`、`acoustic-started.json`、`vocoder-started.json`、两份 `*-first-return.json`、`returned.json`、实际 `input_ids.npy`/`speaker_id.npy`/`mel.npy`/`acoustic.npy`/`vocoder.npy`/WAV。`np.load` 禁止 pickle。

验证器同时核验：请求与 frozen design、实际 integer tensor 与 IDs/SID、原生 speaker-map 摘要、组件开始与首返回 hash 链、完整 mel/全 waveform 的 dtype/shape/内容摘要、两组件真实 feed 文件。FastPitch mel transpose 的每个元素会重算对比；Paddle identity 同样逐元素比较。不能只提供 `verified: true`、模型名字或“已调用”字符串。

原生浮点波形到 16k PCM 使用固定 SciPy `resample_poly`（Kaiser 5、constant zero padding、按采样率 gcd 化简），先转 float64，再 `rint(clip(y,-1,32767/32768)*32768).astype('<i2')`。不峰值归一化、不裁尾、不伪造 WAV 头。验证器重算并逐字节比较实际 PCM，绑定转换程序文件及 SciPy 版本。

原生返回 schema `kws-native-tts-returned-v1` 必须为 `RETURNED`、1 logical attempt、2 component attempts/returns、0 retry、UNKNOWN evidence，原始 native waveform 不超过 8 秒。当前 W1 前瞻策略要求全部 144 行状态均为 returned 后才消费任何 fit；训练器只检查 HOLDOUT 状态与摘要元数据，不打开其 PCM/原生数组。所执行角色仍须有完整真实 native 回执。生成失败、超时、未派发等保留在完整语料名册中，使本登记 cohort 停止且不消费 fit，不能自动补样、换根或制造 native success。生成完整性不表示发音支持率通过。

## 3. 两次实际拟合

两个候选必须使用同一 frozen protocol/corpus，输出目录不可已存在。训练器仅打开 TRAIN 波形/原生张量；HOLDOUT 只读固定元数据和摘要，不读其 PCM 或声学数组。

```bash
python research/english_kws_v7/weak_intent/train.py \
  --protocol PROTOCOL.json --protocol-sha256 "$PROTOCOL_SHA256" \
  --corpus CORPUS.json --corpus-sha256 "$CORPUS_SHA256" --root /ABS/WORKSPACE \
  --candidate MERO --output NEW_MERO_MODEL --max-seconds 7200

python research/english_kws_v7/weak_intent/train.py \
  --protocol PROTOCOL.json --protocol-sha256 "$PROTOCOL_SHA256" \
  --corpus CORPUS.json --corpus-sha256 "$CORPUS_SHA256" --root /ABS/WORKSPACE \
  --candidate VOSEN --output NEW_VOSEN_MODEL --max-seconds 7200
```

没有可替换的 `--ledger` 参数，实际 ledger 来自冻结协议。每次拟合完成后，从真实保存的 `candidate.pt` 以 `weights_only=True` 重新加载、输出 `candidate.npz` 和 216,960 字节 `candidate.kwv7`；对全部 96 TRAIN PCM 做实际 PyTorch/C11 logits 比较，atol/rtol=0.0002。逐条 native logits、frames、callbacks 及原始 receipts 保留在 `native-train-parity/`，不能用夹具通过记录代替。

主要产物包括四个 checkpoint、候选权重和 pack、`TRAINING_TRACE.json`、`NATIVE_BUILD.json`、`EXPORT_PARITY.json`、`MODEL_MANIFEST.json`、`RETURNED.json`。如果任一步失败，写 `FAILED.json`，本次预算保持已消费。正常状态为 `WEAK_INTENT_FIT_COMPLETE_NOT_QUALIFIED`。

## 4. 一次独立留源读出

只有两个候选的真实 2048 更新、checkpoint/pack 和导出对齐均完成后，才允许任一候选打开 HOLDOUT。各候选在原全局 ledger 生成唯一 `holdout-MERO.json`/`holdout-VOSEN.json` claim；失败也不自动重新读出。

```bash
python research/english_kws_v7/weak_intent/replay.py \
  --protocol PROTOCOL.json --protocol-sha256 "$PROTOCOL_SHA256" \
  --corpus CORPUS.json --corpus-sha256 "$CORPUS_SHA256" --root /ABS/WORKSPACE \
  --model-directory NEW_MERO_MODEL --model-manifest-sha256 "$MERO_MODEL_MANIFEST_SHA256" \
  --output NEW_MERO_HOLDOUT --max-seconds 7200
```

VOSEN 对应另一模型及新的输出。每模型实际执行 48 条 HOLDOUT 语音 + 12 条程序非语音控制（每条 2 秒）C11 前向。程序控制为 8 条全新种子噪声和 4 次同一个固定全零静音控制；静音重复不计作独立样本泛化。TRAIN 全部程序种子区间与 HOLDOUT 区间必须不相交。native runner 在 C11 中完成声学和 scored 状态机；Python 用相同实际 logits 重放同一点，逐帧检查 score、margin、状态、样本钟及最终回调一致。固定点不调阈值。

`READOUT.json` 给出逐行真实原始事件、候选 × 生成意图的 planned/returned/triggered/event 数，以及分数分布；source/engine 字段可用于声型分层。报告明确 UNKNOWN、无独立词尾、不提供语音真值 FRR 或整轨非目标 FA/h。程序非语音的行为不能外推到电视/音乐/连续口语。所有留源触发与失败都须报告，不能只展示本词命中。

此结果可以证明权重、导出和 native 路径实际运行，并测量新声型上的生成意图一致性；是否识别了正确发音、是否满足真实产品误唤/远场指标，仍需独立来源与整轨/实板证据。

## W1R v2：保留原始短输入的独立恢复协议

W1 v1 的 WAV reader 与共享训练前端要求至少 6400 个采样点。这个合同下限比实际 FFT512、hop160 和三个不同 CTC 标签所需的几何下限更长：完整帧数为 `1 + floor((N − 512) / 160)`，因此 `N = 832` 正好有 3 帧，能够容纳 `[1,2,3]` 的 CTC 路径。W1R 为已完整生成、仅因该最短输入检查而未通过 custody 的固定语料提供单独版本；它属于**生成后、首次拟合前的透明协议修订**。它不会把原失败记录改成成功。

| 身份 | W1 v1 | W1R v2 |
| --- | --- | --- |
| 协议 schema | `kws-weak-intent-protocol-v1` | `kws-weak-intent-recovery-protocol-v2` |
| 研究臂 | `W1-positive-intent-unlabeled-consistency-v1` | `W1R-short-input-native-pcm-v2` |
| 语料 schema | `kws-weak-intent-corpus-v1` | `kws-weak-intent-recovery-corpus-v2` |
| 模型 schema | `kws-weak-intent-trained-model-v1` | `kws-weak-intent-recovery-trained-model-v2` |
| WAV / 前端下限 | 原 6400 样本要求 | 832 样本、3 个完整前端帧 |
| 实际原生生成身份 | 原 source protocol SHA | 同一个原 source protocol SHA；新 training protocol SHA 单列 |

v1 的 reader 默认值和共享强训练器保持原规则。v2 的弱研究前端独立实现相同的 Hann400/FFT512/hop160/40-Mel/`center=False` 数值公式，参数形状、模型、优化器、目标函数、种子、固定最终权重、工作点及真实 C11 内核不变。恢复不对原 PCM 补零、剪裁、变速、重新合成或弃样；完整 144 行的顺序、来源、角色、意图、原始回执和 WAV/PCM 摘要必须与原两份语料清单完全相同。语音证据仍为 `UNKNOWN`。

恢复请求只包含以下文件引用，均为相对 `--root` 的真实 `{path,sha256}`：

```json
{
  "schema": "kws-weak-intent-recovery-request-v2",
  "source_protocol": {"path": "ORIGINAL-PROTOCOL.json", "sha256": "ACTUAL_SHA256"},
  "source_custody_input": {"path": "original/SOURCE_CUSTODY_INPUT.json", "sha256": "ACTUAL_SHA256"},
  "incomplete_corpus": {"path": "original/INCOMPLETE_CORPUS.json", "sha256": "ACTUAL_SHA256"},
  "failed_terminal": {"path": "original/TERMINAL.json", "sha256": "ACTUAL_SHA256"},
  "custody_stderr": {"path": "original/custody.stderr.log", "sha256": "ACTUAL_SHA256"},
  "source_configuration": {"path": "ORIGINAL-SOURCE-CONFIG.json", "sha256": "ACTUAL_SHA256"},
  "original_implementation_retention": {"path": "ORIGINAL-IMPLEMENTATION-RETENTION.json", "sha256": "ACTUAL_SHA256"}
}
```

原实现保留清单 schema 为 `kws-w1-original-implementation-retention-v1`。它的 `original_protocol` 引用原协议，`files` 完整覆盖原协议的 `implementation_sha256`：每项含原 repo 相对 `path`、相对 workspace 的 `retained_path`、原 `sha256` 与 `bytes`。验证器逐个读取保留的真实源码字节，不把修订后的文件冒充旧实现。原 source config/design、全局预算审计、原 `FAILED_NO_RETRY`、原 custody 错误及全分母均继续核验。

```bash
python research/english_kws_v7/weak_intent/protocol.py freeze-recovery \
  --request W1R-RECOVERY-REQUEST.json --request-sha256 "$RECOVERY_REQUEST_SHA256" \
  --root /ABS/WORKSPACE \
  --output W1R-TRAINING-PROTOCOL.json --corpus-output W1R-CORPUS.json
```

此操作不调用模型。它锁住原全局账本，核实历史目标 fits/updates 为零且没有新 fit/holdout 记录；随后对 TRAIN 与 HOLDOUT 全部原始请求、两级首返回、实际张量、mel 交接及完整 native→PCM 转换做真实核验，全部通过才写两个新文件。`recovery.pre_fit_zero_audit` 保存这次冻结时的零拟合快照，`original_rows_sha256` 固定有序行对象。原失败文件保留在原路径，新协议和新语料写到新路径。

后续 `validate_protocol` 的 recovery 检查只读取来源元数据、保留源码及配置资产，不打开语料 WAV 或 native 数组。`validate_corpus(..., role='train')` 只对 96 条 TRAIN 执行音频/张量验证，HOLDOUT 的首次 KWS 前向仍须等两个独立 fit 完成。独立 custody 阶段读过 HOLDOUT 音频不构成训练、模型选择或留源 KWS 读出。

训练与回放使用前述同一 CLI，替换成新 W1R protocol/corpus 的实际文件 SHA 和全新输出目录。模型 `candidate_id` 后缀变为 `-w1r`，manifest 同时记录原 `source_protocol_sha256`、新 `training_protocol_sha256` 和恢复绑定的摘要。`reserve_fit` 将 W1/W1R 两个身份合并计入同一 2 fits/4096 更新限额，同时继续占用原 16 fits/32768 更新全局额度；版本变更不会重新分配预算或允许重试。正式 G5 继续拒绝两个弱研究模型 schema。

## 验证范围

```bash
python -m unittest tests.test_english_kws_v7_weak_intent -v
```

小测试验证 UNKNOWN 不进 blank、双视图梯度、全局预算不重置、源根/SID 拒绝、两级原生数组与重采样防篡改、弱 schema 被正式 G5 拒绝，以及非语音零权重 C11 解析夹具。夹具测试没有目标模型优化更新或 TTS 调用；任何测试通过都不能记成实际训练或来源资格成果。

W1R 回归还验证 831 拒绝、832→3 帧、原 v1 仍拒绝短波形、完整长度前端与共享公式逐元素一致，以及解析构造的 Mel 透传参数在实际 C11 中得到同一短输入输出。该参数包由手写恒等映射和零记忆权重构成，不是训练权重。元数据防读测试不创建任何 HOLDOUT WAV/native 文件，确认协议校验与 TRAIN 路径能保持隔离，并拒绝改序行、改写原失败身份、替换旧 source SHA 和篡改保留源码。
