# KWS R1：/r/-/m/ 与 /v/-/b/ 关键辅音干预研究

日期：2026-12-11  
仓库：`jiying2007/kws-pipeline`  
研究 ID：`KWS-PHONETIC-INTERVENTION-R1-20261211`  
状态：`PREPARED_NOT_DISPATCHED`

## 1. 研究目标

先解决 Hey Mero 的 /r/↔/m/，再解决 Hey Vosen 的 /v/↔/b/。/s/↔/z/ 暂不进入本轮生成和训练。

最终验收不是目标触发率单独上升，而是两个独立模型都能在未暴露声源上：
- 接受自己的完整目标词；
- 拒绝对应的一音素近音；
- 拒绝残词、孤立 Hey、普通句和非语音；
- 在不同合成引擎与新声源上保持上述区分。

本轮先判定错误发生在生成端、音素观察端还是 KWS 识别端。来源未获得机器证据支持前，不生成训练标签、不启动新拟合。

## 2. 现有证据与边界

### 2.1 W11 新声源结果

W11 科研报告显示，原始解码器在 N5 开发面板上：
- MERO 原音：目标触发 1/16，近音触发 1/48；
- VOSEN 原音：目标触发 2/16，近音触发 5/48；
- VOSEN 的 T3 滚窗提高到 9/16 目标触发，同时近音升至 13/48。

滚窗不能作为解决方案：它改善目标触发，却同时放大近音误触发。N5 已暴露，只能作开发诊断，不能作独立确认集。

### 2.2 本轮只读复算的 W11 logits 结果

从已保存 W11_N5 原始序列分数中，按同一 PCM 比较目标词与一音素近音。使用 whole-original 视图；不新增模型推理。

| 模型 | 目标输入上目标-近音分数为正 | 近音输入上目标-近音分数仍为正 |
|---|---:|---:|
| MERO | 16/16 | 16/16 |
| VOSEN | 16/16 | 16/16 |

这里的分数是同一输入上完整 CTC 序列 log probability 的差，不是准确率或发音真值。它说明 W11 在这批已暴露波形上存在明显目标偏好：即使生成请求是 MEMO 或 BOSEN_S，模型仍偏向自己的目标序列。

### 2.3 N5 原始波形的探索性信号特征

对 N5 已暴露的 64 条开发 PCM 做只读 CPU 特征分析，按引擎与命名声源配对；时间窗依赖 TTS 原生 token 预计时长，不是独立音素对齐。

初步线索：
- MERO/MEMO：Paddle 的 F3 中位数差异比 FastPitch 明显；FastPitch 的 F3 变化接近零。F3-F2 差异方向在两引擎均多数符合 /r/ 的 rhoticity 预期，但仍有声源间波动。
- VOSEN/BOSEN_S：Paddle 的 token 窗口周期性与高频能量差异方向较一致；FastPitch 的方向一致性较弱。
- 这些特征受 token 时间边界、协同发音、音量及种子影响；不得当作发音真值或来源准入。

### 2.4 观察器已知失败

2026-12-10 的 XLSR onset-control 预注册实验为 6/9 通过：
- ray、rake 的首个非空输出为 /b/，持续一帧，随后均为 /ɹ/。记录与前插相符，不能认定 /ɹ/ 被替换；
- best 的首音素 /b/ 被识别为 /v/；
- 静音通过。

因此 XLSR 不得作为唯一标签器。该失败保留，不通过调阈值或替换历史结果追认通过。

## 3. 可证伪假设

- H-GEN：生成端未按请求稳定实现 /r/-/m/ 或 /v/-/b/ 差异。
- H-OBS：音频中存在差异，但当前音素观察器无法稳定检出。
- H-KWS：音频及独立观察器均支持差异，但 W11 KWS logits 仍不能正确排序或拒识。
- H-SRC：差异只在某个 TTS 引擎/声源中存在，跨引擎或跨声源不稳定。

每个样本允许的结论只有：SUPPORTED、CONTRADICTED、UNKNOWN。缺失、观察器冲突、无合法对齐、声学特征不稳定均保留 UNKNOWN；UNKNOWN 不转为负样本。

## 4. 前置门禁：先修复观察器准入

### 4.1 独立观察器候选

保留既有 XLSR 作为观察器 A，但不赋予单独真值权。

观察器 B 候选：`espnet/powsm_ctc`，其公开模型说明为 phone-recognition CTC，基于 OWSM-CTC/IPAPack++，与 XLSR-53 不是同一预训练架构；模型卡标注 CC-BY-4.0。模型说明要求 16 kHz、20 秒输入，推理需 ESPnet。候选 revision 暂锁 `e51d1a0ac0ebcfec6b6e79f8924ee8c1bc4f572f`，已登记官方 LFS 指针，权重本体、完整资产清单、运行依赖和资源预算尚未核验，故不得下载或运行。

参考：
- https://huggingface.co/espnet/powsm_ctc
- https://huggingface.co/espnet/powsm_ctc/blob/e51d1a0ac0ebcfec6b6e79f8924ee8c1bc4f572f/README.md

### 4.2 控制验证

在任何 R1 目标音频生成之前，先冻结并验证独立观察器控制：
- /r/：ray、rake；
- /m/：may、make；
- /v/：van、vest；
- /b/：ban、best；
- 一秒数字静音。

控制波形必须由新的、已登记的纯合成控制任务生成；观察器看不到目标文本、请求标签、引擎和声源身份。至少两个观察器逐条保存原始 logits、自由解码和模型身份。控制失败不调阈值；该观察器退出标签链。两个观察器冲突则 UNKNOWN。

### 4.3 资源预检

截至 2026-12-11 可回读的 Dot Linux、Kaggle CPU 与 Colab T4 收据只证明整数 smoke：
- Dot Linux：无 GPU、无模型、无网络、无训练；
- Kaggle：无 Accelerator，CPU fixture 尚未提交；
- Colab T4：Tesla T4 整数 smoke 后 runtime 已释放。

因此当前没有可派发的、已验证的模型推理运行时。先重新核验免费环境的实际登录、可用额度、CPU/GPU、时长、存储和安全入口；不使用付费端点、Work、Codex 共享额度或凭据写入仓库/Notebook/聊天。

## 5. 来源审计与样本设计

N5 已消耗 24 个 VCTK 命名根，其中 16 个进入训练、8 个进入已暴露诊断。全部 24 个均不可再作为 R1 的独立新声源。

此前的剩余根审计给出 24 个候选，但 N5 随后已使用全部 24 个。不能继续引用旧候选清单作为当前可用来源。必须重新审计完整来源历史、原始 speaker metadata、双引擎 native speaker key 和全部既有角色，形成新的未暴露候选池；不得从 N5 根换名或重新分配角色。

若双引擎 VCTK 无新增合格根，停止该来源路线，转为审查新的、许可明确的合成 TTS 声源/引擎组合；新引擎需先通过固定发音控制和 observer control，不得直接进入训练。

来源审计通过后，开发批次设计：
- 4 个新命名合成声源；
- 2 个具备已冻结资产身份的独立 TTS 引擎；
- 2 个配对种子；
- 2 个辅音对：MERO/MEMO、VOSEN/BOSEN_S；
- 共 32 个配对、64 条完整 PCM。

配对必须使用相同声源、引擎、上下文、音量、语速和随机状态。优先注入完全相同的可控 latent/noise；若 TTS 不支持共享随机张量，只能称 matched-seed exploratory，不得称为单辅音因果干预。所有实际随机张量、时长、token 序列、音频祖先和派生关系均登记。

该 64 条是开发样本，不是 CAL/LOCKED 或最终独立确认集。样本一旦被观察即永久标记为 exposed。

## 6. 生成端、观察端、识别端的分层判定

对每条 PCM 使用同一波形，分三层处理：

1. 生成端：核验请求/原生 token、完整 PCM、时长、波形完整性和配对随机输入；不得用文本请求直接充当声学真值。
2. 观察端：XLSR 与 POWSM-CTC 各自独立返回原始 logits、自由音素序列及对齐证据；另做非神经声学特征诊断。
3. 识别端：对同一 PCM 回放冻结 W11 MERO/VOSEN 权重，读取目标与近音完整 CTC 分数、逐帧 phone logits、原解码和 T3 对照；不训练、不调阈值、不改变模型。

归因规则：
- 两观察器和声学特征均支持目标差异，而 KWS 对目标/近音排序失败：归因识别端候选问题。
- 两观察器都不支持，且声学差异不足：归因生成端/来源候选问题。
- 观察器冲突或时序证据不足：UNKNOWN，不归因。
- 同一现象只出现在单一引擎：归因引擎条件交互，不推广到其他引擎。

## 7. R1 停止条件

- observer control 未通过：停止目标样本生成。
- 新声源来源谱系不完整：停止该来源。
- 无法固定或记录配对随机输入：降级为探索诊断，不得声称因果。
- 生成失败、观察失败或回执缺失：保留 started/returned/UNKNOWN，不自动重跑。
- 不根据已观察样本调整规则后再把同批数据作为确认。
- 本轮不启动 FSMN 训练、不启动 CAL/LOCKED、不宣称 FAR/FRR、不进行 SSC305 部署验收。

## 8. 本次登记状态

- Task ID：`KWS-PHONETIC-INTERVENTION-R1-20261211`
- 研究设计：已登记
- started：未创建（没有派发执行）
- returned：未创建（没有模型/生成回执）
- 新 TTS 调用：0
- 新 observer 调用：0
- 新模型初始化：0
- 新训练拟合：0
- 新优化更新：0
- 生产/SSC305 修改：0

本次提交只归档研究协议和历史证据分析，不代表 R1 实验已经开始或完成。


## 9. 2026-12-11 continuation audit addendum

A read-only inspection of the preserved `KWS-N5-Source-Selection-and-Research-20261210.zip` and `KWS-N5-576-Native-First-Returns-20261210.zip` confirms:

- The prior bounded audit found 24 prospective VCTK roots, status `24_BOUNDED_NAMESPACE_SUPPORTED_CANDIDATES_UNASSIGNED_1_NOT_DUAL_ENGINE`.
- The subsequent N5 role allocation assigned 16 of those roots to TRAIN and the remaining 8 to reserved diagnostics. All 24 are now consumed/exposed for this study; none can be reused as R1 independent roots.
- The prior audit itself was scoped, not a complete semantic scan of every historical source document. Its limits explicitly state that only 11 selected original source/ancestry documents were reread and that empty search matches are not proof of no prior use.
- Therefore R1 currently has **zero proven fresh VCTK roots**. Do not carry forward the old 24-candidate list or infer a fresh pool from unassigned status in its historical snapshot.
- No source generation, observer inference, model initialization, or training was started in this continuation.

The previous R1 panel size of 4 roots / 2 engines / 2 paired seeds / 32 pairs / 64 PCM is a conditional design only. It is not executable until a new complete source-history audit identifies fresh eligible roots and an independent reviewer confirms the role exclusions. If no such roots exist, stop the VCTK route and assess a genuinely new, licensed synthetic source family; do not rename or remap existing roots.

Resource receipts were also re-read. Dot Linux and Kaggle evidence is CPU integer smoke only; Colab T4 evidence is a CUDA integer smoke and explicitly records runtime released. None establishes a currently available model inference environment. No model task may be dispatched from these historical smoke receipts.


## 10. Correction: exact N5 role allocation recovered

The prior addendum's wording that "all 24 roots were consumed" was imprecise. The exact frozen role allocation was recovered from `KWS-N5-Frozen-Sources-Preparation-20261210.zip` and independently matched to the N5 completion record:

- The 24 candidates in `REMAINING-NAMED-ROOT-CANDIDATES.json` were allocated as 16 TRAIN roots and 8 reserved diagnostic roots.
- TRAIN: p231, p233, p240, p246, p248, p251, p254, p258, p260, p272, p278, p288, p298, p302, p303, p311.
- Diagnostic: p318, p323, p329, p335, p339, p340, p345, p374.
- N5 then generated 384 TRAIN rows and 192 diagnostic rows, 576 total, with native first returns complete. The diagnostic eight roots are now exposed and cannot be used as independent R1 confirmation.
- All 24 roots in that bounded candidate pool are therefore consumed for new independent R1 purposes. This does **not** establish that the entire VCTK corpus has zero unused roots. The original candidate audit explicitly covered a bounded W1/R17 ancestry basis, re-read eleven selected original source/ancestry documents, and did not claim complete all-history or biometric independence.

Corrected source status: `NO_FRESH_ROOTS_YET_PROVEN; FULL_HISTORICAL_SOURCE_AUDIT_REQUIRED`. Search beyond the 24-row bounded candidate pool is permitted only through a new complete source/ancestry audit with exact source pins and independent review. No root may be called fresh based solely on absence from the prior 24 candidates.


## 10. Additional source-history reconciliation (2026-12-11)

A second preserved source-preparation record, `SOURCE17_PREPARATION.json`, was recovered and read. It contains a distinct, scoped source-role ledger and clarifies that the earlier N5 24-root candidate list is not the complete VCTK universe.

Important role protections:
- Six VCTK roots `p228,p230,p232,p234,p236,p237` are explicitly assigned `scorer_blind` in SOURCE17; they are not available for R1 development or training.
- Six Piper/LibriTTS roots are also assigned `scorer_blind` and must not be repurposed.
- Three Amphion and three Piper calibration parents are previously opened calibration sources, not fresh independent roots.
- SOURCE17 reports 72 VCTK parents remaining after its proposed six-parent blind selection for a separate Coqui VITS study. This is a scoped count, not a permission or a new R1 role allocation.
- The Coqui FastPitch official weights in that preparation are CC BY-NC-ND 4.0; the package scope is private noncommercial research and does not establish commercial redistribution rights. The environment archive is not standalone and depends on an external sourceenv/CPython runtime.
- SOURCE17 is `FINAL_SOURCE_READY_CODE_ONLY_NOT_REGISTERED`; its admission entry, calibration result and blind result are null, and training authority is false.

Decision: do not take any SOURCE17 scorer-blind or calibration root into R1. Do not assume the 72 VCTK VITS parents are available for the FastPitch/Paddle R1 design. Any new VITS source path requires its own rights review, exact asset and environment verification, complete role-history join, and separate prospective registration. R1 remains unstarted.

This reconciliation corrects the earlier overbroad statement that all VCTK candidates were exhausted: only the specific 24-root N5 candidate pool is exhausted. It does not establish a presently admissible new R1 pool.

## 11. 2026-12-12 配对和候选版本校正

固定 /v/ 比较 VOSEN 与 VOZEN 才能考察 /s/ 和 /z/。固定 /b/ 时使用 BOSEN_S 和 BOSEN_Z。此前的 VOZEN 与 BOSEN_Z 保持 /z/ 不变，考察的是 /v/ 和 /b/。第三组依然推迟，R1 的 64 条设计及执行状态保持不变。

候选观察器采用[官方提交](https://huggingface.co/espnet/powsm_ctc/commit/e51d1a0ac0ebcfec6b6e79f8924ee8c1bc4f572f)的完整版本号。登记中的预期大小与 SHA-256 来自[权重指针](https://huggingface.co/espnet/powsm_ctc/raw/main/exp/s2t_train_conv2d_size768_e9_d9_mel80_raw_bpe40000/valid.total_count.ave_5best.till70epoch.pth)。下载后仍需逐字节校验。未执行观察器，未授予下载或生成权限。
