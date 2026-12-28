# 重训方案 — 2026-12-21

## 为什么必须重训（结论链）
1. THCHS-30 34.16h 自然普通话负例：默认工作点 FAR≈15.5/h（超标 155×）。
2. 联合 FRR@FAR：无可行工作点（gate56 正例，`plan/joint-frr-far-result-20261220.md`）。
3. 配对 checkpoint（gate57 五模型重放正例）：仍全模型 `NO_OPERATING_POINT`，
   口径限制消除（`plan/joint-paired-result-20261221.md`）。
4. 结论：正负置信度分布无法用阈值分离——**判别力问题，调阈值无解**。

## 根因（数据侧）
训练负例未覆盖自然普通话朗读语音。THCHS 类语料的近音素/连续读音对
当前 word31 一级分类器构成硬负例（55/60 speaker 误触），而 dev 负例
（HI-MIA 2.8h）在默认工作点 0 误触——**dev 过拟合，掩蔽了真实分布**。

## 重训数据方案
### 负例来源与隔离（已验证）
- **训练负例**：THCHS-30 60 speaker / 13388 wav / 34.16h（当前 sealed FAR 源）。
- **sealed 评测负例**：HI-MIA 15 holdout speaker / 7006 wav / 2.807h。
- 两者 speaker 层级零重叠：见 `plan/retrain-isolation-report-20261221.json`
  （`plan/retrain_isolation_gate.py` 实测 valid=true，overlaps={}）。

### 强制门禁（工具侧，非文档规则）
`plan/retrain_isolation_gate.py --train <train-neg> --sealed <sealed-neg>`
- speaker_id / source_id / room_id 不得跨 train/sealed 重叠；
- pcm_sha256（若存在）不得跨集重叠；
- 无 speaker_id 的行直接拒绝（无法证明隔离）。
- 已锁定 HI-MIA 教训：哈希文件名 + 不同 PCM 哈希，只要 speaker 相同就是泄漏
  （`test_speaker_overlap_rejected_even_with_distinct_hashes`）。

### 关键矛盾（必须先解决）
THCHS 目前**同时是 sealed FAR 的证据源和提议的训练负例**——这正是泄漏。
重训时不能沿用 THCHS 作 sealed 评测：一旦 THCHS 进训练集，它就不能再
单独证明"未训练数据上的 FAR"。两种合规路径：
- **路径 A**：THCHS 拆分——部分 speaker 进训练，保留的 speaker 作 sealed。
- **路径 B**：THCHS 全部进训练，另找新的独立普通话负例作 sealed
  （需另采 ≥30h）。

### 路径 A 已实测不可行（2026-12-21，工具侧硬证据）
原方案"45 训练 / 15 sealed"按 speaker 数量看似合理，但曝光按**小时**计，
THCHS speaker 时长高度偏斜（0.014h~0.746h，中位 0.63h）。实测：
- sealed=15 speaker（最低时长，最大化训练）：sealed 仅 **4.85h**（需 ≥30h）→ FAIL。
- sealed=15 speaker（最高时长，最大化 sealed）：sealed 仅 **10.55h** → FAIL。
- 要用 THCHS 单独凑满 30h sealed，需保留 **47 个 speaker**（30.45h），
  训练侧只剩 **13 speaker / 3.71h**——不够重训。
- 结论：**单一 THCHS 语料无法同时满足 sealed≥30h 与训练负例充足**。
- 证据：`plan/retrain-split-pathA-20261221.json`；
  门禁 `plan/retrain_split_feasibility.py`（按实际时长核算，非 speaker 数量），
  +5 测试锁定"数量≠曝光"陷阱（tests 62 OK）。

### 修正后的推荐：路径 B
THCHS 全量进训练作自然普通话负例；sealed 另采**独立 ≥30h 普通话负例**
（新数据源，speaker 与 THCHS 零重叠）。用 `retrain_isolation_gate.py`
做跨文件核验，`retrain_split_feasibility.py` 确认 sealed 曝光达标。
路径 A 只有在后续补充另一独立语料扩大总量后才可能成立。

## 重训后验收（沿用现有门禁，不放宽）
1. 负例曝光 ≥30h（`plan/gates.json`，`min_negative_hours`）。
2. 固定 FAR：目标 0.10/h，点估计 + 95% 上界均达标。
3. FAR parity：候选 FAR ≤ 基线 +0.1/h，否则 REJECT。
4. 联合可行点：`joint_operating_point.py` 必须有 `joint_viable_thresholds`；
   `validate-record` 强制 joint 门禁（`plan/promote-joint-gate-20261221.md`）。
5. SEALED 一次性放行：manifest 变更即失效。
6. 供给=消费：runner `processed_samples` 必须与供给一致。

## 训练执行（待具备算力/环境）
- 训练入口：`training/train_ctc.py`（manifest 驱动，多 `--manifest`）。
- 数据准入：`training_admission.verify_training_manifests` 校验 identity 字段。
- 本轮未执行实际训练：41 上无适配的 GPU 训练环境，且需先定路径 A/B 的
  speaker 切分。方案与门禁已落地，训练可在具备环境后按上述验收执行。

## 交付物
- `plan/retrain_isolation_gate.py` + 5 测试（tests 57 OK）。
- `plan/retrain-isolation-report-20261221.json`（真实数据实测通过）。
- 本方案文档。
