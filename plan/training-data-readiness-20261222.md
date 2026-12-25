# 训练数据就绪审计 — 2026-12-22

## 背景
环境已纠正为就绪（`training-readiness-correction-20261222.md`：CPU torch
2.4.1+cpu，训练器可导入）。真实阻塞转移到**数据**：`train_ctc.py` 每行需
`audio`（落盘）+ `target_ids`（唤醒词 token 序列）+ identity 字段。

## 审计工具（`plan/training_data_audit.py`）
扫描 manifest JSONL，分类：READY / NO_TARGETS / NO_AUDIO / PARTIAL_* / EMPTY。
关键判定：label-based 研究 manifest（`kind`/`label`/`wav`）**不可训练**——
`label=1` 只说"唤醒词"，不说哪个 keyword（你好小窝 vs 小窝小窝），
无法生成 `target_ids`。+4 测试（77 OK）。

## 真实数据审计（41）
| 源 | 行数 | 音频落盘 | target_ids | identity | 判定 |
|---|---|---|---|---|---|
| PCR02 depth151 | 504 | 504 ✅ | 0 ❌ | 0 | **NO_TARGETS** |
| dev-syn | 42 | 0 ❌ | 0 ❌ | 42 ✅ | **OTHER** |

证据：`plan/training-data-audit-pcr02.json`（depth151，verdict=NO_TARGETS）。

## 结论
- 项目里两类主流数据**都不能直接进 CTC 重训**：
  - PCR02 15484 个真实音频：label-based，缺 keyword 标注 → 需重新标注
    每个正例的 keyword_id（1/2）才能生成 target_ids。
  - dev-syn：有 identity 但无音频、无 targets（评测产物）。
- 重训数据准备的确定起点：**为 PCR02 正例补 keyword_id 标注**，
  或生成带 target_ids 的全新训练 manifest（合成场景生成器可能有此能力）。

## 数据准备清单（按依赖顺序）
1. **正例标注**：PCR02 label=1 的 360 条（depth151）需判定 keyword_id。
   不可靠则放弃，改用带 token 标注的合成正例源。
2. **token 映射**：用 `keywords/tokens.example.txt`（ni3/hao3/xiao3/wo1）
   或真实模型 tokens 生成 target_ids。
3. **负例**：THCHS 34.16h（训练）+ AISHELL-1 178h（sealed，待下载）。
4. **identity**：每行填 speaker_id/source_id/room_id，供 split 隔离。
5. 生成训练 manifest → `retraining_isolation_gate` 核验 → smoke → 训练。

## 交付物
- `plan/training_data_audit.py` + 4 测试（77 OK）。
- `plan/training-data-audit-pcr02.json`（真实审计证据）。
- 本文档。
