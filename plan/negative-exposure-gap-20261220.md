# 独立负例曝光缺口与采集方案 — 2026-12-20

## 现状（已核实）
- 干净独立负例：HI-MIA holdout 15 speaker / 7006 clips / **2.807084 h**（`plan/negative-source-inventory-20261218.md`）。
- 原始 HI-MIA 全包 16343 wav / 6.645 h / 35 speaker；其中 20 train speaker 用于训练 provenance（119 条负例来自这些 speaker），按 speaker 级隔离**不可**作独立负例。
- 逐事件 FAR 曲线（`plan/negative57-far-curve-20261220.md`）：全 5 模型在默认 word2≥0.70 工作点 0 误触，但 FAR 95% 上界 1.067/h，全部 `INSUFFICIENT_EXPOSURE`。

## 缺口（Poisson one-sided 95%，FAR=0.10/h）
| 误触次数 | 所需负例小时 | 当前小时 | 缺口 |
|---|---|---|---|
| 0 | 29.957 | 2.807 | **27.150 h（10.7×）** |
| 1 | 47.439 | 2.807 | 44.632 h（16.9×） |
| 2 | 62.958 | 2.807 | 60.151 h（21.4×） |

复算：`python3 plan/negative_exposure_budget.py --far 0.10 --false-alarms 0 1 2`。

## 41 上源盘点（本次确认）
已逐目录核查，无现成 ≥30 h speaker 级隔离的干净负例源：
- `audio-pipeline`（24 G）：`build/` 18 G 全为 f10 AEC / 前端开发回放（短片段、多含唤醒词或同源房间），非独立负例。
- `audio_pipeline`（2.9 G）：源码与模型，无原始语音语料。
- `aispeech-earbuds`（49 M）、`sherpa`（70 M）、`vad`（17 M）、`silero_vad_c`：SDK / 工具，无语音数据。
- `kws-pipeline/build` 下最大 wav 集合为 HI-MIA 16343（已用）与 PCR02 房间回放（1800/2016 文件，开发集、含唤醒、room 复用，不满足隔离）。
- `*.pcm`（athena-signal examples）：个位数示例，不足量。

结论：**必须由外部采集/授权语音数据补齐**，不能靠现有回放拼凑。

## 采集方案（按优先级）
1. **授权开源语音库**（最快、可复现）：AISHELL-1 dev/test（约 15 h/集）、LibriSpeech test-clean（约 5.4 h）、Common Voice zh-CN。要求：
   - 说话人 ID 可解析，与 HI-MIA 20 train + 15 holdout 及 qwen3 种子无交集；
   - 过 `plan/build_manifest.py` 生成 split，speaker_id / pcm_sha256 不得跨 split；
   - 用同一 IFORD 模型跑 `plan/export_negative57_events.py` 同类流程导出逐事件分数。
   - 目标：合计 ≥30 h（建议 35 h 留余量）。
2. **真实场景采集**：目标设备连续录音 ≥30 h，覆盖家居背景音 / 电视 / 人声闲聊 / 相近发音。按 `plan/data-collection-protocol.md` 记录 speaker / room / 设备，禁止与 DEV / SEALED 同说话人。
3. **合成负例**（仅补充，不能单独放行）：用 qwen3/TTS 生成非唤醒语句，需过 source-retention 门禁并标记 `DEV-SYN`，不计入独立负例曝光。

## 采集后验收（工具侧硬门，不可人工放行）
1. `plan/build_manifest.py` + `eval/manifest_check.py`：speaker_id / source_id / room_id / pcm_sha256 跨 split 零重复。
2. `plan/negative57_far_curve.py`（或扩展为多源版）：重算 FAR-阈值曲线，`exposure_ok=true` 且目标 FAR=0.10/h 下有可行工作点。
3. `eval/iteration_report.py check-gates`：`min_negative_hours=30` 与 `gate_config_negative_hours_budget` 通过。
4. 只有上述全绿，`plan/sealed_gate.py` 才允许 `consume`，`validate-record` 才允许 `decision=promote`。

## 结论
数据阻塞是**唯一**硬约束（评测工具链已就绪）。在补齐 ≥27 h 干净独立负例前，禁止任何模型 `promote`；当前所有候选维持 `REJECT` 或 `NON_INFERIOR`（见基线复现报告）。
