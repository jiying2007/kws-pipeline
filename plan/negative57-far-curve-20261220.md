# 独立负例 FAR-阈值曲线（HI-MIA holdout）— 2026-12-20

## 目的
把 41 上导出的 `kws-negative57-events-v1` 逐事件分数接入统一 harness，产出**独立负例**的 FAR-阈值关系，并修正此前"阈值 0.60 有 2 事件"的计数口径错误。

## 数据
- 源：15 个 HI-MIA holdout speaker（7006 clips，161,688,053 int16 采样点 = 2.807084 h）。
- 隔离：按 speaker 划分，15 holdout 与 20 train speaker 无交集；训练 provenance 的 119 条负例来自 train speaker，不污染本集。
- 逐事件导出：`plan/export_negative57_events.py`（41 + `.venv-kws44`），产物 SHA256 `abbd5e9c…1ba63801c3efd703eda0667f0a2a30045e1`。

## 口径修正（关键）
逐事件导出保存的是 `candidates()` 的原始输出：同一次声学事件在相邻帧重复出现（如 old 的帧 22514–22517）。官方 gate57 用 `replay()`（30 帧冷却 + word2≥0.70）去重后才计数。`plan/convert_negative57_events.py` 复刻该冷却语义：

- 相邻帧（间隔 <30 帧）合并为 1 次检测；帧→时间 `frame × 0.02 s`（`run()` 每 2 个 10 ms AFE 帧出 1 帧，与 `BLOCK_SECONDS=0.04`、`block=frame//2` 一致）。
- **修正**：old 在阈值 0.60 时，raw 候选 22514/22515 是同一次事件，去重后为 **1 次**误触，不是此前记录的 2 次。未去重会把 FAR 高估一倍。

## 结果（默认 gate 工作点 word2≥0.70）
| 模型 | raw 候选 | @0.70 误触 | 点 FAR/h | FAR 95% 上界/h | 所需曝光/h | 状态 |
|---|---|---|---|---|---|---|
| old | 11 | 0 | 0.000 | 1.067 | 29.96 | INSUFFICIENT_EXPOSURE |
| joint1212 | 6 | 0 | 0.000 | 1.067 | 29.96 | INSUFFICIENT_EXPOSURE |
| joint2346 | 6 | 0 | 0.000 | 1.067 | 29.96 | INSUFFICIENT_EXPOSURE |
| margin1212 | 5 | 0 | 0.000 | 1.067 | 29.96 | INSUFFICIENT_EXPOSURE |
| margin2346 | 5 | 0 | 0.000 | 1.067 | 29.96 | INSUFFICIENT_EXPOSURE |

全模型在默认工作点 0 误触，但曝光仅 2.807 h：0 误触下要把 FAR 95% 上界压到 0.10/h 需 ≥29.96 h（Poisson 单侧）。当前上界 1.067/h，**距目标约 10.7×**。任何模型都不得据此宣称满足 FAR 门禁。

## 阈值敏感性（去重后误触次数）
- @0.70：全部 0 误触。
- @0.60：old/joint/margin 各 1 次误触（FAR 0.356/h，上界 1.690/h，需 47.44 h）。
- 误触集中在 speaker 0032 的帧 22514–22517（word2），是同一段相近发音，非多次独立误触。

## 工具与复现
- `plan/convert_negative57_events.py`：逐事件 → harness JSONL（references=负例流，detections=冷却去重事件），支持 `--threshold` / `--cooldown-frames` / `--frame-seconds`。
- `plan/negative57_far_curve.py`：扫描阈值，`--target-far` / `--confidence`；复用 `eval/score_events.py` 的 `stream_hours` / `poisson_rate_upper_bound_per_hour` / `required_negative_hours`（单一统计实现），曝光不足返回 `INSUFFICIENT_EXPOSURE`。
- 机器可读结果：`plan/negative57-far-curve-20261220.json`（含事件源 SHA、逐阈值逐模型 FAR/上界/所需曝光）。
- 测试：`tests/test_iteration_harness.py` +5 项（29 OK），锁定冷却去重的帧→事件映射与 0.60 阈值 1 事件口径。

## 结论与下一步
- 独立负例质量可信（speaker 级隔离、全模型默认工作点 0 误触），但**曝光不足是当前唯一硬阻塞**：无法在 95% 置信下证明 FAR≤0.10/h。
- 下一步：补 ≥27 h 干净独立负例（目标 ≥30 h）后重跑本曲线；在此之前 SEALED 放行禁止 `promote`。
