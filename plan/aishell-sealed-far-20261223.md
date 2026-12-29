# AISHELL-1 独立 sealed FAR 实测（2026-12-23）

> 决定性独立佐证：**在与训练完全无关的 AISHELL-1 sealed 源上，旧方案 5 个冻结模型
> 全部 `NO_OPERATING_POINT`，非退化阈值 FAR 最低 4.80/h（超标 48×）。**
> 此前 THCHS 的 15.5/h 结论不再可能归因于"训练源自测/曝光不足"——独立 sealed 源复现同样崩塌。

## 1. 评测链
- 首次端到端打通 AISHELL sealed 评测链：
  `export_negative_events.py`（gate57 冻结 5 模型 ONNX）→
  `negative57_far_curve.py`（`eval/score_events.py` 单一统计实现 + 30 帧 replay 冷却）。
- 环境：`_scratch/venv-kws-diag`（torch 2.4.1+cpu / numpy 1.24.4 /
  onnxruntime 1.16.3 / onnx 1.15.0，Python 3.8.10）。
  - 坑：venv Python 3.8 最高 onnxruntime 1.16.3；`/tmp` 满须 `TMPDIR=.../_scratch/pip-tmp`。

## 2. 曝光（满足硬门）
- 子集：67 speakers / 35.388254 h（≥30h `min_negative_hours`），24099 clips。
- 由 `plan/select_far_subset.py` 贪心选时长最长者达标；完整 sealed 179.38h 留待重训后验收。

## 3. 结果（默认工作点 0.70 / target FAR=0.10/h）
| 模型 | @0.70 FA | @0.70 FAR/h | upper95/h | 状态 |
|---|---|---|---|---|
| old | 220 | 6.2168 | 6.9517 | NO_OPERATING_POINT |
| joint1212 | 184 | 5.1995 | 5.8756 | NO_OPERATING_POINT |
| joint2346 | 184 | 5.1995 | 5.8756 | NO_OPERATING_POINT |
| margin1212 | 170 | 4.8039 | 5.4556 | NO_OPERATING_POINT |
| margin2346 | 175 | 4.9451 | 5.6057 | NO_OPERATING_POINT |

- 全 checkpoint 扫描（0.45~0.70）：非退化最低 FAR=4.8039/h（margin1212 @0.70），
  仍超标 **48×**；阈值越降 FAR 越炸（0.45 时 56.6~68.0/h）。
- 唯一 `far_feasible_point` 是 t=1.00（FA=0），但 `degenerate=True`（超过全部观测分数，
  非可用工作点，按门禁不计入）。

## 4. 结论
- 旧方案在独立 sealed 源上同样无可行工作点，**"必须重训"结论完全坐实**，
  且不再受"训练源自测"或"曝光不足"质疑。
- 验证 sealed 评测链端到端可用：重训后可直接用同一 `export_negative_events.py` +
  `negative57_far_curve.py` 在完整 179.38h AISHELL 上验收 joint 门禁。

## 5. 证据（41 scratch `aishell1-20261222/`）
`far-subset-speakers.json` / `far-subset-manifest.jsonl` /
`aishell-negative-events.json` / `aishell-far-curve.json`

## 6. 剩余边界
- 本轮是**旧 gate57 模型**在 sealed 上的 FAR（负例侧），joint FRR@FAR 仍需重训模型。
- 真实重训仍缺 reviewed 正例源（合成数据 test-only contract，不满足产品准入）。
- PR 仍未创建（GitHub 工具只渲染表单，需用户点 Submit）。
