# 补断链：product-CTC checkpoint → sealed FAR 事件链（2026-12-24）

## 1. 发现的断链

重训入口 `training/train_ctc.py` 产出 **TinyStreamingRNN 5-token CTC**
（`in_proj/rec_proj/out_proj`，vocab=`<blk>,ni3,hao3,xiao3,wo1`），
而 sealed FAR / joint 评测链（`plan/export_negative_events.py` →
`plan/negative57_far_curve.py` → `plan/sealed_far_gate.py`）只消费 gate57
`word31.onnx` 的 **3 类 word 输出**（`candidates(z[:, :3].softmax(1))`）。

`training/export_model.py` 把 train_ctc checkpoint 导出为 KWSP 二进制（ABI v2
固件），不产出 ONNX；`plan/` 下没有任何工具消费 CTC 模型。重训产出因此无法
进入 joint / sealed_far 四门验收 —— 这是"重训 → 评测 → promote"的最后一公里。

## 2. 修复：`plan/export_ctc_negative_events.py`

- 输入：train_ctc checkpoint + 负例 manifest（speaker 分组、拒绝非空 `expected`）。
- 特征/前向：复用 `training/frontend.py::features` 与 `training/model.py::TinyStreamingRNN`，
  按 checkpoint 自带 `feature_dim/hidden_dim/vocab_size/frontend_name` 构建。
- 事件：collapsed-CTC suffix matching（与 `research/model_comparison/runner.py`
  `GreedyKeywordDecoder` 同语义：非 blank 且相对上一帧变化才入历史，尾部匹配
  `keyword_sequences` 时取匹配 token 的最小置信度）。
- **不**做 threshold/cooldown：导出 raw candidates，由下游
  `convert_negative57_events.replay_events` 统一做 30 帧冷却去重（单一权威）。
- 帧单位：`train_ctc` `frame_hop_samples=320` → 20 ms，与
  `convert_negative57_events.FRAME_SECONDS=0.02` 完全一致，frame 索引直接透传。
- 输出 schema `kws-negative57-events-v1`（`models: {"ctc": sha256}`），
  `negative57_far_curve.py` 可原样消费。

## 3. 41 实测（诊断 checkpoint）

- 模型：`_scratch/scaled-train-20261222/model-diag`（4 epoch 合成诊断，不可 promote）
- 负例：AISHELL smoke 2.440626h / 4 spk / 1439 clips（`chain-smoke-manifest.jsonl`）
- `export_ctc_negative_events.py`：42s 跑完，`ctc-smoke-events.json`（每 speaker 0 候选）
- `negative57_far_curve.py --checkpoints-only` → `ctc: INSUFFICIENT_EXPOSURE`
  （`raw_candidates=0`、`far_feasible_points=7`、exposure 2.44h < 29.96h 门）

结论：链路已贯通，门禁诚实（曝光不足不给 OK）。诊断模型 0 候选属预期
（仅 4 epoch 合成训练）；真实重训后同一命令直接产出 sealed FAR 曲线。

## 4. 测试

+6（`CtecNegativeEventsTests`：kw1/kw2 匹配、重复 token collapse、
blank/非匹配不产出、长度不一致拒绝、checkpoint 序列解析）→ **113 OK**。
