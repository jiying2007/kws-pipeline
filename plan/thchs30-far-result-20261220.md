# THCHS-30 独立负例 FAR 实测结果 — 2026-12-20

## 结论（关键）
**默认工作点 word2≥0.70 在真实普通话朗读语音上 FAR ≈ 15/h，超目标 0.10/h 约 150 倍；
全模型无可行工作点（NO_OPERATING_POINT）。**

这是"当前研发方案效果不行"的直接、可复现证据：
问题不是负例曝光不足（已补到 34.16 h，达标），而是**工作点在实际语音上根本不安全**。

## 数据
| 项 | 值 |
|---|---|
| 源 | THCHS-30 (SLR18, Apache-2.0)，`data/` 权威全量 13,388 wav / 60 speaker |
| 曝光 | **34.159 h**（mono/16k/PCM16，bad=0）|
| 隔离 | 与 HI-MIA 20 train + 15 holdout、qwen3 合成声线零交集 |
| 事件导出 | 5 模型逐事件，60 stream，raw candidates 9,867（joint1212）|
| 曲线 | `plan/thchs30-far-curve-20261220.json`（`--checkpoints-only`）|

## 默认工作点 @0.70
| 模型 | FA@0.70 | FAR/h | 95% 上界/h | 所需曝光/h | exposure_ok |
|---|---|---|---|---|---|
| old | 575 | 16.83 | 18.03 | 6160 | false |
| joint1212 | 530 | 15.52 | 16.67 | 5695 | false |
| joint2346 | 541 | 15.84 | 17.00 | 5809 | false |
| margin1212 | 502 | 14.70 | 15.82 | 5405 | false |
| margin2346 | 524 | 15.34 | 16.49 | 5632 | false |

误触分布广：55/60 speaker 有误触（非单一异常）；最差 D13 76 次/0.586h=129.6 FA/h。
置信度：≥0.70 有 1208 个，≥0.90 有 28 个，最高 0.9662，**无 ≥1.0**。

## 唯一"达标"点是退化解
阈值 1.0 时 0 误触、FAR=0，但这是**数学退化**：所有观测分数最高 0.9662，
阈值 1.0 不可能被任何事件跨越，0 误触不是模型安全，而是阈值顶到数据范围之外。
修正前脚本把此点算作可行 → 误报 `status=OK`；提交 `2372fc0` 修复：
高于该模型全部观测分数的阈值标记 `degenerate`，不得计入 viable/OK。
修正后全模型 `NO_OPERATING_POINT`，**非退化可行点数 = 0**。

## 与 HI-MIA 结果的对比
| 源 | 曝光 | @0.70 误触 | FAR |
|---|---|---|---|
| HI-MIA holdout 15 spk | 2.807 h | 0 | 上界 1.067/h（曝光不足）|
| THCHS-30 60 spk | 34.159 h | 500+ | 15/h（曝光充足但不安全）|

HI-MIA 是"近混淆词"集（围绕"你好米雅"），THCHS 是自然朗读普通话。
两者给出**相反**结论：前者看似安全只是曝光不足，后者证明默认工作点在高覆盖普通话上大量误触。
必须两个源都达标才能放行；当前 THCHS 明确不达标。

## 影响与下一步
1. **禁止 promote**：这是硬性否决证据，所有候选维持 REJECT / NO_OPERATING_POINT。
2. **工作点必须重标定**：0.70 是 dev 过拟合产物。需在 THCHS 类自然语音上重新选阈值，
   且必须配对评估 FRR（阈值升高会恶化召回）。当前最高非退化分数 0.9662，
   但把阈值拉到 0.97 的 FRR 代价未测，不能宣称可行。
3. **FRR@FAR 配对**：用 gate56/57 正例集在候选工作点上重算 FRR，确认是否存在
   FAR≤0.10/h 且 FRR 可接受的联合工作点。若无，则模型本身需要重训，不是阈值问题。
4. **门禁已修**：`2372fc0` 防退化可行点假绿；后续所有曲线用修正版重算。

## 复现
```bash
# 41, worktree with .venv-kws44
export PYTHONPATH=$PWD
python3 plan/export_negative_events.py \
  --manifest <thchs-manifest.jsonl> --wav-root <data_thchs30/data> \
  --model-root build/iford-gate57 --out <thchs-events.json>
python3 plan/negative57_far_curve.py --events <thchs-events.json> \
  --out plan/thchs30-far-curve-20261220.json --checkpoints-only
```
