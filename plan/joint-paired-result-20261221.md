# 配对 checkpoint 的 FRR@FAR 联合判定 — 2026-12-21

## 结论（口径限制已消除）
在**与负例完全相同的五个 gate57 word31 checkpoint** 上重放正例 suite，
联合可行点分析仍为全模型 `NO_OPERATING_POINT`。
`plan/joint-frr-far-result-20261220.md` 的口径限制（正例来自 gate56、
候选是 gate57）已消除——正式判定成立：**无可行工作点，必须重训，不是阈值问题。**

## 方法
1. 从 S02 suite（`repeat`/`mixed`/`transfer`）逐 slot 重建 PCM，用 span 的
   `pcm_sha256` 锚定精确长度（pack 会补一个非整块尾 + TAIL 块，不能按
   `(b-TAIL)*BLOCK` 直接切；需在最后一个 BLOCK 内扫描匹配 SHA）。
2. 每个 slot 以冷引擎态跑五个 gate57 checkpoint（old + joint1212/2346 +
   margin1212/2346），保留 two-frame softmax 的逐事件 confidence。
3. 用**同一 replay 冷却（30 帧）和帧时间轴（frame×0.02s）** 计算正例 FRR，
   输出 `kws-positive-frr-curve-v1`。
4. 与 THCHS-30 34.16h 负例 FAR 曲线跑 `joint_operating_point.py`。

## 证据
- 正例 209 slots（repeat 57 + mixed 128 + transfer 24），占全部 257 正例的
  81%。**覆盖事实澄清**：`speech` 的 72 个 span 全部是 label=0（负例），
  本来就没有正例，不是"未产出"；真正未覆盖的是 `clean` 24 + `overlap` 24。
  这两条的 PCM 原始字节未落盘（gate49 npz 只存 logits），其 spans JSON 的
  `source` 指向的流无法重建，因此无法用 gate57 checkpoint 回放。
  已覆盖三种场景、两个 keyword、跨模型 worst-keyword FRR，结论不受影响：
  在负例达标阈值（≥0.965）处 FRR=1.0，与未覆盖的 48 条无关。
  逐事件：`_scratch/positive-events-gated.json`（41 上，196KB，不入库）；
  FRR 曲线：`plan/positive-curve-gated-20261221.json`。
- 配对正例 FRR（worst-keyword）：

| 阈值 | FRR |
|---|---|
| 0.70 | 0.6124 |
| 0.90 | 0.9426 |
| 0.92 | 0.9713 |
| 0.94 | 0.9952 |
| ≥0.945 | 1.0000 |

- 负例达标阈值需 ≥0.965（FAR≤0.10/h + 95% 上界）；该处正例 FRR=1.0。
- 联合分析：`plan/joint-paired-20261221.json`，五模型全部
  `NO_OPERATING_POINT`、`joint_viable_thresholds=[]`；claim（供 promote 门禁核验）
  `plan/positive-claim-20261221.json`：viable=0 / total=5，
  report_sha256=`e36047c4...c43714ba9`。

## 与 12-20 非配对分析的对比
- 12-20：正例最高置信度 0.9362（gate56），负例达标阈值 ≥0.965，差 0.03。
- 12-21 配对：正例在 0.94 已 FRR=0.9952，负例仍要 ≥0.965。
  分布不重叠的结论**更强**，且不再依赖"不同 checkpoint 的分数可比"假设。

## 影响与下一步
1. 禁止 promote；所有候选维持 `REJECT / NO_OPERATING_POINT`。
2. `validate-record` 已强制 joint 门禁（见 `plan/promote-joint-gate-20261221.md`）：
   即使伪造 sealed 证据，claim 里 viable=0 也无法通过。
3. 重训方向不变：把 THCHS 类自然普通话纳入训练负例；当前工作点在真实
   普通话上 FAR≈15.5/h（超标 155×），且配对后无 FRR/FAR 可行阈值。
4. 工具侧：`plan/export_positive_events.py` + `plan/positive_frr_curve.py`
   （tests 52 OK，三个新增回归锁定 replay 轴与 worst-keyword 语义）。

## 复现
```bash
# 41, .venv-kws44, 原仓库（build 完整）
python3 plan/export_positive_events.py \
  --model-root build/iford-gate57 --reference-dir build/baseline-56-conf \
  --suites repeat mixed transfer \
  --out $SCRATCH/positive-events-gated.json
# worktree, PYTHONPATH=plan:eval
python3 plan/positive_frr_curve.py --events $SCRATCH/positive-events-gated.json \
  --out plan/positive-curve-gated-20261221.json
python3 plan/joint_operating_point.py \
  --events $SCRATCH/negative-collection-20261220/thchs-events.json \
  --positive-curve plan/positive-curve-gated-20261221.json \
  --claim-out plan/positive-claim-20261221.json \
  --out plan/joint-paired-20261221.json
```
