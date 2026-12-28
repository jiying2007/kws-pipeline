# 重训后验收门禁落地 — 2026-12-21

## 缺口
`plan/retrain-plan-20261221.md` 列出重训后 6 条验收门禁，但都是文档描述。
其中数据侧三条（联合可行点、跨 manifest 隔离、sealed 曝光）各自有工具，
却没有一个统一的验收入口；`validate-record` 的 promote 只校验 sealed
manifest/commit 与联合可行点，**不校验训练负例与 sealed 负例的隔离**——
重训后可用已进训练集的数据自证 sealed FAR，复核时无法发现。

## 落地（`plan/retrain_acceptance.py`）
统一验收入口，三条数据侧硬门一次性全查：
1. **联合可行点**：直接调用 `eval.iteration_report.validate_joint_report`，
   不重算判定表（复用单一 digest 实现）。
2. **跨 manifest 隔离**：直接调用 `plan.retrain_isolation_gate.check` 的
   报告（校验 schema + valid），不重算判定表。
3. **sealed 曝光**：直接调用 `plan.retrain_split_feasibility.evaluate` 的
   报告（校验 schema + valid + sealed hours ≥ gates.min_negative_hours）。

关键纪律：
- 缺任一报告 = FAIL（不跳过）。门禁必须能说"我没看"，空转报绿是最贵的缺陷。
- 所有判定表从归属模块导入，验收工具只聚合、不重算。
- 独立子命令，不破坏现有 `validate-record` harness（66 tests OK）。

## 真实报告实测
用当前真实证据跑一次验收：
- joint = `plan/joint-paired-20261221.json`（配对 checkpoint，全 5 模型
  `NO_OPERATING_POINT`）
- isolation = `plan/retrain-isolation-report-20261221.json`（THCHS 60 vs
  HI-MIA 15，valid=true）
- split = `plan/retrain-split-pathA-20261221.json`（路径 A 不可行，
  valid=false）

结果：`valid=false`，三个检查全运行（`checks_run=[joint,isolation,split]`），
错误逐条列出 5 个模型的 `NO_OPERATING_POINT` + 无可行点。重训前无候选能过。

## 用法
```
python3 plan/retrain_acceptance.py \
  --joint-report <joint.json> \
  --isolation-report <isolation.json> \
  --split-report <split.json> \
  --record <record.json> \
  --gates plan/gates.json \
  --out acceptance.json
```
退出码 0 仅当三报告齐且全过。

## 测试
+4 回归测试（`RetrainAcceptanceTests`）：全过 / 缺报告 FAIL 且明示 /
无联合可行点 FAIL / 隔离泄漏 FAIL。总计 66 tests OK。
