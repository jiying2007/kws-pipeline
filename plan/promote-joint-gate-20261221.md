# Promote 放行缺联合可行点硬门 — 2026-12-21

## 缺陷（工具侧漏洞）
`eval/iteration_report.py validate-record` 对 `decision=promote` 只检查：
- `dev_syn` 两个指标非空；
- `sealed_evaluation` 哈希与一次性放行的 CONSUMED 状态一致。

它**不检查**负例曝光是否达标、FAR 是否越门、是否存在联合可行工作点。
`plan/joint-frr-far-result-20261220.md` 写了"任何候选都必须过联合可行点门禁"，
但那只是文档规则——按纪律，写进文档的规则不算门禁。后果：
一份 claim 了 `NO_OPERATING_POINT` 记录、却手工塞入 sealed 证据的 promote，
仍会被 `validate-record` 判为 valid。

## 修复（本提交）
1. `validate_joint_report(report, record, gates)`：promote 必须携带
   `joint_operating_point` 声明 + 独立提供的 joint 报告，逐项从报告重算：
   - 报告 schema = `kws-joint-frr-far-v1`；
   - `report_sha256` 与报告规范哈希一致（单一实现 `joint_report_digest`）；
   - `target_far_per_hour` / `target_frr` 与 `plan/gates.json` 一致；
   - `negative_hours >= min_negative_hours`（30h）；
   - 每模型 `status=OK` 且有 `joint_viable_thresholds`；
   - 每个 viable point 非退化、FAR/上界/FRR 均不越门；
   - 声明的 viable/total 模型数与报告一致。
2. `joint_report_digest()` 单一实现：门禁与报告生成器共用，测试夹具也调用它，
   不再各自重算判定表。
3. `plan/joint_operating_point.py --claim-out`：出报告时同步生成合法 claim，
   避免手抄 digest。
4. CLI `validate-record` 新增 `--joint-report` / `--gates`。

## 证据
- 49 tests OK（+6 回归：缺报告、无可行点、曝光不足、哈希篡改、越门点、越门 FAR/FRR）。
- 源保留 PASS；inventory declared 完整；三个改动文件 CRLF=0。
- 用真实 `plan/joint-frr-far-20261220.json`（全模型 `NO_OPERATING_POINT`）
  配任意 sealed 证据，新门禁会拒——这是本修复要堵的确切场景。

## 影响
- 当前所有候选仍全部 `REJECT / NO_OPERATING_POINT`，禁止 promote。
- PR 未创建：GitHub 工具只渲染表单，需用户点 Submit。
