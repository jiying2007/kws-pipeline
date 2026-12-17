# KWS 迭代计划执行板（12 周）

配套方案：`kws-pipeline-完整迭代方案-20261217.md`（审查 + 对标 + 计划）
基线：`main` = `58d45a8a`（2026-12-17，PR #929）

## 状态

| 阶段 | 周 | 状态 | 产物 |
|---|---|---|---|
| 0 冻结止损 | W1 | 进行中 | 归档标签 `archive/v7-r1-20261217`；44B/56 基线冻结清单（待补 SHA） |
| 1 评测基建 | W1–W2 | **已交付工具** | `eval/iteration_report.py`、`eval/manifest_check.py`、`eval/iford_report_adapter.py`、`plan/gates.json`、`plan/experiment-template.json`、`plan/baseline-freeze.json`、测试 2 个文件 |
| 2 数据基建 | W2–W5 | **协议已交付** | `plan/data-collection-protocol.md`、`plan/collection-sheet.csv`；待采集：合成正例 ≥10k/词；真人 ≥2k/词；负例 ≥1000h |
| 3 模型三路线 | W3–W9 | 待启动 | A 现有 64ch 对齐训练 / B 蒸馏 sherpa / C 两阶段关键词偏置 |
| 4 实时性板端 | W6–W11 | 待启动 | P99 ≤40ms、CPU ≤4%、24h soak |
| 5 盲测放行 | W11–W12 | 待启动 | 冻结 + SEALED 一次 + 3 台 DUT |

## 周 1 验收清单

- [x] 统一评测工具（`score` / `curve` / `compare` / `check-gates` / `validate-record`）
- [x] 数据清单隔离检查（说话人 / 声源 / 房间 跨 split；PCM 重复）
- [x] 机器可读门禁 `plan/gates.json`（FRR ≤5%、FAR ≤0.10/h、上界 ≤0.13/h、P95 ≤500ms、P99 ≤40ms、CPU ≤4%）
- [x] 实验记录模板 + 校验
- [x] IFORD 回放报告 → harness JSONL 适配器（`eval/iford_report_adapter.py`）
- [x] 基线冻结清单 `plan/baseline-freeze.json`（44B / 56 / acoustic28 身份）
- [x] 数据采集协议 `plan/data-collection-protocol.md` + 记录表
- [x] 清单构建器 `plan/build_manifest.py`（算 SHA256 / 时长 → 生成 manifest → 过隔离检查）
- [x] 归档标签推送 `archive/v7-r1-20261217`
- [x] aiot22 远程验证：分支检出 `e1dd43bc`、Python 测试 24 项通过、CMake 构建 + ctest 7/7 通过
- [ ] 44B / 56 基线在同一 harness 上复现（aiot22 无 `build/iford-*` 与回放报告，需在 IFORD 实验机执行）
- [ ] 73 → ≤10 条 workflow（单独 PR；测试大量引用 workflow 文件，需同步改测试）

## 工具用法

```bash
# 1) 单系统评分（FRR / FAR / Wilson & Poisson 上界 / 延迟 / 切片）
python3 eval/iteration_report.py score \
  --references refs.jsonl --detections dets.jsonl --out summary.json

# 2) 阈值扫描：固定 FAR 下选 operating point
python3 eval/iteration_report.py curve \
  --references refs.jsonl --detections dets.jsonl \
  --target-far 0.10 --out curve.json

# 3) 配对比较（按说话人聚类 bootstrap，主指标 = worst-keyword FRR）
python3 eval/iteration_report.py compare \
  --references refs.jsonl \
  --baseline-detections base.jsonl --candidate-detections cand.jsonl \
  --out compare.json
# 退出码：0 = PROMOTE/NON_INFERIOR；2 = REJECT

# 4) 对照门禁检查
python3 eval/iteration_report.py check-gates \
  --summary summary.json --system system.json --out gate.json

# 5) 实验记录校验
python3 eval/iteration_report.py validate-record --record record.json

# 6) 数据清单隔离检查
python3 eval/manifest_check.py --manifest manifest.jsonl --out manifest-check.json

# 7) IFORD 回放报告转 harness 输入（continuous / reset / quarter_gain ...）
python3 eval/iford_report_adapter.py --report iford-report.json --mode continuous --out-dir out/

# 8) 一键基线复现（报告 → summary + FRR@FAR 曲线）
python3 plan/reproduce_baseline.py --report iford-report.json --mode continuous --out-dir build/baseline --target-far 0.10

# 9) 采集元数据 → manifest（自动算 pcm_sha256 / duration_s 并跑隔离检查）
python3 plan/build_manifest.py --metadata data/collection/metadata.jsonl \
  --root data/collection --out data/manifest.jsonl --check-out data/manifest-check.json

# 10) 自测
python3 tests/test_iteration_harness.py -v
python3 tests/test_iford_report_adapter.py -v
python3 tests/test_build_manifest.py -v
```

## 数据格式

- references：`{"recording","duration_s","expected":[{"keyword_id","start_s","end_s"}],"speaker_id","scenario","distance_m"}`
  （与 `eval/score_events.py` 一致；`speaker_id` / `scenario` / `distance_m` 用于切片与聚类 bootstrap）
- detections：`{"recording","keyword_id","time_s","confidence"}`
- manifest：`{"id","split":"train|dev|sealed","pcm_sha256","speaker_id","source_id","room_id","engine"}`

## 判胜规则（替代旧"逐条件零退化"门）

1. 预注册单一主指标：固定 FAR 上限下的 **worst-keyword FRR**；
2. `compare` 输出配对 bootstrap 95% 区间（按 `speaker_id` 聚类）；
3. 区间上界 ≤ `non_inferiority_margin`（+1pp）且下界 < 0 → `PROMOTE`；
4. 上界 ≤ +1pp 但下界 ≥ 0 → `NON_INFERIOR`；否则 `REJECT`；
5. `SEALED` 集只在 W11 用一次，不入库公开。

## 下一步（W2）

1. 把 44B / 56 的逐条回放结果转成 `detections.jsonl`，跑 `score` + `curve`，得到第一份基线 FRR@FAR 曲线与连续流 FA/h。
2. 建 `DEV-SYN` / `DEV-REAL` / `SEALED` 三份 manifest，过 `manifest_check`（用 `plan/build_manifest.py`）。
3. 启动合成正例扩量（多 TTS、多声线）与真人采集。

## 远程执行记录（aiot22，2026-12-17）

- 工作区 `/work/aiot03/workbuddy/workspaces/kws-pipeline`：原为 `main`@`bb3843a`（领先 56 / 落后 618），已切到 `plan/iteration-foundation-20261217`@`e1dd43bc`，工作树干净
- 验证：Python 测试 24 项通过；`cmake --build build -j16` 成功，`ctest --test-dir build` 7/7 通过
- `build_manifest.py` 在 aiot22 上以 `scratch/kws-smoke-6/dataset-line/ds-v1` 烟测集跑通：跨 split 重复 PCM 被拦截（exit 1），同 split 通过（exit 0）；该烟测集 15 个 wav 全部字节相同（静音占位），只能当格式夹具
- 环境：Python 3.10.12、20 核、31 GB 内存、ffmpeg 可用；无 torch / numpy / TTS
- 阻塞：`/work/aiot03`、`/home/aiot03` 下无 `build/iford-*`、无 `*iford*.json` 回放报告；IFORD 基线复现需在产生这些制品的实验机上执行
