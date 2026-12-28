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
- [x] IFORD 回放报告 → harness JSONL 适配器（`eval/iford_report_adapter.py`、`eval/iford_chain_adapter.py`）
- [x] 基线冻结清单 `plan/baseline-freeze.json`（44B / 56 / acoustic28 身份）
- [x] 数据采集协议 `plan/data-collection-protocol.md` + 记录表
- [x] 清单构建器 `plan/build_manifest.py`（算 SHA256 / 时长 → 生成 manifest → 过隔离检查）
- [x] 归档标签推送 `archive/v7-r1-20261217`
- [x] aiot22 远程验证：分支检出 `e1dd43bc`、Python 测试 24 项通过、CMake 构建 + ctest 7/7 通过
- [x] 56 基线在 192.168.1.41 上用统一 harness 复现：7 组流 / 537 区间，逐项 IFORD 指标交叉核对通过
- [x] 57 候选配对比较跑通：`candidate57` = REJECT、`old57` = NON_INFERIOR（与原人工判定一致）
- [x] 44B 逐条回放（41 上建 `.venv-kws44` 装 torch/onnxruntime，重跑后 7/7 suite 聚合表与 `triple.json` 一致；逐事件 JSON 已进 harness）
- [ ] 73 → ≤10 条 workflow（单独分支 `plan/workflow-consolidation-20261217`；测试含 62 处 / 28 个路径引用，需同步改测试与 retention 门禁）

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

# 10) 汇总 IFORD gate49 冻结区间表 → spans JSON（需要 numpy）
python3 plan/extract_iford_spans.py --ref-dir build/iford-gate49 --out-dir build/baseline-56/spans

# 11) 复现 gate56 old_cal / gate57 候选（逐项指标与报告交叉核对）
python3 plan/reproduce_chain_baseline.py \
  --ref-dir build/iford-gate49 \
  --report-template "build/iford-gate56/chain-{suite}-calibrated.json" \
  --variant old_cal --out-dir build/baseline-56 --target-far 0.10
python3 eval/iteration_report.py compare \
  --references build/baseline-56/references.jsonl \
  --baseline-detections build/baseline-56/detections.jsonl \
  --candidate-detections build/baseline-57-candidate/detections.jsonl \
  --out build/baseline-57-candidate/compare.json

# 12) 首份 FRR@FAR 曲线（给定冻结 logits 时给事件附一级置信度）
python3 plan/reproduce_chain_baseline.py \
  --ref-dir build/iford-gate49 \
  --report-template "build/iford-gate56/chain-{suite}-calibrated.json" \
  --variant old_cal --logits-template "build/iford-gate56/{variant}-{suite}.npz" \
  --logits-variant old --out-dir build/baseline-56-conf --target-far 0.10
python3 eval/iteration_report.py curve \
  --references build/baseline-56-conf/references.jsonl \
  --detections build/baseline-56-conf/detections.jsonl \
  --target-far 0.10 --out build/baseline-56-conf/curve.json

# 13) Gate44B 逐事件导出（需要 torch + 研究 traces；41 默认环境不具备）
python3 tools/codex_assets/iford_pair44.py \
  --root build/iford-gate44 \
  --model build/iford-gate44b/prog_pcr02 \
  --traces build/iford-gate44/traces \
  --aligned --repeat-check \
  --events-lo 0.25 --events-hi 1.00 \
  --output build/iford-gate44b/pair-summary.json \
  --events-output build/iford-gate44b/pair-events.json
# pair-events.json schema = kws-iford-gate44b-events-v1

# 14) Gate44B 逐事件 JSON → harness JSONL
python3 plan/convert_iford_gate44b_events.py \
  --events build/iford-gate44b-events/pair-events.json \
  --out-dir build/baseline-44b
python3 eval/iteration_report.py score \
  --references build/baseline-44b/references.jsonl \
  --detections build/baseline-44b/detections.jsonl \
  --out build/baseline-44b/summary.json

# 15) 自测（33 项）
python3 -m unittest tests.test_iteration_harness tests.test_iford_report_adapter \
  tests.test_build_manifest tests.test_iford_chain_adapter \
  tests.test_convert_iford_gate44b_events
```

## 数据格式

- references：`{"recording","duration_s","expected":[{"keyword_id","start_s","end_s"}],"speaker_id","scenario","distance_m"}`
  （与 `eval/score_events.py` 一致；`speaker_id` / `scenario` / `distance_m` 用于切片与聚类 bootstrap）
- detections：`{"recording","keyword_id","time_s","confidence"}`
- manifest：`{"id","split":"train|dev|sealed","pcm_sha256","file_sha256","speaker_id","source_id","room_id","engine"}`；`pcm_sha256` = WAV `data` 块 raw PCM 哈希，`file_sha256` = 容器字节哈希
- 数据现状与缺口见 `plan/data-inventory-20261217.md`（41 上 42 条中文 TTS 种子已验清单；旧划分有 5 名说话人跨 split，不可直接复用）

`build_aishell_sealed_manifest.py` 和 `enrich_manifest_hashes.py` 将原始 PCM 的指纹写入 `pcm_sha256`，将 WAV 容器指纹写入 `wav_sha256`。如果旧清单曾把整个 WAV 的指纹写入 `pcm_sha256`，配对检查前须从原始 WAV 同时重建训练与封存清单。空 WAV 不计入 AISHELL 清单和共同曝光。

## 判胜规则（替代旧"逐条件零退化"门）

1. 预注册单一主指标：固定 FAR 上限下的 **worst-keyword FRR**；
2. `compare` 输出配对 bootstrap 95% 区间（按 `speaker_id` 聚类）；
3. 区间上界 ≤ `non_inferiority_margin`（+1pp）且下界 < 0 → `PROMOTE`；
4. 上界 ≤ +1pp 但下界 ≥ 0 → `NON_INFERIOR`；否则 `REJECT`；
5. FAR 对齐硬门：候选 `negative_far_per_hour` 不得高于基线 + `far_parity_abs_per_hour`（默认 0.1/h）；不满足时无论 FRR CI 多好都 `REJECT`；
6. `SEALED` 集只在 W11 用一次，不入库公开；工具侧用 `python3 plan/sealed_gate.py init --manifest sealed-manifest.jsonl --operator <name>` 武装，最终评测后用 `consume --report final.json --commit <sha>` 消费，此后 `check` 恒失败。状态文件 `plan/sealed-use.json` 必须随最终报告一起提交，作为审计轨迹；`validate-record` 对 `decision=promote` 强制核验该状态必须为 `CONSUMED`、`history` 恰好一次，且 manifest / report / commit 三处哈希与记录一致，否则记录无效。

## 下一步（W2，量化）

1. 负例曝光：固定 FAR=0.10/h 的 one-sided 95% 上界要求：0 次误触时 ≥29.96 h 负例；1 次误触时 ≥47.44 h。当前干净独立负例（HI-MIA 15 holdout speaker）2.807 h，0 误触上界 1.067/h，距目标约 10.7×，仍缺 ≥27 h；旧开发回放 0.173 h 不可替代。用 `python3 plan/negative_exposure_budget.py --far 0.10 --false-alarms 0 1 2` 复算预算；独立负例曲线用 `python3 plan/negative57_far_curve.py --events <neg57-events.json> --out <curve.json>`，详见 `plan/negative57-far-curve-20261220.md`；源盘点与采集方案见 `plan/negative-exposure-gap-20261220.md`；THCHS-30（Apache-2.0、30 h）采集 runbook 见 `plan/thchs30-collection-20261220.md`，通用导出工具 `plan/build_negative_manifest.py` + `plan/export_negative_events.py`（已用 HI-MIA holdout 端到端验证）。**实测结论**：THCHS 34.16h 上默认工作点 0.70 的 FAR 15.5/h（超目标 155×），全模型 `NO_OPERATING_POINT`，禁止 promote，详见 `plan/thchs30-far-result-20261220.md`。**FRR@FAR 联合分析**：正例最高置信度 0.9362 < 负例达标阈值 0.965，全模型无联合可行工作点（`NO_OPERATING_POINT`），需重训而非调阈值，详见 `plan/joint-frr-far-result-20261220.md`。
2. 建 `DEV-SYN` / `DEV-REAL` / `SEALED` 三份 manifest，过 `manifest_check`（用 `plan/build_manifest.py`）；`speaker_id` / `source_id` / `room_id` / `pcm_sha256` 不得跨 split。
3. 正例扩量：合成 ≥10k/词、真人 ≥2k/词；qwen3 42 条仅作种子，旧发布划分有 5 名说话人跨 split，禁止直接复用。
4. 在独立负例集上重做 56 / 44B 的 FRR@FAR 曲线；`SEALED` 只在 W11 用一次，不入库公开。
5. 候选放行必须同时过 `compare` 的 worst-keyword FRR 配对区间与 FAR parity 硬门；FAR 超基线 +0.1/h 时无论 FRR 改善多少都 `REJECT`。
6. 跨分支门禁已收口：迭代分支已合并 workflow 收敛（10 active + 63 archived），并把本分支新增的 3 个测试声明加入 `ci.yml`；`python tools/verify_research_sources.py` 与 `python tools/test_inventory.py --official-workflows` 均通过。
7. 工具侧统计功效门禁：Poisson 上界反解统一到 `eval/score_events.py`，`plan/negative_exposure_budget.py` 只保留 CLI；`plan/gates.json` 的 `min_negative_hours` 由 24 提升到 30，`check-gates` 新增 `gate_config_negative_hours_budget` 自洽检查——配置门槛低于 FAR=0.10/h 所需 29.96 h 即失败；`curve` 只从「FAR 达标且曝光充分」的点选 operating point，否则返回 `status=INSUFFICIENT_EXPOSURE`、`selected=null`。旧 44B 开发回放（0.173 h）因此不能被误读为固定 FAR 曲线。

## 远程执行记录（aiot22，2026-12-17）

- 工作区 `/work/aiot03/workbuddy/workspaces/kws-pipeline`：原为 `main`@`bb3843a`（领先 56 / 落后 618），已切到 `plan/iteration-foundation-20261217`@`e1dd43bc`，工作树干净
- 验证：Python 测试 24 项通过；`cmake --build build -j16` 成功，`ctest --test-dir build` 7/7 通过
- `build_manifest.py` 在 aiot22 上以 `scratch/kws-smoke-6/dataset-line/ds-v1` 烟测集跑通：跨 split 重复 PCM 被拦截（exit 1），同 split 通过（exit 0）；该烟测集 15 个 wav 全部字节相同（静音占位），只能当格式夹具
- 环境：Python 3.10.12、20 核、31 GB 内存、ffmpeg 可用；无 torch / numpy / TTS
- 阻塞：`/work/aiot03`、`/home/aiot03` 下无 `build/iford-*`、无 `*iford*.json` 回放报告；IFORD 基线复现需在产生这些制品的实验机上执行

## 远程执行记录（192.168.1.41，2026-12-17）

- 制品位置：`/vsdata/leiwenjun/work/audio_process/kws-pipeline`；工作分支检出到 `kws-pipeline-plan` worktree（`732defb0` → `196122cf`），29 项 Python 测试通过
- 身份核对：`build/iford-gate44b/prog_pcr02` SHA256 = `79488e90...`（与冻结清单一致）；`build/iford-gate56/old-cal/prog_pcr02` SHA256 = `09d0a691...`（已回填清单）
- 区间表：`build/iford-gate49/{suite}-0.npz["info"]["spans"]`，7 组共 537 区间；56 回放 `build/iford-gate56/chain-{suite}-calibrated.json["old_cal"]`，57 回放 `build/iford-gate57/full.json`
- 56 基线（harness，逐项 IFORD 指标 7/7 组交叉核对通过）：正例 257，命中 219，FRR 14.8%（上界 18.8%）；你好小窝 89/100（FRR 11.0%），小窝小窝 130/157（FRR 17.2%，worst）；负例 624 s 内 43 次误触，折算 248 次/h（仅开发集压缩回放，不能当现场误触率）
- 切片：repeat 42/57、clean 24/24、overlap 16/24、transfer 23/24、mixed 114/128；误触 speech 19、mixed 17、transfer 6、background 1。harness 命中比 IFORD 严格口径每词多 1 次（含额外事件的正例仍计 1 次命中），交叉核对按 IFORD 严格口径执行
- 57 配对比较：56 → `candidate57` 的 worst-keyword FRR 差 +0.64pp，95% CI [0, +2.07pp] > +1pp 门 → **REJECT**；56 → `old57` 差 0、CI [0,0] → **NON_INFERIOR**。与原第 57 轮人工判定一致
- 限制：回放无逐事件置信度 → 单一工作点、无阈值曲线；无词尾真实时标 → 延迟不可评；开发集多次复用 → 不得作为放行证据
- 44B：41 上新建 `/vsdata/leiwenjun/work/audio_process/.venv-kws44`（torch 2.4.1+cpu / onnxruntime 1.16.3 / numpy 1.24.4），把原仓库缺失的 218 个 build 子目录符号链接到 worktree；用 `build/iford-gate43` 作 root、`build/iford-gate44/L5` 作 traces、`roomB/word31.qdq.onnx` 作 primary，重跑 `--l5 --repeat-check --triple --events-out`，7/7 suite 聚合值与 `build/iford-gate44/triple.json` 完全一致。逐事件 JSON 经 `plan/convert_iford_gate44b_events.py` 进 harness：expected 257 / matched 204 / FRR 20.6%（worst-keyword 23.6%，上界 29.6%），负例 0.173 h 内 29 次 → 167 次/h；56 → 44B 未过滤配对 verdict=REJECT，差 +6.37pp、CI [+2.88pp, +10.53pp]。Gate42 基础事件也附了 soft score，85 个阈值点仍无法达到 FAR≤0.10/h（最低 150/h）；在 56 的 0.624 工作点上，44B FRR 29.9% 看似优于 56 的 88.0%，但 FAR 155.8/h vs 0，旧门会误报 PROMOTE；新 FAR parity 门已强制 REJECT
- 数据：qwen3 中文 TTS 42 条（kw1 9 / kw2 11 / 易混 22）在 41 上过 `build_manifest.py` 全部通过（pcm 哈希与发布清单逐条一致）；按旧发布划分建 3 split 时 5 名说话人跨 split，被 `manifest_check` 拦截，详见 `plan/data-inventory-20261217.md`
- 首份 FRR@FAR 曲线：用 `build/iford-gate56/old-{suite}.npz` 双帧一级 softmax 给出事件置信度，265 个阈值点；FAR ≤0.10/h 时 worst-keyword FRR 87%（负例曝光仅 0.173 h，即使 0 误触上界仍 17.3/h）；FAR ≤10/h → 81%，≤50/h → 58.6%，≤100/h → 44%。结果在 `build/baseline-56-conf/curve.json`
- 独立负例 FAR 曲线（2026-12-20）：`plan/export_negative57_events.py` 导出 15 holdout 流逐事件分数（2.807 h）；`plan/convert_negative57_events.py` 复刻 gate57 的 30 帧冷却去重（相邻帧合并为 1 事件，修正 0.60 阈值"2 事件"高估为 1），`plan/negative57_far_curve.py` 复用 `eval/score_events.py` 统计函数出曲线。全 5 模型在默认 word2≥0.70 工作点 0 误触，但 FAR 上界 1.067/h（需 29.96 h，实 2.807 h）→ `INSUFFICIENT_EXPOSURE`；0.60 阈值各 1 次误触。详见 `plan/negative57-far-curve-20261220.md`
