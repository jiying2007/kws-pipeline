# far-nightly 冻结模型硬负例回归失败归因（2026-12-26）

## 1. 事实与边界

- 触发：`far-nightly.yml` 定时作业（`schedule`，cron `47 18 * * *`），非 PR #975 推送触发。
  main `e035b12f` 的 push CI（run 51783995794 / 51783995694）与 PR #975 CI 均全绿。
- 失败步骤：`Aggregate eight hours for the frozen research comparator only`
  （`eval/aggregate_far.py`），退出码 1；frozen 冻结模型 provenance 校验
  （256/256、0 FR/0 FA）与 sha256sum 闭包均通过。
- 连续失败：最近 15 次 `far-nightly` 定时运行（2026-12-12 ~ 12-25）全部 failure；
  近 5 次聚合结果完全一致：**2 false accepts / 8h → FAR 0.25/h，
  Poisson 95% 上界 0.786974/h**，门限 `max-far-per-hour=0`、
  `max-upper-bound-per-hour=0.40`，违反 2 条。
- 证据：`actions/runs/51862516363` artifact `far-frozen-model-regression`
  （id 17878259778，43 文件）；`build/far-aggregate.json`、
  `build/far-run-*/detection-source-map.jsonl`。
- 本轮**未**修改任何门禁阈值或冻结模型证据；红项如实保留。

## 2. 两次误触的精确来源归因

| seed | 时间 | 检测 keyword_id / 置信度 | 活跃注入家族 / split | 令牌序列 | 声学场景 |
|---|---|---|---|---|---|
| 1103 | 7191.345s | 2 / 0.603046 | `qualification-negative-0-3` / qualification | `xiao3 xiao3 xiao3 wo1`（小小小窝，严格负例） | far 4.88m / az 0° / rt60 0.27s / motor / SNR 24.23dB / playback on |
| 3301 | 2372.645s | 2 / 0.962665 | `qualification-confusable-2-5` / qualification | `xiao3 wo1 xiao3 ni3`（小窝小你，近似唤醒词） | mid 1.89m / az 120° / rt60 0.61s / white / SNR 10.55dB / playback off |

- 两次均 `unattributed_detections=0`，且 `active_injection` 与检测窗口重合：
  不是归因缺口或评测 bug，而是冻结模型对**近似唤醒词语音**的真实误触。
- 注入规模：1442 次硬负例 / 3679.45s 硬负例音频（门限 ≥800 / ≥800s 已满足），
  240 域行，4×7200s 独立种子流。

## 3. 对重训方案的具体输入

1. 进一步证伪冻结历史模型：在 AISHELL-1 sealed 179.38h 上 0 误触
   （自然语音 FAR 曲线）并不代表对目标词近似语音稳健；硬负例压力下
   稳定 0.25/h，无法 promote。
2. 重训负例集必须显式覆盖这两类近邻：
   `xiao3 xiao3 xiao3 wo1`（重复首音节）与
   `xiao3 wo1 xiao3 ni3`（末音节替换），以及 far+motor、mid+white+高 rt60
   等声学条件；仅靠通用 ASR 负例不足以抑制。
3. 后续四门验收除 sealed FAR 外，建议把本 nightly 硬负例回归作为独立
   诊断压力集（不改既有 promote 门禁、不复用 qualification holdout 种子
   271838 或正式 namespace），用于比较重训前后的近似词误触率。
4. 训练标签路径 B 仍受 `PENDING_EXTERNAL_VERIFICATION` 阻塞（见
   `plan/train-root-review-20261225.md`）；本归因不解除该门禁。
