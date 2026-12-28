# 一键 sealed FAR 验收链（2026-12-24）

## 工具：`plan/run_sealed_far_chain.py`
把既有权威工具串成单命令，可复现地评测任意 sealed 语料：

```
export_negative_events.py  →  negative57_far_curve.py  →  sealed_far_gate.py
   (frozen 5 ONNX 模型导出)     (唯一统计实现)             (绑定 qualification 门禁)
```

- 每个判定都委托给归属模块，本工具**不重算 status**。
- 新增**串档防护**：核验 `far-curve.json` 的 `source_events_sha256` 确实绑定本次
  `negative-events.json`（复用 `build_curve` 的 digest 公式），防止跨运行产物混用。
- 输出 4 份产物：`negative-events.json`、`far-curve.json`、`sealed-far-gate.json`、
  `chain-summary.json`；缺输入 / 门失败均诚实 FAIL 并返回非零码。

## 用法
```bash
python3 plan/run_sealed_far_chain.py \
    --manifest <sealed-manifest.jsonl> \
    --wav-root <wav-flat> \
    --model-root <iford-gate57> \
    --out-dir <chain-out> \
    --target-far 0.10 --checkpoints-only
```
需 `onnxruntime`（41 上用 `_scratch/venv-kws-diag/bin/python`，`TMPDIR` 指 scratch）。

## 41 端到端实测（2.44h smoke 子集）
- 输入：4 speaker / 2.440626h / 1439 clips（AISHELL sealed 子集）。
- 3 步全执行，4 份产物齐备，binding 校验通过；`sealed-far-gate.json` 与
  `chain-summary.json` 落盘。
- 结果：`valid=false`、`ready_for_acceptance=false`、`CHAIN_RC=1`；
  曝光 2.440626h < 30h 门，5 模型全 `INSUFFICIENT_EXPOSURE`（诚实 FAIL，未空转报绿）。
- 另核验既有 35.388h `aishell-far-curve.json` 与
  `aishell-negative-events.json` 的 `check_binding = True`。

## 意义
重训后统一验收只需一条命令即可在 179.38h 全量 AISHELL sealed 上产出
`sealed-far-report`，直接喂给 `retrain_acceptance.py --sealed-far-report`；
无需再手工串联三步或担心产物串档。

## 测试
+5（`SealedFarChainTests`）：binding 串档检测、缺输入诚实 FAIL、正常链 4 产物、
串档阻断、`NO_OPERATING_POINT` 阻断。共 **107 OK**，CRLF=0。
