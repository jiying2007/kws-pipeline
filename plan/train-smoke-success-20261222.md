# 重训端到端跑通（smoke）— 2026-12-22

## 里程碑
此前所有"训练阻塞"（GPU / 环境 / 数据标注）已全部解除。本轮在 41 上
用真实 `train_ctc.py` 跑通完整训练循环（--synthetic-contract-test-only
诊断通道，输出不可 promote），证明**重训端到端可执行**。

```
epoch=1 loss=2.062986 ctc=1.407020 ... ordered_token_acc=0.512500
saved .../model42: examples=42 vocab=5 frontend=logmel ...
```

## 突破口
dev-syn manifest（42 行）有 `keyword_id`（1/2/0），音频此前误判"未落盘"——
实际在 `build/data-publish/kws-data-*/datasets/` 下，42/42 全部存在。

## 数据转换工具（`plan/build_train_manifest.py`）
keyword 标注 manifest + 音频库 → `train_ctc.py` 格式：
- keyword_id 1→[1,2,3,4]（你好小窝）、2→[3,4,3,4]（小窝小窝）、
  0→[]（负例，blank-only，训练器第 573 行明确支持 target_lengths==0）。
- 解析音频相对路径（多 --audio-base 回退）、绝对路径输出、identity 字段透传。
- 未知 keyword_id / 缺音频 → 明确拒绝，不静默跳过。
- +4 测试（81 OK）。

41 实测：42/42 转换成功（20 正 + 22 负），零拒绝。
证据：`plan/train-smoke-manifest-20261222.jsonl`。

## smoke 结果
- manifest：`plan/train-smoke-manifest-20261222.jsonl`（42 行）
- 日志：`plan/train-smoke-42-log-20261222.txt`
- 命令：train_ctc.py --manifest <42行> --tokens keywords/tokens.example.txt
  --keywords models/registry/model-749187ec1d66/xiaowo-keywords.tsv
  --epochs 1 --batch-size 8 --synthetic-contract-test-only
- 结论：训练循环、CTC loss、模型保存全通过。

## 重要边界
- 这是**诊断通道** smoke（42 条 dev-syn 样本），不可 promote。
- 真实重训仍需：路径 B 数据（THCHS 训练负例 + AISHELL-1 sealed），
  更大规模合成正例，过统一验收门禁（`retrain_acceptance.py`）。
- 但"能否重训"这个悬而未决的问题已确定性回答：**能**。

## 交付物
- `plan/build_train_manifest.py` + 4 测试（81 OK）。
- `plan/train-smoke-manifest-20261222.jsonl`、`plan/train-smoke-42-log-20261222.txt`。
- 本文档。
