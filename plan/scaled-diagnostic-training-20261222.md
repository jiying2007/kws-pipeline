# 规模化诊断训练 — 2026-12-22

## 结论
42 条 smoke 之后，首次把合成训练数据放大到 **1560 条**并跑完 4 个 epoch。
训练循环稳定、loss 单调下降、token 准确率 0.781→0.988。
这是**诊断证据**，不是产品候选：数据为 tone-rendered synthetic，未过
reviewed-source 准入，不能 promote。

## 数据
- 生成器：`training/synthetic_audio.py`
- 配置：`configs/training/xiaowo.torch-domain.json`
- 输出：`/vsdata/leiwenjun/work/audio_process/_scratch/scaled-train-20261222`
- train：1560 条（864 positive / 672 token-negative / 24 background）
- 转换：`plan/build_synthetic_train_manifest.py`（新增，+3 测试）
  - 保留 confusable/negative 的显式 `tokens`，不塌缩为 keyword_id 0
  - 校验 `tokens -> target_ids` 一致，缺音频/未知 token 直接拒绝
  - 输出 identity 字段（synthetic source/speaker/room/session）
- manifest：`train-manifest.jsonl`（1560 行，valid=true，0 rejected）
- 本地测试：84 OK

## 训练
```text
epoch=1 loss=0.680855 ctc=0.417199 ordered_token_acc=0.781329
epoch=2 loss=0.143855 ctc=0.057857 ordered_token_acc=0.929577
epoch=3 loss=0.100863 ctc=0.046179 ordered_token_acc=0.982304
epoch=4 loss=0.078313 ctc=0.039525 ordered_token_acc=0.988263
saved .../model-diag: examples=1560 vocab=5 frontend=logmel
```
命令要点：`train_ctc.py --synthetic-contract-test-only --epochs 4
--batch-size 16 --hidden-dim 64`。输出模型不可 promote。

## 环境纠正（重要）
本轮在 41 上执行时发现此前记录的 `.venv-kws44` 已不存在：
- `python3`（3.8.10）无 torch；系统 site-packages、现有 Docker 镜像均无 torch。
- 已在 `/vsdata/leiwenjun/work/audio_process/_scratch/venv-kws-diag`
  重建隔离环境：`torch 2.4.1+cpu`、`numpy 1.24.4`。
- 因此"环境已就绪"仍成立，但就绪的是**本轮新建的 venv**，
  不是旧记录中的 `.venv-kws44`。后续复现必须显式使用该 venv。

## 仍未完成
- 可 promote 的 reviewed 正例 / 硬负例（合成 tone 不满足 REAL_MODE 准入）。
- AISHELL-1 sealed 负例（15G 下载已启动，本轮未声明完成）。
- 重训后联合门禁：joint FRR@FAR + isolation + split + 30h 曝光。
- 诊断模型尚未做 THCHS FAR 回放；即使做，也不能替代 sealed 验收。

## 交付物
- `plan/build_synthetic_train_manifest.py` + 3 测试（commit `58b2b18`）。
- 本文档。
