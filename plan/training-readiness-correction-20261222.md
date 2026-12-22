# 纠正：重训不被 GPU 阻塞 — 2026-12-22

## 错误结论（此前多轮）
`retrain-plan-20261221.md` 及日志多次写"41 无适配 GPU 训练环境，未执行实际训练"。
依据：GT 710 979MiB、无 torch。据此把训练列为"待具备算力/环境"。

## 核实后的事实
1. **训练器是 CPU-only**：`training/train_ctc.py` 强制确定性单线程 CPU 环境
   （`OMP_NUM_THREADS=1`/`MKL_NUM_THREADS=1`/`ATEN_CPU_CAPABILITY=default`），
   全程无 `.cuda()`/`.to(device)`，CUDA 只在环境报告里记录、从不参与训练。
   → GPU 与训练无关，GT 710 不构成阻塞。
2. **41 已有 torch**：`.venv-kws44` = torch **2.4.1+cpu**。dtype 与算子均 CPU 版，
   正是训练器所需。无需安装、无需 GPU。

## 可执行环境检查（`plan/training_env_check.py`）
把"环境是否就绪"从文档变成工具：torch 版本 ≥2.0、trainer 可导入、
tokens/keywords/manifest 资产齐备；CUDA 明确**非门禁**（`cuda_is_gating=false`）。
+3 测试（73 OK）。

41 真实实测（`plan/training-env-check-20261222.json`）：
```
valid=true
checks: torch=true, trainer_import=true, tokens=true, keywords=true, manifest=true
info: torch=2.4.1+cpu, cuda_available=false, cuda_is_gating=false
```

## 训练 smoke 测试（止于资产格式，非环境）
用 `--synthetic-contract-test-only` 诊断通道跑 1 epoch 验证训练器可执行：
- 第一次：keywords 传了 example.json → 失败（训练器要 keyword TSV，非 JSON）。
- 第二次：换真实 `xiaowo-keywords.tsv` → 进入数据加载后失败：
  dev-syn manifest 缺 token id 字段（它是评测 manifest，非训练 manifest）。
- 两次失败均为**资产格式不匹配**，未触及 torch/CPU 算子层；训练器 import、
  参数解析、keyword 加载均正常通过。结论：环境就绪成立；实际训练需按
  路径 B 生成**训练格式** manifest（含 token id / identity 字段），
  不能用评测 manifest 代替。日志：`_scratch/train-smoke/smoke.log`（41 上，不入库）。

## 结论修正
- **重训不被算力阻塞**。环境已就绪（CPU torch 即可）。
- 此前"待具备算力"的判断作废。重训可随时在 41 上启动，只需按路径 B
  准备 THCHS 训练 manifest + AISHELL-1 sealed manifest，并过验收门禁。
- 真正的阻塞仍是数据：路径 B 的 AISHELL-1 需下载（15G，41 剩 188G，可行）
  并生成独立 manifest。

## 交付物
- `plan/training_env_check.py` + 3 测试（73 OK）。
- `plan/training-env-check-20261222.json`（41 真实就绪证据）。
- 本文档（纠正错误结论）。
