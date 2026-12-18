# KWS 数据盘点（2026-12-17，192.168.1.41）

## 可用资产

| 资产 | 路径（相对 `kws-pipeline`） | 规模 | 性质 | 用途判断 |
|---|---|---:|---|---|
| qwen3 中文 TTS（20260930 发布） | `build/data-publish/kws-data-20260930/datasets/qwen3-*` | 42 条 wav（kw1 9、kw2 11、易混 22），5 名合成声线 | 合成正例 + 易混负例 | DEV-SYN 流程种子；远不足训练配额 |
| IFORD 冻结区间表 | `build/iford-gate49/{suite}-0.npz` | 7 组 537 区间 | 标签 + PCM 摘要 | 开发回放参照，不是独立样本 |
| HI-MIA-CW 非目标语音（第 57 轮） | `build/iford-gate57/negative-float.json`、`negative-qdq.json` | 15 条流 / 7006 条 / 约 2.8 h | 真人负例统计 | DEV-REAL 负例候选；原始音频需另行定位 |
| IFORD 训练材料 | `build/iford-gate56/{train0,train1,mined.npz}` 等 | 426 条基础样本派生 | 开发集，已多轮复用 | 不可当独立验收集 |

## 实测：清单构建器（真数据）

- 42 条 qwen3 录音全部 `split=dev` 建 manifest：`valid=true`，42/42 条声明的 `pcm_sha256` 与 WAV `data` 块的 raw PCM 哈希一致；同时记录容器 `file_sha256`。
- 按发布方划分（reviewed→dev、train-asr→train、holdout-asr→sealed）建 3 份 split：**invalid**，5 名说话人跨 split：
  - Dylan / Uncle_Fu / Vivian：dev + train
  - Eric / Serena：dev + sealed
- 结论：旧数据集的划分不满足新协议的说话人隔离，不能直接复用为 train/dev/sealed。

产物（41 上）：`build/iteration-dev-syn/{metadata.jsonl,manifest.jsonl,manifest-check.json,metadata-published-splits.jsonl,manifest-published-splits.jsonl,manifest-check-published-splits.json}`。

2026-12-18 复验：在 worktree `kws-pipeline-plan` @ `f6e67069` 上用当前 `plan/build_manifest.py` 重建 `build/iteration-dev-syn/manifest.jsonl` 与 `manifest-check.json`：42 行、dev=42、valid=true、0 errors、0 warnings；声明 `pcm_sha256` 与实测 `pcm_sha256` 逐行 diff 为空。结论不变：只能作为流程夹具与 DEV-SYN 种子，不能作为独立验收集。

## 配额缺口

| 集合 | 计划目标 | 现状 | 缺口 |
|---|---:|---:|---|
| DEV-SYN | ≥10,000 正例/词 | kw1 9、kw2 11（合成声线 5） | 约 1000 倍 |
| DEV-REAL | ≥2,000 正例/词 | 0 | 全部 |
| 负例 | ≥1,000 h | 约 2.8 h（特定非目标集） | 约 350 倍 |
| 说话人 | ≥40 | 5（合成声线） | 真人说话人 0 |

## 下一步

1. 启动多引擎、多声线合成（目标 ≥100 声线、≥10k/词），按说话人分组落 split。
2. 真人采集：20 人 DEV-REAL + 20 人 SEALED，每人 2 词 × 3 距离，用 `plan/collection-sheet.csv` 记录。
3. 负例采集：目标 1,000 h，涵盖电视、对话、近音词、播放重叠；与正例说话人隔离。
4. 每批入库都过 `plan/build_manifest.py`，失败（跨 split 泄漏）不得进入训练。
