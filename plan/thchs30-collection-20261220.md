# THCHS-30 独立负例采集与接入 runbook — 2026-12-20

## 目标
补齐独立负例曝光缺口：当前 2.807 h，FAR=0.10/h、0 误触需 ≥29.957 h，缺 27.150 h
（`plan/negative-exposure-gap-20261220.md`）。THCHS-30（SLR18）提供约 30 h 普通话朗读语音，
Apache-2.0，与 HI-MIA / qwen3 种子无 speaker 交集，且从未用于本模型训练或开发。

## 源选择依据
| 候选 | 体积 | 许可 | 排除原因 |
|---|---|---|---|
| LibriSpeech | 6 GB+ | CC BY 4.0 | 已暴露 517 条（English backbone 路线），不能作 unseen |
| AISHELL-1 | 15 GB | 许可待澄清 | 权利未澄清前不得标 commercial-clean |
| MobvoiHotwords | 17 GB | Apache-2.0 | 220 h 非关键词，但 0.6 MB/s 下载需 ~8 h |
| **THCHS-30** | **6.4 GB** | **Apache-2.0** | **选定**：30 h、speaker 可解析、provenance 干净 |

## 管线（已用 HI-MIA holdout 20 clips 端到端验证）
1. 下载：`wget -c https://openslr.trmal.net/resources/18/data_thchs30.tgz`
   - 41 上 trmal 镜像实测峰值 6-7 MB/s；`_scratch/negative-collection-20261220/thchs30.tgz`。
2. 解包：到 `_scratch/negative-collection-20261220/thchs30/`，只读 `data/` 下 16k wav。
3. 生成 manifest：`plan/build_negative_manifest.py --wav-dir <data> --out <manifest.jsonl>`
   - speaker_id = 文件名前缀；`expected=[]`；无音轨来自 HI-MIA / qwen3。
4. 导出逐事件：`plan/export_negative_events.py --manifest <manifest> --wav-root <dir> --model-root build/iford-gate57 --out <events.json>`
   - 输出 schema `kws-negative57-events-v1`，与原 HI-MIA 导出一致。
5. 出曲线：`plan/negative57_far_curve.py --events <events.json> --out <curve.json>`
   - 检查 `exposure_ok` 与目标 FAR=0.10/h 下是否存在可行工作点。
6. 验收：`eval/iteration_report.py check-gates` + `manifest_check.py` 跨 split 零重复。

## 曝光达标策略（合并双源）
THCHS-30 标称 30 h 但 wav 精确时长待测；若仅 ~30 h，对门槛 29.957 h 余量不足。
达标路径 = **HI-MIA holdout 2.807 h + THCHS-30 ~30 h ≈ 32.8 h**，两源 speaker 天然隔离
（HI-MIA `0004` 数字前缀 vs THCHS `A2`/`B1` 字母前缀，零冲突）。
实现：把两份 manifest 拼接为一个 `combined-manifest.jsonl`（speaker_id 全局唯一即可），
喂 `export_negative_events.py` → 曲线自动按总曝光计算，无需改工具。

## 隔离硬约束
- THCHS-30 speaker 与 HI-MIA 20 train / 15 holdout、qwen3 种子零交集（不同语料库，天然隔离）。
- 仅用 `data/` 朗读语音；`test-noise.tgz` 属噪声增强，不计入独立语音曝光。
- 不得与 DEV / SEALED 同说话人；全程 `split=dev` 独立负例，不进训练。

## 状态（2026-12-20）
- [x] 通用导出脚本 `plan/export_negative_events.py` + manifest builder（提交 `2516882`）
- [x] HI-MIA holdout 20 clips 端到端验证：导出→曲线 schema 兼容，`INSUFFICIENT_EXPOSURE` 符合预期
- [ ] THCHS-30 下载中（41 scratch，wget 断点续传）
- [ ] 解包 → manifest → 全量导出 → FAR 曲线
- [ ] 验收门禁全绿后，才允许重新评估 `promote`

## 注意
- 曝光达标是**必要非充分**条件：FAR 曲线达标后仍需 FRR@FAR 配对比较与 SEALED 一次性放行。
- 合成负例（qwen3/TTS）不计入独立曝光，不能单独放行。
