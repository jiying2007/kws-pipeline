# AISHELL-1 sealed 负例源就绪（2026-12-22）

> 路径 B 的 sealed 侧数据准备完成并通过全部数据侧门禁。
> 训练侧（THCHS 全量 + 合成正例）与 sealed 侧（AISHELL-1）字节级隔离已核验。

## 1. 语料落地
- 源：OpenSLR 33 `data_aishell.tgz`，trmal 镜像，15,582,913,665 B，`gzip -t` OK。
- 落地：`192.168.1.41:/vsdata/leiwenjun/work/audio_process/_scratch/aishell1-20261222/`
- 解压：400 speaker tarball → `wav-flat/train/S####/*.wav`，共 141,925 个 WAV。
- 格式：全量 16 kHz / mono / PCM16（`build_aishell_sealed_manifest.py` 逐文件校验）。

## 2. sealed manifest（`sealed-manifest.jsonl`）
- 141,925 行 / 400 speakers / **179.3776 h** / 141,909 个唯一 PCM SHA-256。
- 每行：`id` / `speaker_id`(aishell-S####) / `path` / `pcm_sha256` /
  `source_id`(openslr-33-aishell1) / `room_id`(aishell1-room) / `split`(sealed) / `expected:[]`。
- 兼容 `export_negative_events.py`（speaker_id+path+expected）与
  `retrain_isolation_gate.py`（speaker_id+pcm_sha256+source_id+room_id）。
- transcript 筛查（141,600 行）："你好小窝" 0、"小窝小窝" 0、"小窝" 0、
  "你好" 4 —— 无唤醒词污染。

## 3. 数据侧门禁（实测，均在 41）
| 门禁 | 工具 | 结果 |
|---|---|---|
| sealed 源准入 | `sealed_source_admission.py` | **PASS**（Apache-2.0 / 179.38h≥30 / 400≥40 spk / 16k / independent） |
| 字节级跨源隔离 | `retrain_isolation_gate.py` | **PASS**（train 13388 vs sealed 141925 PCM 哈希，0 重叠；60 vs 400 spk，0 重叠） |
| 曝光可行性（path B） | `retrain_split_feasibility.py` | **PASS**（train THCHS 34.1591h/60spk；sealed AISHELL 179.3776h/400spk） |
| 三门聚合 | `retrain_acceptance.py` | **FAIL（诚实）**：`joint report missing`，`all_checks_ran=false` |

- 为让 PCM 级隔离真正可核验，新增 `plan/enrich_manifest_hashes.py`
  给 THCHS 训练侧补 `pcm_sha256`/`source_id`/`room_id`
  （旧 manifest 缺此字段，否则隔离门禁的 PCM 比对是"未看"）。
- 加固测试：+4（AISHELL manifest 命名空间/WAV 校验/transcript 筛查 + enrich 哈希），
  本地 **88 tests OK**。

## 4. 剩余边界（未声明完成）
- `joint` 可行点需真实重训模型产出，当前仅有诊断模型（不可 promote）。
- 真实重训仍缺 reviewed 正例源（合成数据为 test-only contract，不满足产品准入）。
- 未在 AISHELL 上跑 FAR 曲线（179h 全量流式推理成本高，留待重训后统一验收）。

## 5. 证据文件（41 scratch）
`aishell1-20261222/{sealed-manifest.jsonl, speaker-hours.json, sealed-summary.json,
thchs-train-enriched.jsonl, isolation-report-bytelevel.json, pathB-speaker-hours.json,
pathB-sealed-speakers.json, pathB-feasibility-report.json, aishell-candidate.json,
aishell-admission.json, acceptance-dataside.json}`
