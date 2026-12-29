# 数据采集协议（W2–W5）

目标：把 IFORD/PCR02 线的数据从"6+8 条合成正例"扩到可统计验收的规模。

## 1. 配额

| 集合 | 词 | 说话人 | 距离/方位 | 场景 | 数量 |
|---|---|---|---:|---|---:|
| DEV-REAL | 你好小窝 / 小窝小窝 | 20 人（≥10 男 ≥10 女） | 0.3–1 m / 1–3 m / 3–5 m；正面/侧面/后方 | 安静、混响、播放、双讲 | 每词每距离 3 次 × 2 会话 = 360/词 |
| SEALED | 同上 | 另 20 人（不重叠） | 同上 | 同上 + 移动 | 每词 600 次（政策最低） |
| DEV-SYN | 同上 | ≥100 TTS 声线 / ≥4 引擎 | 合成混响/加噪 | — | ≥10,000/词 |
| 负流 DEV | — | — | — | 电视/音乐/播放/对话/电机/家居 | ≥200 h |
| 负流 SEALED | — | — | — | 同上 | ≥24 h（0 FA 目标） |

> 说话人、声源、房间、引擎均不得跨 train / dev / sealed（`eval/manifest_check.py` 强制）。

## 2. 采集链路

1. 设备：PCR02（或 SSC305）最终 AFE 输出，16 kHz 单声道 S16LE；同时保留原始 PCM（若可）。
2. 同步记录：`device_id`、固件/程序 SHA-256、AFE 参数（DMIC/DPGA/NR/AEC）、采样率、增益。
3. 试次：每次唤醒词单独成段；前后各留 ≥0.5 s 静音；段内只出现一次目标词。
4. 负流：连续录制 ≥30 min/段，不切分、不补静音；标注场景与时间。

## 3. 元数据（每条录音一行，JSONL）

```json
{"id":"real-s01-0012","split":"dev","pcm_sha256":"<64hex>","duration_s":2.4,
 "speaker_id":"s01","source_id":"human","room_id":"r1","engine":"human",
 "word":"你好小窝","keyword_id":2,"distance_m":3.0,"azimuth":"front",
 "scenario":"quiet","session_id":"s01-a","afp_version":"...","path":"..."}
```

- `speaker_id`：匿名编号，不存真实姓名；跨会话保持一致。
- `source_id`：`human` / `piper` / `qwen-tts` / `cosyvoice` / `espeak` …
- `room_id`：录音房间编号；`scenario`：quiet / reverb / playback / double-talk / motor / far-field。

## 4. 试次标注（转 `references.jsonl`）

```json
{"recording":"real-s01-0012","duration_s":2.4,"speaker_id":"s01",
 "scenario":"quiet","distance_m":3.0,
 "expected":[{"keyword_id":2,"start_s":0.6,"end_s":1.35}]}
```

- `start_s` / `end_s`：词首 / 词尾（人工听辨或强制对齐后复核）；无词尾真值时标 `end_s = 词末能量包络`，不得省略。
- 负例录音 `expected: []`。

## 5. 质检（入库前）

- 采样率 16 kHz、单声道、PCM16；无 clipping（|peak| < 0.99 FS）；有效语音段 ≥ 0.3 s。
- 每条计算 `pcm_sha256`（解码后 PCM，不是 WAV 容器）。
- 跑 `python3 eval/manifest_check.py --manifest manifest.jsonl`：无 speaker/source/room 跨 split、无 PCM 重复。
- 每个 split 打印计数与时长；`SEALED` 单独存放，开发期不可读。

## 6. 隐私与授权

- 书面同意（用途、留存期、撤回方式）；不存真实姓名/联系方式。
- 原始音频只留内部存储；公开仓库只放脱敏聚合与 hash。
- TTS 声线/引擎的许可逐条登记（`engine` + 许可文件 hash）。

## 7. 交付物

| 文件 | 内容 |
|---|---|
| `manifest.jsonl` | 每行一条录音元数据（见 §3） |
| `references.jsonl` | 评分用（见 §4） |
| `collection-sheet.csv` | 现场记录表（`plan/collection-sheet.csv`） |
| `manifest-check.json` | `manifest_check` 输出（须 `valid: true`） |

## 8. R1 与锁定 QIVW 的配对验收采集

第 1 节的配额用于原采集计划。R1 与锁定 QIVW 的双工作点验收使用同一份独立封存清单，并以实际交给两套引擎的 PCM 哈希配对。两套引擎都要完整处理每条封存流，分别记录输入分包、工作点、模型或词资源哈希及回调位置。

- **自然负例**在锁定工作点前完成独立审核并记录审核哈希。当前配对评估器使用单侧 98.75% 界。在各自零误唤醒的最有利情况下，证明两套引擎均不超过每小时 0.1 次至少需要约 **43.83 小时**的已复核共同曝光。出现回调时按实测计数重新计算曝光下限。第 1 节的 24 小时适用于原采集配额。
- **正例**逐试次记录说话人匿名标识与已复核词界。当前评估器按说话人聚类，以 `总试次数² ÷ 各说话人试次数平方之和` 计算每词有效说话人数。在全部正确的最有利情况下，证明召回下界达到 95% 仍需至少 **877 位有效说话人**。试次数在说话人间不均衡，或存在漏检时，所需说话人数会增加。该数字用于采集可行性估算，实际验收以置信界为准。
- **板端链路**记录 F20 实际采集、唤醒回调、线程或进程 CPU、RSS 和交付延迟。F10 的同 PCM 锁定 QIVW 重放用于核对基线回调，单独保存设备及制品身份。

采集方先隔离封存，评估方再锁定两组工作点。开发集的零回调和按开发集挑选的门槛可用于筛选候选。封存验收按 `tools/codex_assets/pcr02_operating_point.py` 对照两组固定工作点与同一封存清单。

AISHELL 自然负例候选可用 `python3 -m tools.codex_assets.pcr02_negative_review plan --candidate CANDIDATES.jsonl --directory REVIEW_DIR` 生成听审批次，默认每批最多 30 分钟。独立听审人员按清单中的相对路径 `path` 在数据根目录打开原始 WAV，听完整条后填写 `reviewer_id` 和 `verdict`。整条确认无两条目标词填 `negative`，有任一目标词填 `target`，无法确认填 `uncertain`。其余列保留原值。

用 `python3 -m tools.codex_assets.pcr02_negative_review collect --candidate CANDIDATES.jsonl --audio-root WAV_ROOT --reviews REVIEW_DIR/review-*.csv --far-budget 0.1 --out REVIEWED.json` 复核提交的 WAV、PCM、样点数和候选身份。若分批时修改了 `--batch-minutes`，汇总使用相同的值。报告的 `recordings` 只收录确认的自然负例，封存方可将这些条目与独立正例放入同一份封存清单。空白批次不会增加已复核时长。

正例拼接或添加噪声前，先按原始目标片段完成分组。仅核对整段 PCM 会漏掉重新拼接的相同语音。运行 `python3 -m tools.codex_assets.pcr02_target_isolation --train fit.json --train-group fit --evaluation sealed.json`，核对每个目标的 PCM 切片与同时间轴的原始片段。输入以 `records` 或 `rows` 映射提供 `external_pcm`、`pcm_sha256`、`samples`、`targets`。添加噪声等保持目标边界的变换用 `source_pcm_sha256` 指向输入原始流，并在清单中保留该原始流记录。将工具回执随封存材料保存，并继续核对说话人、房间和录音来源隔离。
