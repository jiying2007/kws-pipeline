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
