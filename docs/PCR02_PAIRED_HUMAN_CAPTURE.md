# PCR02 中文唤醒词同人配对采集

用于验证「你好小窝」「小窝小窝」与「你好小布」「小布小布」「你好小屋」「小屋小屋」在同一说话人、同设备、同采集链上的差异。该采集批用于轻量末音复核的开发与按说话人留出验证。自然误唤醒率和产品比较继续使用另行封存的长流与双词真人数据。

## 生成采集表

从仓库根目录运行，提供一个尚未创建的私有采集目录。命令需要 Python 3.10 或更新版本。

```sh
rtk python3 -m tools.codex_assets.pcr02_paired_capture plan --output /restricted/pcr02/paired-plan
```

默认给 12 个匿名说话人安排两个会话。每个会话包含六条短语，每条两遍，顺序打散。按人冻结划分，8 人用于拟合，4 人用于留出验证，一共 288 条采集任务。改变人数、重复数等参数应在采集前完成。

- `capture.csv` 交给录音执行者。每个会话保持房间、位置、设备、音频路由、前端处理方式和采集增益一致。被试逐条自然发声。按 `speaker_id/session_id/recording.wav` 保存原 PCM16 单声道 16 kHz 音频，每条留出可用的前后背景，避免截止词尾。
- `sessions.csv` 记录实际房间与设备匿名编号、配置对应的音频路由 SHA-256、距离、方位角和研究用途的 consent scope。仅在已先核明该会话的研究授权后填写 `research-kws-development`，登记页不会验证授权文件。
- `review.csv` 交给独立复核者。用匿名录音 ID、实际听到的文字和发声起止采样点回填，通过才写 `reviewed=yes`。复核时只提供录音和这张表，把含预设短语的 `capture.csv` 留给录音执行者。如实际所读短语与采集任务不符，重录并重审相应任务，保留真实转写。

## 验证采集结果

```sh
rtk python3 -m tools.codex_assets.pcr02_paired_capture intake \
  --plan /restricted/pcr02/paired-plan \
  --audio-root /restricted/pcr02/wav \
  --output /restricted/pcr02/paired-reviewed
```

工具要求两组计划、会话和复核完整，校验音频 PCM、完整 WAV 摘要和样本时间。两组之间及组内的重复 PCM 都会拒绝。只在校验通过后输出私有 `fit.json`、`holdout.json`、留出片段和词尾清单，以及 `receipt.json`。两个开发清单遵循现有 [受限开发语料契约](RESTRICTED_DEVELOPMENT_CORPUS.md)。同人同会话对应的四条近音录音保留为空唤醒窗口。`receipt.json` 绑定计划、会话声明、两组开发清单及留出回放清单的摘要。调用方检查命令退出状态及回执后再使用输出。

需要音节对齐开发样本时，在 `intake` 添加 `--syllable-review /restricted/pcr02/syllable-review.json`。文件包含 `schema`（`pcr02-syllable-review-v1`）和 `recordings`。每条记录包含匿名 `recording`、PCM 内容的 `pcm_sha256` 和 `syllables`，其中每个音节用 `[字, 起点, 终点]` 表示。音节与已复核的听写逐字对应，使用 PCM 样点半开区间，允许音节间保留静音。首尾与 `review.csv` 中整条短语的起止一致。可逐批提交完成标注的子集，工具按原计划的说话人切分导出 `fit-syllables.jsonl` 与 `holdout-syllables.jsonl`，并记录相应的行数和 SHA-256。带停顿的发音保留原样点坐标，便于检查跨停顿候选是否由同一条发声组成。

用现有同 PCM 评测工具的计划模式导出留出录音的锁定 QIVW 输入身份。真实回放时使用同一 `--manifest`，绑定已冻结的 R1 制品和 QIVW 事件回执，再用 `--word-ends /restricted/pcr02/paired-reviewed/holdout-word-ends.jsonl` 计算词尾交付偏差。近音单片全标为 `human_clip`，从这些片段计算触发比例。

```sh
rtk python3 -m tools.codex_assets.pcr02_field_pair \
  --root /restricted/pcr02/wav \
  --manifest /restricted/pcr02/paired-reviewed/holdout-clips.jsonl \
  --delivery --feed-only --plan
```

拟合模型、选阈值和特征筛选只读取 `fit.json`。`holdout.json` 用于候选冻结后的单次对照；报告压制近音的收益时，同时报告两个目标词正确单次的损失。结构验证的回执不证明实际说话人身份、实际路由、授权真实性或人工标签质量。原音和两个清单仅留在受限本机存储。
