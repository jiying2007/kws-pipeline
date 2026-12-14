# PCR02 真人片段与连续负例的离线对照

同一录音含多次双词唤醒时使用[带时间标注的连续录音对照](R1-MIXED-FIELD.md)，单独统计跨边界回调。

[双词开发盲测与身份核验](R1-FIELD-IDENTITY.md)提供双词无标签计划、模型和词包摘要校验、尾部输入对照及报告摘要的解释。

仅供独立非商业研究。沿用 QIVW-PAIR.md 的 SDK 版本、资源、槽位和 640 样本协议。工具只启动指定的本地 R1 回放程序。QIVW 参考必须来自另一独立测试实例，禁止使用在用业务会话。没有参考时只能选择 --candidate-only。

## 输入与复测

准备经授权的单声道 16 kHz PCM16LE WAV，逐文件使用一行 JSON。wav 必须为根目录下的相对路径。pcm_sha256 是去除 WAV 头后的有序 PCM 摘要。如下仅展示格式，摘要需替换。

```json
{"wav":"voice/0001.wav","pcm_sha256":"<64 hex>","label":1,"kind":"human_clip"}
{"wav":"ambient/0001.wav","pcm_sha256":"<64 hex>","label":0,"kind":"natural_negative"}
```

- human_clip 为独立真人片段。1 对应你好小窝，2 对应小窝小窝，0 为非唤醒片段。每条正例只允许一次预期唤醒。
- natural_negative 只接收标签 0，必须是确认没有唤醒词的自然连续录音。不得将重复、重叠、合成或拼接负例标为自然长录。
- development 用于研发和协议验证，标签为 0、1、2。类别、授权与标签依赖提供方核实，脚本无法鉴别真实性。相同 PCM 拒绝重复计数，无法识别部分重叠。
- 一个文件对应一个会话，文件内不重置，不补静音，不截断尾块。为控制内存，每次读取最多 40960 个样本，经管道由 R1 以 640 样本为单位消费。音频不整体加载，事件和程序诊断输出仍占内存。

```sh
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --dry-run
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --plan
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --replay "$REPLAY" --candidate-only
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --reference "$REFERENCE" --dry-run
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$AUDIO" --manifest "$MANIFEST" --reference "$REFERENCE" --replay "$REPLAY"
```

计划只给出协议、库和资源摘要、PCM 摘要和样本数。参考行必须逐条补齐 completed=true 和按时间排序的 slots，零事件填空数组。对照中的 pairs 以 QIVW/R1 为顺序。自然负例按总触发次数除以总时长计算每小时事件数，同一文件多次触发全部计入。仅有槽位时无法做事件时间对齐或词尾延迟分析。无参考不输出厂商计数。

## 按说话人留出

短语音清单可选加 `--speaker-split "$SPLIT"`。本地 JSONL 每条 PCM 对应一行，四个字段分别为当前 PCM 的 SHA256、增强前原始录音 PCM 的 SHA256、不含身份信息的稳定说话人代号和分组。未做增强时两份摘要相同。

```json
{"pcm_sha256":"<当前摘要>","source_sha256":"<原音摘要>","speaker":"s01","split":"holdout"}
```

每条录音只声明一次，分组必须包含 train 和 holdout。说话人代号、原音不能跨组。适用于 human_clip 和 development，连续环境负例请单独处理。工具只能核对声明一致性，无法识别同一人使用多个代号或验证原音与派生录音的关系。全量清单仍逐条核验音频，计划、回放、厂商参考和可选词尾标注只覆盖 holdout。每次执行都应传入相同的分组文件。计划不输出代号和标签。

holdout_by_speaker 按来源和标签分别统计。每位有该标签的说话人先计算正确命中比例或负例触发比例，再等权取平均。worst 分别取最低命中比例和最高触发比例。正例只有恰好一次正确词才算命中。该统计不能替代时长误触率。

同时提供独立 QIVW 参考时，holdout_by_speaker.paired 对相同片段比较两引擎。正例以恰好一次正确唤醒为成功，负例以无触发为成功。r1_only 和 qivw_only 为仅该引擎成功的片段数。每位说话人先计算 R1 成功比例减去 QIVW 成功比例，再统计等权平均差 mean_delta、最低差 worst_delta、改善与退化的说话人数。正值对 R1 有利，负值对 QIVW 有利。即使总体命中相同，仍应检查 speakers_regressed。

## 口音和近音分组

可在上述命令同时追加 `--speaker-split "$SPLIT" --holdout-tags "$TAGS"`。仅适用于留出集全部为 human_clip 的情况。标签文件为本地 JSONL，每个留出片段恰好一行，训练片段不得写入。没有可靠分组依据时填 unknown，不筛掉难例。

```json
{"pcm_sha256":"<留出片段摘要>","tag":"accented"}
```

正例按该次发音标为 standard、accented 或 unknown。负例按目标使用场景标为 frequent、rare、challenge 或 unknown，分别表示常见短语、少见短语、刻意构造的真人挑战读法和未分类。先确认文本与录音是否构成目标词，再依据独立的场景频次资料标记常见度。仅凭发音相似不能推断出现频率。不要把合成或拼接片段标成真人。工具只校验声明，不识别口音，也不推断说话人的籍贯。

在查看引擎结果前冻结标注。标签参与 cohort_sha256，不进入厂商回放计划。holdout_by_tag 按组给出逐词计数和说话人等权结果。核对两词的实际覆盖人数，缺失组没有输出。优先检查带口音正例的退化和高频短语的触发。挑战组单列排查，不与自然环境时长合算。每小时误触仍需单独使用 natural_negative 连续录音。

本轮主机验证使用七条不同长度的静音协议夹具模拟声明，其中留出六条，覆盖六种标签。预检和实际 R1 回放的分组摘要一致，未加载厂商实例。配对差异用模拟事件验证。上述夹具不能作为真人或 QIVW 性能证据。

评估口音时按经授权、已标注的口音组分别准备清单，保持同人同原音在所有清单的留出归属一致。工具不从声音或代号猜测口音，也不跨多次调用检查分组。常见称呼、日常对话和刻意构造的近音压力样本分开测，报告对应的命中、错词和误触。自然连续背景另按确认的负例时长统计，避免用同一句话的多次相位偏移估算生活中的误触频率。

## 主机验证

- 仓库外 help、dry-run、plan 及 20 条模拟空参考的格式检查通过。模拟参考未用于效果对照。26 项 Python 测试通过。120 秒加 1 个样本的合成静音在主机基线单次连续输入 1920001 样本，零事件，仅验证管道及尾块。
- Qwen20 共 559360 样本，开发集无前后补零，逐条复位。基线 10/10，增益加替换峰间隔版 9/10，负例均 0/10。沿用 pcr02_qivw_pair.inputs 的完整 64 条顺序，逐条比较 host-f32、host-level、host-pair 和 host-pairlevel，四版均为 20/38、负例触发 0/26。开启增益的两版在零基索引 9 丢失一次、53 增加一次。该组差异随增益开关变化，未随间隔规则变化。维持增益默认关闭。
- 此轮未获得真人双词、自然长录或真实 QIVW 参考，不能据此推断产品准确率。

## 只统计送入音频期间的回调

对照持续工作的业务时，使用 `--delivery --feed-only` 导出 v3 计划。文件结束时不追加音频，不调用 R1 离线结束函数。只计入从首块提交到最后一块提交返回期间已观察到的回调。按 v2 的块进度和槽位格式记录，协议标识使用计划给出的 `qivw-pcr02-sdk-850-650-16k-mono-s16le-640-reset-no-tail-feed-only-v3`。独立参考必须能在相同边界取到可靠快照。随后正常结束并清理独立实例，排除结束阶段及迟到的回调。completed 表示输入处理和该边界的记录均已完成。不能把 v2 结果改名作为 v3，工具拒绝两个版本交叉读取。无法可靠分离时保留 v2。

```sh
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --feed-only --plan
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --feed-only --replay "$REPLAY" --candidate-only
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --feed-only --reference "$V3" --dry-run
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --feed-only --replay "$REPLAY" --reference "$V3"
```

v3 要求支持 --live-delivery 的回放。零事件也必须有准确的模式和样本数标记。回放只在模型实际收到输入时计数。文件在待定期结束时可能少报尚需后续语音才能确认的词，仍须单列录音尾长。见[结束与分块对照](R1-FEED-ONLY.md)。

## 可选的回调输入进度对照

给原有命令追加 `--delivery` 使用独立的 v2 协议。默认 v1 只比较槽位。首次导出计划、独立参考的格式检查、仅自研回放、双方对照依次如下。R1 回放程序也须支持 `--delivery`。

```sh
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --plan
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --reference "$REFERENCE" --dry-run
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --replay "$REPLAY" --candidate-only
rtk python3 -B tools/codex_assets/pcr02_field_pair.py --root "$ROOT" --manifest "$MANIFEST" --delivery --replay "$REPLAY" --reference "$REFERENCE"
```

v2 沿用 [QIVW-PAIR.md](QIVW-PAIR.md) 的库、资源、槽位、阈值及单文件会话规则。使用计划中的新 protocol 标识，除 completed、slots 外必须追加 delivery_samples。两个数组逐项对应，无事件时均为空。每个值是观察到该回调时已提交的累计样本数，按原始顺序记录，允许同一块的多个回调。每块 640 个样本，末块按真实长度。发起本块调用前先计入本块。独立实例必须能可靠记录回调对应的提交进度，无法获得时沿用 v1，禁止用声学位置或事后推测填充 v2。

R1 直接在同步回调处记录输入块末端，另校验完成标记和模型依赖位置。仅双方都恰好命中一次正确词的正例参与 delivery_pairs。按来源和词分别报告配对数、R1 早于、同块、晚于参考的计数，以及 R1 减参考的中位差。每 16 个采样点为 1 ms。负值表示提交更少音频时已观察到 R1 回调。该差值受到输入分块及异步调度影响，不能代替词尾标注、墙钟响应时间或用户体验延迟。漏检、错词和重复仍保留在完整分类统计中。无参考时仅提供自研计数。

## 可选人工词尾标注

在 --delivery 下给 --dry-run、--candidate-only 或 --reference 增加 --word-ends "$MARKS"。仅在本地使用，不进入 --plan。JSONL 每个正例一行，字段为 pcm_sha256 和 word_end_sample。后者为从文件起点到人工标记词尾的采样点数，左闭右开，范围为 1 到文件样本数。禁止用回调、模型依赖或文件长度推断标注。须覆盖全部正例，不能重复或标注负例。

word_end_offsets 按引擎、来源、词号分组。min_tail_ms 表示组内词尾到录音结束的最短时长。outcomes 保留全部分类。仅恰好一次正确命中的文件计入偏移，按回调时已提交样本数减人工标注值再除以 16，给出中位数、最大值和提前触发数。两个引擎可能命中不同子集，配对比较继续使用 delivery_pairs。偏移受回调分块影响，不能作为墙钟延迟。采集边界影响见[尾部实验](R1-TAIL.md)。

## 设备观察

通过既有 ADB 通道只读观察，业务 PID 在约 130 秒的抽样窗口内相同。僵尸进程三次计数为 69、70、71，中间一次 70 个均为 sh，其父进程对应 adbd。不可中断等待任务 21 个，父进程均为内核线程管理进程。该关联不足以确定资源耗尽根因。停止新建 shell，未上传、运行回放、切换业务或重启服务。待设备侧确认进程回收恢复后再进行独立负载验证。
