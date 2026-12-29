# KWS 声学与实际唤醒验收 V3（2026-12-29）

**生效范围：后续研究方案和新冻结的评测；历史实验及旧 G1/G5 原始规则、结果、模型 SHA 和失败记录不改写。** 两个英文目标继续独立保留。当前仅纯合成、非商业科研；真人/最终 AFE/SSC305 产品测量保持延期和 NOT_RUN。此口径不赋予训练数据准入、商用发布、产品认证或模型晋升权限。

## 1. 行业依据与项目指标

- 正式技术规范 [ETSI TS 103 504 V1.1.2 (2026-07)](https://www.etsi.org/deliver/etsi_ts/103500_103599/103504/01.01.02_60/ts_103504v010102p.pdf#page=30) §5.4/§6.3–6.4/§7：远讲语音助手 FRR 建议每测试条件至少 60 次唤醒试验；DUT 的 FAR 流程使用 24 小时通用语音，报告素材来源及其中实际唤醒短语出现情况，FAR 以单位时间错误唤醒数表示。规范描述测量及报告方法，不规定本项目合格阈值。其无目标泛语音设备程序与本项目「无唤醒意图」实际运营流是不同测试口径，两者分别报告。现阶段 40h 与 0.10/h 等仍是项目自定研究目标，不是 ETSI 的强制合格值。

- Amazon [AVS 声学测试说明](https://developer.amazon.com/en-US/blogs/alexa/device-makers/2023/08/acoustic-certification-alexa-august-2023) 将 FRR、FAR 和响应准确率分开，在近场、远场、安静、设备播放、背景噪声中测试。
- Google [Small-footprint multi-channel keyword spotting](https://research.google/pubs/small-footprint-multi-channel-keyword-spotting/) 报告固定 0.1 FA/hour 工作点的 FRR；[Google Assistant contextual ASR](https://research.google/pubs/keyword-spotting-for-google-assistant-using-contextual-speech-recognition/) 区分端侧误接受、误拒绝和后级上下文验证。
- [Interspeech 2023 DET research](https://www.isca-archive.org/interspeech_2023/ribeiro23_interspeech.pdf) 使用 FRR/FAh 曲线，将 0.1 FA/h 下约 5% FRR 作为体验参考，10% 在一些场景可接受；[Interspeech 2025 confusable phrase research](https://www.isca-archive.org/interspeech_2025/zhang25h_interspeech.pdf) 单独研究近音混淆。

这些是公开行业实践和论文参考，**不是通用于所有产品的强制合格阈值，也不是 Alexa/Google 官方认证门限**。本项目保留原英文 G5 研究约束并明确系统级目标。

## 2. 两层真值，禁止把文字等同于声音

在打开候选锁定结果前，由独立评审按目标词、实际发音、语境、口音和原始 PCM 固定类别。保留请求意图、实际声学身份、原始观察器文本及冲突，不能根据候选触发与否改标签。

| 类别 | 处理 |
|---|---|
| TARGET | 有意唤醒且完整目标声学路径成立；正常口音、轻声、连读及预登记合法变体仍为正例 |
| EQUIVALENT | 在登记口音和实际语音中与完整目标声学等价；若有意唤醒，计入正例，否则单列混淆诊断；不作为纯声学必拒负例 |
| NEAR_DISTINCT | 有独立证据支持实际音素/完整路径与目标不同；只在独立困难负例分母计算触发率 |
| OTHER_WAKE | 另一真实唤醒词，对当前模型为竞争负例，须绑定另一词的声学支持 |
| OPEN | 已知普通语音、缺前缀/尾词、无关语音或非语音；剪辑诊断不替代自然长流 |
| UNKNOWN / UNAVAILABLE | 无法确定声学类别或生成失败；保留计划分母和原始事件，不冒充正或负，不增加有效证据 |

Hey Mero /heɪ ˈmɛroʊ/ 与 Hey Marrow 在有 Mary/marry/merry 合并等相关读音的口音中**可能**声学等价。不是所有口音或每次合成都相同；必须按同一原 PCM 和真实可支持读音逐条确认。Hey Vosen 的 /v/–/b/、/s/–/z/ 等若实际存在有辨识力的不同音素，仍为困难负例。中文同理：文字“窝/屋/吴”不同或多 ASR 拼写一致不能代替实际声学类别。

**操作意图层与声学层分离：** 在没有唤醒意图的真实连续背景（普通对话、TV、播放等）中，实际发生的唤醒仍计入系统 FA，包括意外出现的同音完整词。不得借同音原则事后删除这些长流事件或剔除曝光。同音挑战只取消不可能的逐词强制拒绝，不取消用户体验指标。

如果意图本身需要区分真正同音词，需要另一个已授权的可测信号（上下文、交互验证等）或改词；不应把纯声学模型无法解决的任务当成算法缺陷。当前先保留两词，不因同音争议删模型或训练目标。

## 3. 固定工作点和分层门限

### 当前纯合成科研（独立固定 CAL/LOCKED）

- 延续 G5：CAL 20h、LOCKED 40 个独立母轨小时的预登记设计；严格绑定两独立模型、真实重放、阈值、完整性 margin、decoder cooldown、音频身份、声源和数据划分。阈值仅由 CAL 决定；开放 LOCKED 后不再选择阈值。
- 每词至少 96 个计划目标，已支持目标至少 92/96；确认正例 FRR ≤10%，计划目标实际有效命中 ≥90%。生成失败/不确定仍纳入计划覆盖和有效命中报告，不混入「已确认正例」FRR。
- 每个**预先声明、真实可区分**的困难负例族至少 96 个计划条件，确认覆盖 ≥90%；困难负例逐剪辑触发率 ≤5%（保留原 G5 5% 项目预算），另列交叉唤醒相同预算。不是零误触硬门；以 96 条为例，4 次触发 ≤5%，5 次 >5%。不把未知近音当成正确拒绝。
- 每词连续 FA/h ≤0.10，原 G5 更严格的单侧 97.5% Poisson 上界亦 ≤0.10/h；至少 40h、40 个不同母轨。须有独立常数率假设审查；相关/聚集流量需独立评审调整后的置信界，不能强行套 Poisson。40h 零事件的上界约 0.0922/h，而不是 0。另测实际仲裁后双模型系统总 FA/h，项目目标 ≤0.10（单侧 95% 上界），不得把两路计数简单相加当成真实整机回调。
- 匹配窗保留 word end −100ms 到 +750ms；成功匹配事件词尾时延 P95 ≤500ms。重复或超窗回调另计，不用离线声学 score 代替真实事件。报告 p50/p95/p99 及未匹配数；新增入口首先输出 P95，完整 G5 仍负责分位及独立重放。
- 合成 1 FA/h 可作早期开发参考操作点，但不是 0.10/h 的替代正式研究门。短孤立片段、强教师准确率、观察器局部分类、PER、TTS 合成覆盖数均是诊断，不能给出自然 FA/h 或当前最终模型通过。

### 将来单独授权真实研究/产品验收

项目目标（非行业统一强制阈值）：自然独立人声 FRR ≤5%（主要场景），5m 等困难场景另行预登记非劣界限及目标（可设 ≤10%），双模型整机实际 FA/h ≤0.10/h，词尾真实回调延迟 P95 ≤500ms。分别覆盖 1m、3m、5m，方位、口音、音量、静音、背景语音、TV/音乐/设备自身播放，以及最终双麦 AFE 与机器人自身噪声。CPU/RSS、模型/工作区大小、RTF、p99、deadline miss 用实际 SSC305 测量。实际自然流与合成流不混池、不用同一原音重复拼接制造独立时数。延迟必须说明 sample clock 还是应用回调；QEMU 不是实板。

上述目标只用于将来独立测量，不改变当前纯合成科研继续推进的授权。真实验收没有输入时仍为 NOT_RUN，不能把当前合成结果写成产品认证通过。

## 4. 统计和审计

报告每个词、声源、家庭/说话人、场景、困难负例族的分子/分母、点估计及不确定性，包含 UNKNOWN、UNAVAILABLE、错读和代价。FRR/剪辑误触提供单侧 Wilson 描述性上界；相同家庭或派生录音相关时需家庭/会话级 bootstrap 或既有 G5 家庭配对区间，不把逐条 Wilson 当独立人群推断。DET 曲线用于开发，锁定集只验证冻结工作点。极小分母不能证明可靠、0 次误触不证明真实 FAR=0，也不要求每个小切片估计量完全不回退。按 ETSI 建议，未来真实主要条件逐条件预登记至少 60 次有效唤醒试验、足够独立说话人/母轨和各自目标；不足时为未建立证据。现有数字评分的合并门（numeric_all_checks）仅表示 pooled research checks，不表示每场景达标；即使整体95/96通过而远场1/1漏唤，也不得宣布远场通过。逐条件支持数量和结果必须独立呈现。

## 5. 新增可执行读回（不改历史 G5）

`research/english_kws_v7/industry_metrics.py` 采用冻结设计和重放两个独立 JSON（各自原始 SHA256）。它计算候选相对声学标签、确认 FRR、计划召回、同音诊断、真实区分困难负例和实际连续回调 FA/h；系统级仅接受绑定实际仲裁日志。程序只检查固定身份与统计契约，不自行证明数据声学真值、来源资格、外部评审或真实设备；始终 `promotion_allowed=false` 和 `product_acceptance=NOT_ESTABLISHED`。

```sh
python3 -I -S -B research/english_kws_v7/industry_metrics.py \
  --design DESIGN.json --design-sha256 DESIGN_FILE_SHA \
  --replay REPLAY.json --replay-sha256 REPLAY_FILE_SHA \
  --output REPORT.json
python3 -I -S -B tests/test_english_kws_v7_industry_metrics.py -v
```

设计 schema `english-kws-industry-eval-design-v1`：scope（synthetic_locked/natural_locked）、固定 annotation/split/corpus/calibration SHA、每模型 pack 与工作点 SHA、预登记场景及近音 stratum、逐行计划/实际类别和证据、PCM/采样数/词尾/声源/家庭，独立母轨与负意图评审 SHA、可选实际系统仲裁绑定。重放 schema `english-kws-industry-eval-replay-v1`：设计规范 JSON SHA、双模型相同绑定、每模型短句及连续母轨的真实事件采样号和 rate assessment；可选实际系统仲裁回调。原始冻结设计的所有条目必须完整回读。测试为程序夹具，不宣称实际模型测评。

历史 `g5_metrics.py` / `scored_decoder.md`、旧数值门和此前 V1230/V1231 等代理试验记录原样保存；新规则只能应用于重新冻结、具有足够声学分类证据的新研究（旧数据回溯仅作敏感性诊断，不得晋升）。不因过去失败或某个唤醒词的低成绩而回头挑选近音分类、阈值、排除条目。
