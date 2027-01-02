# V1372 噪声底条件化与配对一致性

针对 V1371 已证伪的评分残差，不再改候选评分器。检索 [PCEN far-field KWS](https://arxiv.org/abs/1607.05666)、[LEAF/PCEN adaptation](https://arxiv.org/abs/2404.06702)、[Temporal Convolution KWS](https://www.isca-archive.org/interspeech_2019/choi19_interspeech.html)，以及既往 V1258 PCEN 失败；这次不替换 log-Mel，而把严格因果逐带地板作为条件输入。保留原 40 维 log-Mel、增 40 维非归一化地板（同原 TRAIN mean/std），初始扩展权重为零；对照同参数数目、同初始化、同样本和优化步，但地板置零。第三臂在已知同波形坐标的干净/含噪标签上加 stop-gradient clean KL，不改变推理形状。非商用合成研究，不是产品模型。

TRAIN 历史 573 已准入普通词对；2292 原视图 + 2292 新随机有色噪声局部/上下文互补位置变体，原始 PCM 和目标逐条校验。三个候选各 384 更新、4608 条呈现、151532 对齐有效帧、487596 标注帧；实际抽中 386/573 pairs，Piper/Kitten 768/384 pair draws，存在根不平衡，三臂一致。无目标词/人声训练。

全新冻结板以 1132 既往词与 684 音素路径排除后选 12 普通最小对立词族，35 音素、23 关键类别。新载句 state…slowly / utter…aloud，Piper 671/672，Kitten Otis/Eleanor（TRAIN 外、曾用于其他研究）。192 原声 / 384 配对波形，Piper 84/96、Kitten 96/96 每条件 native qualified，0 rail；未准入样本不纳入局部指标但连续诊断保留。真实前向 1600 次，8,872,624 评分单元。第一次评估在评分前发现少数7/6音素长度没有同长度第三个新词；加入已有 TRAIN 词典可证物理缺席路径，未看分数，未重训。

|5dB near+全竞争（qualified）|冻结基线|同预算控制|条件化|条件化+一致性|
|---|---:|---:|---:|---:|
|Piper phase0 /84|5|7|8|12|
|Piper phase2 /84|5|5|8|6|
|Kitten phase0 /96|9|9|10|8|
|Kitten phase2 /96|10|7|11|7|

条件化 AUC .766/.782/.709/.699 vs control .741/.754/.708/.694；局部音素正确数未持续提升；一致性在 Kitten noisy phase2 86/360 vs control 98/360，clean 135/360 vs control 147/360。保留原近全竞争弱结果，无降门槛。

16 条连续拼接真实前向流/臂，每臂 691.36 秒（四臂同流 64 真前向；CAL/LOCKED 各六词族独立，纯合成）。CAL 取所有负释放峰值作为严格阈值，LOCKED 四臂均 0/96 可覆盖、0 负 query-stream crossing；CAL 仅条件化和一致性各 1/96 可覆盖。这是候选峰可覆盖上界，不是事件 FAR 或真实产品验收；不另调阈值。

C11 独立地板 19,743 帧/789,720 band cells、629 分块，最大误差 1.91e-6；状态 164B。x86 一线程前向基线/候选 23400/25960 参数、93600/103840 float 权重字节，单 157 帧 clip median 0.69/0.75/0.67/0.66ms（非完整前端/ARM/SSC305）。5 focused tests 通过。无产品晋升。

结论：地板条件化相较等预算控制存在小幅有利趋势，但未解决绝对开放拒绝；一致性不稳定。不得将这轮作为双词交付。下一阶段从声学标签/编码器能力上限重新审视，避免同一训练集继续堆特征与评分器。

独立观察器固定 Parakeet TDT INT8 真实 384 次前向，结果仅作为新声学板的词级诊断，具体见 observer-aggregate.json（并非人工发音标签）。
