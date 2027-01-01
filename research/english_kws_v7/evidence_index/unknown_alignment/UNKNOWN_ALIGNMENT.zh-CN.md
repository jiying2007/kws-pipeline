# V1342 名义词内未知标签与独立教师对齐实训
Base staging 068d2029bea0b63296d47fdc5778cd33063865cd，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。纯合成非商业研究，目标真实音频不进入训练。参考 [CTC原论文](https://www.cs.utoronto.ca/~graves/icml_2006.pdf) 和 [Less Peaky and More Accurate CTC Forced Alignment](https://arxiv.org/abs/2406.02560)；CTC输出峰不是持续音素时间真值，不采用密集教师blank作为静音。
- V1340原TRAIN manifest逐行完全不变。仅按既有clean PCM SHA缓存可用性排序、随机固定种子选择64 matched配置，两根128原始、384 clean/white5/white10 TRAIN视图，36普通body词。合成根相同、各根声线与本次训练互斥。独立新CHECK 96原始/192条件，6新普通词族（wink/winked,wrap/wrapped,sniff/sniffs,foam/foams,fade/faded,peel/peeled），各2载句/2后词onset/2角色，两根48/48，旧词体、旧PCM SHA不交叉。原生对齐Piper body 48/48；不是人类真值。 
- 128 TRAIN clean PCM重构SHA全部一致；61 TIMIT冻结缓存与实际PCM/post SHA匹配，67次新增真实teacher encoder。使用body nominal±80ms范围及每phone nominal±80ms可行slot，exact CTC前后向状态后验。把原生closure、h#、pau、epi、分隔与blank合成non-emission类别，不与release合并；受限图语义非原模型完整分词概率。AH0→ax、ZH→z遵循冻结映射。要求整串质量高于全nuisance路径且每个位置至少一个直接p≥0.2；局部填充再要求受限状态后验≥0.7、原始直接p≥0.2、最近teacher帧≤10ms。只恢复已归属body内原OTHER质量，不覆盖已知标签、不填unknown全遮罩、不改变词外背景。clean-derived监督在同时间轴白噪视图复用，非噪声教师真值。
- 50/128获得候选对齐（Piper33/64，Kitten17/64），3未映射词、75缺独立支持。已映射身体全部存在单调路径，但75条至少一个phone直接p<0.2（另1条teacher ref不胜nuisance，属该75条）。Piper/Kitten受限状态峰157/236、210/252位于自身名义phone范围之外：是峰/标记不匹配，不证明峰为真实边界。遮罩词内OTHER质量Piper885.59、Kitten1239.75帧当量；teacher仅恢复157.71和20.97（423/84受影响帧），总恢复约8.4%，跨根严重不均。
- 同14,488参数、同初始化、相同归一化、固定基线类别权重/384更新/4608实例每臂：native，gap_mask，teacher_gap，共1152实际更新13824实例。不同预算V1340 mixed另作冻结对照，不能直接归因。
|臂|Piper clean/5dB 标记正确（各3543）|Kitten clean/5dB 标记正确（各3684）|绝对严格事件|相对严格片段正确/回调|暖态相对正确/回调|
|---|---|---|---|---|---|
|native|1006/667|814/521|0/192|2/47|0/54|
|gap_mask|1072/663|840/537|0/192|1/60|1/68|
|teacher_gap|1086/695|792/508|0/192|2/47|1/55|
|V1340 mixed|1176/694|975/712|0/192|1/85|0/76|
- 固定V1341严格可行路径，480ms尾窗、40ms步、门限0、完整12查询；严格名义结束到+500ms为匹配窗，一对一回调。每臂四实际暖态流384.9435秒，共1539.774秒/768意图，所有绝对门0/192。相对门暖态teacher_gap相比gap_mask回调68→55、正确1→1、错误67→54（含早触发），相对门不是概率/FAR；无晋升。每臂16真前缀最大误差0，x86单线程Torch网络0.604–0.762ms/音频秒，FP32参数57952B，非全链路C11/SSC305。3测试普通/-O/-OO，穷举概率质量和状态后验、无路径、背景及已知标签不变。
- 首次teacher加载由data导入路径污染误触历史V1310同名train模块，失败于interop线程设置；未计入本实验训练，随后移除污染导入，四个误覆盖历史文件从已归档原ZIP按原member SHA准确恢复，历史公开提交/私有档案未改写。 
结论：简单mask显著改变弱门误触发分布但无绝对召回；稀疏教师补标签不足且偏源。停止同类帧分类与仅按峰填标签。下一代用有序区间级多实例phone位置监督（独立位置+持续时间/边界对比，不退回裸CTC），对抗近音与未知拒绝，并在新词板对照。
复现：恢复V1340清单特征、V1326/27/35/36原合成缓存、V1335/36 TIMIT教师缓存、V1277 teacher、V1310/17 TTS资产、V1337 features、V1339 native marks、V1341 feasible算法。按 `PYTHONPATH=deps python v1342_unknown_alignment/data.py`、teacher.py、train.py、eval_stage.py、audit_support.py、test_alignment.py。仅公开源码及聚合指标，不公开逐条声学证据和权重；产品/SSC305验收暂缓。
