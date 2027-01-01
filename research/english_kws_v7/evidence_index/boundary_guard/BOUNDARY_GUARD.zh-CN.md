# V1333：新词族多路径、真实词尾与独立声学二阶段拒绝

Base abeb6eec2d38ef1c90092131647911dc96f40cf4。V1332只覆盖/k/→/kt/，同最短路径改善在曝光两词族，必须另冻新板。参考[TDT原生beam实现](https://docs.nvidia.com/nemo/speech/nightly/_modules/nemo/collections/asr/parts/submodules/tdt_beam_decoding.html)、[TDT原论文](https://arxiv.org/html/2304.06795)及[英文/t,d/变体研究](https://gregoryrguy.com/wp-content/uploads/Guy-and-Boyd-1990-The-development-of-a-morphological-class.pdf)、[整词与词内片段时长线索](https://pubmed.ncbi.nlm.nih.gov/14597270/)。不复制论文性能，也不以生成标记等同真人声学真值。

## 1. 冻结新板
80条新普通原音、160条件（clean、配对共同白噪5dB），281.602秒；CAL/CHECK各32正、32真实词尾负、16无关负。每集4个不同词族、8查询与8相应词尾及4无关词。词尾覆盖/t,s,z,ɪz,d/等，不再局限/kt/；两TTS根、CAL/ CHECK不同voice ID和载句集，每族固定载句奇偶选择而非全交叉，同根及部分历史声线复用。原Piper名义契约38/40（faced实际名义末d与预期t差异，mitten喉塞/成节n），两例不剔除；Kitten 16对distinct nominal suffix recipe。仍无独立人工发音证据。

所有候选使用V1332 C11严格末blank格、同最短路径max、实际native free prefix状态、4/6/8真实valid长度网格，每步2；标注仅用于噪声生成与验分。四臂：compact固定背景（空、其他查询及不同表面greedy片段）；boundary额外拒绝与查询同表面但并非完整left/right词的片段；suffix在原网格之后增加2帧且仅在真实valid范围内，base和本词真实后缀备选在同一扩展窗口、同一prefix重评，取原分与差值的min；all_suffix扩展对所有8备选竞争。增2帧是名义160ms特征网格，不是测得时延。不是完整开放beam或整个词汇空间后验，不能直接宣称真实FAR。CAL阈值满足0无关误接受、词尾及错词/错位≤5%，最大正确数，冻结后才运行CHECK。

## 2. 实际新板主实验

160真实encoder、436477 Joiner、4536个网格窗、116167精确格；CAL 179385/2244/52649，CHECK257092/2292/63518。独立逐窗复算133776个分数、完整音频缓存SHA和行顺序一致；可扩展窗CAL1860、CHECK1968；两集各8个截断风险窗。4测试普通/-O/-OO通过。

|方案|CAL正/32|CAL词尾误接受/32|CHECK正/32|CHECK词尾误接受/32|CHECK无关误接受/16|
|---|---:|---:|---:|---:|---:|
|原生greedy|11|8|21|4|0|
|compact阈值10|3|1|1|1|0|
|boundary阈值8|4|1|4|2|0|
|suffix阈值10|3|0|0|0|0|
|all_suffix阈值10|3|0|0|0|0|

有限背景不能解决真实词尾判别：suffix相对compact将词尾候选中位分数CAL -0.420→-3.541、CHECK0.056→-2.352，但冻结门禁下CHECK正确归零。boundary在CHECK误接受2/32也不满足5%口径。拒绝所有主试验guard晋升，free仅科研基线；0误接受但0 recall不算成功。

## 3. 实际物理前缀回放及相同PCM分支协议

后置曝光机制诊断（固定选择CAL pack/packed与bus/buses、CHECK face/faced的role0、两根清洁音频，共6正6词尾负）。每次真正截取物理已收到PCM再重跑完整TDT，不切全句encoder张量。6400起、每2560样点（160ms）加真实末尾；仅真正完整录音最后一行EOS，普通前缀明确final_closed=False；比较任意截断误作EOS（naive）、闭合一次、连续两次闭合的不可撤回试验回调。未实现真实因果TDT或稳定词首/时间身份跟踪；重复同词在不同位置仍可能被此简化规则合并，不能直接部署。

126次实际encoder（含8次相同前缀分支）、1390 Joiner。6正均三种策略释放，6词尾负均3误释放。正例相对名义体窗末尾，naive中位147.97ms、闭合一次147.97ms、两次稳定307.97ms，后者最大605.25ms；负误释放两次稳定中位472.5ms。仅6个正例，不报V3 P95。Piper face一个正例naive 11520样点（早于12116名义词末），要求完整边界后14080、连续两次16640。人工分支取相同实际stem PCM后接两尾，第一不同样点11745（0-based），4个共同物理prefix逐对PCM/encoder/free输出完全相同、决策4/4相同、共同段无closed；仅协议fixture，不是自然发音证据。半数词尾假回调无法靠简单等待解决，不能单独使用全句边界判定。

## 4. 独立TIMIT二阶段及失败原因

另登记observer-protocol，在已知主CAL、未读主CHECK结果时冻结具体方法；CAL独立前向后冻结阈值，然后才运行CHECK的TIMIT。模型[excalibur12 TIMIT simplified](https://huggingface.co/excalibur12/wav2vec2-large-lv60_phoneme-timit_english_timit-4k_simplified/tree/82740019cfe43e6f3e1103f9bf8be6ed232f05a5) 固定rev及模型SHA 1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8，Apache-2.0；官方预训练含真人语音，本任务未对其训练或用真人数据训练。使用V1277原native mapping，blank53、全句输入正规化、有效phone中心200+320k；在实际compact最高query窗口同样增加2帧，不用标注。对base vs 对应词尾，求和互斥精确phone CTC路径（可选stop closure、h#边缘），两类都有限才计relative margin，不能用不可行另一路伪造通过。TDT分与独立phone差值双网格均仅CAL拟合，冻结TDT8/phone-8。真实160次phone encoder、3908精确CTC paths，80/80+80/80有效；CAL/CHECK均4/32正确、词尾1/32、无关0/16。2个独立CTC穷举/UNKNOWN专项测试通过，仍然不能晋升。

进一步曝光追因：复用同一真实TIMIT后验，使用每对共享名义体窗union±80ms物理时段，64对（每集32），2752精确phone路径。没有运行时标注权，不是新的准入实验。

|固定名义体窗|base正确/16|词尾正确/16|完整双角色/16|配对差值正向/16|
|---|---:|---:|---:|---:|
|CAL clean|12|14|10|13|
|CAL white5|14|4|4|9|
|CHECK clean|15|14|13|16|
|CHECK white5|15|4|4|9|

清洁时独立音素观测对词尾对比有实质证据，而相同score原理在5dB白噪却偏向base（CHECK median pair delta 9.763→0.325，shared bias -4.201→+1.707）。**结论：截断修复、延长等待和同一TDT/独立phone相对竞争均未解决噪声下的尾部声学缺失。** 清洁对比有潜力，下一阶段应独立验证真实尾部可控合成与声学证据，加入不同声源、/t,d,s,z,ɪd,ɪz/和完整base后跟同辅音起始词的对照，非同一白噪board阈值复调。对可验证尾部证据先做局部因果辅助任务和同噪声条件对照，再转移到全词学生。现候选拒绝，V3与模型/SSC305落地仍未完成。

复现：还原V1329 native、V1330 lattice、V1332 C11评分器和segmentation、原TIMIT固定权重、Piper/Kitten合法资产。design/render/prepare，frontend_audit，score CAL→gate freeze→score CHECK→gate report；audit/diagnostics；phone_observer CAL→freeze→CHECK→report独立顺序，test_phone/phone_pair_probe；prefix_replay另作曝光诊断。公共仅复用源码、protocol及聚合；私有保留音频、原native后验、逐条收据、哈希及测试日志。
