# V1344 有序区间、完整句与词界竞争联合实训
Base staging e3204eb7d3c09435584fb724b474b91f8b4b8d41；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。研究纯合成、实际目标音频不得训练，产品/SSC305暂缓。参考 [Discriminative KWS](https://research.google/pubs/discriminative-keyword-spotting/) 与 [CTC and Segmental CRF](https://www.isca-archive.org/interspeech_2017/lu17_interspeech.html)，不复刻论文训练。
冻结V1342 TRAIN原manifest/feature SHA、64 matched配置/128原始/384视图；完全相同schedule、初始化、baseline类别权重及归一化。14,488参数、384更新/4608例每臂。新独立于TRAIN和此前V1342 CHECK词体/PCM的新六普通词族，96原始/192条件，两根历史声线与本TRAIN不交叉。最初pin/pinned和旧TRAIN交叉被断言拒绝，修正grin/grinned后才正式渲染，未训练或评估失败板。
- 三新臂：local（gap mask CE+.6局部正例有序区间）；joint（再+.4完整句全部可映射的有序正例，nominal位置±160ms，共120/128原始）；joint_comp（再+.6负例softplus：固定首元音替换、其他完整非嵌套query、长度相近且真实TRAIN存在的嵌套近词、body start前160ms早载句负例）。局部480ms尾窗至名义body end+160ms，query所有位置允许槽共享均匀先验；full句不复用教师pseudo-label。归一化log-mean-exp平均log odds，不是概率；与V1343相同零证据原则。全序列约束与局部负例分别检验。
- 1152实际更新、13824训练实例；local/每另臂4608局部正例，各joint 4295完整句正例；joint_comp 4608替换、4608其他、2597嵌套、4608早载句负例。候选相同推理网络，两个既有V1342模型冻结对照。
- 已曝光TRAIN 384视图固定局部正与固定替换对比：gap_mask原0正/0替换强正，local107/56且51仅正，joint111/79且33仅正，joint_comp78/31且47仅正；早载句正0/0/6/1（每384）。训练优化有效改变训练支持和拒绝，而非归一化伪收益；不等于跨新词泛化。
|臂|Piper clean/5dB标记正确各3704|Kitten clean/5dB各3912|绝对/区间池正事件|相对片段正确/回调|相对暖态正确/回调|
|---|---|---|---|---|---|
|V1342 native|957/721|977/681|0/192|0/42|1/43|
|V1342 gap_mask|1060/723|1033/654|0/192|0/44|2/50|
|local|685/430|699/454|0/192|0/46|0/47|
|joint|795/501|824/661|0/192|4/72|5/72|
|joint_comp|772/495|874/621|0/192|5/71|4/75|
固定12全查询/480ms/40ms，严格可行绝对门、最强竞品相对门、归一化区间池门（均0阈值）。5模型×4真实连续暖态流，各391.577875s，共1957.889375s、960意图；绝对门及区间池完全0事件且0召回。joint相对暖态5正伴67错误，joint_comp4正伴71错误。非自然FAR，不晋升，不改变V3。
16真前缀各最大误差0；x86单线程Torch网络中位0.589–1.868ms/音频秒（主机调度差异，不能宣称资源优化），FP32参数57,952B；未测试完整前端/区间解码C11/SSC305。5项测试普通/-O/-OO，包括Torch与NumPy归一化DP对照、梯度有限、空路径拒绝及扫描正/反例。
结论：区间判别优化可在相同TRAIN产生正证据，却未迁移新普通词体。停止继续在相同小合成词板上堆叠同类loss，下一步为更广覆盖的合成训练及独立根切分，冻结强teacher中间表示与因果学生的时间/特征接口，先验证真实跨根新词泛化再扩大keyword模型；保持普通及近音负例与开放连续流共同验收。
复现：恢复V1342 manifest, schedule, teacher receipt（只用于取得原始训练选择与body index，不读取教师后验）、fit/weights，V1343 interval、V1341 feasible、V1337 features及两根TTS资产。按 `PYTHONPATH=deps python v1344_interval_train/data.py`、train.py、eval_stage.py、train_audit.py；`PYTHONPATH=deps:v1343_vowel_anchor python v1344_interval_train/test_pool.py`、test_scan.py。训练首次在manifest尚未落盘时启动失败，无更新；等生成后重启。公开源码和聚合，私有数据与模型。
