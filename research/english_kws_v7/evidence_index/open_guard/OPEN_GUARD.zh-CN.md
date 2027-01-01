# V1331：无标注定位扫描的TDT绝对拒绝与竞争门禁

基线 ce50343429d6c875c26e5db477307557416a0802。V1330证明名义词体切除仍有37/48相对正确而绝对支持降2/48，转向真正独立CAL/CHECK、无词体标注参与推理的有限开放竞争。参考[流式RNNT KWS与keyword/filler](https://arxiv.org/abs/1710.09617)、[小型开放词汇CTC KWS](https://arxiv.org/abs/2002.10851)、[successive refinement拒绝](https://arxiv.org/abs/2304.03416)及V1330严格末blank格。这些文献用于路线参考，不代表复现其论文数字。

## 冻结设计

- CAL、CHECK各4不同普通近音词族、8个不同查询词；每族两个角色为一个正样本意图、另一词是可竞争的近音。各4陌生普通负词，双根Piper/Kitten，各不同voice ID (612/otis与613/frank)、同两载句。96个新原音、288条件，分别clean/white5/protected0，总502.70325秒；每集96正、48无意图负。注意重复词族、条件和声线不独立，TTS根共用，Kitten声线过去曾曝光；部分音素子路径在早期普通材料出现（bill、drum、mug、rice、rise、seal、zeal），不宣称完全未曝光音素。原Piper 48/48严格名义IPA契约一致；Kitten 16对单音素recipe差异、无相同ID。不是独立真人发音真值，未筛掉任何行。
- 使用整个单句非因果TDT编码，实际有效长度，4/6/8帧全窗、扫描步进2及末窗起点；预测history来自原生free greedy在窗口开始前的token而非给定文本。候选固定最少piece、末blank、sigma=0、逐帧逐预测history INT8原生joiner，按frame和预测器输出hash复用。
- 两臂：empty-only=词符精确格logmass减空路径；competition=词符logmass减最大竞争路径（空、其他7个已登记查询词、free greedy在同一窗口内的词符片段，若free文本与当前词一致则不算负）。不是全路径背景概率，也不是开放beam；free备择仅为可计算的下界竞争。实际每个clip跨窗口、跨查询选择唯一最高分。free greedy唯一查询命中为额外冻结参照。名义体窗只用于噪声生成及定位验分，非推理visible特权。
- CAL固定阈值网格，优先在CAL实现0无关负接受、错词或错定位≤floor(5%×96)，再最大化正确数，同分取更高阈值；允许禁用而不捏造有效阈值。冻结实际threshold与protocol和CAL逐条receipt hash，才开始CHECK模型推理。CHECK按完全相同算法评估，禁止回填阈值。
- 合成短句只统计唯一候选的clip-level事件，不能叫真实连续FAR/小时、SSC305时延、目标词准入或产品验收。正样本定位为名义标记窗口中心及重叠代理，不是人类标注的音素起止；真实产品仍暂缓。独立词族数量为4+4，不能把96个增强评估当96独立语料。

执行并行化仅用于CHECK：CAL原版运行完毕后才启动3个固定行索引worker，算法及单行数值合同未变，分片按PCM与原始顺序合并，验证每片SHA及exact-path结果。保留原CAL脚本副本及修改后可复现脚本。CHECK未进行额外拟合。实际发生的进程耗时包含云电脑资源调度，不是端侧延迟。

## 实际结果

288次实际encoder、344367次Joiner（CAL171905/CHECK172462，含逐帧greedy），8028个扫描窗、79876个精确格（40283/39593），128448个逐窗口评分复算、4608个查询全窗极值核验，4专项测试普通/-O/-OO。所有PCM、编码、来源顺序、无标注扫描窗以及真实greedy prefix重放均核验。

|评估|方案|正确/96|错词+错定位|无关误接受/48|
|---|---|---:|---:|---:|
|CAL|free greedy|47|0|0|
|CAL|empty-only冻结|0|0|0|
|CAL|competition 阈值0|57|2|0|
|CHECK|free greedy|70|0|0|
|CHECK|empty-only冻结|0|0|0|
|CHECK|competition 阈值0|38|1|0|

empty-only全部有限网格不符合约束，选择disabled而非降低阈值。CAL competition clean/white5/protected0=23/16/18（每32），free=22/10/15；CHECK competition=13/13/12，free=28/20/22。CAL门限选优收益不能外推：CHECK recall相对free大幅下降，拒绝当前固定最少piece版本。CHECK所有无关负拒绝，但不代表真实连续FAR；条件重复及词族小样本，未达到V3 synthetic FRR≤10%。CAL 2个错词中1配对foil、1其他词；CHECK 1其他词、0配对foil，不能将有限挑战解释为一般近音或同音已解决。

## 暴露后机制定位：固定最少piece与native路径不等价

不新做推理、不调阈值。对同一精确格receipt，若真实greedy片段文本与已登记查询相同，取该片段的实际tokenization路径与固定最少piece路径mass的较大值，并重新计算竞争；其他所有规则及已冻结0阈值不变。CHECK有34条free正确但固定competition遗漏，其中29条出现真正不同的native同词tokenization窗口，3条没有完整同词free窗口。CAL正检57→60、错词2→1；CHECK正检38→67、错词仍1、无关误接受仍0/48。该结果是同一曝光板的追因诊断，不是冻结CHECK候选验收，亦不是对所有分词路径求和、不是开放后验。**技术结论：最少piece无法替代原生SentencePiece分词/真实同词多路径，当前固定路径路线应淘汰；后续应以原生分词或独立预注册的多tokenization格，纳入真正开放背景路径，重新使用未曝光CAL/CHECK；保持free greedy为当前科研参考，不晋升KWS权重。**

复现：恢复V1329固定TDT，V1330 lattice及原已授权Piper/Kitten资产与依赖；运行design、render两根、prepare、frontend_audit。执行原CAL脚本或现脚本CAL，gate freeze后才允许extract_score CHECK，gate report，audit_receipt、diagnostics、tokenization_diagnostic。完整冻结收据归档，公共仅聚合和可复用代码。真实验收与模型部署仍未完成。
