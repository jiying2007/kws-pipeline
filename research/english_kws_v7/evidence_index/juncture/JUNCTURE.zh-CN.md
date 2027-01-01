# V1335：尾部声音与词归属的真实交叉隔离

Base 7eacf4ef7bc81ebd9f9773a9e322269882703926。V1334尾部干预收益主要集中face/phase，TIMIT强约束phone与TDT自由整词并非同一度量。进一步区分“听到了尾部声音”与“声音属于前词还是后词”。参考[英语词边界allophonic cues](https://www.sciencedirect.com/science/article/pii/S009544701931174X)、[juncture感知实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC2677262/)和[前置韵律与切分](https://www.sciencedirect.com/science/article/pii/S0749596X08000636)。这些研究说明对照价值，不用于宣称生成语音真值。

## 冻结真实交叉板

96条新ordinary extension原音：walk/walked, grab/grabbed, clip/clips, bag/bags, want/wanted, wish/wishes。各6族真实2×2×2×2（base/extension、后词起始元音/与首extension phone一致、两根、两载句），后词over或today/down/soon/zero/inside。后两族的/ɪd,ɪz/仅共享首语音IH，不声称后词含完整后缀。独立stratum 16条新whole-utterance juncture原音：grey tie/great eye、play taught/plate ought，名义phone链相同，词边界位置不同，不能当纯声学must-reject。112原音、224 clean及配对white5，共480.80475秒；每一family-root-carrier cell四角色共用同noise及gain（juncture二角色），不是只在一个固定词族跨条件。两共享TTS roots、Piper新617及Kitten旧Frank，不算独立未知TTS来源。

Piper名义两词严格16/48，ER0 rhotic记法统一ʳ后36/48；剩余want /ɑ/-/ɔ/地区差异与zero /ɪɹ/-/iəɹ/前端差异。仍保留原phone recipe与全部样本，不事后修正。juncture Piper 8/8两词名义契约、4/4对去词边界/重音后的IPA链完全相等，Kitten 4/4对名义phone链相同且词界token IDs不同。Kitten为控制音素recipe的完整句，仍非人声真实音素时标。三个配对专项测试普通/-O/-OO。

## 同物理窗跨观察器
每组两角色固定名义共同body union±20ms（local），及共同body+完整后词union±80ms（full），两种真实模型读同物理时段的全句离线输出。TIMIT真实native phone中心200+320k，exact CTC variant sum（stop closure/h#边缘），TDT逐帧原生Joiner、名义80ms网格floor/ceil、严格末blank，固定同一声明carrier predictor state，对完整词符路径同最短max（两词分别组合，不宣称全词汇tokenization）。无阈值、无训练、无动态真实定位，完整后词是已知的候选条件，不是自由KWS。两个不同观察器针对同配对目标比较，仍不是同概率分布或自然真值。另TDT自由两个完整词序列唯一匹配，独立列出，不混为path分数。phone-chain一致的juncture full相同phone路径，应当逐条分数相同，不当负例。

## TDT实际结果

224真实encoder、21131 Joiner、1024严格TDT路径。以下每cell24对；juncture单列8对非严格负例。

|条件|后词|local双正确|full双正确|local pair rank|full pair rank|
|---|---|---:|---:|---:|---:|
|clean|元音|18|23|23|24|
|white5|元音|19|24|24|24|
|clean|同首phone|8|13|22|22|
|white5|同首phone|8|11|18|19|

白噪元音后续，完整配对路径在清晰已声明后词条件下24/24；同辅音起始后续仅11/24，不能把听到音与词归属混为一谈。实际自由两词定位在这四cell分别39/48、30/48、26/48、14/48，更弱。绝不能将受约束词符格作为产品完整词准确率。

额外复用同224缓存真Joiner35200、1056格，完全相同full物理窗与两词路径，仅改变predictor起始：已知carrier、实际free tokens严格早于窗口、blank一次。白噪元音对双正确24/23/24，同首phone11/11/10；配对rank24/24/24和19/21/21。说明两词完整路径增益不单靠正确carrier先验，但后词候选和时标仍是诊断特权。juncture full TDT白噪配对rank7/8、自由prefix及blank8/8，绝对双正确始终4/8，存在偏置和局部语音歧义，未证明真字边界。

## TIMIT及跨观察器实际结果

224真实TIMIT encoder、15488精确phone路径；全部有穷。juncture full每条件8对、16角色两候选phone链完全相同、实际margin逐条严格0。此层不评分正负，TDT可用词界声学/语言线索，但自由输出同一体有限，拒绝把名义真值当硬负。

|条件|后词|TIMIT local双正确|TIMIT full双正确|TDT full双正确|两个observer full均双正确|
|---|---|---:|---:|---:|---:|
|clean|元音|21/24|22/24|23/24|21/24|
|white5|元音|10/24|13/24|24/24|13/24|
|clean|同首phone|8/24|8/24|13/24|8/24|
|white5|同首phone|8/24|5/24|11/24|5/24|

TIMIT同首phone local的真实base错误clean15/24、white10/24，加入完整后词后均降0；但真实extension正确从21→8、14→5，出现base方向共享偏差（clean center−4.010→+9.610，white+0.394→+6.433）。不能以避免错误拒绝为代表成功；完整lexical sequence的phone相对排序有所改善（clean14→21，white15→17），仍不可靠。TDT同首phone白噪local base错误4→full2、extension10→12、full双正确8→11；两观察器full共同rank13/24，共同完整仅5/24。元音后词白噪两者共同rank24/24，完整13/24，说明部分完整序列证据经过真实声学对照存在，但绝对与词界支持不足。独立语音真实尾部及后词归属需要分支建模，而非无条件“检测到辅音即拒绝”。

**决策：保留同物理窗local/full对照、同首phone与juncture控制作为训练/评测协议，不能晋升。** 下一阶段新独立声源/词族上实现局部因果双任务：尾部语音存在与声学边界归属分开，明确同音链只做歧义诊断；先验证独立声学标签和实时release，再考虑训练与完整KWS。不得用已知后词或nominal窗的24/24冒充端侧识别。V3、模型与SSC305实际落地均不变。

复现：恢复V1329 TDT、V1332 C11格、V1277 TIMIT模型，V1319/1310合成原资产与依赖；design→render双根→prepare→frontend_audit→test_pairs→timit/tdt→tdt_context→summarize。全原始音频、固定权重hash、标记、噪声、后验及逐条证据私有归档，公共保留复用代码和聚合。
