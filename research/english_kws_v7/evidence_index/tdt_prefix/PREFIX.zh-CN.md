# V1330：TDT固定词符格、预测历史交叉及开放竞争前置诊断

Base 311d7113595c82a6d61095c045375e8f0d6ec642。V1329自由文本定位和线性完整音素序列使用不同字母表及验收规则，二者差值不直接估计预测网络因果贡献。保持V1329固定声学encoder、真实valid length、6个已曝光普通词族、48原音×3条件，不新训练、不使用目标音频或真人训练。

## 两个独立评分合同

参照[TDT原论文第3节](https://arxiv.org/html/2304.06795)、[NeMo参考loss](https://github.com/NVIDIA-NeMo/Speech/blob/main/nemo/collections/asr/losses/rnnt_pytorch.py)和[Sherpa v1.13.8 greedy](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/csrc/offline-transducer-greedy-search-nemo-decoder.cc)。Token/duration各自归一化、sigma=0（未假定原模型训练sigma）；TDT格不允许blank/zero，最后positive duration blank精确抵达有效长度。仅诊断的另一合同允许最后标签抵达长度，仍非greedy overshoot/guard。单帧反转fixture：严格A=.144 < empty=.150，允许末标签A=.744 > empty。800组固定seed动态规划对穷举，含重复标签、0 duration标签、禁止blank/zero与越界等；4测试普通、-O、-OO通过。

固定词符采用可逆最少piece切分（等长路径ID字典序），不是官方SentencePiece，未汇总所有可能tokenization。名义配对union体窗两端各一个80ms格点扩展，取双方共同valid length；并非真实音素边界或流式定位。预测器初始blank处理一次，随后固定真实/交换载句两个词或无载句；两角色使用完全相同的三个state，候选词history按原预测器逐token推进。剪切窗口仍是全句双向encoder；joiner逐帧逐history运行。INT8批量时间轴与单帧一次试验的最大logit差0.2389431，故不使用批量矩阵结果替代逐帧结果。

## 实际缓存声学交叉

144条件、72配对、3个history、2固定体词，实际14274次joiner前向。两套终止策略各432个成对比较（144音频×3 history），同一音频/窗口/路径保持不变。下表采用最终blank合同，分母48音频/24对。

|条件|matched配对正确|swapped配对正确|blank配对正确|matched双角色完整|matched正确且胜empty|blank正确且胜empty|
|---|---:|---:|---:|---:|---:|---:|
|clean|40|40|40|16|35|1|
|white5|34|34|31|10|11|0|
|protected0|40|40|40|16|29|1|

matched配对声学差值正向24/22/23对；white5 median separation=4.709，但median absolute shared bias=6.309。预测history显著抬高词符对空路径支持（clean median ref-empty matched 3.391 vs blank -9.551），却几乎不改善双角色相对正确数。终止合同在实际配对比较翻转2/432个选择（white matched 1、blank 1，其他0）。不能以空history的低绝对分数判断声学能力，更不能用正确载句已知history替代线上推理。

## 闭集12固定词符路径

23520次真实joiner调用，原两词路径逐条精确相等；每音频10个额外外词。clean/white/protected top1 40/21/40，且胜empty 35/11/29，双角色同时满足11/3/9。外词胜empty 0/1/0，对应48×10名义缺席路径。white配对34/48降至12词竞争21/48，已经暴露词汇外绝对可信度问题。**12词列表不构成开放后验、empty不是全背景模型，不能据此报真实FAR或准入。**

复现：恢复V1329 private cache与原固定模型，运行 test_lattice.py、probe.py、summarize.py、closed_competition.py、intervene.py，环境同V1329。无模型晋升，V3、目标数据隔离及SSC305限制不变。

## 真实波形干预

同一48清洁原音，成对union名义体窗置零、中间保留原长度、两端10ms余弦淡化；等长sham在体窗前20ms间隙之后选取前方载句区域。96次真实encoder重跑、3172次joiner，所有窗口、词符路径、匹配prefix固定，不重新拟合。全句归一化和双向encoder使干预为端到端敏感性，不是严格局部因果定位。两种mask不做能量匹配；删除能量比例中位body 21.1%，sham 35.5%（sham反而去掉更多能量）。

|指标|原clean|body-cut|carrier-sham|
|---|---:|---:|---:|
|两词相对正确 /48|40|37|38|
|正确且胜empty /48|35|2|23|
|median ref-empty (log mass)|3.391|-12.413|-0.806|
|median ref-empty下降|0|15.221|3.879|

44/48体窗切除后的ref-empty低于等长载句sham。说明相对排序在切除名义body后仍大量保留，不能单独用于声学准入，而绝对证据呈明显body特异敏感性。仍有2/48切除后正确且胜empty，23/48 sham后保持，必须独立冻结开放背景guard，不能将同一曝光板用于阈值验证。**决策：保留固定格、绝对证据与波形干预工具；不晋升任何权重、不使用相对排序单独做训练标签准入。** 下一轮优先在未曝光词族和独立声源上预登记绝对开放竞争（真实候选路径之外的证据、未知词拒绝与连续音频），再决定是否蒸馏到因果轻量模型。
