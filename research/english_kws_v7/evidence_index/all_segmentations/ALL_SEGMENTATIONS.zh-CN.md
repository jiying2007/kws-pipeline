# V1332：原生词符多路径与真实词尾边界

Base 2409f2f4b61d7bd6175864db6a55e9f9760757d6。V1331完整CHECK追因29个恢复均为joke/choke 0→20/24及tuck/duck 0→9/24，两族之外38→38/48。CAL增益仅seal/zeal 8→11/24。不能将29条同族/增强样本当独立重复。

## 1. 真实对称路径消融

核验原归档HuggingFace pinned revision c71fb9dd741f3f98f5149db796c59affd29341f3 的token表9384字节、Git blob f0742785f6073e80b911964c455b05f3609bf23b、SHA256 ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d。词符数1025。只枚举字面小写、词首▁、非blank普通pieces，不是官方SentencePiece tokenizer覆盖所有归一化；[SentencePiece官方C++接口](https://google.github.io/sentencepiece/doc/cpp/)用于区分真实分词/合法表面路径。CAL 8词60种合法路径、10条最短等长；CHECK 8词62种、14条最短等长。不同token历史不合并，仅最终精确路径聚合。比较确定单路径、同最短等长max、全路径max、全路径logsumexp，所有8查询对称处理，固定旧empty与greedy背景，sigma=0、严格末positive blank。复用V1331 white5、carrier0、两根各12词（含8查询+4无关），每集24音频，保留全部原窗口（CAL702/CHECK696）；没有新阈值或新encoder。此为曝光诊断，不是新CHECK验收。

C11对数格：576随机fixture与原Python在1e-10内，单元4项普通、-O、-OO通过。真实13980个固定路径/背景分数与历史原Python逐个完全相等（最大差0），单路径winner和窗口完全一致。没有用INT8批量拼接替代单帧前向。

|白噪固定子板|单路径|同最短max|全路径max|全路径sum|自由greedy|
|---|---:|---:|---:|---:|---:|
|CAL /16|8|9|9|9|8|
|CHECK /16|6|12|12|12|10|

所有臂两集无关负0/8，无错词。实际374166次Joiner、87991次精确路径评分；CHECK 5568个query-window中全路径max与最短max完全相同；CAL 5616中74个全路径max更高，但没有clip级决策改善。全路径sum与max的数值在多窗确有差别（CAL5355、CHECK5476个query-window差>1e-8），但没有额外命中收益。CHECK同最短路径对真实词胜竞争得分中位增益4.425。CHECK hit增益全部joke/choke3/4、tuck/duck3/4（旧均0/4）；另外两族仍各3/4。**只需要枚举等长最短候选即可复现这批恢复，不证明长路径无价值；优先紧凑等长trie作为下一轮候选，完整格保留为离线对照。**

## 2. 真实波形词边界干预

生成32条新的清洁普通合成句，choke/choked、joke/joked、tuck/tucked、duck/ducked；两根、两载句、不同voice ID（共享TTS根，Kitten voice历史曝光）。真实32 encoder、2766 Joiner、310精确格。不是目标唤醒词训练。实际完整自由解码base正确15/16，inflected完整正确8/16，另8/16自由解码本身漏识别词尾，不能归咎于窗口截断。对真实自由token片段，仅筛选其表面等于已登记base时，采用旧V1331所有8词固定竞争阈值0，比较单路径、旧同表面greedy rescue、要求完整全句左右词边界的rescue。全句右边界依据下一词首token或已知 utterance结束；非流式可用，未测release latency。

16个词尾负样本中，2个真实Kitten音频产生了base文本的截断窗（全句真实识别词尾），这2窗固定路径均未达到0；旧greedy rescue均跨过0，但要求完整左右词边界后都不再跨过0。不是合成文本fixture而是真实PCM+ encoder+joiner；仅统计受影响窗及音频，不是所有窗的最终clip arbitration或连续FAR。词尾负样本中8/16整句本身识别成base，边界修复不能恢复模型遗漏的辅音。**必须阻止截断rescue，同时单独解决词尾遗漏与整个未见词竞争。**

## 决策与复现

拒绝V1331单固定最短路径；保留同最短max与完整路径格研究候选，不晋升权重。下一步新词族、不同carrier/voice、真实完整词及词尾/词首/跨界近音，冻结CAL/CHECK及开放背景竞争；在此之后才考虑蒸馏因果学生。完整词边界与真正未知路径的拒绝是两个问题。V3、目标音频隔离、真实产品与SSC305暂缓不变。

复现：恢复V1331双缓存及原模型；cc -O3 -fPIC -shared -Wall -Wextra lattice_fast.c -o lattice_fast.so -lm；运行test_segmentation.py，再分别probe.py CAL/CHECK，summarize.py；boundary_design.py，新合成boundary_render.py piper/kitten，boundary_probe.py。私有归档保留原始新音频、编码、逐窗收据与日志，公共只放代码和聚合。非部署CPU/内存/实时性测量。
