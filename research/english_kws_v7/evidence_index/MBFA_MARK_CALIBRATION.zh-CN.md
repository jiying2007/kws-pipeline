# V1316：英文专用与多语音素编码器、原生时标校准
基线 6aa2ad4b850fe364c606fe96f83d71d86d3fd5ad。云电脑工作区重建后由既有Library恢复，原PCM、噪声、模型权重及统一index均精确SHA核对。新 [MBFA English](https://huggingface.co/Tabahi/mbfa-english) 固定3a652c33cbd027c91b1be1b69eb7e259a30035b6，旧 [MBFA Latin](https://huggingface.co/Tabahi/mbfa-latin) 固定9d2f33865b9b101e9f17792f1ebb0b33940ecf18，固定旧V160源码c703cf08fd8a33112eecda2871aba6a03a0a655c严格安全张量加载。同208词表（SIL、noise、未训练blank独立，不把相对二分类当绝对），AGPL-3.0隔离研究，无产品许可或对外发布判断。官方对齐评估不等于自由phone识别。
 
真实120ms窗口输入到末端才可读取，整窗门控非38.9ms即时输出。原生duration中心选窗为事后科研，不是runtime声学定位；前缀RMS仅收到样本，窗RMS固定1e-4 floor。160源既有5dB rep0逐位复现，640窗/模型+零对照，128整段原生全可见/模型；四组冻结512D岭探针（每组11旧DEV完整对、32成对label乱置，lambda10）。Kitten确认native绝对0/32；Latin prefix隐藏真标签23/32、乱置最高21，英文16/32；噪声两模型不超负控。Native全段dense segmental open exact均0/32，干净相对均24/32、噪声18/16。相对条件路径不代表完整词正确。
 
独立教师中心对照揭示偏差：Kitten确认21合格，偏差中位940采样（58.75ms）。DEV固定root中位偏移 Piper -412、Little -308、Kitten -740 samples（22/11/21条）。同physical release、同前缀RMS，未以confirm拟合：Kitten held 32 干净绝对识别 Latin 0→19，English 0→22；噪声0→1/3，B均0。教师peer仅诊断非人工标注。640校准窗逐位复核，3单测三模式。原V1315六模型固定权重384例重放，原生结果逐例核对；校准后真实锚点clean conditional6/21 vs乱置0，但所有绝对0/21，原先发射失败仍成立。
 
共3634例实际MBFA推理（含整段例），384冻结学生例。保留原生定位系统偏差及DEV校准合同，而非晋升英文模型。下一代新独立普通词族验证校准能否修复标签、噪声证据和完整词事件蒸馏，相对排名不算验收。公开保留独立校准算法/测试/聚合与SHA；私有归档复现、原波形、权重及后验。无目标词训练或真实产品验收。
