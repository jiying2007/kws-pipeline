# V1360：动态词典负例与连续事件验证
V1359 暴露训练流的真实误触未被静态每行词典覆盖。依据 Interspeech 2020 Re-weighted Interval Loss、Interspeech 2026 MACR、Interspeech 2017 CRNN hard mining、PLCL 2024，优先提高训练负例覆盖，而不是重新拟合低斜率的冻结校准。
- Base: V1356 hard_compete，1c448c96708575e7deb2e5c28194f3264ec72ae266f9928c731cd6d22086eb73。
- 每臂48 updates、batch 8 reciprocal pairs，固定 seed 1360，均采用相同 dense CE、raw positive anchor、conditional positive、conditional negative loss。静态分层词典与动态全 TRAIN 词典对照，后者保留同一词数预算，低于预定 .06 的候选不精确排序，静态补齐。每个查询只保留一个最佳端点。
- 全词典严格排除名义完整 carrier + body + carrier 的连续子串；不是发音真值。自身早触发/重复不是缺席负例；仅复用原有明确背景段约束。
- 条件分数 ≤ raw，由 raw 进行精确上界筛选；仅对 >= .06 的候选保证排名；同分按端点及字典顺序。禁止使用 CHECK 样本进行训练或门限拟合。
- 新普通词 CHECK 12 families，24 words，双合成根、未训练声源、clean/white5，6 意图组 6 非意图组；冻结 .1/.125/.15/.2/.275/.4；相同连续拼接。TDT 独立观察器仅诊断。不得把短合成连续流推成真实 FAR。
- 资源：训练期增加计算，不更改推理参数、MAC 或算法延迟；实测只代表同环境 host。
- 资料：https://www.isca-archive.org/interspeech_2020/zhang20u_interspeech.html ; https://www.isca-archive.org/interspeech_2026/zhang26ha_interspeech.html ; https://www.isca-archive.org/interspeech_2017/ark17_interspeech.html ; https://arxiv.org/abs/2412.20805
