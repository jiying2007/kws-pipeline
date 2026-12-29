# V1239｜发音属性表征与因果蒸馏技术复审（2026-12-29）

## 研究判断

V1238中B真实正文/v/缺失仍有误触，原始频谱局部验证及比值未建立全面收益；A低秩适配在另一独立普通词族上退化。应把更好的教师及发音属性感知放在训练端，保持端侧推理时钟真实，避免把正例条件标签或未来信息直接作为音素真值。

### 原始研究与可用资产
- [PhonoQ-2.0, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/hernandez26b_interspeech.html)直接预测帧级发音方式、部位、有声和元音属性并按类别限制有效属性。作者在跨域语料上报告优于仅从CTC音素映射的基线，但不是KWS连续FA/h数据。其[英文权重](https://huggingface.co/abnerh/phonoq-2.0-english/tree/main)模型卡标MIT、约0.3B参数，safetensors 1.31GB，仓库3.23GB另含1.92GB checkpoint；需要自定义模型代码，不能直接信任远程执行。适合作为研究教师候选（经固定revision、license、代码及资源审查），不能作为SSC305常驻模型。本轮不下载，先验证现有模型的因果属性迁移。
- [SPAM, SLT 2026预印本](https://arxiv.org/abs/2607.09020)将自监督表示映射成独立发音属性并用轻量头做分段和识别，直接支持局部属性表征的研究方向；同样不能直接用论文指标证明本项目。官方[代码](https://github.com/juice500ml/phonespam)可做后续研究候选，须核查模型和语料许可、音素库存与时间网格。
- [Improving Zero-Shot Phonetic Classification, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/magoshi26b_interspeech.pdf)指出G2P只在抽象字词级定义发音，真实声学和符号约定会不同。显式发音属性分支可能提供互补，但不能用独立观察器条件路径代替物理标注。
- [PanPhon ACL 2016](https://aclanthology.org/C16-1328/)提供IPA属性数据库。本轮为了保留当前ARPA教师定义，采用显式39类英语宽属性表，18项有声、摩擦、鼻音、发音部位等，属于规范发音原型，而非测量发音器官，不宣称直接实现PanPhon或PhonoQ。
- [Causal Temporal Relation Distillation, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/zhang26ia_interspeech.html)提示离线教师未来上下文造成训练-在线失配。本轮先严格做物理前缀教师同窗迁移和固定80ms延迟的稠密块监督，再比较从音素概率导出的属性与独立属性头。
- [Multi-Task Learning for Non-Canonical Phoneme Recognition, 2026](https://arxiv.org/abs/2608.22273)研究属性分解与多任务融合，启发未来教师一致后再把属性直接加入完整词解码而非再加手工局部门。当前先建立表示层可用性。

## 代际方案与淘汰标准

1. 维持真实音素/发音请求/实际回调分离。音素属性教师要在同一物理时钟和源根下重新验证，不能依赖文本。独立普通合成开发集先比较专业教师、多源支持和明确未知类别。旧目标封存，不用于选择。
2. 固定80ms可实现延迟，教师每4帧一个实际物理前缀；取此前4帧标签在随后4个学生可见时刻输出，保证教师不读取相对学生未来的PCM。直接属性分支用已知音素质量加权，空白及OTHER不虚构属性；对照使用同初始权重、同训练批次、同预算的纯音素KD。比较实际全路径事件和独立教师属性误差，不把仅属性误差改善当成KWS成功。
3. 若稠密属性辅助未改善完整事件，优先独立的PhonoQ/SPAM属性教师与同窗音素教师联合，特别针对B实际有声摩擦/元音过渡及/v/缺失，不重复规范音素映射作为唯一监督。若表示提升仍不泛化，先扩大通过独立声学资格的多根前缀/正文因子语料，不扩充未证实发音。
4. 只有新普通词族的完整身份、近邻删除拒绝、跨根和连续事件同时改善，再分拆A/B各自轻量独立头与量化声学表示，核对原始块流和实际回调。真实V3和SSC305延期不降低，不以单段分类或模型层参数替代。
