# V1291：稀疏 CTC 加权路径分母真正作用的同跨度归因

依据 [CTC-CRF](https://oa.ee.tsinghua.edu.cn/~ouzhijian/pdf/ctc-crf.pdf) 的路径语言权重思想。本轮固定两套旧因果稀疏CTC头，不训练候选；独立TRAIN单音素平滑先验仅在新collapsed phone进入时消耗一次，blank与重复raw同phone不消耗，blank后同phone为新token。无EOS，有限时域的加权path模型。全collapsed固定关键词的logW(q)与对齐无关。相同物理span无权重对比logN−logZ不是posterior；logN+logW−logZ才是加权图下归一化posterior。两查询同跨度分母抵消，不可把语言偏置误称声学辨别改善。

同6个过去24/40/56/72/96/112帧，每80ms释放，真实C11一次独立分母共享所有查询，同时比较原始完整CTC numerator、加权posterior、无LM权重contrast、外加V1289固定独立窗口speech因子一次的复合分数。按固定查询phone数归一，非时长。已暴露V1284旧TRAIN校准→旧HOLD、V1283既往独立于拟合但已暴露CAL→CHECK，使用原事件合同统一真实仲裁。历史recent C11基线为单独锚，不冒充相同span分子。不用真实目标/真人数据。

实际256头前向、231464独立分母span、5866096真实关键词span path（四分数共享）、128个物理流显式speech前向复用、4项通用自动测试（穷举、重复、同跨度、C11 O0/O2及prefix/inventory）、48个真实跨度原生和NumPy最大数值误差2.85e-14。

- 1416逐query归因行；两头各222同长度同跨度正/近对。ctx6 raw174/222、无权重contrast174/222、加权161/222，23次身份翻转；pure raw183/222、contrast183/222、加权178/222、19次身份翻转。纯同跨度contrast与raw margin最大7.11e-15，语言权重改变而非声学顺序提升。
- 两头各520244有效query/tick，加权posterior与无权重contrast的差值固定logW/L最大约1.06e-6；极近float32 width并列差异5个。相对于原raw最优span，ctx6改变333662/520244、pure173352/520244。独立speech因子改变部分span但不改善实际事件。
- 8个候选分数旧HOLD clean/noise全部0/48，历史V1283 CHECK全部0/64 each且无误事件；此前原始recent baseline也是0/64。CHECK纯头原raw与无权重contrast相对身份54/64各条件；加权降为52/64。旧TRAIN原头raw9/1，weighted2/0，contrast2/0，speech2/1；pure raw2/1、weighted2/0、contrast3/0、speech2/1各192。不能靠背景分母恢复绝对事件召回。
- 淘汰冻结加权重评分主路径，保留数学及C11核。加权判别实际训练与冻结重评分不同，有待独立新一代显式非语音与CTC null分开、同预算受控训练与真事件验证；禁止仅靠降阈值。两真目标和V3规则不变。

