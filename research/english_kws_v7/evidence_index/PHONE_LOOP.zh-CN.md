# V1290：同物理跨度完整关键词与独立音素循环背景竞争

依据 [Alignment-Free LF-MMI](https://arxiv.org/abs/2005.08347)、[same-span LLR](https://www.isca-archive.org/interspeech_2007/ma07b_interspeech.pdf)。与旧 V1062 6条垃圾路径、V240/V1125均匀全图、V1218互补CTC、V387按时长归一风险不同。本轮独立 TRAIN 学习40态先验（39语音音素+显式SIL）、几何时长自环，真实自由音素renewal循环精确前向；关键词完整左至右可选头尾SIL，使用相同跨度、观测和转移单位，先验状态与独立循环共享。固定query音素长度归一比较，同跨度逐帧scaled概率分母缓存供全部查询使用。非语音不是CTC blank，神经log emission是判别势函数，不声称生成式概率模型。

实际两臂 同 15016 参数frame occupancy读出、同256步/6正窗+4背景、同初始化，约束分子+稀疏声学监督 vs 加入独立循环比值损失；主板结果后额外同预算条件关键词图探索（已读旧CHECK，无新阈值调整）：给定keyword确定推进、移除逐音素LM prior，分母仍独立循环，LLR可为正，不再称子集后验。主图和条件图同六个24/40/56/72/96/112帧过去窗口，每80ms释放，分别比较absolute与同跨度ratio，无已知端点；锁定CAL策略与真实仲裁。

**真实结果：**768 optimizer 更新、4608正窗/3072背景窗，主两个头+条件探索三个头，五次全流native scan，共578660独立分母跨度、14665240关键词跨度、640真实前向（不重复计算absolute/ratio物理路径）；历史CTC基线缓存精确复用，不冒充新C11调用。7测试（穷举、重复、SIL极限、变长、梯度、C11 O0/O2、prefix/inventory不变、条件图另验证）。96个实际跨度C11与PyTorch最大log误差4.12e-7量级。
- 主板旧TRAIN实际正确事件 clean/noise：约束分子absolute2/0，ratio0/1，MMI absolute0/0，ratio0/1（各192），基线28/3。旧HOLD全候选clean/noise0/48；V1283历史暴露CAL及CHECK全候选0/64每条件，CHECK同族相对基线52/45 vs 候选34/32、33/32、34/32、32/35。
- 条件图重放三个头：旧HOLD与历史CHECK均0/48或0/64；conditional ratio全局0/0且无误、conditional absolute有误4/1；不视作提升。其TRAIN ratio仅0/2。
- 重要声学归因：旧HOLD独立锚311/条件，分子臂conditional phone192/117、absolute106/71；MMI143/93、64/60；条件图145/96、65/63。分子SIL正确1723/1721（各1723），MMI1556/1267，条件图1570/1345：显式静音仍有收益，MMI直接强制连续状态占用破坏身份/静音。不能把CTC稀疏发射直接当稠密phone occupancy。
- 单线程主机只有读出+native scan的2查询0.77ms/audio秒、32查询2.36；不含重型ctx6特征CPU与设备开销，40KiB native scaled scratch，FP32读出60064B，非SSC305认证。

淘汰本代稠密phone occupancy HMM（含条件固定词图）。保留有测试的同跨度核与失败原因。下一代仅验证保留CTC blank稀疏语义、显式独立SIL类别及真实独立音素语言图的加权CTC-CRF式结构，避免把归一化posterior的全路径分母简单变成log1。可参考 [CTC-CRF](https://oa.ee.tsinghua.edu.cn/~ouzhijian/pdf/ctc-crf.pdf)。真实目标及真机门禁未运行，V3不变。
