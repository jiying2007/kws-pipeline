# V1315：原音保留因果双轨整词模型与课程训练
基线 58bd40f52fdb623496567e1c9ca8ae9fcb11460c，V1281 PIT GRU权重 cf05570ae0dff97b21ee86b1f796eabfee807ecaf1f47112cce6675cda516787。受 [Small Footprint Multi-channel Keyword Spotting](https://research.google/pubs/small-footprint-multi-channel-keyword-spotting/) 启发，因果深度分离卷积，45,298参数、65帧RF，第一路32维原音logband skip，不是原论文3D SVDF等价实现。四臂同参数/批次/优化次数而输入有效自由度不同：raw/相干浮点平均/双通道功率无相位/双通道功率+IPD。严格使用既有1087合成TRAIN，逐条PCM SHA校验，截掉右补零尾帧，仅已收到物理帧。整段CTC+activity同一个PIT置换，空轨仅空序列；40 split训练保留分别的片段标签。
 
首批blank塌缩，追加相同总1024步扩展/clean课程/clean锚点课程。extended复用dual 512步，第二阶段同512混合；两课程前512同465既有弱教师资格普通合成源同batch；等更新数量非等帧数/计算量；anchor只用V1281已有双教师局部锚点和已知padding/空轨的可靠负发射，不把未知speech作blank。无目标语料、人声或CAL/CHECK训练。额外循环打乱源内锚点标签但保留CTC真标签/时间/负发射的clean对照512step，仅本地锚点诊断。所有七个流式候选在既有暴露旧CAL/CHECK上固定32全查询、160ms tick、1s cooldown、CAL独立阈值（无降低门禁）；真实C11各轨完成路径再取max，而非跨轨拼接。所有指标只是暴露诊断。
 
raw/avg/power/dual 512step CHECK全256正事件命中 0/0/0/0，全词PER错误 3624/3624/3624/3624/3624，解码输出phone 0/0/0/0（对两个轨各窗口计数）；1024step extended/clean curriculum/anchor curriculum CHECK命中 0/0/1/256，PER错误 3624/3545/3388/3624，解码输出phone 0/215/785。独立短句CHECK所有模型0/96完整，原四臂+extended 96/96 speech、纯零和正文反转输出同样固定phone串；anchor mixed 20/96 speech与零相同，45种路径但完整仍0/96。附加512step同clean schedule的循环打乱锚点标签对照；独立Kitten确认21个双教师合格native mark，所有六臂固定标签无关轨选择的conditional和absolute正确均0/21（包括真实锚点及打乱）。只是诊断，不是流式或产品验收。
 
实际新增训练更新 5120，模型流重放前向 742，C11路径 2993088。3项focused tests三模式，原生子智能体独立复审。公开保留算法、输入对照与测试、聚合、SHA、复现；私有存档完整训练权重、归一、日志、评分和数据引用。未达到正式双唤醒验收，候选不晋升。
