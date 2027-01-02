# V1362 每音素瓶颈序列模型
**实际结果：出现一条值得继续验证的研究路线，但没有可晋升的模型。** 新解码器不再让长强音素掩盖短弱音素，而是连续段内平均证据、整词最弱段最大化。分数为判别 logit，不是概率。

|固定 logit 门|冻结基线|密集192|序列192|密集768|序列768|
|---|---:|---:|---:|---:|---:|
|-1|8/0|33/40|38/57|34/29|39/68|
|0|4/0|23/6|22/12|16/5|29/9|
|0.5|2/0|17/0|15/1|12/2|18/4|
|1|1/0|10/0|11/0|9/0|16/1|
|1.5|0/0|9/0|8/0|7/0|10/0|
|2|0/0|7/0|6/0|5/0|7/0|

正/误，每臂96名义意图、366.7045秒；旧分区基线0.2=11/0。密集192新解码0.5=17/0，但拒识率82.3%。序列损失延训0门29/9，相较密集768 16/5，提高命中同时增加误触，严格零误点没超过短预算密集。无候选晋升、无自然FAR推论。

- 两臂相同25,935参数，训练数据549对(513旧+36合格新正交)、2196 views，300词典。192后按训练正分未达margin预定追加576，优化器相同重置，合计1536 updates/18432实例。新 CHECK 96 origins/192 views，TDT192实推，5臂960 body/80连续流。训练源和CHECK词路径/声线/PCM等哈希互斥。
- bottleneck_runtime.c/.h 使用 C11 ring、无未来帧，25,976 bytes解码状态(最大16query×8phone)；Python/C 1,099,980 frame×query分数完全相同，480 callback parity 以及80 encoder prefix parity。原生 x86 decoder-only 20s六query，序列768 O2 0.157 ms/s，O3 0.114 ms/s；不含端侧特征/神经网络，未做ARM验证。
- 0门 sequence768 timely winner31/96，实际29，65名义意图无及时绝对胜出，继续只改回调无效。最短2帧段同时出现在正确和错误路径，不能硬排除。
- 复现：PROTOCOL.zh-CN.md；固定旧合成资产/基线，select_check.py，render_check.py piper/kitten train/check，prepare_check.py train/check，observer.py check，train_sequence.py，train_long.py，gcc C11 O2共享库，evaluate_sequence.py对5arms，verify_data.py，bench.py，aggregate.py，alignment_diagnostic.py。公共仓库保留可复用源和聚合指标，不含私有数据/模型资产。
