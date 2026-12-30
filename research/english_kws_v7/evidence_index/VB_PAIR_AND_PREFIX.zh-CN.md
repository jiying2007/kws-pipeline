# V1308–V1309：声源混淆机制与配对训练（淘汰）
基线 staging c9738c6da4f7c893240ef512b2497c1819c0ea22，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6 不变。参考 [Interventional speech subspaces](https://arxiv.org/abs/2606.17967)、[Synthetic speech keyword discrimination](https://www.isca-archive.org/interspeech_2022/lee22_interspeech.pdf)、[I2CR](https://arxiv.org/abs/2209.06360)。不是论文复现；假设完整角色配对能减少由资格筛选产生的声源/角色偏差，再测试同音频前置载句去偏。
 
V1308：真实合成96条，词首、词中两类，8族，2载句同语速，3声线/分区。两种引擎、各协议内不交叉分区声线；历史Little及词族并未完全去重。确认词首=词汇、词中=音素控制，不能分离这两个因素。两观察器真实192前向，60/96局部资格、20/48完整对、5/16跨引擎族载句。训练DEV33合格个体 vs 11完整对，配对按3声线均衡而非双引擎等权。固定7009参数，3臂256步，同批次配对CE与rank，独立噪声种子和视图（角色不一定同SNR），无成对音频作为推理输入。clean个体CE28/48、pair29/48、rank28/48；5dB72/144、75/144、74/144。旧冻结V1307 28/48和78/144，未超过；clean个体相对排序22/24但双方绝对正确4/24，pair18/24与5/24。这是绝对判别失败，而非相对排序成功。真实量化局部SNR聚合留存，全部确认分母不筛除。
 
V1309：同一确认板已暴露，不是新独立样本。严格先行载句参考4–17帧，同混合音频，不用另一角色或真实噪声参考。原形状/能量坐标逐臂标准化，三臂等参数、等初始化与配对batch；raw logits与V1308逐位一致。两次实际运行768+768步，提取通用函数后原prefix与logits文件SHA一致。全坐标clean29→31/48、双方绝对正确5→8/24但5dB75→62/144，10dB79→70/144，不能晋升。仅局部oracle诊断：前缀严格早于目标窗，但native时序不是自动运行时边界。
 
复现：私有原始证据含冻结设计、两个渲染器和两真实观察器的脚本、PCM/后验、逐例资格、噪声种子和SHA、训练源码及权重；按 V1308 design/render/observe(zipa,timit)/prepare/qualify/train/old_baseline/aggregate，V1309 prepare/train。Piper marks由原始V1305只读图输出补丁复现。可复用 pair_core、prefix_core 及各自独立单元测试公开；完整训练脚本与模型资产保持私有。测试 normal/-O/-OO。下一步推进独立合成器或更高完整对资格，而非同组继续调CNN。目标音频未进入训练；未开展产品真机、连续误唤醒验收。
