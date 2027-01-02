# V1367 固定物理区间的时序片段头预验证
冻结 V1362 dense192 trunk，不使用其历史独立残差；仅在原 V1364 TRAIN 合成音频上拟合新 39 类音素 segment head，保持 V3 与目标/真人不入训。按去重音后的字词音素路径组成无交叉连通分量，固定 hash 划分 246 fit / 60 inner-held 路径。这个 split 只对新头独立，冻结 trunk 以前训练见过历史 TRAIN；另读 V1366 384 个已暴露 CHECK 作为未入训的外部交叉诊断，不称新独立冻结板。原 native marks 代理不等于真值。
 
特征 5×64：区间 mean、std、first、last、第五块分别 zero（预留维）、max（可用参数等宽非时序对照）、centered time moment（保留方向，按 n 和 n−1 归一；单帧置零）。三臂相同 23,207 参数，初始权重逐位一致，标准化只由实际 head-fit 抽样得到；固定同 schedule 192×128，每步根/条件各32；相同 CE、AdamW LR .001。额外 23k 头成本不视为端侧可部署。使用同一实际支持帧区间，预测精确和整体 ±1 frame 平移；不收窄、不按结果重新选择。单/双帧、起中末音素分别记录。
 
最小对同一物理区间的 reciprocal both-role wins 与交互，完整词对照使用每个 native 占优支持区间的平均 log probability，正/foil/最多8预选 absent 同长 query，同一已知每槽边界（可有间隙，非自由解码）。另取相同 root/condition/槽数、实际总支持时长最近、名义完整音素序列不含 query 的其他普通合成语句；查询在真实非目标 speech 上的同段分数单列。固定生成的 12s silence、white RMS .03/.10（非相对 SNR），同槽几何回放；不将静音和 speech 折叠。内点 reverse 是分析干预，不是合成真实反序音频或训练负例。2000 次配对词族 cluster bootstrap 仅作诊断。
 
复现：恢复 V1366 train_margin.py、normalized.py、margin_loss.py、hard_bank.py 和 V1362 bottleneck.py，及已登记 V1362/V1364/V1366 数据。执行 segment_features.py 相关测试 test_segment_features.py；probe.py（build、train、evaluate），strata.py、background_probe.py、permutation.py、paired_bootstrap.py、verify.py。PYTHONPATH=deps OPENBLAS_NUM_THREADS=1。仅公开算法、聚合、测试与哈希；逐条 PCM 身份、特征、预测、权重属私有归档。除已知区间判别之外，不做 C11/streaming/FAR/SSC305 结果声明。
 
研究关联（不是论文复现）：[Efficient Segmental Cascades for Speech Recognition](https://www.isca-archive.org/interspeech_2016/tang16b_interspeech.html)、[Whole-Word Segmental Speech Recognition with Acoustic Word Embeddings](https://arxiv.org/abs/2007.00183)。历史 V1357 同窗共同 filler 无法改变 sibling 排序，本轮未再训练 filler。
