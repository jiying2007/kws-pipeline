# 显式 SIL + 稀疏 CTC-CRF：V1292
参考原始 [CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf)、[CTC-CRF](https://oa.ee.tsinghua.edu.cn/ouzhijian/pdf/ctc-crf.pdf)；本研究是独立的有限时域 unigram 特例，不声称复制论文完整系统。与 V1290 稠密占用、V1291 冻结重评分不同，本轮训练两套 15,146 参数头，显式 non-speech SIL 与 CTC blank 独立。四个可选前后 SIL 的 collapsed strings 互斥，分子精确求和，分母权重仅每次新 collapsed 发射消耗。旧 TRAIN 同预算 512 更新；真实 C11 24/40/56/72/96/112 帧过去窗口、80 ms 释放，旧 HOLD 与历史暴露 CHECK 分离。
 
旧 HOLD 四分数均 0/48 每条件；CHECK 原 CTC raw 1/64 clean（误1），CRF raw 2/64 clean（误1），两者 noisy 0/64；加权 CRF 0/64 clean/noisy 且无误。CRF 改善独立锚的绝对音素发射（79→131/311 clean, 48→80/311 noise），但绝对关键词召回未恢复。SIL/empty 竞争诊断显示学习 SIL 有效，但 unigram 权重压制 SIL 路径。拒绝两个候选；不继续只改变图或阈值，不宣称自然 FAR、目标或设备验收。原始指标见聚合，基线及候选 SHA 固定。
