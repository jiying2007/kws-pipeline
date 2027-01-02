# V1362 序列瓶颈研究协议
V1361 绝对完整词证据失败，局部相对较好。选择按音素段平均证据的 max-min 连续路径，避免强长元音补偿弱短辅音；段长 2–18 个 10ms 帧，连续且每音素均有所有权。独立残差 evidence 学习 + dense CE + phone BCE，事件绝对 margin BCE，负例完整 carrier+body 词路径严格排除，最小近音/同长度缺席/过早及确实不含目标的远后段。非概率、无语义/真实词边界保证。对照相同新增参数与学习预算但无序列损失。
- 固定 V1356 warm encoder，既有513 TRAIN pairs以及新声线载句正交 48 TRAIN pairs（仅双角色 native qualified 入训练），CHECK 6新词对，声线与载句均独立，未参与训练，固定门 -1,0,.5,1,1.5,2。旧分区 raw/conditional 仅基线比较。
- 初次192步/arm，训练后仅凭 TRAIN 正例分数未达 margin1 的事实，在查读 CHECK 指标前预定追加576步对照；从192权重恢复，两臂 AdamW 同样重置，独立seed1363固定调度。不可表称单次连续优化器768步；共计每臂768真实更新。保留192和768两个预算读出，禁止使用 CHECK 拟合。
- 参考 [Silaghi 2005 最弱音素置信度](https://www.isca-archive.org/interspeech_2005/silaghi05_interspeech.html)，[Ketabdar 2006 posterior spotting](https://www.isca-archive.org/interspeech_2006/ketabdar06_interspeech.html)，[Keshet 2007 discriminative KWS](https://www.isca-archive.org/nolisp_2007/keshet07_nolisp.html)；实现和结果独立于论文。
