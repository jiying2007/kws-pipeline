# 1212 紧凑 CTC 阶段权重

冻结的项目自训 R4 1212 实验模型。ctc.qdq.onnx 是本阶段 F20 双路确认实际使用的 QDQ 文件，ctc.pt 是相应的原始训练 checkpoint。模型处理 32 维 log-Mel 特征，每帧 20 ms，一次输入两帧，历史状态显式传递。训练配置和模型身份见 [registry.json](registry.json)。

训练使用项目既有合成弱标签数据。留存范围为非商业技术研究。模型用于 F20 的「小窝小窝」互补证据，直接使用其词号可能造成近音误触。[F20 阶段交付](../../../../research/f20-stage-v479/README.md)
