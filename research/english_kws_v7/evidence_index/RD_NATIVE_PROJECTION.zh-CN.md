# V1264：RD 原生全维可学习投影
研究边界：纯合成、非商业、普通词族；尚未进行目标词或真机验收。

## 证据
- 基线 V1263: be4ec784366e76f7702c3707e113bab0a6a36cd9。RD 原始权重及来源见 [V1263 报告](RD_WAVLM_TAP_SCREEN.zh-CN.md)。
- 576 次真实 RD 单例前向重建全维特征，原始 tap 哈希与上一轮一致，训练集 PCA 重建最大偏差 0；128 个 CAL PCM hash 一致。
- 12 个实际训练头：三种编码 tap × 双路 × 固定投影续训/增量全维低秩32残差。同起点 512 步权重，同 192 步日程，共 2304 更新、55296 样本呈现。Stage1 为 256D 固定重复扩展，保持残差参数数量一致，不意味着输入秩相等。
- 两声源 96 个新合成普通词族输入、186.27 s、0 clipping，独立观察器 192 次实际前向；A 12/12、B 8/12 获跨根条件支持。24 个物理流 171.94s，固定已知 crop，未使用真实目标训练或阈值选择。
- [RobustDistiller](https://arxiv.org/abs/2302.09437)、[WavLM](https://arxiv.org/abs/2110.13900) 支持探索任务侧特征学习，但不能代替本项目实际结果。

## 新板保守阈值结果
每路12个意图样本；记录 A/B 命中、A/B 非目标错误。非自然 FAR，不等于产品验收。
| Encoder/readout | Clean | 10 dB | 20 dB |
|---|---|---|---|
| stage1 frozen | 9/11; 0/2 | 6/5; 0/2 | 6/9; 1/2 |
| stage1 fixed continued | 5/10; 0/0 | 5/5; 1/0 | 6/8; 0/0 |
| stage1 native residual | 6/10; 0/2 | 4/5; 1/0 | 6/7; 0/1 |
| RD raw2 fixed continued | 0/1; 0/1 | 0/0; 0/0 | 0/1; 0/0 |
| RD raw2 native residual | 0/1; 0/1 | 0/0; 0/0 | 0/1; 0/0 |
| RD teacher12 fixed continued | 1/3; 0/0 | 1/1; 0/0 | 1/2; 0/0 |
| RD teacher12 native residual | 1/2; 0/0 | 1/1; 0/0 | 1/2; 0/0 |

原 RD tap 固定投影继续收敛，native 残差略降低训练损失，却没有带来独立词族增益。B 路在20dB的8个经支持样本中，Stage1 有7个有限完整词对比、RD teacher12 5个、raw2 native 3个。继续提高残差秩或再调阈值的证据不足。

## 资源和完整性
新增32768参数（float32 131072 B）、主机单线程 head+projection 约0.8–1.14ms/crop，RD/stage encoder 61.85/15.87ms/crop。上游非因果；不构成 SSC305 性能证据。9 focused tests（normal/-O/-OO）；9088 次真实研究前向、346752 次精确 CTC 路径（另有资源测量）。详见 [聚合指标](rd-native-projection-aggregate.json)、[投影实现](learned_projection.py)、[测试](test_learned_projection.py)。

决策：全部候选不晋升，停止 RD 固定投影及低秩残差盲目试验。保留所有候选 SHA、训练和冻结日程、原始合成 PCM、可复现缓存；下一阶段以能对齐物理时间的强教师音素占用/完整词身份为前提，验证学生能否保留 B 路证据。真实产品验收继续暂缓。
