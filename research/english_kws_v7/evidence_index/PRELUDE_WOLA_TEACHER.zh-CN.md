# V1266：噪声前导 WOLA 与完整词证据

V1265 B路10dB老师无及时完整证据，先修老师声学输入，非盲目扩大蒸馏。参考 [SE 对 KWS 的研究](https://arxiv.org/abs/2309.16060) 及 [DeepFilterNet](https://arxiv.org/abs/2110.05588)。官方Release元数据请求 HTTP403，未运行DF；本轮为本地可复现非神经前端。

## 实际方法
固定已知0.8s过去噪声前导，20/10ms WOLA及幅度floor0.35，原音50%注入；原冻结门槛，干净oracle不部署。576个unity PCM逐值相同、192个真实短长前缀一致，延迟160–319样本。15 focused tests。新的96普通合成音频，A12/B8跨源支持，不训练目标。

## 两板10dB实际结果
每路合格分母A12、B8；命中0/160ms、两个采样点同时命中且同query负例均拒绝、独立观察器条件匹配、全query负例误触0/160。

|board|arm|lane|qualified 0/160|two-open|dual observer|false 0/160|median SNR dB|
|---|---|---|---|---|---|---|---|
|exposed|raw|A|10/10|8|5|1/1|10.00|
|exposed|raw|B|2/0|0|0|0/0|10.00|
|exposed|wola|A|11/11|9|6|1/1|12.54|
|exposed|wola|B|2/2|2|0|0/0|12.53|
|exposed|inject|A|11/11|9|6|1/1|11.37|
|exposed|inject|B|2/2|2|0|0/0|11.33|
|exposed|clean_oracle|A|12/12|10|12|0/1|truth reference|
|exposed|clean_oracle|B|8/8|8|6|0/0|truth reference|
|fresh|raw|A|9/8|8|3|0/0|10.00|
|fresh|raw|B|3/3|1|0|1/0|10.00|
|fresh|wola|A|8/8|7|5|0/0|12.43|
|fresh|wola|B|4/4|2|1|1/0|12.18|
|fresh|inject|A|9/8|8|5|0/0|11.25|
|fresh|inject|B|4/4|2|1|1/0|11.16|
|fresh|clean_oracle|A|12/12|12|10|0/0|truth reference|
|fresh|clean_oracle|B|7/8|7|7|0/0|truth reference|

2880实际前向 / 170496精确CTC查询。见[聚合指标](prelude-wola-teacher-aggregate.json)、[前端算法](prelude_wola.py)、[测试](test_prelude_wola.py)。以合格词族独立、绝对完整词与拒绝为准，非自然FAR、非SSC305，不晋升产品。

## 追加保留性验证
Fresh 20dB：A 11/12不降，B 6/8→7/8，无非目标错误。干净：A12/12、B7/8均未下降，无非目标错误，但72/96波形变化最大298 LSB；不能宣称波形完全保持。10dB B two-open exposed0→2/8、fresh1→2/8，A不降（exposed8→9、fresh8→8），错误不增加。保留50%原音注入作为教师侧控制，并不意味着模型晋升或已解决B。干净oracle B明显强于噪声，下一代应验证更强增强/噪声鲁棒老师，而非直接增加低容量学生训练。
