# V1265：ZIPA 图长度、真实前缀和完整词证据的时效

研究边界：普通纯合成已曝光开发输入；不训练目标、不做产品验收。

## 实际时钟诊断
- 官方 [CTC exporter](https://github.com/lingjzhu/zipa/blob/main/zipformer_crctc/export-onnx-ctc.py) 返回 log_probs_len，[batch 示例](https://github.com/lingjzhu/zipa/blob/main/inference/batch_inference.py) 使用的半长度近似不等价。实际两图100/200输入有效46/96，mixed短项近似50，不能多读4行。
- 真实 mixed 有效行仍与单例不一致：large短/长最大偏差2.605/2.655，small 6.479/5.718；同长批亦不等值。12次单例pad报错。
- 最近8个老师调用路径均明确单例长度或有界TRAIN截断；这不是既往错误证据。反射边缘延伸后旧最后一raw帧最大5.9598，完整前15行0。旧posterior（4行）偏差3.957/4.600，拒绝跨prefix缓存。

## 固定真实物理前缀
192个V1264已曝光普通crop，10与20dB，8个cut相对名义render end。每次前向严格限制可见PCM；名义边界非phone truth；+320可能包含后继，单独统计。

- 10dB A qualified12：teacher nominal10 expanded32010 stable≤80 10 open-stable≤80 8，stage nominal6 stable≤80 6 open-stable≤80 6，teacher及时而stage不及时4，320ms后继重叠6。
- 10dB B qualified8：teacher nominal2 expanded3200 stable≤80 0 open-stable≤80 0，stage nominal3 stable≤80 4 open-stable≤80 2，teacher及时而stage不及时0，320ms后继重叠4。
- 20dB A qualified12：teacher nominal12 expanded32010 stable≤80 10 open-stable≤80 8，stage nominal6 stable≤80 5 open-stable≤80 4，teacher及时而stage不及时5，320ms后继重叠6。
- 20dB B qualified8：teacher nominal6 expanded3206 stable≤80 6 open-stable≤80 6，stage nominal7 stable≤80 7 open-stable≤80 5，teacher及时而stage不及时0，320ms后继重叠4。

### 全部意图命中/非目标错误（每路12个意图）
|SNR|模型|lane|0ms|40ms|80ms|160ms|320ms|
|---|---|---|---|---|---|---|---|
|10|teacher|A|10/1|10/1|10/1|10/1|10/1|
|10|teacher|B|4/0|3/0|3/0|2/0|2/0|
|10|stage|A|6/0|7/0|6/0|6/0|6/0|
|10|stage|B|5/2|5/2|6/2|6/2|6/2|
|20|teacher|A|12/3|12/3|12/3|12/3|10/3|
|20|teacher|B|7/0|8/0|8/0|8/0|7/0|
|20|stage|A|6/1|6/1|6/1|6/1|5/2|
|20|stage|B|9/2|9/1|9/1|9/1|9/1|

固定绝对路径门槛+超过匹配foil，open-stable另要求同query所有负例在后续取样点均不触发。至少两个采样cut并保持命中，不等于连续时刻无误触。见[聚合结果](zipa-clock-prefix-aggregate.json)、[时钟防护](clock_contract.py)、[测试](test_clock_contract.py)。

**0次训练，无模型晋升。** 名义cut Stage1 2304分数逐值与V1264一致。B 路 10dB 老师0/8及时稳定，20dB 6/8而Stage1 7/8且没有老师独有及时事件；这反驳统一老师对齐即可解决B。A 路老师多获4/5及时事件，可另行只用合格训练素材验证。B老师应先提升抗噪声完整词身份及独立声学发音支持；不应盲目训练学生。
