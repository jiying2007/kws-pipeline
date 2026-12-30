# V1300：实际因果 WOLA Wiener 改变波形后的身份与完整路径
- 基于 V1299 条件身份损失发现，固定一项 DSP 研究原型，非更多 posterior 矫正。旧 V1298 八条配对连续流96.545s，候选滤波与仅已知噪声 PSD oracle（同增益律、混合相位，无干净波形输入）共12条波形。20ms平方根半移 Hann / 10ms hop，过去/当前窗、100帧 trailing minimum、decision-directed Wiener、固定增益下限0.15；未拟合CHECK。Python原型不是 audio-pipeline 产品代码。
- 输出每hop末实际新增160样本/10ms等待；原始与候选均按 t+160 标称回调时钟计分，物理 posterior 支撑及所有权不变。原始同等待控制不等于旧V1298精确时钟，collar边界差异单列。无右pad、bypass bit exact；未来注入、oracle未来变化、长度、零及非法输入共5自动测试 normal/-O/-OO。独立审查；复算12波形 bit exact，888实际缓存行当前PCM及posterior SHA核对。TIMIT 跨时刻batch仅离线吞吐，10ms不是实际推理或真机回调延迟。
- 两老师各444物理窗口（候选296+oracle148），ZIPA444模型调用,TIMIT180调用（12批/单窗对照，最大差0）；8808实际有界新路径。候选波形噪声槽相对 clean 的误差信噪比提升约1.17–5.40dB；但干净波形经滤后误差SNR仅10.68–13.71dB，语音有损伤，不可将波形质量冒充唤醒质量。零输出削波。
- CHECK每条件8，同旧锁阈、G24+union1、含10ms延迟原比：ZIPA raw clean/noise2/0，误3/2；候选2/1误4/3；true-noise PSD oracle noise3/8错误3。TIMIT raw5/3、误4/0；候选4/3误3/2；oracle noise3/8错误3。候选独立CAL敏感性ZIPA2/0误3/1 vs raw1/0误3/0；TIMIT5/3误3/2 vs raw6/4误2/0。无两场景共同支配，淘汰候选，oracle不部署。
- 同物理帧正render内clean参考条件nonblank分布加权L1：ZIPA raw-noise .900→candidate .726→oracle .547，TIMIT .985→.676→.463；加权top1翻转 .408→.352→.272、.438→.283→.198。干净候选本身产生 .233/.149 距离；即便 oracle 改善后验统计，也未形成充分完整词绝对识别与开放拒绝。度量为clean一致性代理，非有真值音素准确率。
- 停止简单单路DSP增益扫描。保留实际因果波形测试与条件身份评价，下一阶段针对完整序列噪声鲁棒声学表示，优先比较强teacher跨噪声原生表示冻结/受控适配，不能只优化frame一致性。正式目标、V3自然FAR和SSC305未验收。
- 参考 [Ephraim/Malah spectral amplitude](https://malah.net.technion.ac.il/files/2017/08/Ephraim_Speech_Enhancement_ASSP84.pdf), [Cohen/Berdugo MCRA](https://israelcohen.com/wp-content/uploads/2018/05/SPL_Jan2002.pdf)。本轮是固定灵感原型，非完整MCRA或OM-LSA复现。
