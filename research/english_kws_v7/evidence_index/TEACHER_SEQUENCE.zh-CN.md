# V1321：强教师置信序列监督与CTC初始化根因

Base `22089dcc69409dc18a11153fbc6e3c1d19700514`；V1320已曝光普通词作为TRAIN，独立词族/声线CHECK。不是目标唤醒词训练或产品验收。参考 [TDT原论文](https://proceedings.mlr.press/v202/xu23g.html) 的输出duration是解码帧推进，不是因果可用时刻；[序列学习蒸馏](https://proceedings.mlr.press/v202/yoon23a.html) 仅为方法背景，本轮是冻结整词置信权重，不是教师后验蒸馏。

TRAIN 96×2条件=192，强教师实际补齐144，复用48；clean75/96及5dB59/96严格整词与近似定位，全部保留，按同pair双角色资格0/1/2设0.35/0.65/1.0，同步等权、loss除sum(weights)。CHECK 64原始、128条件，新body/whole phone-path与TRAIN均0交集，声线ID无交集、同两引擎，25非blank音素覆盖。gavel/gabble和ravel/rabble共享韵律子族，不是全历史未曝光保证。

## 独立强教师：完整词与物理前缀
整词full clean 59/64，5dB30/64，完整配对29/32、11/32。实际128 full和物理prefix共364次新TDT推理；四VB pair两条件，80ms同物理release、真实后续vs共同cut后中性噪声/静音，cut前PCM逐位一致，原始教师不用于CHECK训练。clean 500ms内两后续都命中3/8，事后稳定3/8（1/4完整pair）；5dB 3/8及1/8（0/4），曾出现foil5/8，后续差异24个release；截断是离线重复推理，不是实际设备延迟，不能精确逐帧蒸馏。

## 实际模型
三基线/加权/序列竞争均31,466参数因果模型，40 mel、25ms帧、10ms hop、4个dilation blocks，约325ms历史，无未来。每臂512同seed同pair schedule，CTC目标一致；warm blank先验+2.5的三臂为原三臂失败后在同已曝光板的机制诊断，不是预注册独立再测试。

|模型|TRAIN clean/5dB完整body|CHECK clean/5dB完整body|CHECK连续命中/false|CHECK 主导帧类/占比|
|---|---:|---:|---:|---|
|plain|0/96 · 0/96|0/64 · 0/64|0/128 · 0|Z 91.3%|
|weighted|0/96 · 0/96|0/64 · 0/64|0/128 · 0|Z 91.4%|
|weighted_pair|0/96 · 0/96|0/64 · 0/64|0/128 · 0|Z 90.3%|
|blank_prior|81/96 · 58/96|0/64 · 0/64|0/128 · 0|<blank> 85.9%|
|blank_weighted|82/96 · 45/96|0/64 · 0/64|0/128 · 0|<blank> 87.2%|
|blank_weighted_pair|74/96 · 31/96|0/64 · 0/64|0/128 · 0|<blank> 87.9%|

连续实际四流共291.753秒、128词事件真值、八query自由CTC路径，不设可拟合阈值/原生rearm；早于名义词末或非匹配query额外事件计为false，此为诊断而非V3产品门禁。零触发无召回不是低FAR。Host NN耗时见聚合，非SSC305 CPU、RAM或真实设备时延。

真实优化更新总计 3072，教师实际新推理 508，四项自动测试三模式。每个Candidate权重SHA与后验、真实连续输入、轨迹/失败记录保留。无模型晋升。

## 新方案决策
原三臂非blank Z单类占约90%而blank为0，不能用相对CTC更高冒充实际识别。blank先验机制修复训练集识别（但CHECK已经暴露），仍须验证陌生词、声线、载句的真实泛化，不能以训练数代替产品。下一代优先固定该初始化为研究候选、建立更多词族/不同载句和多TTS平衡合成数据，采用独立强教师序列资格；同时考虑冻结预训练声学表示的通用读出做上界，确认真实身份可泛化后才训练SSC305小模型。TDT只作研究教师，不上线0.6B。V3不变。

## 复现
从先前V1320私有归档恢复TRAIN board/audio与TDT receipt（原始条件），当前归档CHECK board、render、物理release以及新教师receipt；模型图、配置、SHA按V1320/1317固定。运行 design/render/prepare、qualify_train、tdt_check、train、continuous，再执行post-exposure blank_prior/blank_continuous、blank_weighted/blank_weighted_continuous、summarize；保留依赖历史路径。6个候选不超过同512步，权重单独留存，不改既往结果。
