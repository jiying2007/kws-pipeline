# V1345 扩大合成覆盖与强教师中间表示蒸馏
Base staging c6d95a20c373751ee474c80a24eab07cc1474e43；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。研究纯合成非商业，真实目标音频不进入训练。参考 [WVC](https://www.isca-archive.org/interspeech_2022/cui22c_interspeech.html)、[DistillW2V2](https://arxiv.org/abs/2303.09278)、[Causal Temporal Relation Distillation](https://www.isca-archive.org/interspeech_2026/zhang26ia_interspeech.html)；只借鉴概念，不复刻论文。
- 扩大V1344 128原始为V1340历史全部592原始、296 matched配置、1776 clean/white5/white10视图，123普通body词、292不同完整phone序列、39phone全覆盖；两历史TTS根7声线。不是592新渲染。新CHECK96原始/192条件，6新词族，body/PCM与当前训练及前一板不交叉，Piper623/Kitten Eleanor训练外声线（历史已使用），两根皆48/48 body nominal mapping。 
- 冻结Apache-2.0 W2V2-base-960h layer6（已有公开真实人声预训练，本次只有合成TRAIN输入）全上下文。精确PCM SHA已缓存优先选120 paired配置/240 clean（各根120，77普通body、120完整序列、39phone；两主要声线各99，选择偏倚）。133可复用真实历史缓存、107新增真实teacher encoder。最初全592方案慢，在64行已处理且未形成权重/可验证缓存时中止；不把该次49推理计入最终107。六层截断保留实际相同表示，2个真实PCM上完整与截断layer6最大误差均0；另外7物理前缀新增teacher forwards，最后5历史帧full/prefix投影cos中位0.848、关系矩阵MAE中位0.045（两统计不同单位，不直接定性因果）。后验含未来上下文，只有实际学生是因果。固定768×64 seed正交投影，L2归一化。 teacher conv中心200+320k，学生release向上对齐中心+640到160样点网格，实际差760 samples=47.5ms；只真实非padding区。clean监督复用同时间轴噪声视图，不冒称噪声教师真实对齐。 
- 三臂同23,400参数（93,600B FP32）、同seed/schedule/基线类权重及归一化、768实际更新/9216实例每臂，共2304更新/27648实例。均gap-mask CE；point加0.7余弦目标；relation加0.7历史lag1,2,4,8帧成对cos MSE（无未来学生帧，教师仍双向）。两蒸馏臂各3771监督实例、249342有效教师帧，关系940803有效历史帧对；4096训练专用映射不作为部署参数。原baseline无教师；冻结V1340 mixed/V1344 joint只作异预算对照。
- 训练后新增48真实CHECK clean teacher encoder，固定carrier0、两根，288 student-model-view测量，无反馈训练。baseline projector从未训练，绝对cos不可作独立语音能力指标。Piper clean/white5 point cos 0.497/0.454（baseline0.032/0.022），Kitten 0.555/0.510（baseline0.016/0.004）；relation MSE Piper0.0334/0.0358（baseline0.1567/0.161），Kitten0.0538/0.051（baseline0.1735/0.1727）。证明表示/关系实际迁移，非完整词身份或词界证据。
|臂|Piper clean/white5 标记正确（各3758）|Kitten clean/white5 标记正确（各3893）|绝对/区间池事件|相对暖态正确/回调|
|---|---|---|---|---|
|baseline|1394/853|1169/410|0/192|0/0|
|point|1365/945|1097/619|0/192|0/0|
|relation|1255/847|1063/391|0/192|0/4|
|V1344 joint|713/444|740/551|0/192|0/0|
|V1340 mixed|1012/661|973/716|0/192|0/0|
固定12查询/480ms/40ms，绝对严格有序/最强竞品相对/归一化区间池门限0。5模型各395.934625秒真实暖态（20流），共1979.673125s/960意图；非自然FAR。第三根Little历史confirm 16原始/32 clean-noise条件，8查询，当前TRAIN无此根且body phone序列均未出现在当前TRAIN各part。所有绝对/池门0；相对baseline0/4，point2/6（clean1+white5 1，4误），relation0/2。历史曝光不是新的独立盲测。 
每臂16真实前缀max error0，x86网络时间0.598–4.776ms/s（主机并发/异构，不能直接宣称资源优化）。三项蒸馏合同测试普通/-O/-OO，代码compile通过；非C11/SSC305。 
结论：点蒸馏取得可复验新词弱噪声标记增益（Piper+92，Kitten+209）及独立根诊断微弱正证据；关系蒸馏虽然拓扑迁移但未带来噪声明显增益。模型仍未晋升；保留point为后续表示研究基线，下一阶段冻结新表示而不是不断添加loss，用共享查询条件完整span判别头、真正普通近音/非意图负例和独立CAL/LOCKED评估验证可用运行点，不按CHECK调阈值。
复现：恢复V1344 manifest/features、V1326/27/35/36渲染缓存、V1327 layer6特征收据、V1319冻结W2V、V1310/17 TTS资产、V1308历史Little渲染、V1337features、V1341/44 scan。运行 `PYTHONPATH=deps python v1345_feature_distill/data.py`、teacher.py、train.py baseline/point/relation、eval_stage.py、feature_eval.py、little_eval.py、test_distill.py。公开源码/聚合，投影、训练教师输出、原始模型及逐条证据私有归档。
