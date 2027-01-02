# V1369 同窗/跨窗错误分解与匹配预算因果时长提议

Base staging 42db5a16498149a61489dce0e4b6a6df38aac5f4；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。V1362 dense192 frozen trunk SHA 8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b。纯合成、研究用普通词；未入训目标/真人录音；V3不变。V1367相同已暴露CHECK及历史TRAIN内held（冻结trunk曾见历史词），非新的独立产品验证。

## 1. 错误究竟发生在同一窗口还是不同窗口
严格复用 V1368 836 真实有效PCM、同score cube: 6,515,320 计算单元；再次实际前向836。对照原逐行 max/near/off/负语句分数误差0。以真query的best near span为基准，独立归约同窗/任意near/off窗口最大错误query分数，分别保留 sibling 和 absent；真query自己的off峰单独计算。near为IoU≥.5且名义末端±80ms，strict >才判胜；既往nominal mark代理不是真实听辨真值。所有exposed white5样本在完整bank中都有near候选。

| 已暴露white5 shared bank | Piper /92 | Kitten /96 |
|---|---:|---:|
| 真query全局最大近且赢全部query |37|38|
| 近但错query胜/平 |31|46|
| 真query同窗被其他query胜/平 |18|27|
| 任意near被其他query胜/平 |27|41|
| 任意off被其他query胜/平 |34|43|
| 真query自己off更高/平 |24|12|
| 同query实际匹配无关语句最大胜/平于near真值 |10|15|

对近且全局rank失败的77个样本，位置通过但竞争失败：同窗失败35 (14/21)，其他near（同窗通过）16 (5/11)；**只有off失败26 (12/14)**。off失败总53 (20/33)，其中与near失败重叠27。因此完美删去off仍不能解决51/77中的near或同窗竞争；同样，仅改善同窗也不能解决所有off。sibling same failure 11/15，absent same 3/9（有重叠）；absent off 18/32 vs sibling off 3/6。oracle length Kitten 47个近且全局rank失败中22同窗、33任意near、36任意off。详见聚合按根/条件/模式及交叉旗标。非绝对开放集触发率。

## 2. 匹配实际候选发布预算的提议实验
固定原 V1367 head_fit 中全部1832已知完整支撑TRAIN音频（Piper clean/white5各388、Kitten各528）、同 frozen trunk。836 完整支持的 inner-held/已暴露CHECK 仅评估。实际2668次前向。TRAIN 每条16个真实near，16随机非near，16按简单声学启发式挑选hard非near；无绝对时标/句长特征、无query身份分数参与提议，已知query槽数k是先验。可能学习载句和词体统计，不能认作任意自然语音的word boundary detector。37维特征由前缀内四维声学统计、四个等比例槽、已知过去邻域、端点差与相对时长构成。937参数 MLP (37→24→1)，256 updates /32768 draws，4根条件每组32/step，87936个已登记TRAIN样本（包括重复抽样），末32 BCE .24004。SHA ec8755b33e9b1e9b364270119b28a9abb969dcb50c5ce76fad2a2a83f0acf538；schedule SHA 401b8387349f97d33b5e695af7217e4bd8abef915565989ce0ebbbefab8d599a，train receipt aad82f35ac8c59c61180cb0963b23cff4493453ddfc36f28d89f6ebaa6155b44。

固定每5帧发布一个跨度，每个同长query共享同一实际end和4/6/8/10 frame/slot候选；三臂 uniform round robin、声学occupancy/phone置信+前边界、TRAIN learned duration rank。两个固定相位0/2，无未来，三个臂逐样本逐end真实发布次数完全相等；候选生成时长评分仍按四个计算，不能以最终候选释放率声称总CPU变小。query identity打分还是V1368 equal-bin冻结logp，未训练联合分类器、没有阈值。5,193,208离线scan cells，保留1跨度每end相同实际query cells。白噪已暴露Piper phase0 2257 spans/18626 query cells/127.07s (17.76 spans/s)，phase2 2295/18994；Kitten phase0 3620/30104/194.76s (18.59/s)，phase2 3652/30436。句子独立起始而非暖连续流。

| white5 | uniform覆盖/联合胜 | heuristic覆盖/联合胜 | learned覆盖/联合胜 |
|---|---:|---:|---:|
| exposed Piper phase0 (92)|86/23|64/12|88/20|
| exposed Piper phase2 (92)|82/22|68/16|87/25|
| exposed Kitten phase0 (96)|94/25|85/24|90/19|
| exposed Kitten phase2 (96)|95/28|85/25|92/14|
| inner Piper phase0 (110)|110/43|105/35|110/56|
| inner Piper phase2 (110)|110/43|104/32|109/56|
| inner Kitten phase0 (120)|119/52|118/32|120/66|
| inner Kitten phase2 (120)|119/54|118/31|119/59|

exposed真实配对无关语句 AUC uniform/learned Piper .778/.799 phase0; .799/.804 phase2; Kitten .702/.686 phase0; .766/.708 phase2。inner learned AUC .936/.939 Piper与 .941/.939 Kitten 显著更好，但这种优势不迁移到exposed；不能拿训练内结果晋升。候选覆盖改善并不带来稳定联合胜，低预算共同定位不足以修复多窗、同窗竞争。7 focused tests（3空间归约边界/空near/平局，3因果前缀/相同发布预算/near判据）均通过。训练阶段18.42s含推理与评估（不含历史数据准备），非ARM实时性能；无C11/RSS/SSC305结论。

## 3. 决策与复现
淘汰这一937参数方案及当前启发式作为晋升，uniform仅作固定预算对照；不继续对暴露板调整发布相位或阈值。优先固定uniform实际发布跨度，TRAIN中挖掘真实同窗sibling、near/异长absent、off和真实无关语句同query、数字silence/noise，训练候选级身份/绝对拒绝分开的模型，避免对所有query共同加分。与此前 V1365 frame/路径margin 不同，针对实际冻结发布预算的分布，保持共享 proposal/独立词判定。若需再做定位，先引入新载句/词位/跨声源变化以消除提议的载句捷径。下一轮冻结训练、全新普通词根/载句板及暖流，再判定是否值得C11。真实模型落地仍未完成，暂缓产品验收。

恢复 V1368 和 V1367历史归档及 V1366 CHECK/V1364 TRAIN/V1362权重，按已有目录，运行 PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1 python -m unittest -v test_reduction test_proposal；python run.py；python fit_proposal.py。公共仅算法、测试、汇总、复现，私有逐行及权重存档。
