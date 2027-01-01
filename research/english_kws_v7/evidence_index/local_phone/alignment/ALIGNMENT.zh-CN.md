# V1353 冻结局部音素与独立词级观察、实际流式完成诊断
Base 693d059a812b1cb4dadf662f4877dd854ab48f47; main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。纯合成、非商业研究，目标及真人音频不入训，V3未变。V1352 CHECK之前已被评测；本轮为暴露样本的诊断，不是新盲验，不训练/调阈值。
 
## 完整声学路径与时序
四个冻结编码器同384条实际语音共1536次 forward，严格时间标记、预置固定±40/80ms平移及局部±160ms逐帧峰值；峰值是乐观oracle，不是可部署对齐。全部每条件696音素位置，其中626有native支持。
 
| encoder | clean 固定-80/-40/0/+40/+80ms top | 5dB 同序 | clean oracle top / 落在原区外top | 5dB 同序 |
|---|---|---|---|---|
| frozen | 12/34/109/63/13 | 5/39/75/25/12 | 259/134 | 218/121 |
| scratch_dense | 21/99/173/86/12 | 14/55/93/53/16 | 344/173 | 232/130 |
| warm_dense | 23/102/179/78/16 | 30/66/107/53/14 | 357/169 | 271/156 |
| warm_pair | 25/103/188/87/14 | 24/63/106/58/9 | 357/161 | 245/137 |
 
各臂/噪声原固定40ms滞后优于四个全局替代点，故不是单一全局时移可解决。扩张oracles常落在nominal区外，可能侵入邻音，仍远未覆盖全部音素。固定body上完整有序归一化path与所有同长度非目标/foil对比，每条件184可计算（192全分母）；clean winner 84/90/113/107, white5 54/60/75/69；且几何mean≥.2的绝对open代理 clean1/5/7/9, white5 0/1/3/2。等长prior窗只有满足几何者用于诊断；无选取CHECK通过者训练。
 
## 新读法：不依赖query head直接冻结因果phone后验
复用V1350暴露CAL四流，原始PCM、事件回执逐字节核验；每模型96意图、356.632秒，4个encoder共16次实际流forward，855360个实际窗口/query/mode分数。固定最近64格、末4格和相应精确组合null，归一化全路径与近终端路径；按既有窗口网格、竞争winner和match合约。固定切点.025/.05/.1/.2只作诊断，没有拟合阈值，没有LOCKED再读。5个focused tests普通/O/OO，含穷举组合null、无未来、物理crop等。
 
| encoder | all64 .10 正/误 | recent4 .10 正/误 | all64 .20 正/误 | recent4 .20 正/误 |
|---|---:|---:|---:|---:|
| frozen | 1/0 | 3/1 | 0/0 | 0/0 |
| scratch_dense | 16/21 | 19/67 | 1/0 | 4/0 |
| warm_dense | 14/18 | 24/47 | 0/0 | 2/1 |
| warm_pair | 12/20 | 21/44 | 0/0 | 1/1 |
 
首次在此轮固定绝对切点直接小encoder路径确有少量正确回调（scratch recent4 .20 4/96，0误），并非完整模型达标：FRR 95.8%，仅356.6秒合成暴露，零误不能形成40小时自然FAR结论。近期归一化增加低门正确亦增加大量误报；冻结baseline在.10已1正0误，故不能宣称绝对从无到有。旧V1350头零正确，直接读法的局部候选保留，不晋升。首轮16次前向和score trace已完成，但聚合JSON遇NumPy int64序列化错误；直接保存的完整trace重建聚合，无二次模型推理；源码修复显式int转型。5个focused tests均普通/O/OO通过。
 
Host同20秒CAL前缀，12 query双读法，四臂每个三次有效重复，单Torch线程。feature+encoder+score CPU/墙钟 ms每音频秒 frozen40.37/16.63，scratch40.78/17.43，warm_dense45.51/21.63，warm_pair45.11/20.29；process peak RSS 294504 KiB 含Python/Torch，不代表MCU RAM；同时teacher运行，墙钟可受干扰，不推断SSC305。无C11/ARM资源验收。

## 独立冻结强观察器
官方Parakeet TDT0.6B v2 INT8 CC-BY4.0，revision c71fb9dd741f3f98f5149db796c59affd29341f3；四资产逐字节hash、sherpa-onnx 1.13.8；非端侧模型、公开预训练观察器，仅诊断不入训。384完整句+180 nominal body±80ms裁片+180同长度前载句物理sham实际744次free decode，无提示/热词。carrier0 192逻辑样本中180具同长度前区几何（12缺口保持整句分母），裁片可含相邻音素、sham非等能量，不宣称局部因果真值。
 
| 根/条件 | intact strict expected-only /96 | 双角色/48 | body crop /实际 | prior sham |
|---|---:|---:|---:|---:|
| Piper clean | 78 | 32 | 22/42 | 0/42 |
| Piper 5dB | 34 | 12 | 2/42 | 0/42 |
| Kitten clean | 81 | 37 | 33/48 | 0/48 |
| Kitten 5dB | 8 | 1 | 2/48 | 0/48 |
 
完整句合计clean159/192、5dB42/192；完整词对69/96→13/96。裁片clean55/90、5dB4/90，前载句全0/180。强观察器也在5dB严重失效，Kitten尤甚，不能把全部失败归于小模型。TDT正确词首token偏离nominal起点中位Piper clean−33.47ms/5dB−12.15ms，Kitten clean−80ms/5dB−62.5ms；首token在原body±80ms内Piper75/78、34/34，Kitten40/81、5/8。最后token时间非词尾，双向encoder、80ms格、词拼写与生成器duration非独立音素边界真值。
 
即使TDT正确的条件组，小模型仍缺绝对声学证据：159 clean句(589位置) strict top frozen97/scratch149/warm_dense151/warm_pair159，151有body对比的绝对open代理1/5/7/9；42 noisy句(156位置)strict top24/20/33/29，41有body对比的绝对open代理0/0/1/1。强观察器正确率不足与轻量学生音素/开放失败同时存在，不能删CHECK或调低门槛。完整原PCM及模型绑定回执、实际前向结果、trace和失败JSON修复记录留存owner-private。
 
## 决策
直接端点归属读法可作为研究工具，scratch局部基线少量实际正确事件仍远不达标；warm_dense整体clean/noisy局部较好。停止同样的全局时移和仅阈值改造。下一阶段先按声源/实际噪声频段质量建立独立生成诊断（不丢弃失败例），在已稳定标记的合法普通词合成数据上试验显式连续时长/完整序列和开放背景联合监督；新独立声源及流式板复验后方可进入双词真实验收阶段。用户要求的真实产品验收继续暂缓，无SSC305。
 
复现：从V1352/V1350/V1351及V1347/V1345归档恢复确切PCM/模型与代码；下载上述固定公开观察器资产并按asset-receipt核hash，安装固定sherpa-onnx。执行evidence.py、observer.py、aggregate.py、stream.py、bench.py；test_evidence.py、test_stream.py普通/O/OO。recover_stream.py仅用于既存完成trace恢复，不重训或重跑推理。
