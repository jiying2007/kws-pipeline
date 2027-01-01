# V1352 广覆盖因果局部音素编码器真实训练
Base staging a0dfe630ad1eee4b21ab515cd4f9a5e2dc5001f2，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。V1351已证冻结query-head时序问题存在但绝对开放身份弱是主因，故此次实际训练音频encoder，不训练新query-head、不调门。纯合成非商业，目标及真人音频不入训，不做产品验收。
 
## 原始PCM与标签闭环
V1350 513 admitted pair/1026 orig，之前原始生成未保留每phone duration；为恢复标签仅重新执行已准入同ID图，不重做无关评分。Piper450实际rerender与原PCM逐样本一致、原clean/white5保持原SHA。Kitten576实际同ID rerender全部PCM不同但长度全相同，最大差4589 LSB、逐clip最大差中位999；原图1968e082...含1未设seed的RandomNormalLike，不能把新时标绑定旧波形。实际新训练Kitten原始576及其共享pair白噪/gain保存，只对新波形作局部监督；不声称差异唯一由此随机节点造成。训练两根各39查询音素，1026真实orig/2052实际views，无rail。已知的原生phone标配与外部物理padding标签，空白、重音和未配准内部不强制归为OTHER；固定10ms release grid、40ms标签滞后、20ms重叠软标签（至少半覆盖）。所有39 phone及显式外部padding类有实际标签，2052 feature输入216232有效帧、11124 critical mask帧，类别质量与实际调度记录绑定SHA。
 
预先冻结新 CHECK 24普通最小词对，词首/中/末各8，全部39 phone且critical类别亦39；V1350和V1348词/去stress路径无重叠，既往body词排除；CMUDict及wordfreq版本与V1350相同，不将拼写或字典当语音真值。Piper新654声线、Kitten已训练外Eleanor声线，两个新载句（say...clearly, repeat...please），两根各96原始共192、clean/5dB共享噪声共384视图；Piper48 pair有38双方原生配准，160/192 view可用；Kitten全48/192。32个Piper未配准视图仍在完整词/critical总分母内，不删除。无rail。标记时标尚非人工听感真值，无独立强观察器本轮。
 
## 训练
固定V1345原生宽64因果encoder输入统计、23400参数结构，frozen baseline比对，三实际训练臂 scratch dense、warm dense、warm dense+局部最小对pair对比。每臂同768更新×8真实对×2 roles，12288训练examples；三臂2304真实更新、18432 pair实例、36864实际训练样本、每臂1295941有效帧、12288局部critical项（只warm_pair加0.5权重，另两臂诊断计算不入loss）。同源每步4对、clean/white5配对，固定schedule及类别权重由TRAIN质量计算，所有新CHECK完全隔离。局部目标仅该角色原生critical phone时间区内的期望/foil log平均后验对比，不能当真实人耳音素。

## 新CHECK实际音频推理
四个模型共1536实际forward。严格原生区内全部body位置1392、可配准1252（未配准位置计失败）；每条件696位置、每条件96配对（两根各48）。以下均是合成native标记代理，非真实人耳正确率。

| 模型 | clean/5dB局部phone top（各696） | critical双正确相对 clean/5dB（各96对） | critical双正确绝对 clean/5dB | 完整词逐phone全top/384 | 严格词体有序path双正确/192 | 词体open代理双正确/192 |
|---|---:|---:|---:|---:|---:|---:|
| frozen | 109/75 | 45/37 | 9/4 | 0 | 84 | 0 |
| scratch_dense | 173/93 | 63/36 | 15/5 | 5 | 99 | 1 |
| warm_dense | 179/107 | 60/38 | 15/4 | 6 | 95 | 2 |
| warm_pair | 188/106 | 64/41 | 18/5 | 5 | 94 | 2 |

局部绝对为两role各期望mean≥.2且超过本foil；整词path为固定同词体span上的全序列严格递增归一化logmeanexp对照，open代理同时要求期望>foil、几何mean≥.2且另一个等长无关词<.2；不是全流事件门。Warm_pair严格局部总184→294/1392，critical两角色82→105/192、绝对13→23，clean主要增益；5dB双绝对仅4→5。Warm_dense局部286/1392且整词全top6/384，scratch相对path99/192略高；绝对词体代理仅2/192（所有模型最多），未达开放要求。扩大±80ms诊断使绝对完整phone top仍弱（frozen65、scratch147、warm dense167、warm pair166/1392），不能把更宽标记当真实边界。Warm_pair的三头同预算最后32 CE/pair诊断.868/.202，warm_dense .812/.428，scratch1.033/.598；局部对比变好不等于全词识别。保留warm_pair和warm_dense为局部研究候选，未晋升KWS/产品。
 
3 focused tests普通/-O/-OO；实际schedule/feature及模型SHA核验普通/-O/-OO全部通过，32真实改未来相同prefix fixtures hidden/logit差0。Host Torch同19.754秒样本三次process CPU/墙钟中位 frozen11.06/1.95、scratch16.67/2.70、warm dense12.22/2.10、warm pair13.43/2.30ms每音频秒；同23400参数，native并发未控，不作为ARM或真实CPU收益结论。三层次模型SHA scratch d8146299af9afd0451c348456139d5e8130d96656a3992430ad0481ab59d89fa；warm dense8651586e76733330b34250de4196259e17ef0155a6e2a4a84549f31d0cae8cb7；warm pair a06324598fb71123db3e947d8dfaf6b3a2e7966ffae340c37938f77f365c1606。CHECK回执5f70ea0bfb6687502b7b62f94bd763060e66ec3d80c20c7511c12e6ce9b0168d。
 
下一步：以本阶段真实局部增益为新的研究encoder基线，但完整词/绝对开放仍不足，不能仅凭局部top进入部署。优先实际独立强声学/词级观察器、标记误差和声源差异审计，随后完整路径与终端拥有的开放模型训练和独立全流验证；不降V3。复现恢复V1350及原TTS资产，select_check.py、align.py piper/kitten（Kitten新随机波形只可用留存原始复现完全一致训练，不能要求重渲染字节相同）、prepare.py、train_local.py、evaluate_local.py、random_audit.py、verify_training.py、prefix_test.py、host_bench.py、test_labels.py。全部实际原始/混合PCM及标记/权重留存owner-private。
