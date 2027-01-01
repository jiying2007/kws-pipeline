# V1349 等预算完整句/拼接/混合研究训练

Base staging 4b9381ca932840a170f280ea703b9138076f4618，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。沿用V1348新纯合成普通词24族，训练仅96真实最小对/12词族；CAL/LOCKED各24对，词首/中元音/词末目标各一组，加相同类别非意图。完整句是独立主板；两板均不含训练词/训练PCM、Piper声线不同、Kitten两个板共用Eleanor训练外声。非真实目标，纯合成非商业研究。V1348已证独立TDT完整句42/48优于拼接32/48，故不使用拼接替代真实合成完整句，测量是否有互补收益，所有弱行留存。

冻结V1345 baseline 原生hidden，SHA e569ae4e6898454df84bbd558269dbbb58085ffdae04a0dd6b81dc7fbd5f3346；三相同7651参数头、统一TRAIN特征统计、固定384步、每步8配对（4每根）；intact、splice、mixed（1544拼接/1528完整）各3072对实例，总1152真实优化更新/9216 pair instances/36864 2×2分数、55296擦槽及非相关负问（每对6负问）。TRAIN 1152实际原生hidden replays，clean与5dB全句RMS白噪声成对向量和同gain；擦槽与对应拼接严格同噪声/gain，全部成对擦槽PCM/hidden完全一致；不同合成形态全句RMS不等于同有效语音SNR，机制对照而非产品声学指标。拼接共用更晚的−40dB 10ms活动末帧（能量非音素真值）；完整句共用更晚名义词末；同量擦槽负问与互易损失。未用CAL/LOCKED拟合头、未根据TDT筛数据。

| 臂 | CAL完整句双正确/48 | LOCKED完整句双正确/48 | LOCKED方向正确/48 | LOCKED绝对双正确/48 |
|---|---:|---:|---:|---:|
| intact | 10 | 9 | 25 | 0 |
| splice | 3 | 1 | 27 | 0 |
| mixed | 12 | 12 | 34 | 0 |

LOCKED Piper clean/5dB双正确 intact5/3，splice1/0，mixed5/3（各12）；Kitten intact1/0，splice0/0，mixed3/1。混合对方向与另一根微弱正向迁移，拼接独用明显劣化。然而三模型所有完整句连续CAL48和LOCKED48目标无正确回调，CAL预注册零误门均12，三臂每板0误0触发；CAL每臂179.74675s非意图89.793s，LOCKED每臂194.20925s非意图95.4865s，24真实暖流共1121.868s，288意图、6 query 40ms stride赢家仲裁；无自然FAR推断。事后CAL网格容许1/5/10/20错误下也均0正确，不能用门限挽救。完整句时标名义，尚非真实词末。18真实前缀改变未来验证max hidden/logit误差0。核对1152实际feature receipts、三384更新、SHA绑定、严格TRAIN身份与根平衡普通/-O/-OO全部PASS。相同部署参数头，仅host运行；不声称SSC305 CPU/RAM/延迟实测。

SHA intact 65320f30d524c109d9714b59c6b77864265492e11bbc3f21d73af758938f0f5a；splice 9067db0236896ae02996024c8a07b8b7c05082272afbf6c980ed28d148fc7725；mixed c4718784ec1c357ad952e398d1debb7e6fccabb9f8708375f2346c896e9f394c。结论三臂不晋升；混合可以作为日后大规模合成数据源之一，不再增加同小样本head损失或循环调门；优先跨词族、音素上下文与动态形态的规模独立变化，完整句保持主验证。保留V3和目标音频隔离。复现：恢复V1348私有输入和V1345冻结模型等前置，运行train_placement.py、verify_training.py、prefix_test.py、evaluate_placement.py CAL 后 LOCKED。
