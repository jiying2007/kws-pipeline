# V1367 物理区间时序片段证据

**真实冻结特征和三臂实训完成，时序moment不晋升。已知音素区间的字词判别较强，但与自由流不是同一指标；下一步直接定位未知边界的损失，不能继续堆frame评分。**

真实冻结 V1362 dense192 trunk SHA 8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b；2292历史TRAIN+384已暴露CHECK，2676实际encoder forward，34536个支持片段×jitter per arm。153 词路径连通分量固定hash划分 246 head-fit/60 inner-held/24 exposed CHECK 路径，PCM 1832/460/384 无交叉。inner-held仅新头独立，冻结trunk曾见历史TRAIN；CHECK未入新头拟合但已暴露。头 23,207 参数（不是总端侧模型），等宽zero/max/moment同初始 1a9854ae62bbfdb99ca67a2c3bd0978597fd10e587e52bb3251d328c17e00d2a，同schedule 329ebe00470db02e27fb183bb4a617f804c4c00b59206d4ca1c6aa91f330dfd1，192×128每臂共576次更新/73,728 draws，15,451 unique采样行，各步4根/条件组32；CE末24 zero 1.5312, max 1.5190, moment 1.5191；候选 SHA zero d5e574bc727f99c78b105ff0131fccb1e7fd7c5e10fe253e593551af0ecc66ea, max ea341fd9e2600140ad9e673018c311437dee60f7c9a1c000056ed4ba17b4ee46, moment c562a07c3e9353e8cc1a4a435a7c5b083a0f64a059f73a4aef97f4329f629b13。

|白噪5dB固定区间双角色均正确|trunk|zero|max|moment|
|---|---:|---:|---:|---:|
|inner_held|piper|white5 0|43/55|42/55|43/55|44/55|
|inner_held|piper|white5 -1|43/55|42/55|41/55|41/55|
|inner_held|piper|white5 1|45/55|42/55|42/55|43/55|
|inner_held|kitten|white5 0|44/60|43/60|43/60|42/60|
|inner_held|kitten|white5 -1|46/60|43/60|46/60|45/60|
|inner_held|kitten|white5 1|43/60|44/60|42/60|44/60|
|exposed_check|piper|white5 0|33/44|35/44|36/44|36/44|
|exposed_check|piper|white5 -1|31/44|33/44|35/44|33/44|
|exposed_check|piper|white5 1|33/44|34/44|36/44|33/44|
|exposed_check|kitten|white5 0|30/48|33/48|33/48|33/48|
|exposed_check|kitten|white5 -1|33/48|34/48|34/48|32/48|
|exposed_check|kitten|white5 1|31/48|35/48|35/48|36/48|

白噪 reciprocal both（trunk/zero/max/moment），inner Piper exact43/42/43/44 of55，-1=43/42/41/41，+1=45/42/42/43；Kitten exact44/43/43/42 of60，-1=46/43/46/45，+1=43/44/42/44。exposed CHECK Piper exact33/35/36/36 of44，Kitten30/33/33/33 of48；moment无可靠双根优势。不确定性 bootstrap moment-max inner Piper +1.82pp CI[0,5.56]、Kitten −1.67pp CI[−8.33,3.33]；CHECK两根0pp，Piper CI±6.82，Kitten CI[0,0]（配对样本相同，非普遍精度）。全三jitter同角色均正 inner Piper97/89/91/92 of110，Kitten101/97/97/98 of120；exposed Piper77/78/81/78 of92，Kitten76/77/75/75 of96。

真实完整槽相同边界正/foil/absent诊断，inner noisy word_all_win Piper96/94/96/95 of110、Kitten101/96/96/97 of120；exposed Piper71/75/76/75 of92，Kitten69/71/73/73 of96。固定 query 在匹配实际其他普通语句上的 AUC inner Piper trunk .9991/moment .9966，Kitten .9927/.9905；exposed Piper .942/.949，Kitten .974/.984。非连续流 FAR；此任务已知关键区间并限定真实槽数，不能拿结果替代自由时长/词边界识别。不同长度/位置分层已保留。3×836真实数字 silence/white RMS .03/.10 几何复用，3296槽每条件，非自然 SNR。exposed white5 对 RMS .1，trunk正分胜89/92、96/96，moment87/92、92/96；头对 silence/噪声的相对间隔较trunk大幅收窄，无拒绝晋升。

特征内部反向不改变 mean/std/端点、仅改变 moment，直接公式验证max err1.19e-7；n>=4 inner noisy Piper85→86 of94、Kitten89→88 of104，各1翻转；exposed Piper47→47 of52、Kitten59→59 of70，0翻转。无显著方向特征机制。5 focused tests与独立cache/split/schedule/weight/pred验证通过；没有因为少量known-span改善投入C11或流式实现。

下一步：淘汰 signed-moment 作为新增时序特征；不再在已知胞内增加池化复杂度。重要发现是同一冻结 trunk 在native support oracle段有强相对身份与真实非目标分离，而V1366自由连续事件仍极差。下一步固定同一查询/同一真实语音/同一总起止，分离内部边界oracle与可学/自由内部段的因果几何损失，并以同 query 同真实 unrelated speech 的全可行候选搜索比较（先审查V1355/57/58已失败同窗DP，不能重复只调门或换分数）。如需要改代际，训练独立低成本 boundary ownership/length proposal，对真正持续语流未知边界验证，若固定同窗无增益则不做C11。保持V3、纯合成、无目标/真人训练、无产品真机验收。

复现见 PROTOCOL.zh-CN.md。
