# V1365 短音素判别与全词序列
固定V1362 dense192 research checkpoint；V1364 573 TRAIN pair、2292 views、192步根内均衡schedule逐字绑定。三臂同初始参数、LR、样本与预算，均有dense CE+phone BCE；margin臂增加native主导帧(>=.65且中心在区间)的绝对段证据与同段关键foil margin，margin_event再增加真实全同长度词典max-min hard2负例和完成端点目标。候选时序采样在TRAIN以固定phase跨4个端点相位，不标负的未完成body；自身远前/远后条件排除名义词路径。保留2–18帧，禁止最短3硬拒绝。
新独立CHECK 12词对，192 origins/384 views，声线Piper667/668, KittenOtis/Eleanor，mention…once/repeat…clearly；全部native未合格保留；旧+新TRAIN无词路径/PCM/声线交叉。固定logit门-1,0,.5,1,1.5,2，不调整分数。按实际连续流one-to-one名义窗口回调，无自然FAR推论。
参考：[MPA-KWS](https://www.isca-archive.org/interspeech_2026/zhang26fa_interspeech.html)，[PhonMatchNet](https://www.isca-archive.org/interspeech_2023/lee23d_interspeech.html)，[Discriminative KWS](https://www.isca-archive.org/nolisp_2007/keshet07_nolisp.html)。实现为本地实验，不是论文复现。
