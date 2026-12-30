# V1310：Kitten Pico第三合成源
基线 staging a4b9b3d0cb99dfb9db6e86fdfc692eab645d7826，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。官方 [KittenML/kitten-tts-2-pico](https://huggingface.co/KittenML/kitten-tts-2-pico) revision a5632deac7d92f6178db814d933eba746a97f2dc，Apache-2.0；[原生推理合同](https://github.com/KittenML/KittenTTS/blob/main/docs/kitten-tts-2-tiny.md)、[Misaki English phones](https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md)。严格校验官方 LFS SHA 和普通 Git blob；源码审阅固定 7dbd28f8d5183a2c1657675977813c91fb6d2c0c。未调用收费API。
 
沿用V1308 8词族×2载句×2角色，分区每两新Kitten声线，每个分区含一个男声和女声；64真实不同PCM/95.5秒，32对角色只改变一个V/B token，style索引相同。显式CMU到Misaki单元映射；直接ONNX原始音频，无SDK首尾剪切或淡化，600样本/时长单位，2/3重采样；64/64时长闭合。原生时长不是声学真值。两独立观察器128次真正推理，42/64局部合格，19/32完整双角色对，5/16→10/16族载句存在至少两根完整对，三根同时5/16。旧文本已曝光，不是新词族盲测。
 
固定旧特征归一化和零阈值，冻结旧模型、真实旧配对重训、三根完整配对采样。另增加事后旧根均衡控制，均为7009参数、每步24条、256步，各训练臂相同预算（768实际更新）；旧重训权重 SHA 完全一致。Kitten held clean 18/32→24/32，双方正确2→8/16，5dB47→50/96；旧根均衡控制18/32与47/96，提示真实新源的干净收益。但旧源10dB79→70/144、0dB74→66/144，故三根模型淘汰而合成器保留为研究源。不用于正式双唤醒或真机，不主张模型落地。噪声视图非独立语料，量化实际局部SNR聚合见JSON。从训练日志与候选权重可复现。
 
复现：锁定官方来源与SHA，原始证据保留render/observe/prepare/qualify/train/control/aggregate以及各阶段PCM、时长、后验、资格、特征和权重。公开native/marks及focused tests，测试普通/-O/-OO；分区及源权重均记录。下一步以该新合成器扩展真正新普通词族，在冻结未见文本、声音的板上验证，避免对旧板继续选参。
