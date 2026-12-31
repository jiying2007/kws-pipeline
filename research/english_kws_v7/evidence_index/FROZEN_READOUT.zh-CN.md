# V1322：冻结声学基础模型序列读出和跨词族验证

基线研究 staging 15d28ba2b72c81bef7bc35c53386141816daa163；完成时标补充 9e1e4d61ed49b0b0c5b6b8d300f07c5459a0f066。Main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6 不变。仅非商业、纯合成任务特定拟合；预训练模型原有训练数据不是本次合成研究数据。没有真实目标语音训练或产品验收。

## 机制

使用已登记 Apache-2.0 Wav2Vec2-base-960h checkpoint (22aad52d435eb6dbaf354bdad9b0da84ce7d6156)，全输入逐条提取 hidden 0/6/12；20ms grid 和400样本卷积支持与隔帧 logmel 相同，但 hidden0 已含位置卷积和全输入归一化，所有隐藏层均非因果。“20ms 网格”绝不是物理回调释放。公开模型 tensor 94,395,552 elements；只训练小读出 head，19,994参数（mel40 1,066，非等有效维度）。各臂零权重初始化，blank logit+2.5，512次 AdamW 更新，同采样和标签，TRAIN 独立每臂标准化，未调 CHECK 或新板。既有模型架构、特征及优化器差异说明限制，不能归因于某个单项。

416 core 条件（192 TRAIN、128已曝光新词 CHECK、96已曝光同词迁移）；另生成40新原始普通词PCM、80条件，2合成根各1声线未进本轮任务TRAIN。五组词族相对于这两份板为新，非全历史盲集。实际 W2V forwards 按两份 receipt：416+1、80+1 = 498 次（每板一条重复检查），另 TDT80。四读出2048次更新，四臂 ×496条 =1984条实际读出评估。新板 contrast triphone 24 covered/16 uncovered 每条件；覆盖为名义音素的跨词三元组，不是随机处理、词尾、声源和对比类别仍可能混杂。长词包含短词前缀；离线 substring 不能判定真实误唤醒，未建立共享原PCM前缀，未做因果延迟/40h独立FAR。

| 冻结层 | TRAIN clean/noise (各96) | CHECK clean/noise (各64) | 同词迁移 clean/noise (各48) | 新普通词 clean/noise (各40) |
|---|---:|---:|---:|---:|
| logmel线性 |0/0|0/0|0/0|0/0|
| hidden0 |77/62|0/0|29/3|0/0|
| hidden6 |96/96|0/0|48/32|0/3|
| hidden12 |92/61|0/0|44/12|10/1|

hidden6 跨声线+载句 clean四格均12/12，噪声11、6、8、7/12；历史 best blank_prior 为11、6、7、4 与5、3、4、2。其 CHECK 仍 0/128；hidden12 CHECK PER 较旧模型改善但不等于完整body，clean/noisy 编辑395/1056、563/1056（旧614、805）。CHECK 强 TDT 在同输入59/64、30/64位置代理，不能把数据失败解释成全部新词本身不可识别。新板 hidden12 10/24 clean covered、0/16 uncovered，5dB 1/24 与0/16，完整双角色3/20 clean、0/20 noise。hidden6新板5dB仅3/24 covered 且配对0。独立完整 TDT 新板 clean34/40定位，5dB10/40；完整配对14/20、1/20。文字可能存在同音拼写差异（非严苛音频排斥）；TDT定位仍名义生成器代理。新板 hidden12 longer 5/8 clean 同时含短前缀，说明词边界必须单独评价，不代表5个真实误触发。

## 科研判断

冻结预训练可显著改善同已见词的源/载句迁移，音素新组合仍是瓶颈。不能只增加容量、调整 blank、反复同模板训练或直接对齐全上下文 teacher 逐帧。转向覆盖驱动多词族合成及有界语境关系蒸馏；保持可计算的因果时标与词末歧义诊断。参考 [Wav2Vec2](https://arxiv.org/abs/2006.11477)、[分层表示分析](https://arxiv.org/abs/2107.04734)、[端侧SSL蒸馏](https://www.isca-archive.org/interspeech_2023/yang23y_interspeech.pdf)、[因果时序关系蒸馏](https://www.isca-archive.org/interspeech_2026/zhang26ia_interspeech.html)、[流式CTC音频文本对齐](https://www.isca-archive.org/interspeech_2024/jin24d_interspeech.html)。论文中的数据和结果不能替代本站工程验证。本轮不晋升任何模型；V3 不变。

复现：在有权限的工作环境恢复 V1320/V1321 音频、模型和元数据，按原归档目录 v1320_grounded、v1321_sequence、v1321_transfer_pilot、v1319_lexical/assets/w2v、v1317_new_roots/assets/piper、v1310_kitten/assets。公开脚本按 readout 和 new_board 两个语义目录还原为相邻 v1322_readout、v1322_new_board。先 design/render/prepare 新板，再 extract 两板，train/summarize core，evaluate/tdt 新板。torch/NumPy等沿用已登记 CPU 环境；所有输入和特征、权重哈希校验。私有缓存、原PCM、逐条结果和小读出权重另保留。两项 focused tests 普通/-O/-OO 全通过。申请的原生子智能体 gpt-6.3-astra/high 本轮启动失败，未用其他 ChatGPT/Codex 任务替代。因此独立代码审查未完成，不合并主线。
