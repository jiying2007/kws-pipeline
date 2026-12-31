# V1323：等预算互补音素上下文及词尾训练

基线 staging 2ea2fbad19c54512cc7c21e8de2fde299ad30e1e；Main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。科研非商业、任务特定拟合仅合成；Wav2Vec2-base-960h 原始预训练另有历史数据，不称为纯合成预训练。

## 冻结对照

核心新增128原音：A/B 各32训练、同一持出板64；补充词尾训练32原音，每臂16。合计160原音、320条件，Piper/Kitten各半；全部80个Piper body符号与名义音素映射相符，40个Kitten配对仅一个ID变化，非人工发音真值。新held路径与检查的V1320/1321/1322及此次训练完全不同，声线与训练隔离（共享两个生成根，部分声线过去CHECK已暴露）。两个载句前音分别EY/Z，固定持出音频不变。A/B每臂分别一个VB和一个RM词族，都是4+3音素；补充尾部每臂1个3音素词族。A支持vest/best、rush/mush；B支持vote/boat、reed/mead。Aplus/Bplus在相同训练预算内用尾部配对替换一半词首训练采样；各覆盖对应两个held族的中心词首三音素，只有rush/mush及vote/boat新增共享尾部二元组和右边界三元组。所有held内部完整三元组仍缺；不能认为单靠词首支持足够。组间词本身难度仍不同，四个held词族的小样本是设计层限制。

W2V hidden6/12冻结，两原有线性读出作为起点（19,994参数），固定V1322 TRAIN标准化，AdamW 0.0005，256更新，base-only 4原配对；A/B 2原+2新增词首配对；Aplus/Bplus 2原+1词首+1词尾配对；无持出数据拟合。共322 W2V前向（320不同条件+两次复查）、128强TDT、10款实际训练候选2,560更新、2款冻结基线、8,640读出评估。真实训练完成，非在线端侧模型。

## 完整body任意位置唯一出现（每条件64条）

| 层/臂 | clean | 5dB | clean完整配对/32 | 5dB完整配对/32 | 其他查询出现 clean/noisy |
|---|---:|---:|---:|---:|---:|---:|
| hidden6 frozen/base |0|0|0|0|0/0|
| hidden6 A |0|0|0|0|0/0|
| hidden6 B |0|0|0|0|4/0|
| hidden6 Aplus |3|1|0|0|1/1|
| hidden6 Bplus |17|2|8|0|4/1|
| hidden12 frozen/base |0|0|0|0|0/0|
| hidden12 A |8|10|1|4|1/0|
| hidden12 B |4|1|0|0|0/0|
| hidden12 Aplus |12|10|3|5|1/0|
| hidden12 Bplus |8|3|1|0|0/0|

关键反事实：hidden6 B和Bplus的vote/boat为0→16/16 clean、0→1/16 5dB，同一held PCM；Bplus的其他词族仍仅1个clean和1个noisy。hidden12 A/Aplus的rush/mush清洁5→10/16，5dB 10→10/16；B/Bplus的vote/boat清洁1→5/16、5dB1→3/16。新增尾部重放支持完整词恢复假设，但不是独立的理论因果识别（同预算替换语料，字词/音素/声学耦合、小家族数）。Aplus/Bplus对未支持族影响不一致，不能融合各最优条件为一个候选。在held八个查询上报告真实离线自由后验的其他词串出现，非连续FAR；即使相对正确率高也仍有错误。旧TRAIN回归：hidden6 frozen 96/96 clean及96/96 5dB，Bplus 91/96与83/96；hidden12 frozen 92/96、61/96，Aplus 84/96、45/96。旧CHECK依旧弱，任何臂均不晋升。

TDT独立自由解码名义定位 clean 41/64、5dB22/64；A族29/32、16/32，B族12/32、6/32。强教师原有字词难度不均，reed/mead精确拼写0/16（如read可能同音，meet则不同），不将拼写缺失视为已证实发音错误。

参考：[Synth4Kws](https://arxiv.org/abs/2407.16840)、[Training Keyword Spotters with Limited and Synthesized Speech Data](https://arxiv.org/abs/2002.01322)、[confusable speech synthesis](https://www.isca-archive.org/interspeech_2025/zhang25h_interspeech.pdf)、[causal temporal relation distillation](https://www.isca-archive.org/interspeech_2026/zhang26ia_interspeech.html)。本轮实际证据说明：扩大覆盖应从词首到词尾和边界，不是单纯扩大语料数量；后续需要覆盖完整内部路径的多个持出词族、分层声源/噪声、旧能力保持约束和真实因果事件。无产品验收、不改V3、不移除目标词、不向main合并。

复现：按私有 V1320/V1321/V1322 及固定外部资产的历史目录恢复基础输入、W2V特征缓存和原有头；新脚本按 curriculum、tail_support 两语义目录还原到相邻 v1323_curriculum、v1323_tail_support。各自 design/render(piper,kitten)/prepare/extract；运行 frontend_audit、train、summarize、tdt、prefix、三项单测。私有原始PCM、权重、后验、逐条结果与特征另存。申请原生 gpt-6.3-astra/high 审核环境拒绝，Dot直接执行，无ChatGPT/Codex任务，独立审核未完成。

## 物理前缀补验

同一已曝光held子集：两个有词尾支持的词族、两个生成根各1声线、两个角色×clean/5dB，共16条件。每条对名义终点−160、0、160、320、480ms的已接收PCM真正重跑W2V，80次教师前向、960次读出。全臂只读取当次prefix，未输入未来音频。全12臂在名义终点前无唯一完整body，但这个时间锚仍是生成器duration。hidden6-Bplus clean 4/8出现且事后稳定，2/4配对；5dB 1/8曾出现，0/8稳定。hidden12-Aplus clean4/8曾出现、3/8稳定、1/4完整配对；5dB2/8稳定、1/4完整。hidden12-Bplus 5dB一个非本词查询出现。这里的“稳定”是截至480ms所有后续采样释放仍有同一唯一body的事后诊断，单次最终释放也可能满足；不是在线判定器或严格连续稳定性。结果进一步否决当前候选的真实落地资格。
