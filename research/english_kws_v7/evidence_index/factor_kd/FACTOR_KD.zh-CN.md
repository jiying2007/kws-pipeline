# V1325：同物理网格 clean→noise 双因子蒸馏

## 研究设计及来源

基线公共 staging 35d3c6f1728b5bdd0cc2bb86d9bba080bcecda19，模型初始 V1324 固定 hidden12-full，六臂同初始化、同样本、同标签、同批次、同 AdamW 步数。此前 V1324 的三分布和同源层比较证实整句相对优势不是绝对质量，层6旧 TRAIN 强但新声源绝对质量很低。参考 [Factorized and progressive KD for CTC ASR](https://doi.org/10.1016/j.specom.2024.103071)、[Parallel clean/noisy teacher-student ASR](https://www.fit.vut.cz/research/group/speech/public/publi/2019/mosner_icassp2019_0006475.pdf)、[CTC alignment self-KD](https://arxiv.org/abs/2406.07909)。本实验实现的是明确的概率链式分解，不宣称复现论文数值。

- P(blank), P(nonblank) 的 Bernoulli KL；
- 非 blank 条件分布 KL，按教师非 blank 概率加权；两部分和为完整 KL。
- clean 教师仅由旧 TRAIN 固定支持门挑选（完整词唯一、无 foil、整句参考质量≥.1、参考/两条候选之和≥.9），弱支持仍接受真实 CTC 标注。两噪声同物理索引旧着色与新 white，弱行不剔除。
- label；retain12 (old same-condition clean/noisy KL)；mass / identity / joint（各加同一 retain12）；joint6（仅替换旧保留教师层6，同一 clean→noise 教师）。
- 新白噪声160条由已存档 TRAIN 的精确 clean PCM 合成，共用一对噪声，原参考 PCM 未变。新 held 四个普通词32新原音，四声线两载句、三条件96条。小型普通词闭集研究，不是唤醒词或独立未知合成器；声线与任务训练分离但部分在以往评估出现。
- 32 held clean 白噪声和独立 AM 高通均按成对联合5dB RMS，white 4–8k噪声占约50%，AM 高通约81%；无饱和。物理样本/网格一致不代表 CTC 发射时标对齐。W2V 全句双向，且其公开预训练自身并非纯合成；本轮任务特定读出训练只使用合成素材。非实时性或端侧资源验收。
- 新词整路径未出现在检查过的历史 V1320–1324 及当前训练句（含跨词边界）。Piper16/16 nominal体音素相符，Kitten 8/8 每对恰一ID变化；仍非人工语音真值。独立 Parakeet TDT 96次实际自由解码，严格拼写/定位 clean23/32、white7/32、AM highpass13/32；单列有限的标准同音拼写等价（vane/vain/vein、rude/rood）29/8/15，完整对13/1/6（各16）。并未用它过滤或调整评价板。

复现：在授权私有目录恢复 V1320/V1321/V1322/V1324 输入和上一补充 sequence_mass_bins.py，恢复已验证原始模型与 feature receipt。将本目录源码放在同级 v1325_factor_kd，按原归档环境执行 design.py，render.py piper/kitten，prepare.py，frontend_audit.py，noise_audit.py，extract.py，tdt.py，tdt_homophone.py，train.py，summarize.py。Piper/Kitten 权利及固定 revision 见此前研究；TDT 和 W2V 评估固定原始 checkpoint 与 SHA。train.py 固定协议，逐条特征/教师缓存 SHA 核对。test_factor_loss.py 普通/-O/-OO。公共聚合唯一不含逐条语音及权重。

## 真实结果及淘汰

新256 PCM（160 TRAIN white + 96 fresh CHECK），257 W2V 前向（含一次训练掩码不影响输出的奇偶校验），96 TDT 前向，6×256=1536更新，八个实际权重读出(两冻结+六训练)×800=6400。固定 gate base90/96、onset27/32、full13/32；四因子臂各3226合格噪声行次，使用相同采样。冻结两头旧证据逐项 unique/foil/relative/exact 一致。5项 focused tests 普通/-O/-OO 均通过。

|臂|新词 clean/32|white/32|AM高通/32|旧迁移5dB/48|旧TRAIN5dB/96|
|---|---:|---:|---:|---:|---:|
|frozen12|9|0|0|12|61|
|prior full|13|0|2|7|42|
|label|13|1|2|8|49|
|retain12|14|0|1|10|52|
|mass|12|0|1|9|49|
|identity|13|0|1|9|54|
|joint|12|0|1|9|54|
|joint6|7|0|0|6|24|

完全双角色对：clean 最高4/16，各 noisy 条件 **0/16 全部臂**；新词 strict support noisy 全部0/32。旧词独立已曝光迁移均未恢复冻结12。label 旧 held clean23/32、5dB2/32，虽较原 full14/1 有改善，但 fresh noise 不通过。identity/joint 的本板名义缺席词发生为0，不能替代事件 FAR。joint6 尽管旧层6教师在自己训练内的质量高，跨层逐帧保留损失明显冲突；旧5dB/white 仅24/9，迁移 clean/noisy23/6，淘汰。不能据此排除所有跨层蒸馏方法。

精确因子回读（2560次缓存读出，320对 clean→noise 行×8）：base 5dB 合格帧 retain12 mass/identity 0.8251/0.4832，mass 0.3382/0.4567，identity 0.7910/0.2817，joint 0.3351/0.2821。full-tail white retain12 0.7947/0.4761→joint 0.3602/0.3387。**训练目标确实下降，但新词绝对识别未提高**，不再将同批帧级 KL、相对胜负或增大权重作为晋升依据。

决定：六臂均不晋升。下一代先解决词汇/音素覆盖及跨声源绝对身份，现有仅26类别（含blank）封闭音素头缺少大量普通音素，不能作为开放语音可复用辨别器；广谱、交叉词汇与独立生成器的训练/验证优于同一窄词板继续优化线性 KL。保留显式应答/开放拒绝的 CTC 事件与 V3 合同，只有新独立板达标才值得进一步蒸馏轻量因果学生。产品/双目标/SSC305验收未执行，双唤醒词不删除。

代码及公开聚合 aggregate.json / factor-audit-aggregate.json；协议 SHA d636570972b641a4fad2d0d649ad8f1c2398ed100d0285923cf3cedc5c2e3e6f，采样序列 SHA 03673867618326c0f0b3cfad14d138b2670269f3420ef3bece24d97bd39661e1。主聚合 SHA 2e62758f807286e7896af3df19bc93afad1af241c8e3b12d643c1a31d552aa39；因子复核 SHA 71562ccdc1a0bc558a6f02282287ea0ae127cc4592ff15c4dac20d62615f6933。
