# V1326：完整39音素（+blank）广谱词汇对照

基线 public staging 8b9eb3efab0abe7bdacf9926a6e004be0c2918b5，模型初始化 V1325 prior-full（V1324 full）。V1325 六个因子蒸馏候选均淘汰；上一补充在480真实旧TRAIN行上证明26→40同旧词 logits 完全一致，但新增类质量改变完整 CTC 概率分母，不能直接复用旧 .1 门禁。

## 对照设计

本轮切换完整音素库并扩充独立普通词；参考 [CTC-aligned Audio-Text Embedding](https://www.isca-archive.org/interspeech_2024/jin24d_interspeech.html)、[W-CTC+multimodal phoneme alignment](https://www.isca-archive.org/interspeech_2026/zhang26fa_interspeech.html) 和 [phoneme-level contrastive open-vocabulary KWS](https://arxiv.org/abs/2412.20805)。本实验只验证其中声学编码前提，未复现这些系统或其性能。

- 新 TRAIN broad/shared 各9词对、18普通词、72原音，每词相同两载句、Piper/Kitten各一声线，平均整句11.333音素、body3.333音素。broad/shared 实际平均PCM 1.669/1.650s，body标记0.184/0.179s。broad加旧base覆盖全部39音素，shared加旧base仍25音素。训练旧base合成192行复用；每次抽2旧对+2新对，384相同步数，每次16有效句，旧 replay比例和优化器相同。四个线性训练臂 legacy26 shared / expanded40 shared / expanded40 broad / expanded40 mixed；训练开始前预登记第五臂 broad-residual（768→64→40 GELU残差，输出层零初始化保持初始 logits），相同 broad数据与步数，区分容量。扩展头旧 rows 完全复制，新 rows 固定零权重和bias -2；初始化 fixture prior26 / masked40 固定读出，真实训练不屏蔽新类。
- Novel held broad/shared 各4词对、32原音，另加两个相关词族后缀扩展对 kings/sings 与 maps/mats（各8原音）。四个新词对每组名义音素数和源数匹配；相关词族独立报告，不能充当全新词族。总224新原音，528实际条件（144 TRAIN原音×2 +80 held原音×3）。独立白噪声和调制高通噪声，成对共享真实混合、固定联合5dB，均无rail；新词语句训练未出现完整 held body path（包括跨词边界，检查V1320–1325已有设计）。20个held词路径来自80条新的物理原音，但共享两合成根和部分历史已曝光声线；当前任务 TRAIN 与 held声线分离，不是未知TTS根验收。
- 名义整体 train body 37/39，carrier补齐39/39；26→40迁移保持原始blank和ID，无未知→blank。每个合成根 broad 14新增音素名义均覆盖；Piper broad 34/36严格匹配，2个ER变体，shared32/36，4个/rattle,battle/美式flap；原有标签保留，不用生成器标记冒充真实音素。held Piper40/40严格相符；Kitten held各对 nominal单音素差异、不同 native IDs，训练 broad中6对双音素不同，不能视为纯最小对照。
- 业已冻结的旧迁移、V1324 held与V1325 held只作暴露回归，不用于选择。旧26头无法发出新增音素的词按真实不支持计算，query使用统一40类ID，不将缺项别名为blank。比较完整词、foil、缺席名义query、完整对和确定性编辑对齐的新增音素正确数；无阈值调参、无跨词表绝对CTC直接比较。
- TDT 独立自由解码240 held条件：新 broad clean/white/AM高通定位22/12/14（每32）；shared26/6/14（每32）；相关后缀 broad5/4/4、shared5/2/4（每8）；整体58/24/36（每80），没有过滤候选评价板。词拼写及定位只是离线代理，不是人工标注或流式回调。

复现：恢复原V1320/1322/1324/1325档案和 vocab_migration、factor_kd helper；本目录放在同级 v1326_broad_phone。design.py、render.py piper和kitten、prepare.py、frontend_audit.py、noise_audit.py、extract.py、tdt.py、train.py、summarize.py。固定模型权重SHA和feature receipt；prepare复用明确成对联合噪声函数，采用未见噪声seed。test_broad.py普通/-O/-OO，迁移/覆盖额外5项均实跑。全部模型双向 W2V 离线特征，仅任务特定输出头合成训练，其公开预训练并非纯合成。无正式双目标、live callback、连续FAR或SSC305验收。

## 实际训练结果

529 W2V 前向（含一次训练掩码反证）、240 TDT 前向、5×384=1920真实训练更新，7×976=6832真实读出。Masked40与prior26全部976条逐字段及后验哈希完全一致；历史旧板后验哈希与V1325一致。每个训练臂固定6144句次，broad/mixed/residual实际训练标签计数覆盖39/39，shared两臂25/39。26输出头19,994参数、40线性头30,760参数、残差82,576参数（不含共享离线W2V）；不是端侧模型性能。

|臂|新 broad clean/white/AM (各32)|新 shared clean/white/AM (各32)|新 broad新增音素正确 clean/white/AM (各36)|旧迁移5dB/48|
|---|---:|---:|---:|---:|
|prior26 / masked40|0/0/0|3/2/2|0/0/0|7|
|legacy shared|0/0/0|7/1/3|0/0/0|10|
|expanded shared|0/0/0|7/1/3|0/0/0|10|
|expanded broad|4/0/1|1/0/0|23/6/9|9|
|expanded mixed|4/0/1|7/1/3|25/4/11|9|
|expanded broad residual|4/0/1|2/0/0|18/2/9|10|

新增类别可学习：expanded broad 新 TRAIN clean/white 新增音素96/33（各100），mixed83/18，residual97/41。新独立clean broad中 mixed25/36（K12/12、OY8/8，TH0/4、HH1/4），broad23/36但TH0/4、HH0/4。残差实际训练完整词62/72 clean、15/72 white（broad线性45/7），旧base 5dB52/96（broad45/96）；却没有提高新完整词结果，新音素正确甚至下降。broad的相关扩展 clean3/8→residual4/8，两种噪声均0/8。**真实学习新音素，但噪声新词完全双角色对全臂0**，不作模型晋升。旧迁移仍不达标；名义缺席查询与foil仅研究诊断。

研究裁决：保留完整39音素映射和 broad/mixed作为下一代证据，不保留这些权重为正式候选。单纯扩大输出维度不产生新能力，需真实广谱训练；单纯增加残差容量只拟合训练。下一代扩充**每音素多个词族、词内位置和独立上下文**（当前 novel broad/shared内部三元组均0/9，related extension内部覆盖2/3和2/4）；重点HH/TH与高频噪声下完整词，增加独立TTS根或声源，建立预声明连续候选/拒绝门后才考虑轻量因果部署。不要再次仅扩大相同词的重复次数。

源码与聚合保留。协议 SHA 37cddda52273b3ead3f76a1f4a8b5bf3ac04a239d849cd94e621deee0afe92d1，schedule SHA 14cca3d9f3d495061749b220d5ceb1dcd0bd5b0f8b6169b3c2cb76cebfb21c87，聚合SHA 4e6d32eaeae6e3e1757f991087ce0d1837d4b7e39d36398423d7b08faa48492a。无真实人声/目标音频训练，无新产品验收；保留双唤醒词及V3未变。
