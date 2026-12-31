# V1327：HH/TH 跨词族上下文与直接中层特征融合

基线公共 staging e16da2472d887065a61531daa32755b03591392e，权重初始化 V1326 expanded_mixed 40类头。本轮不撤销完整39音素地图，不恢复已否决的帧级跨层KL；将新词族多上下文与直接H6+H12特征输入作2×2真实对照。参考 [Context-dependent acoustic modeling](https://www-i6.informatik.rwth-aachen.de/publications/download/1160/RaissiTinaBeckEugenSchl%EF%BF%BDterRalfNeyHermann--Context-DependentAcousticModelingwithoutExplicitPhoneClustering--2020.pdf)、[Phoneme-Level Contrastive Learning](https://arxiv.org/abs/2412.20805)、[No Word Left Behind / partial overlap](https://arxiv.org/abs/2602.08930)；本轮不声称实现这些论文完整算法或性能。

## 固定设计

- 新训练 HH 4个词族/TH 6个词族/其他支撑10个词族，总160原音（各词两载句×两根×双角色）。旧 broad replay 36对和旧base 48对共享，每次1 base对+1 broad对+1 HH对+1 TH对+1其他对，20句/步；固定384步、所有候选同初始化/优化器/实际 HH、TH 计数。一类覆盖 vs 重复其旧 height/night、thin/fin 词族，匹配源/载句以及 clean/white条件，不匹配语句长度、噪声实现或其他音素分布：不能归因于唯一单因素。
- 四臂 repeat/ diverse / repeat_fusion / diverse_fusion。保持H12前向基线，直接融合冻结的H6特征，H6按同一历史冻结均值方差，附加768列零初值，新分支不做跨层教师KL；实际全行初始 logits parity核验，不宣称发射时标相同或端侧可用。原始prior_mixed只作冻结对照。
- 新 held HH/TH 各三词对，48原音，两根两载句、训练不共享声线；同一训练/历史根曾暴露，不是独立未知模型。完整独立词路径不在检查过的V1320–1326任何句序列或本轮TRAIN。多上下文的内部三元组从0/8→4/8（HH），0/8→6/8（TH）；边界从5/30→14/30、4/34→17/34。目标是完整词及角色对，不能把局部音素增益当成功。HH通常不在词尾，避免构造不自然的尾音。
- 实际 held clean/white/独立AM-highpass各24×2组，合成白噪声与高通按成对联合5dB，模型只见白噪声训练，旧base仍历史着色噪声；不滤掉难/异读行。Piper严格名义 body 匹配HH16/16、TH18/24、other26/40、held HH/TH各8/12；偏差为ER/rhotic及弱元音变体，不等同语音错误；Kitten held12对皆单音素差异且不同native ID，非独立音素真值。
- 独立Parakeet自由转写与位置仅资格诊断；不作为主模型训练标签或阈值。旧任务TRAIN、transfer、V1324 held、V1326 broad TRAIN均仅作曝光回归，不使用V1326 held来选本轮权重；因融合需要新H6，本轮只重提V1326旧broad TRAIN原样本，不重提全部旧held。
- 统一40标签ID，完全词、foil、缺席查询与目标音素 aligned correctness；独立记录目标音素在缺席角色中的出现，不允许显著升高误判掩盖正例收益。本阶段无连续FAR、流式真实回调或产品/SSC305验收，所有任务特定训练纯合成；W2V公开预训练自身并非纯合成。

复现：恢复V1320/V1322/V1324/V1326缓存/模型，v1325_vocab_migration和factor_kd helper，以及v1326_broad_phone/train.py中的完全序列对齐工具。将源码放同级v1327_context_diversity；design.py，render.py piper/kitten，prepare.py，frontend_audit.py，noise_audit.py，extract.py，tdt.py，train.py，summarize.py。使用原固定模型SHA和逐条PCM/feature receipt；test_context.py普通/-O/-OO。历史缓存及结果不修改，公共聚合只含指标和模型SHA。

独立 TDT 144 次实际自由推理：HH clean/white/AM定位18/6/7（各24），TH19/4/8；完整对HH7/2/2、TH8/0/2，各12。无评价过滤。Piper nominal目标 h/θ 符号实际出现：TRAIN HH8/8、TH12/12，held各6/6；对应foil均0；其他rhotic变体照常保留。这里仍是生成器符号合同，不是人工声学真值。

实际联合5dB不等于辅音带内5dB：held HH white/AM high 的body 2–4k与4–8k中位SNR分别约(-16.3,-24.6)/(-15.4,-27.4)dB，TH约(-18.4,-21.8)/(-17.6,-23.6)dB。未削减噪声或过滤评价。这是极端高频遮蔽的研究压力板，不能直接当作产品现场V3统计或用作任意降低V3门禁的理由。

## 实际结果及裁决

609 W2V前向（464新PCM、144旧broad重提H6及1次训练掩码反证），144 TDT；4×384=1536训练更新，5×960=4800真实读出，720次同词表CTC三分布复算（1440条路径递推）。真实旧基线后验逐条SHA一致；实际融合初始全960行 logits 最大差0.0。训练每臂 HH/TH标签868/872完全一致、7680句次；repeat336、diverse656不重复训练条件。H12头30,760参数、直接融合61,480参数（不含W2V）。2 focused tests普通/-O/-OO。

|臂|新完整词 clean/48|white/48|AM high/48|clean完整对/24|旧词迁移5dB/48|
|---|---:|---:|---:|---:|---:|
|冻结prior_mixed|5|0|0|0|9|
|repeat|9|1|1|2|6|
|diverse|22|2|2|8|9|
|repeat fusion|14|0|1|4|19|
|diverse fusion|32|1|8|13|13|

多上下文收益在两根 held 上成立，diverse fusion HH clean15/24（Piper7、Kitten8），TH17/24（Piper8、Kitten9），目标角色音素正确HH12/12、TH11/12；clean目标缺席角色HH/TH误发0，完整词foil/缺席query 0。白噪声HH0/24、TH1/24；AM high各4/24。全部臂噪声完整对仍0/24，diverse fusion AM high有1次名义缺席query/foil。融合 repeat旧TRAIN噪声80/96、diverse fusion77/96（冻结43/96）；repeat融合旧迁移19/48优于diverse融合13/48，保留旧能力与新上下文存在实际取舍。
绝对整句：diverse fusion clean HH/TH严格支持（唯一词 & ref质量≥.1 & conditional≥.9）8/9各24；AM high2/1；white0/0。不能把相对判别23/24等解释成绝对事件置信度。实际完整路径质量中位白噪声HH6.34e-12、TH1.55e-10。新词干净泛化首次获得可重复机制改善，强高频遮蔽尚未解决。原始融合不是实时模型；普通词指标不是V3验收。

裁决：保留diverse fusion为**研究比较基线**（词汇多样性及中层直接特征融合能协同改善清洁外推，并改善部分旧词噪声）；repeat fusion作为旧词保留机制对照。四训练权重均不晋升为正式唤醒词模型。下一代不再简单增大同一板白噪声训练；以新独立词族、频带SNR匹配的成对噪声与同样本频带介入验证高频信息缺失/下游识别限制，并继续更强声学表征。在独立完整词/开放拒绝达到可用水平后，才推进真实因果模型和V3事件门。既有验收阈值不变。

聚合SHA 7c839689902f1bd42c536c98f3533438ee71b061fffc242772f1a5e378c74a60；同词表整句质量复算SHA 7727696c05d1b750ae951a62bea52a24fc9e8362632d81f6edb4dafadef0dce1；协议SHA c7a671552bd17321676d6debcca04049ecae6c53e1971aa6a657986042302bee；采样SHA 4e3868f3d26b71807ce64e04646f42fc561be34136180d2790b2f9d0143b7572。
