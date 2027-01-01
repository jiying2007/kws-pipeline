# V1347 实际配对2×2互易语义监督与开放拒绝
Base staging 6b49f001417a2d4a45d28c654ea21563ea2fe589，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。纯合成非商业，实际目标音频不训练，产品/SSC305未验收。参考 [Audio-text agreement](https://www.isca-archive.org/interspeech_2022/shin22_interspeech.html) 与 [ABX](https://zerospeech.com/tasks/task_1/metrics/)；本次不是标准ABX，直接成对两角色各两query评分。
- V1326/27历史真实合成缓存，严格同载句同源/等phone数一phone不同、双role映射可用。Piper94 eligible、Kitten86，固定随机选86/根，172实际最小pair、344原始，clean/white5/white10合计1032 TRAIN views。共享实际PCM padding、共同末端、噪声向量和gain；两根5声线（Piper613未出现在V1345 frozen TRAIN），总612 pair-condition逐一校验共同钟/增益/噪声、phone数与差异。新CAL和LOCKED各24实际最小pair/48原始、96条件，12新词族内容与既往body均不重叠，Piper631/633互异，Kitten Eleanor共用训练外声线；所有新body名义映射成立但非真值。每板4目标词族8query、2非意图词族，无同音严格拒绝。
- 冻结V1345 baseline/point原生hidden、geometry能量对照，同7651参数头、同512更新与4096 pair实例/臂，每对4真实2×2分数（16384），另16384 carrier早拒绝、8192其他query负例/臂。5臂2560实际更新、20480 pair instances、81920矩阵评分，另122880负例评分。基线和点蒸馏各对称BCE及额外行列互易+差分交互loss，geometry互易对照；差分对任意query列bias和audio行bias严格不变，与BCE绝对项结合而非改阈值。9测试普通/-O/-OO。
|头|TRAIN双角色正确/344|CAL双正确/48|LOCKED双正确/48|LOCKED同query偏好/48|
|---|---:|---:|---:|---:|
|baseline_bce|219|9|7|39|
|baseline_recip|294|12|11|33|
|point_bce|207|11|8|39|
|point_recip|271|7|5|40|
|geometry_recip|2|0|0|48|
TRAIN绝对双正且交叉负：89→193/344 baseline、47→121 point；同query偏好123→49、133→73。新LOCKED绝对双正确仅point_recip 1/48，其余0。方向metric与双正确区分；不能将TRAIN改善当新词泛化。 
- CAL/LOCKED真实独立内容板各4暖流167.82675/173.66325s（真正非意图56.5185/57.7685s），5头40流共1707.45s/640意图。V1346相同640ms/40ms/8query赢家仲裁、CAL仅固定零/一误网格，五头均12门且CAL、LOCKED 0/64正确0回调；事后CAL曲线10误baseline_recip1正，20误point_bce5正、point_recip2正，不能放宽V3或转用于LOCKED。非自然FA/h。 
- CAL实际paired body union擦除、等长前载句sham18 pair可用，6几何不足；90真实相同byte prefix/修改未来对照hidden/logit max0。Piper baseline_recip original交互中位.715→body .105/sham1.263；Kitten point_recip .271→body .644/sham .271（擦body反而增交互、双正确2→4/12），不支持稳定局部身份因果，能量不等。Geometry交互近0；不宣称等能量或phone真值。 
结论：互易objective在实际成对TRAIN确实减少query偏置，基线新词双正确7→11/48有限改善，point 8→5/48恶化，所有开放事件无召回；停止同样小词板追加loss。后续转向物理确定词体边界的独立合成/拼接训练、大规模多音素/声源覆盖，并使用真实完整句独立新板验证边界与声学迁移。不得将人工拼接当真实自然语音，保持原V3和目标隔离。C11/SSC305未执行。
复现：恢复V1345冻结模型、V1326/27原合成缓存、V1310/17 TTS、V1337 features；按 `PYTHONPATH=deps python v1347_reciprocal/data.py`、cache.py、train.py (baseline_bce baseline_recip point_bce point_recip geometry_recip)、evaluate.py CAL、paired_eval.py CAL、evaluate.py LOCKED、paired_eval.py LOCKED、train_audit.py、paired_control.py及3测试。公开源码/聚合，私有音频/hidden/模型/完整阈值曲线。
