# V1370 实际发布候选的单音素证据分解及两段候选头实训

Base staging d4bf2b920c4cf3aa4ca033da5aaf9e9e44504d2c，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。冻结V1362 trunk SHA 8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b。普通词纯合成、研发用途、未使用目标/真人训练。沿用V1367 head-fit内held及已暴露V1366 CHECK（trunk历史TRAIN已见），非独立产品验收。

## 1. 固定实际发布跨度的单槽错位
V1369 uniform固定5帧发布1个跨度、相位0/2，共836实际波形前向、4,704,400 query-window cells，与原uniform预算、最佳近窗/分数完全相符。单音素foil真减foil整词logp差=关键槽同帧差均值/槽数U，数值误差3.10e-7。在实际best-near span（IoU>=.5且名义末端±80ms）上，原等宽bin、与native support交集、span内native支持、等长native中心（限制在span内）、完整support、同长偏移/镜像控制。真值时序仅诊断，运行期不知。全部near windows与最优near分开，覆盖不足保留计数。

| 5 dB exposed 根/相位 | 近窗 /总 | 原bin胜 | 等长native中心胜 | 原生支持胜 | 原bin /中心双角色 |
|---|---:|---:|---:|---:|---:|
| Piper 0 |86/92|62|73|75|19/40 → 28/40|
| Piper 2 |82/92|55|65|70|16/37 → 23/37|
| Kitten 0 |94/96|70|72|75|25/47 → 27/47|
| Kitten 2 |95/96|73|74|76|26/47 → 28/47|

原bin与native无交集29/28、33/30；native support完全外于候选7/6、11/12；完整在候选内68/71、64/73。中心救回/损失 Piper11/0、11/1，Kitten4/2、3/2。共同左右偏移合法样本，中心/左/右 Piper36/26/34 of39、36/28/32 of46，Kitten31/32/28 of36、28/28/28 of35。镜像共同样本少且Kitten无一致优势。Piper部分错位，Kitten已知中心几乎无额外收益，因此不训练复杂内部分割。参考[Kintzley等局部事件证据](https://www.isca-archive.org/interspeech_2011/kintzley11_interspeech.pdf)作为聚合相关研究而非本模型证据。

## 2. 真实发布候选身份与绝对拒绝两阶段学习
固定V1369 uniform（相位0/2），实际1832历史head-fit TRAIN，836 eval。在可执行候选而非已知裁剪选择best或随机near；5546正near、5546同窗真实foil、5546同窗全字典hard absent（nominal full lexical path不含）、5546全发布峰absent、5546 target清晰载区off（与body≥80ms且载区未含查询）；112个相位无near不制造阳性。另训练数字背景3×12秒（silence/white RMS .03/.10），246普通TRAIN路径各条件共738负项。28,468候选、11,092同窗配对。共享145参数7→16→1局部身份，初始残差0，softplus margin；七维平均logp、相对最佳非查询音素、相对blank、中央/左/右半槽、blank。256×128配对更新。独立161参数8→16→1拒绝，固定identity后，实际发布正/负及背景，256×144；共512更新，69632 draws（identity每draw两候选）。权重 identity SHA 3baf6a98f8a119b64227e9e4d52a2c970bff050bddd4399ae466f38117437ccd，rejection SHA c0a48c727987e322c42b1f40390e3dd8571c5c16de7d5c540282ccee3c8bad01。schedule SHA 0f1d0ac5e237f3326f6a3ac0095a2efdf565a41d8ddded22edce89b9caa0bd50，receipt SHA 762b52c55e5fc5858eecfa7e1e76535e84bb58fb6fe57138689e30d2671439a9。训练2668真实前向+3数字；权重及schedule已保存，首次eval float32 vs float64超过2e-6，修正1e-5仅重跑836评估前向、最大误差3.020e-6，uniform baseline聚合与V1369一致；未重训。末loss未在首eval断点前落盘，不补造，修复代码在eval前写fit-summary。560,016 released query cells每臂（含匹配无关语句）。

| 5 dB exposed | baseline 联合胜 | identity 残差 | rejection 排序 | baseline/rejection 同query无关AUC |
|---|---:|---:|---:|---:|
| Piper phase0/92 |23|0|18|.778/.653|
| Piper phase2/92 |22|0|18|.799/.599|
| Kitten phase0/96 |25|0|16|.702/.587|
| Kitten phase2/96 |28|0|18|.766/.628|

身份残差下全部188×2 noisy的真query最大值不在near，wrong query≥0全数；同窗排序目标无法约束off/background分布，并非证明所有identity必然失败。rejection零logit下Piper phase0/2 near77/73、wrong92/91、off91/89、matched unrelated91/91；Kitten92/89、wrong96/96、off95/94、unrelated95/95，完全不满足。baseline logp≤0不是二分类logit，不比较0阈值。inner-held也下降，identity joint全0、rejection31/28 Piper,32/35 Kitten，对照43/43、52/54。无阈值调优。

独立4×12s数字背景（新种子silence/.02/.08/.12 RMS），24不入训CHECK普通路径，两个相位5696/5692 cells每条件，固定rejection 0分下全部0；真实其他语句仍大量假阳性。数字背景不等自然FAR。6 focused tests（槽差恒等、镜像/无交集/外部、candidate baseline parity/前缀因果）通过。没有C11/ARM/SSC305。

## 决策与复现
淘汰这两个新增头，不晋升。单独同跨度排序会出现共同加分/分布外极值，不把因果对齐当万能修复。下一步在固定发布候选上分解相对修正与共同偏置，审查V1366保blank归一方案，候选分数必须有约束的分布/量纲；训练实际开放语音同窗与跨窗联合竞争，而非无界rank再追补gate。新载句/位置/根及词独立连续流，失败及时停。V3不变，实际双目标模型尚未落地。

恢复V1369/V1367/V1366/V1364/V1362归档及原目录，运行 PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1 python -m unittest -v test_slot test_candidate；python run.py；python train_candidate.py；python background.py；已存在权重且eval中断，python resume_candidate.py，不重训。公开仅源码、聚合及复现，逐行/权重/日志私有归档。
