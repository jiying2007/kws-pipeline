# V1359 实际误触尾部与采样覆盖、冻结校准控制
Base staging 9086d503252ba9c4aa5ba8d3abf61c7e3c2ac87f；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6；冻结 V1356 hard_compete 权重 1c448c96708575e7deb2e5c28194f3264ec72ae266f9928c731cd6d22086eb73，不新训练声学权重、不使用 CHECK、目标音频或真人训练。V1358 所称98%斜率饱和为真实 pooled statistic，不代表误触尾部梯度小。负 loss 导数 sigmoid(6(s−log(.12)))，低于.001 对应 exp(s)<.03795366；.20 callback 对应斜率至少 .955424。先验证错误窗的采样覆盖，而不是抬高容易负例权重。

## 实际连续流逐事件回读
复用 V1357 TRAIN DEV_A/B 各12词对，两根两条件8整流，379.93275s，96意图。按原顺序、原PCM SHA和原声学权重复现；全raw网格、raw bin、同窗 free-adjusted trace 完整 parity 0。固定 .1/.15/.2，逐回调保留 winner query、端点、raw-first duration、raw/free/score、负项斜率。回调错误按一对一及时匹配判定，早触发或重复属于事件错误但原词存在，不当声学负例；词串用去 stress 完整期望路径排除精确子串，不是人工发音真值。按 group、pair、role、query 去重，同一门下本次均无重复键。核对 V1358 lexical-receipt 和训练 schedule SHA；这是冻结模型的采样资格检查，不能重建历史动态权重每次实际梯度。

| cut | 误触回调 | 期望路径缺席且 bank 漏查 | 自身词时序不确定 | 缺席中对应音频条件曾进入训练 | 缺席误触 slope 中位数 |
|---|---:|---:|---:|---:|---:|
| .10 |16|10|6|3|.7782|
| .15 |8|5|3|2|.9256|
| .20 |6|3|3|1|.9916|

所有缺席误触的 query 均不在原静态每行 bank；原策略精确覆盖0。.10 的10个缺席错误集中在两个查询（9/1），.20 三个分成2/1，非全局泛化。最低 slope .4327/.8203/.9712，不能以 pooled 饱和解释这些漏查错误。自身时序错误在 .2 为1早、2重复，不能强行标为缺席负例。扩大到实际全 bank 后，不改权重，原连续相位在同合法物理 clip 内每 query 取最高条件窗，.1/.15/.2 精确复现8/10、3/5、3/3个错误窗；余为同 query 同 clip 更高分窗口替代。另做10个真正孤立 clip forward，对相同 query 最大窗，精确相同 timestamp+duration为1/10、0/5、1/3；包含 ±40ms 且同 duration 为8/10、3/5、3/3。局部相位与连续相位不同，不能把近似当 exact。新采样窗 slope 中位 .6893/.8983/.9916。仅证明补齐查询覆盖有实质可训练信号，不声称已修复模型；这些词已经暴露，不允许作为新独立验证。

## 冻结校准对照：真实粗门事件而非仅排序
同一组8条已验证真实 trace，针对每个物理 clip、query，正例端点名义完结到+160ms；期望整句中缺席的查询为负，窗口完整在 clip 内。每个 episode 取 raw 最大与 bg_phone 最大端点并去重，权重按 episode 平均，正负各等总权重，短3phone/长分层。DEV_A 48正/1104负 episodes，1472个窗口，DEV_B相同 episodes、1397窗；仅 A 拟合，B 为不同词但已暴露的TRAIN，不是新 CHECK。两种 L2 正权标量 logistic 拟合：scalar a(r+c)+d；separate ar+bc+d (a,b≥0, c=bg_phone−r≤0)。两者保留精确 upper=ar+d，逐窗口固定cut稀疏裁剪后8流×14门×2臂224次回调完全相同。分数非真实概率，阈值不得宣称部署。

标量 short a=b=.3408,d=2.4958，long .3441,d=2.6954；分离 short a=0,b=.4238,d=2.2998，long a=.4776,b=.3144,d=2.8011。短 query 的 raw 项被拟合归零，表明冻结小头并未保留绝对声学约束。固定 .5 标量 A10/229,B1/243；分离 A10/238,B2/247（正/误）。固定 .9 标量A2/2,B10/2，分离A6/2,B16/2。预置假误预算5，原 .15 A10/5→B19/3，标量及分离 .9 如上；预算20原 .1 A12/11→B23/5，拟合头无新增选择。不同数值 cut 尺度不同，不能从相同数字比较优劣；在各自粗门网格下无稳健召回改善。预算0均0召回；此次不优化门网格继续追涨。冻结头不晋升。

## 结论与断点
优先修正**模型自适应的全查询 hard-negative 覆盖**：用 TRAIN 中去 stress 路径字典，排除完整载句子串；raw upper bound 减少精确条件计算，保证真实 top-K 的全库竞争。每 query/clip episode 取高分错误窗，避免窗口重复过度加权；动态刷新 bank 并记录覆盖，不依赖已经一次选中的固定5 query。保留原任务声学正支持。早/重复错误分开解决：完整性所有权/事件状态，不把它们伪标缺席。先训练新候选并以全新独立合成词和连续流验证，不再靠重新拟合冻结 logistic。参照 [Discriminative KWS](https://www.isca-archive.org/nolisp_2007/keshet07_nolisp.html) 及 [CORD-KWS](https://arxiv.org/abs/2609.31869)（仅理念，不等同复现实验）。原 V3、目标与真人隔离及产品验收延后不变。无新声学参数、无 ARM/SSC305 结果。

复现：恢复 V1357 冻结 TRAIN 选择/trace、V1358 lexical/schedule、V1356 权重与 V1352 TRAIN 的 hash-bound 资产；在本地 v1359_miner 执行 audit.py/aggregate.py、calibrate.py、test_audit.py/test_calibrate.py 普通、-O、-OO。原始回调逐条记录保存在 owner-private 归档，GitHub 仅公开复用代码与聚合。
