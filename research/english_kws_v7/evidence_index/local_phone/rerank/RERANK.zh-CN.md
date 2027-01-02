# V1357 精确时长竞争顺序、同窗全序列条件分区与稀疏执行
Base staging 043bc4f1c760dabe5563585d05e7295bbb54a6c5；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6，全部实推理固定V1356 hard_compete权重1c448c96708575e7deb2e5c28194f3264ec72ae266f9928c731cd6d22086eb73，不重训、不拟合新CHECK、不用目标/真人、不验收产品。
 
## 原V1356删除竞争顺序缺陷及实际判别
归一化toy五块各6帧posterior [159,93,63,685],[707,211,14,68],[8,564,308,120],[847,1,122,30],[624,2,373,1] /1000；同端点12/18/24/30帧 raw .331700/.184866/.305551/.263947，删除竞争后 .179431/.129953/.305551/.263947。raw-first选择12后不达.2，而精确竞争first选24并达.2；仅数学反例，不代表真语音恢复。实现raw upper bound精确筛选，固定duration tie取小index；全四格exhaustive parity验证。
 
TRAIN-only预冻结DEV_A/B两套互不相交12普通词对每套（6意图6非意图，3/长query各半），两根原已训练声线、同词不同根，全部expected载句path排除bank的非目标精确子序列；无新声源盲验。8实际全流前向，379.93275秒、各48名义意图（每panel），113856窗口/query逻辑格；短query合法duration 227040，lazy实际计算95013（41.85%），全exhaustive逐格score/bin差0。5862次选窗交换，固定.2跨门6格，其中及时正确query仅1，其余5非正。DEV_A固定.2原16正143误→16/142，DEV_B18/135→18/135。预置21个cut诊断跨8误报预算，A预算≤20双方仅0正0误；A预算40/80双方4/40、13/79，冻结同cut B6/14、12/50；其他预算无稳健优势。拒绝为此改评分顺序训练；保留可复用exact lazy实现。
 
## 独立结构改造：同物理窗、同U分区
原始组合null只计算C(T−1,U−1)，不考虑其他phone序列。新算法在同一个raw获胜T物理帧、同等非空段数U上精确边缘化**全部40^U有序标签串及全部正整数duration划分**。均匀序列/划分prior下固定query的条件质量 q_mass/free_mass，包含外部padding类，允许重复label segment。原始raw=(log Z_q−log C)/T；free=(log Z_all−log C)/T；log条件质量=T(raw−free)≤0。条件在U、T和该后验上，非自然词概率、非真实语音background、无独立LM。预置bg_frame=raw+(raw−free)，bg_phone=raw+T/U(raw−free)；保留raw、V1356删除读法对照。共享同T,U物理窗，精确动态规划O(U×T×40)，无枚举40^U，float64。原始raw上界保证固定门稀疏等价；不把这个数学条件质量视校准的KWS概率。
 
相同两套TRAIN流8新增实际forward（仅新分区目的），38345个共享真实full partition；固定.2按[A正误,B正误] raw[11/140,14/176]、原删除[16/143,18/135]、bg_frame[13/94,18/37]、bg_phone[8/3,16/3]。预置A误预算5，bg_phone cut .15 10正5误→未调B19/3，原删除仅0正0误；预算20 bg_phone cut .1 12/11→B23/5，原删除0/0。TRAIN内结果强，但不是模型验证或部署阈值。
 
因条件分区惩罚也≤raw，另做8实流前向的exact all-duration bg_phone排序，75632共享分区，raw-first对前一trace分数校验≤1e−8；77302获胜duration交换、.2跨门2格且均及时正，事件A仍8/3，B16/3→16/1。冻结A预算5/20同cut B19/3→19/2、23/5→23/3，A不增正，计算增加，暂不采用额外排序训练。这个实验与删除排序严格分开。
 
## 新普通词板冻结验证
选12最小词对、24词/24去stress path，与TRAIN/V1352/V1355/V1356历史词和query路径不交叉；预先排除载句/其它词中精确query substring，长度3/≥4、起中末及意图非意图平衡。Piper训练外657/658、Kitten训练外历史Otis/Eleanor与两个载句mention...slowly/read...once交叉（声线和载句相关联，不是纯声线实验），96实际原始/192 clean/white5；Piper每条件2不可配准保留，span全有，rail0。固定独立TDT 192实推理：Piper clean38/48→noise21/48、Kitten48→25；pair16→6、24→5；noisy Piper657/658 16/24 vs5/24、Kitten Otis/Eleanor17/24 vs8/24，证明同词不同载句/声线组合差异，不证明单独声线根因。
 
冻结同一学生192 actual body forward，raw/删除/bg_frame/bg_phone绝对代理 clean31/30/19/10、noise22/21/12/3（各96）。同长度竞争winner全部75/74，因为同窗同U公共分区不改变raw ranking，绝对代理下降需诚实报告，非真实FAR。4新增实连续流 380.26s/96意图，53255共享分区。固定cut和TRAIN预选择.15/.1应用新板，不拟合：
 
| 读法 | .10 正/误 | .15 正/误 | .20 正/误 | .275 正/误 | .40 正/误 |
|---|---:|---:|---:|---:|---:|
| raw | 21/882 | 14/340 | 10/148 | 8/47 | 9/10 |
| 原删除 | 19/453 | 15/151 | 13/59 | 8/15 | 11/6 |
| bg_frame | 12/105 | 9/43 | 9/20 | 10/11 | 10/6 |
| bg_phone | 10/10 | 9/9 | 7/4 | 7/2 | 4/1 |
 
同.20原删除59→4误（−93.2%），正确13→7；原raw148→4误，10→7正。TRAIN A预算5的选择.15新板9/9，超过5误；A预算20的.1新板10/10。同新板可见原删除.4 11/6（此cut在A为4/40，不能事后当优胜门），故尚无稳健匹配误报预算的独立收益、召回严重不足（bg_phone .15 FRR90.6%），不能晋升。固定.2 bg_phone名义P95延迟53.94ms仅7匹配、非产品口径。
 
## 计算与验证
固定cut稀疏：raw<cut则条件调整也<cut，不参与有效winner，直接skip。实际新板全53255共享分区，.1/.15/.2仅1619/609/281，4真实流每阈值12个回放验证callback完全相同，普通/O/OO。Host同20秒12query，3次1线程中位 encoder1.00 ms/s + raw/精确删除排序8.07 + full分区49.32；稀疏分区.1/.15/.2实际142/79/47个，CPU .96/.61/.35ms/s，full2805；仅固定cut回调等价，不返回低分完整trace，不是A32/SSC305测量。此前并行benchmark CPU80.86ms/s，不把差异归为算法提升。4 rerank tests +6 background tests普通/O/OO；实际fresh词/phone路径隔离、12 callback replay普通/O/OO；无新模型参数。
 
## 决策
删除排序拒绝重训；同窗全标签分区有可复用结构和资源优化，但需要真实声学训练提高完整序列质量。下一步在TRAIN使用**同一固定读法的实际hard-window all-query**（查询长度覆盖、排除预期子序列/同音、共享背景分区），对比raw hard mining与条件分区loss，且独立冻结新板，不再试旧模型的阈值。保留两词、V3及产品延后，未主线合并。
 
复现依赖V1352 TRAIN、V1356冻结权重、V1353固定teacher。依次 rerank.py/test_rerank.py、train_panel.py、aggregate.py；background.py/test_background.py、background_panel.py/background_aggregate.py、background_rerank_panel.py/background_rerank_aggregate.py；新词先select_check.py/render_check.py/prepare_check.py冻结，后observer.py/fresh.py/fresh_aggregate.py；verify_fresh.py/bench.py/sparse_bench.py。私有保存PCM/真实trace与模型证据，公共只保留代码和聚合。
