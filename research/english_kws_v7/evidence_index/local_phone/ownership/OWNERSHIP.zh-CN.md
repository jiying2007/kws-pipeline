# V1356 连续路径占用误差与实际流式hard-negative训练
Base staging b5f1e62be7d99fdbc6da4035642adf1f1bd2bd40，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6；纯合成非商业研究，不拟合任何CHECK或用户目标，不做真实产品或SSC305验收。
 
## 发现及实际冻结审查（TRAIN only）
V1355完整连续path的几何组合null不是语言/语音背景。令每帧 posterior A=.01,B=.95,C=.01,other=.03；查询A-B-C在12/18/24/30帧的归一化几何概率.319/.436/.517/.574，全部高于原 .2 诊断门，反序C-B-A相同。正常三段分明的toy正序约.779、反序.044。posterior上数学结构缺陷不是实际误触因果证明。实现正后向log-domain占用，逐帧状态后验守恒、同原DP精确校验；比较同一物理窗口删除一个phone后的最高竞争路径（非独立更短时间窗）；不设置固定phone时长下限。
 
固定V1352 TRAIN 72对，Piper/Kitten×3/4/≥5phone每stratum 12对、两角色、clean/5dB共288实际原始条件。冻结V1352 warm_dense和V1355 open两个模型，576真实forward、553408 query/duration grid cells、5568个实际峰及同端点诊断，原DP/后向分数最大差5.33e−15。短query预期完整载句不存在的候选路径按词典确定，非人耳真值；true query只在nominal body end至+500ms取峰。无训练/无CHECK评分。高分.2的3phone结果：
 
| encoder / 类型 | 总行 | raw ≥.2 | 同窗删除软竞争 ≥.2 | 最大占用>80%（raw高分中） |
|---|---:|---:|---:|---:|
| warm_dense 正确词 | 96 | 49 | 42 | 8 |
| warm_dense absent | 576 | 88 | 27 | 66 |
| warm_dense foil | 96 | 25 | 12 | 12 |
| open 正确词 | 96 | 69 | 63 | 5 |
| open absent | 576 | 96 | 33 | 72 |
| open foil | 96 | 44 | 31 | 13 |
 
raw高分中open正例/absent三音素最大期望占用中位 .566/.857，最弱phone logp −1.65/−7.43，删除margin +.230/−.485。warm_dense .578/.830、−2.16/−7.16、+.184/−.470。不是所有负例都被识别，也不是实际对齐时间。长query正例删除margin接近0或负，故竞争仅针对3phone并作为软分数，不施加硬时限。后续训练是在学习实际流式hard-negative时比较raw arm与竞争arm，而非直接在CHECK上选择门。
 
## 实际训练
同V1352 513对1026原始，重新固定随机pair guard 0/40/80ms与±20ms jitter（seed1356），4模式4104真实feature；共同clean/white5真实残差精确补集，保留全噪。两臂同V1355 open初始权重 2996e18a39b0782a85b7fda53ebca095d3347d51557b31ab5676b3b54fb5fa85，23,400 params。同192步/臂、8对/步、两角色，384实际更新、6144 examples。实际脱梯度raw score对同一整句4/6/8/10帧/phone全可行端点grid挖掘：positive只在nominal end后160ms，absent/short/foil排除整个预期完整句phoneme路径，pre/post需物理窗口完整在body外至少80ms且query不存在于相应预期载句。hard: CE + .25 positive path loss + .75 raw hard-negative softplus；hard_compete同损失再加.5短query真序列删除差与.5短query竞争后负项，删除路径不搜索新的时长，直接同raw获胜物理窗。实际计算不直接约束人耳短辅音长度。训练保留真实全波形，不使用新CHECK。
 
每臂3,252,960实际脱梯度grid cells、3072正峰、3072same-length absent、3072short absent、3072foil、3064pre、3072post，8个pre无几何留计数；640正短query、5632负短query、323825有效帧。两臂完全同预算；末24平均raw负分hard−3.8994 vs hard_compete−3.9113，短正删除损失.1168→.1069，短竞争负loss .0670→.0596，不能视为新板解决。
 
## 新普通词板及实际连续流
训练前冻结12新词对、24词/24去stress路径，与TRAIN及V1355 CHECK不交叉；每长度短/长及起中末、意图/非意图交叉平衡。Piper656（训练外）、Kitten Eleanor（训练外历史声线）、两个新载句 listen...carefully/spell...now，96真实合成原始、192clean/5dB视图。Piper每条件8未配准保留，span全有、0rail。固定独立TDT 192真实free decode，Piper clean44/48→noise34/48、Kitten46/48→7/48，pair21→12、22→1。新Kitten声线/词/载句与V1355 Otis不同；再次显示5dB成因严重依赖源、不可用历史根平均替代真实观测。
 
三实际编码器576次新board forward。按raw/竞争读法，每条件96角色：先验open raw绝对 clean21/noise11，竞争20/11；hard raw29/11、竞争27/11；hard_compete raw29/10、竞争26/10。两角色绝对pair分别raw3/2、5/3、5/2，竞争3/2、4/3、4/2。相对/绝对代理仍不达标。
 
每臂4实际流384.1235s/96意图，12整流forward、691056窗口/query双mode分数（raw grid另含4 duration；竞争只在同获胜span做短query删除DP）。固定cut不拟合，query12个，其中6三音素。 
| encoder | raw .10 正/误 | 竞争 .10 正/误 | raw .20 正/误 | 竞争 .20 正/误 |
|---|---:|---:|---:|---:|
| prior_open | 26/890 | 27/646 | 11/160 | 13/100 |
| hard | 22/589 | 25/415 | 11/113 | 12/82 |
| hard_compete | 22/572 | 24/407 | 10/113 | 12/77 |
 
与同板raw先验比，hard_compete+竞争固定 .20 误160→77（−51.9%），正确11→12；同解码先验100→77，正确13→12；同训练hard竞争82→77，正确12→12。结构贡献与训练贡献分开，改进不代表过关。3phone误123→55，5phone误37→22，且早期误触明显减少；依旧FRR87.5%，即使假设合成流也有77误，V3远未达。保留机制和代码，不晋升KWS。
 
## 进一步实际获胜窗回读
hard_compete竞争 .20 再进行4实际全流forward，只为回读原89个回调同一raw获胜物理窗口，归一化重新评分与既有trace最大差8.66e−7，无拟合。77误中52个释放在nominal body后，其中29获胜窗完全不重叠词体、23重叠；51/52查询不是当前词体对应词，1为同词重复。剩25个释于body区。不是只需cooldown或过期清除的问题；大部分错误是其他query对非目标词/后载句的假证据。下一步重点不是再次缩短窗口或提高阈值，而是训练时覆盖真实载句/词体/词间交互多query竞争，尤其所有短/较长query的最难实际候选，与同窗自由phone或真实背景 likelihood 比较；再冻结独立声源板完整检验。
 
Host同20秒、12查询raw+删除竞争，1线程三次中位CPU ms/音频秒encoder+score prior0.92+7.68、hard.99+8.09、hard_compete.97+9.28，RSS349656 KiB含Python/Torch，非ARM。5 focused tests普通/O/OO（toy、exact posterior、同窗DP、same-prefix），实际schedule/权重/新词/PCM隔离及48prefix cases各模式最大差0。Candidate SHA hard5c117ffd93e255001c44fbe892d1b9e9f29d4fb991b9cedb18f774b26f6c8648，hard_compete1c448c96708575e7deb2e5c28194f3264ec72ae266f9928c731cd6d22086eb73。双唤醒词保留，V3不降，产品验收延后。
 
复现：V1352输入/模型与V1355 open权重、V1354 mask工具、V1353 pinned teacher均依照原SHA恢复；运行test_ownership.py、audit.py、audit_aggregate.py；先冻结select_check.py、render_check.py piper/kitten、prepare_check.py（使用保存的原音频而非要求Kitten随机重渲染字节相同）；train_data.py为mine.py的实际输入构造，mine.py、observer.py、evaluate.py、aggregate.py、false_provenance.py、postbody.py、bench.py、verify_training.py。原始PCM和权重留owner-private，公共GitHub保留代码、自动测试和聚合。
