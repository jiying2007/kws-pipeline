# V1350 查询音素覆盖修复与无意图窗网格实训
Base staging 87802842a7fc348d07bbbd38d0b14214bb17c9c7；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。纯合成非商业研究，目标音频隔离，不进行真实产品/SSC305验收。

## V1349 冻结结果的局限
恢复 V1348/V1349 已登记原始ZIP/模型，真实核对：TRAIN 正查询仅17/39音素，LOCKED六正查询全含至少一个从未作为正/负查询进入新 lookup 的音素，9/18 occurrence、一阶内部相邻对1/12、三元0/6。实际三头22个未访问embedding行完全一致（最大差0），已见行最大跨头差.164308；与相同seed×AdamW衰减预测最大差3.91e−5，说明不能误称未见行权重绝对不变，但未给数据梯度。旧失败仍有效，不是单独的组合泛化实验。旧每对6显式负评分4为同一擦槽角色重复，单端点训练与每40ms扫描不一致。

## 实际覆盖构建
云环境工作区重置；从9个已登记owner-private档案恢复699,247,825字节并逐哈希验证，恢复冻结encoder与Piper/Kitten图；Piper duration图重建后SHA与旧完全相同。使用固定公共软件依赖，源模型SHA和版本见dependencies；新软件版本不等于旧运行时完全相同。以 [CMU Pronouncing Dictionary](https://www.speech.cs.cmu.edu/cgi-bin/cmudict) ARPAbet39作为查询空间，安装版本cmudict1.1.3；词频选择使用Robyn Speer的wordfreq3.1.1已发布Apache2.0代码，源数据归属详见其版本许可（含Marc Brysbaert等SUBTLEX自由可用词频、OpenSubtitles、Google Books Ngram Viewer 等；[wordfreq](https://github.com/rspeer/wordfreq/tree/v3.1.1)，[研究引用](https://doi.org/10.5281/zenodo.7199437)）。仅词典/词频抽样，不使用真实录音。剔除字典多发音及同音路径、此前body字面集合和目标名称；自动词表不是人工消费者语料审核。4675可选等长单phone差词对，贪心新增1/2/3元覆盖及罕见phone，按预计长度成本排序（不是实测成本）。144 TRAIN新词对，39种最低8独立词位，568内部bigram、643 trigram；完整句CAL/LOCKED各12新族，两种组合层级×起/中/末×意图/非意图各一族，词与去stress路径无交集。每个held query所有内部bigram都已见，covered组所有trigram已见，novel组每个query至少一个trigram未见，完全由先验覆盖决定而非声学结果。
实际两根各672完整句生成，共1344原始（1893.098125秒），Piper实际图/处理约93.75秒、Kitten208.38秒；Piper4真实原图/标记图回放最大差0；无rail；Piper TRAIN288对双方原生映射225对合格，Kitten288/288，实际513配对、1026原始训练声学样本，均用clean与共享5dB白噪声，共2052训练输入。Piper保留63个不合格TRAIN对但不训练，held一律保留（LOCKED两对Piper不合格且四条名义不合格，所有真实波形有名义span）。两根各自正查询覆盖39（Piper453/481、Kitten568/643二/三元）；整体568/643。CAL/LOCKED每板48实际配对96原始192视图，各stratum48原始；实测正查询覆盖在入选TRAIN后仍准确。Piper650/651 TRAIN、652 CAL、653 LOCKED，Kitten Edith/Frank TRAIN、Eleanor两板；四载句TRAIN，独立词族和实际PCM，Kitten held声线在两板共用，不宣称根之间独立。名义时标及字典发音不是人耳真值。

## 训练与实际验证
冻结原生64D encoder（SHA e569ae4e6898454df84bbd558269dbbb58085ffdae04a0dd6b81dc7fbd5f3346），实际2052 hidden前向，单共同TRAIN归一化；两同构7651参数头，768更新/臂、8对/步，合1536真实优化更新、12288 pair instances、49152矩阵分数和73728显式负分。两个臂逐项使用同样有正标签的完整句及不同词族的完整非意图片段、同query、相同负问数，基线固定负窗末尾，grid将其中每对4项替为同负音频不同40ms网格时刻；剩余每对两项为正音频的其他不相关query。所有负问按完整载句字典phone串无包含审计，非人工绝对语音真值。各根每步4对，实际调度39正query行全覆盖，最少333/最多3124次，59种负窗口端点。原始TTS成本预估与实际每族平均配对音频秒Pearson Piper.540、Kitten.798。两测试普通/-O/-OO与实际schedule/feature/fit绑定核验全部通过；16真实相同byte prefix改未来hidden/logit max0。
 
| 完整句词体共同末端配对 | CAL covered / novel 双正确（每组48） | LOCKED covered / novel 双正确 | LOCKED covered / novel 方向 | LOCKED绝对双正确 |
|---|---|---|---|---:|
| endpoint | 13 / 16 | 11 / 15 | 36 / 33 | 1 / 2 |
| grid | 20 / 16 | 13 / 16 | 35 / 35 | 3 / 0 |

CAL绝对双正确endpoint2/0、grid2/6；LOCKED总相对双正确26→29/96而绝对3→3；已覆盖trigram和未覆盖trigram并未呈现稳定大差距。完整句主验证，12query赢家仲裁、40ms步进，两臂每板96真实目标均0正确0误0触发，冻结CAL零误选择门12；CAL每臂356.632秒，非意图177.29625；LOCKED383.053秒，非意图190.27125；16实际暖流共1479.37秒、384目标。无真实自然FAR推断。事后CAL网格即使1/5/10/20误也0正确，50误诊断endpoint2正确21误、grid0（未用于LOCKED）。LOCKED非意图窗口P95 Piper clean 1.659→1.083但Kitten clean2.048→2.194、Kitten white5 1.278→2.165；正峰中位亦变化，非稳定跨声线拒绝提升。需区分绝对开放身份与相对排序，不因query覆盖改善而推定部署成功。
 
Host Torch线程设1，同19.02秒12query流，三次process CPU/墙钟中位endpoint64.35/21.02、grid58.75/15.73ms每音频秒；CPU包括native库线程，未控制系统并发，不能解释为真实优化或SSC305算力实测；两者同31051参数。候选SHA endpoint e268f018b9f254354388ec3c3bdbfffe91dc3e7eb1156b3b03eb265cabab7040、grid 3d7925142d902b9ac0e273314d83f6bbaf786d18d86261d7f14e07754d334384。CAL freeze 743214691934ba06b197921d3d6b2ee8e894ee14435a05900a7b5b6a9925574a，LOCKED回执e4b0a613cfff09ef68114f7beb54a7fe11f13b651533ae83facb2ecba12a0f8c。
 
结论：真正修复查询覆盖不足，但开放事件仍失败且grid并不稳定。保留语料/模型/测试、淘汰两头，不再用同型head增加损失，下一阶段优先检验已覆盖39查询的真实音频局部表示是否能支持完整词，并采用覆盖广的固定KWS音频编码器训练/蒸馏与开放负类建模；不能继续仅改文本embedding或评分门。保留V3、目标隔离、人声仅负回归授权。复现依赖已登记原始资产，按本阶段文件恢复同名目录和固定依赖，audit.py、coverage_select.py、render.py piper/kitten、prepare.py、render_stats.py、train_grid.py、verify_schedule.py、evaluate_grid.py CAL后LOCKED、prefix_test.py、host_bench.py及test_coverage.py。实际选择与音频、所有逐行SHA回执保留owner-private。
