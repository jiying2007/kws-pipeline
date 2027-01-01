# V1339：嵌套子串缺陷与因果局部音素监督实训

Base staging `84707e3de6f01923586d38225e9a6e6ffb4ebf72`，main `6d61f15b1b9898f27c29a2e86303d8f8624db8a6`。纯合成普通词研究，不训练真实目标词或人声，不做产品/SSC305验收。参考 [Unrestricted Vocabulary Keyword Spotting Using LSTM-CTC](https://www.isca-archive.org/interspeech_2016/zhuang16_interspeech.pdf) 的词界处理与 [W-CTC 强制对齐](https://www.isca-archive.org/interspeech_2025/kim25d_interspeech.html) 的局部监督路线；本实验不是复刻论文。

## 1 精确嵌套概率实验

对于基词 B、包含其为前缀的扩展 E，同窗路径事件 E ⊂ B，因此 P(B)≥P(E)。同阈值不可能仅接受 E，排名也不能偏好 E。三帧 A/C/D、对应概率各 0.9、否则 blank：B=AC 子串 0.81，E=ACD 子串 0.729，exact AC 0.081。互斥分区 P(B但不含E)、P(E)、P(非B) 仍**不等于词界**（后接词首与后缀同音时会发生跨字界匹配）。实现全路径 canonical 输出准确匹配：合并相邻相同原始符号再去 blank 与 closure，不允许任何额外 phone；exact 窗口不是整词预测，真词界与后词 oracle 单独报告。4 测试普通/-O/-OO 通过，含30个全路径穷举与8个嵌套窗。

复用 V1337 已曝光的192条 TIMIT 后验，7窗（local/full、名义生成器 body/two oracle、local 右侧扩展80/160/320ms）× 6查询路径，共1344窗口8064次DP，SHA验明。全句双向编码器缓存切片，**绝非因果前缀推理**。词体 clean 原始子串正确/邻错误/仅正确 42/21/24，分区 37/8/37，准确输出 12/7/12；white5 2/3/1→2/0/2，exact全0。两词 clean 原始72/44/32→分区61/15/61，white5 3/3/2→3/1/3。两词 clean 扩展词+元音后词分区仅正确17/24、短词+同音后词却邻错误11/24（短词+元音0/24）；短词后跟延长相同音素仍混淆。已知后词及名义两词窗 exact 仅正确12/96 clean、0/96 white；延长至320ms亦12/0。所有阈值固定>0.5，不拟合，不升级。

## 2 新因果局部监督实训

V1326/1327/1335/1336 用已曝光Kitten非Eleanor普通词296原始渲染、clean/white5/white10共888训练视图193878帧，原始PCM与token ID验明，完整本地标签重新由 native groups/时长生成。仅新 CHECK 使用 Eleanor（训练声线互斥；历史用过该声线，因此非新TTS根），新普通词48原始渲染（6词族×2role×2onset×2carrier），96 clean/white5视图；训练body文字互斥、PCM哈希互斥。第一次设计与训练已有 pass 冲突，实际渲染前改为 kiss，错误日志留存。噪声按clip确定性独立生成，不宣称成对波形同噪。Kitten Apache2.0 pinned graph a5632de，生成器时长仅对齐代理。Phone输出39类加OTHER，不把相邻同音强逼为两个脉冲。

40维因果fbank 25ms窗/10ms hop，40ms输出标签延迟；48宽四层深度可分离卷积 d=1,2,4,8；14,488参数。Hard中心点和Soft 40ms矩形窗标签，两臂相同参数/初始化/采样预算，共512次真实更新、6144条实例；最后32步loss 1.257/1.387；soft目标熵不同，不能直接判优。固定96 TRAIN抽样点 hard/soft clean mark准确1562/2188 vs1535/2188，white5 1124/2088 vs1169/2088。新CHECK每条件3996标记帧：hard clean1646(41.2%)、white5 935(23.4%)；soft1636(40.9%)、1001(25.1%)。完整12 query oracle nominal body ordered top1 clean24/21 of48，white5 19/20 of48。严格平均 log odds>0与最弱>0均无命中。四十毫秒扫描步、480ms因果尾窗、12注册查询全扫描、clean/noisy均0事件，也无有效召回；不是FAR验收。未调整阈值。两权重拒绝晋升；局部监督仍源依赖且绝对证据不足，不以零误报冒充成功。真实16个音频前缀每臂误差0；单线程 Torch 主机100帧输入60次中位0.710/0.564ms每音频秒（仅网络非端到端；非C11或A32，不据此宣称资源落地）。两测试普通/-O/-OO通过。

## 复现与决策

恢复 V1337 TIMIT缓存及 V1277 vocab/contract、V1326/1327/1335/1336 原始普通词已授权合成缓存及 V1310 Kitten 固定模型。以原档案目录 `v1339_nested_query` 运行 `PYTHONPATH=deps python v1339_nested_query/replay.py`、`local_data.py`、`local_train.py`、`local_eval.py`、`fit_audit.py`；`test_nested.py`、`test_local.py`。旧公共 `ordered_evidence` 的 ordered.py 及 `joint_word` 的 features.py 可复用；原档案目录布局见私有复现包。公开只保留代码、聚合、权重 SHA 和复现方法，完整样本、清单、时长、后验与权重放 owner-private。后续不再盲扫相同阈值；新增不同生成根及稳健音素判别监督，区分语音学对齐误差与声学不足，采用含明确 word boundary 的匹配及连续开放负例。V3 和纯合成研究边界不变。
