# V1376：出现概率与完成时序监督

## 真实研发

固定 V1373 AX 因果 trunk。V1375 已证明多样载句可以降低编辑错误，但开放拒绝仍未解决。本轮不把 off-time 覆盖当作词不存在：CTC contains mass 在嵌套窗口上非递减，晚窗口包含已完成词时，强制低于短窗是不相容的。使用 guarded full containment 正例（含迟到重观测），完整 native path/clean TDT 联合准入的明确错词，以及词前守护窗；post-body 和边界重叠不赋不存在标签。时序臂在有界窗口内对首次进入接受态的直接转移概率施加条件内带损失，避免用相邻累计概率相减。独立判定首回调、迟到重观测、重复、错词、nominal absent。

原始 4/6/8/10×词长释放窗实际仅 76/240 新 TRAIN views 有守护完整正窗（Piper6/48、Kitten70/120、Flite0/72）。先完成原 control 192 updates，停止不均衡原方案，无 held 评价、不得晋升；原权重/失败记录保留。只据 TRAIN 预检，冻结 6/10/14/18×词长宽窗，同 5-frame cadence，完整正窗 232/240（48/120/64），all-role eligible pairs 12/30/14。仍保留全部 60 新 TRAIN 对和 72 V1373 exact 旧对 replay，并单独抽选每根一个 eligible pair。每步每根固定 12 CE+CTC 条目，相同三臂、144 steps、5184 presentations，1728/root CTC terms，累计归一化系数 9.6/root。每步每根一个 occurrence plan，event loss 根均值。432 complete + 395 late-contained positives；432 wrong-sibling + 408 pre-disjoint negatives。所有 root 144 complete/144 wrong，晚窗144/139/112，pre120/144/144。训练 event 权重 .1，timing 条件内带 .25，未据 held 调整。模型 23,400 params /93,600 B FP32。

本轮新 CAL/LOCKED 24 普通词族、48 路径，排除 1348 历史词 /900 paths，三根 288 实际音频 /576 PCM，零 rail，288 clean TDT forwards。CAL 与 LOCKED 各 6 个完整模板，彼此与 V1375 TRAIN 不交；声线与词族隔离，非新于整个历史的声线、非 held-root。名义熟悉 flank 根据 V1375 两训练臂合并；实际准入 Piper 缺句中熟悉 flank；template × intent × position 实际收据保留，不声称完整训练因子。完整 native/observer 准入仅诊断，全部波形参与连续流。实际顺序上的 nominal joins 和 native marks 代理独立检查，未知标注不等于真实不存在。

6 focused tests：CTC exact contains parity、概率守恒、first completion、嵌套单调及 guard 排斥、自动梯度检验，回调 rearm 和分类。初次固定单一位置的嵌套 fixture 未覆盖所有长度，改成穷举验证，原失败日志保留。

## 复现

历史 V1373 AX 及 V1375 TRAIN 私有 PCM/receipt；V1374 C audit lib。先 `PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1 python select_fresh.py`，三根 render_factorial/prepare_factorial/observer_clean；verify_board/admit_context/join_audit。训练 `python train_occurrence.py`，随后 `python eval_context.py`、`python callback.py`、`python full_readout.py`、`python test_occurrence.py`、`python test_callback.py`、`python bench_context.py`。所有模型、逐条 PCM/训练权重和原始 receipt 保存在授权研究档案，GitHub 保存代码、指标、可复现方法、失败原因。保持纯合成非商业研究、V3 不变，禁止将合成评分当作自然 FAR 或 SSC305 验收。

## 结果与决策

- 原 V1374 release 短窗 bridge：2400 实际 causal forwards /1155816 score cells；LOCKED 5 dB body-native 合格136、近窗133。base/control/occurrence/timing 的 body edits 790/696/652/608（564 reference phones），carrier1486/1177/1077/1058（944 ref），完整 greedy 0/0/0/0。exact joint 8/10/10/10，contains joint 20/27/25/24；局部编辑改善没有转化为开放身份。bridge 使用真实 seed1375（一次独立峰值 parity 验证），新 callback seed1376，不能把两种 packing 当同一输入。
- 宽窗 causal callback：96 actual stream forwards /943392 cells。以 CAL 不同词库的 guarded nominal absence max 冻结阈值，LOCKED 两种噪声合计144 intents/486.24 s，各臂 matched4/4/4/3、其他 callbacks362/263/323/351；远不足以晋升。CAL 0 callbacks。P95 是极少数匹配代理样本，负值是提前触发而非负物理耗时。
- 追加预声明 LOCKED **同一查询库**的 CAL 负语音校准，独立实际96 forwards/943680cells，零 nominal query collision；仅使用 CAL 音频和预先已知查询字符串，不使用 LOCKED 正音频拟合。global 共享阈值 LOCKED match0/0/1/1、其他19/5/40/28；per-query 阈值及归一化竞争 match2/2/3/3、其他87/105/137/133；所有臂 noisy 0/72，证实 query prior 与开放身份均有问题，非自然 FAR。实际 callback 口径更严，保留旧 bridge 而不改旧结果。
- 两个额外 fixed-bank tests（总 8 focused tests）通过。三臂权重大小相同，无端侧验证；host trunk benchmark 保留在 bench-aggregate.json。最终拒绝晋升 occurrence/timing 候选，不能把小的编辑改善视为完整唤醒能力。下一步停止同一小型 phone trunk 的 event loss 微调；优先独立多根可验证词序列监督，建立受限直接关键词分类/模板对照上界（不引入实际 target 人声；保持两个词与 V3）。需要更多真实声学证据，而非反复阈值搜索。
