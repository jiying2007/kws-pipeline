# V1375：新载句、词位置和固定三根 CTC 监督预算

V1374 已显示放大 CTC 搜索不能解决开放拒绝。这里开展小型真实合成训练对照，而不是再次调阈值。

## 数据和准入

- 48 全新普通最小词对族、96 独立词及规范音素路径，历史排除 1252 词/804 路径。TRAIN/CAL/LOCKED = 24/12/12 族。跨句首、句中、句尾，各 split 的 phrase position × contrast position 9 格均覆盖；意图与词位置均衡。
- TRAIN 两组：每位置一个重复完整载句模板（共 3），与两个多样完整模板（共 6）；每族每组同一引擎、声线、角色、条件且仅一次原始合成。两条训练臂均见同族，不是拼接语料。CAL/LOCKED 使用不同于 TRAIN 的完整模板，分相同边邻音与未见边邻音；两 held splits 共享模板、不同族和声线，故仅声线/词独立，非彼此模板独立。
- 实际三根 576 原始合成、1152 PCM，0 rail；Piper 673/674、Kitten Edith/Frank、Flite RMS/KAL16 TRAIN，每根两个声线；独立 held voice CAL/LOCKED。576 次真实无提示完整句 TDT clean 推理。Flite AX 仅在载句映射 AH，完整规范路径与 TDT 原文全词一致才准入。两组×两角色全部通过的 matched family：Piper 6，Kitten 15，Flite 9。Piper 无准入句中族，其他格亦不均衡；不能把计划全因子当成实际训练全因子。
- 预审 nominal joined path 跨所有 held 24 组连续流无意外 query；12 组独立 clean 顺序的 native marks 276 joins，未见可观察跨 join/query 碰撞，但存在未知 native 标注，因此只是代理诊断；非真实声学 absence 证明。

## 同预算真实训练

基线 V1373 AX 权重 SHA 83c5690d3998ee707eb04f22f20828edce71e1b1b577ee59175a9bd5379d3981。每臂 192 updates、2304 presentations（每根 768 CTC terms，.2 乘根均值的累计有效系数 12.8），相同 family/root draw schedule 和共同 CE 类权，实际有效帧 291018/290898。对照训练 repeat/different carrier 权重见 fit receipts。无旧语料 replay，可能存在遗忘；不是端侧落地。

## 结果

1,800 实际 causal forwards，885,726 score cells；每臂 12 CAL + 12 LOCKED 连续流，LOCKED 496.92 s/144 意图。固定 CAL max-negative threshold，LOCKED exact/contains 分别 base 0/0、repeat 0/0、diverse 1/1（均 144），negative query streams exact/contains base 0/0、repeat 0/1、diverse 1/1。不是 event callback 或 FAR。Clean/native 标注合格词下，完整 greedy 0；不晋升。
 
LOCKED white5 body-native qualified，熟悉 flank 62 条（281 body / 442 carrier phones），新 flank 62 条（281 body / 419 carrier phones）：

| Panel | Arm | body edit | carrier edit | 边界 ambiguous insertion | full edit |
|---|---|---:|---:|---:|---:|
| 熟悉 | base | 397 | 597 | 219 | 1213 |
| 熟悉 | repeat | 296 | 489 | 166 | 951 |
| 熟悉 | diverse | 298 | 549 | 153 | 1000 |
| 新 | base | 409 | 884 | 155 | 1448 |
| 新 | repeat | 380 | 662 | 170 | 1212 |
| 新 | diverse | 354 | 607 | 132 | 1093 |

新 flank 下完整句改善 119/1212，body 26/281，但仍零 greedy，开放释放窗 exact joint 6→4/60、contains joint 8→5/60；不支持模型晋升。熟悉 flank diverse 全句反而更差。独立完整路径/TDT 准入子集另列 full-readout-aggregate.json。2 focused tests；23400 params /93600 B FP32；host benchmark 191 frames p50 .695/.784/.680 ms，p99 2.25/9.04/3.93 ms，存在主机噪声，非 SSC305。

## 复现和决策

依赖历史 V1373/V1374 以及先前局部 PCM/模型，使用相同旧依赖目录及模型已验证 SHA；在本目录用 `PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1`，依次执行 select_context.py、三根 render_factorial.py/prepare_factorial.py/observer_clean.py（observer 需要已固定的 Sherpa lib）、verify_board.py、admit_context.py、train_context.py、eval_context.py、full_readout.py、join_audit.py、test_context.py、bench_context.py。V1374 C accelerator 已测试并保留。原始波形、权重、逐条结果及训练 schedule 存放在研究档案；公开版为算法/测试/指标。
 
保持纯合成研究、非商业、V3 不变。下一阶段不是再加同一载句：扩大独立准入，优先解决 Piper 句中缺格及 Flite native unknown，显式沿连续完整 utterance 训练词/时间/背景对照（同词在其他上下文、同窗错误词、跨句假匹配），固定根监督预算与独立 held template；需真实连续门禁和端侧验证才晋升。
