# V1368 同冻结编码器、同物理跨度：内部分割与外层搜索的损失分解

Base 研究分支 cc5ad9b6153403af5f6653063e43f0e84d99d3d2；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。冻结 V1362 dense192 trunk SHA 8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b。无新增权重、无门限调优、无真实目标词或真人训练。V1367 已暴露的普通词诊断板，inner-held仅新片段头独立，trunk历史训练已见；不是产品验收。

## 方法与文献
与 V1355 不同，不换训练目标、不换打分函数。每个 query 固定 U，按每个物理槽的平均 39 类 logsoftmax 分数再平均 U。原生支持间隙不强行当作标签真值。使用同一实际 PCM、同一 query/foil/最多8个缺席查询、同一外部总跨度，比较 support（非连续原始支持）、midpoint（将间隙按中点分给相邻槽）、equal（均分）、independent（以任意类含 blank 的最大平均 logp 选同一 U 槽几何）、free（每个 query 单独最大和 DP，所有槽非空，完全覆盖跨度）。最后两个均不使用内部标签，不代表概率归一的词后验。匹配真实 unrelated speech 与同条件、同槽数的相同 query，按原 V1367 固定配对复用。

来源： [Lu et al., Segmental Recurrent Neural Networks for End-to-End Speech Recognition](https://www.isca-archive.org/interspeech_2016/lu16b_interspeech.html)；[Multitask Learning with CTC and Segmental CRF](https://www.isca-archive.org/interspeech_2017/lu17_interspeech.html)。两者强调隐变量分割全局建模；本轮 max DP 是诊断，不是这些模型的实现。既往 V1355 完整连续分割提高误触；V1357共享分母无法改变同长度同窗顺序；V1362 max-min瓶颈仍需固定外界。避免把已知标签时长产生的优势误作推理性能。

## 实际计算结果
836 个完整支撑波形实际前向、8532 个查询/背景对照，support 对 V1367 原缓存最大误差 6.162e-7。5种几何正/同长度候选全胜（white5）：
| 板/根 | support | midpoint | equal | independent | free |
|---|---:|---:|---:|---:|---:|
| inner Piper (110) |96|93|92|71|94|
| inner Kitten (120)|101|100|94|74|94|
| exposed Piper (92)|71|71|60|52|65|
| exposed Kitten (96)|69|68|70|57|59|

exposed Piper/Kitten 同 query 对真实匹配 unrelated speech AUC support .9418/.9736, midpoint .9439/.9702, equal .9153/.9676, independent .8598/.8788, free .9364/.9460。中点补齐间隙几乎不损失；自由 query-specific DP 并未恢复性能，因候选各自优化边界也抬高错误分；query-independent max-label 几何更差，不能直接用贪胜类别提议作为音素边界。本轮不证明其他可学分割必然失败。

## 第二实验：外层未知搜索
同一 logp、equal 槽评分，扫描整个真实句子，oracle_length 保留真实 U 槽整体时长（有先验）；shared_length_bank 使用预定义每槽4/6/8/10帧（历史 V1355），所有同长 queries 共享搜索域，matched unrelated 同样搜索。near 指 IoU≥.5 且相对名义支撑末端±80ms；仅完整句离线 max，不是持续流事件或 V3 FAR。额外836次实际前向、6,515,320 query-window 打分，oracle长度原窗与第一实验 equal 结果完全一致。
| white5 exposed | 固定窗 equal 全胜 | oracle length 全句最大且近端点/胜全部候选 | shared bank 同判据 | oracle/shared unrelated AUC |
|---|---:|---:|---:|---:|
| Piper 92 |60|55|37|.8954/.9081|
| Kitten 96 |70|42|38|.8624/.8394|

shared bank 正 query 的最大候选仍近真实区间：Piper 68/92、Kitten84/96，但时间正确且压住所有错误 query 仅37/92、38/96；中位绝对end误差5/2帧；即使给真实时长也不能解决绝对开放集竞争。inner noisy 同判据79/110、81/120，与外部暴露板差异说明历史训练优势；不同板不能直接泛化。
6 focused tests（DP brute/间隙/单槽/覆盖/invalid、scan逐窗公式）全通过。耗时第一实验6.71s、第二5.35s（各含冻结推理与离线查询计算，不含读取历史数据；非端侧实时RTF）。没有C11、ARM、RSS或真机验证，也不宣称达V3。代码 SHA 与可核查输入输出均在索引。复现：恢复 V1367 原归档及 V1366 CHECK/V1364 TRAIN/V1362 frozen trunk，按历史目录布局；在本目录执行 PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1 python -m unittest -v test_geometry test_outer；依次 python run.py、python outer.py。私有证据包含逐行诊断，不提交公共仓库。

## 决策
拒绝将复杂内部自由分割或 query-independent max-label 直接作为下一代部署。实际瓶颈主要在未知外部候选的全句多个假设竞争，而不只内部音素标记。下一步将真实训练普通词和非意图片段的候选级联合定位/绝对拒绝作为学习目标，直接挖掘相同候选跨度的跨词错误峰、不同长度错误峰、无关语音同 query 最大峰；候选质量与词身份分开标定，共享定位但对每个最终目标保留独立模型和门。在 TRAIN 内固定提议数量/预算，以全新源与全新词、连续事件判据验证。先用最小 causal endpoint/length proposal 消除多窗搜索偏差，再看独立 held 流是否真实改善，避免重做 V1355/V1362 的纯解码分数或同窗门限；不满足则淘汰。保持纯合成研究、V3及产品验收暂缓。
