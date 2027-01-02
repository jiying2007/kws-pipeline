# V1365 短音素判别与开放集训练
**结果：局部证据提升，但新独立板不支持模型晋升，原瓶颈基线的收益未能泛化。** 固定冻结V1362 dense192初始化和V1364均衡池573对/2292views，三臂共576更新/6912真实训练实例。组合臂全同长词典真实筛选3187万分数格，4608 hard absent，2304正/10162负episode。

|固定logit|冻结基线|密集|margin|margin+event|
|---|---:|---:|---:|---:|
|-1|37/94|57/116|76/349|83/424|
|0|19/5|16/7|33/28|33/42|
|0.5|5/2|5/2|13/8|20/14|
|1|1/0|1/0|4/0|7/0|
|1.5|0/0|0/0|1/0|2/0|
|2|0/0|0/0|0/0|0/0|

每臂192名义意图、756.9475秒；新独立测试384条件、384次TDT、1536学生body、64实际连续流。旧板17/96零误触的结果没有在新板复现。新组合虽在logit1处7/192零误触，拒识率仍96.35%，0门误触42。不得解释为自然FAR或产品成功。

核心机制：短音素margin提高绝对支持但没有增加稳定的完整词区分。相对密集臂，margin的噪声期望/竞争分数同时上升92/96 Piper、89/96 Kitten；净margin中位-0.113/-0.103。组合同升86/96、78/96，净margin-0.039/-0.111。离名义意图±500ms的保守外部窗口最高分中位上移0.988/1.183（不等于确认词典缺席）。继续直接拉高独立evidence全局bias不足以解决开放拒绝。下一代采用可训练归一化竞争证据，保持局部目标与真实完整序列正负共同约束。
 
六项focused tests、64流×6门384回调、3,633,216个C/Python分数完全一致、64 encoder prefix一致。25,976 bytes解码状态，原生x86 O2 12query每秒0.212–0.240ms（解码器单独，不代表SSC305全网络）。
复现：PROTOCOL.zh-CN.md；依赖已登记V1362/1364 TRAIN，select_check.py、render_check.py piper/kitten check、prepare_check.py check、observer.py check、train_margin.py、gcc C11共享库、evaluate.py baseline/dense/margin/margin_event、verify.py、aggregate.py、drift.py、bench.py。完整权重与语料私有归档；公开仅聚合、复用代码和测试。

代码复用：公开目录依赖已归档 bottleneck/ 的 bottleneck.py、bottleneck_runtime.c/.h、bn_runtime.py、test_bottleneck.py；复现本轮时将这些完全相同的文件复制至执行目录后按协议编译。私有ZIP已保留执行快照。
