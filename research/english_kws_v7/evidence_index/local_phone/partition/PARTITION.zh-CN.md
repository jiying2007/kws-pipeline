# V1358 同窗全标签条件竞争的真实联合训练
固定主线 6d61f15b1b9898f27c29a2e86303d8f8624db8a6，研究 staging b10cf5572e6e60a68f47915bc7b5cc876b1513dc；既有 V1356 23400 参数硬竞争权重 1c448c96708575e7deb2e5c28194f3264ec72ae266f9928c731cd6d22086eb73 为两个候选共同初始化。仅普通合成词研究，实际两唤醒词及真人数据不参与训练。产品验收仍暂缓。

## 科学假设
上一轮同物理段和相同非空标签段数 U 的全标签分区在 TRAIN 有误触抑制证据，但独立召回不足。此次将全标签同窗条件分数应用到实际训练，而非对原权重调阈值。参考 [Keshet et al. discriminative keyword spotting](https://www.isca-archive.org/nolisp_2007/keshet07_nolisp.html)、[Povey et al. LF-MMI](https://www.isca-archive.org/interspeech_2016/povey16_interspeech.html) 与 [Li et al. phoneme contrast](https://arxiv.org/abs/2412.20805)：真正任务竞争损失可区别于单纯声学 CE；本实现不等同 LF-MMI，不引入外部真人数据或付费模型。
 
精确 partition 延续 V1357 均匀标签、正整数 duration，允许重复段和背景标签，score = raw + T/U × min(0,raw-free)。torch 全分区可微实现，有限 sentinel 避免 −inf 梯度，实际数学校验包括小规模穷举、float64 NumPy parity、有限梯度、query 上界、raw-first 端点 hard mining 精确性；普通、-O、-OO 各四 focused tests。
 
513 TRAIN 最小对 / 1026 原始合成，重用实际 hash-bound 音频，重新确定性生成 clean、white5、body/context 局部噪声各1026，共4104 view。固定同 pair union mask、随机 guard 0/40/80ms 与 ±20ms jitter，冻结同训练 schedule。每条查询含等长、短、中、长、严格不同词近音，以完整期望载句子串排除碰撞；另真实 q 前后背景窗。名义结束到 +160ms 为正端点；背景在名义前后至少 80ms，并排除载句精确出现。按每端点 raw 胜出 duration (4/6/8/10 帧每音素) 固定实际窗口，条件组随后对端点精确 score 上界排序，原始组 raw hard。两组分别96步、16条/步，训练预算与样本相同。损失 = dense CE + .25 raw 正 + .25实际读法正 + .75实际读法负 softplus（门 .12）；这是不同目标和对应实际选择的组合，不单独归因于其中一项。 
 
## 独立评估
先冻结新12最小对24个普通词，去 stress query 路径不交叉历史词/路径；6 对意图、6 对非意图；两个合成根分别使用训练外 Piper659/660、Kitten Otis/Eleanor，载句 utter…slowly/repeat…gently 与声线耦合，不能单独归因声线。96原始/192 clean/white5 view，Piper 每条件4条未配准均保留，全部 span 有值，零 rail。固定 Parakeet TDT 192条真实推理只是独立观察诊断；名义 native duration 不等于标注真值。整流按固定顺序与200ms静音间隔拼接，实际回调比对名义完结与500ms窗口，固定cut，不在新板选门。

## 实际训练与独立结果
两组各96次更新，总192次、3072 examples、每组2172224 raw duration 格；条件组额外234011共享分区。相同 feature/schedule/lexical SHA。raw组 26.08s，条件组175.81s；并行其他任务，不作为独立 CPU benchmark。候选 SHA：
* raw_hard 773e1cc1e885d8c5a2deb4eaa8e4d3082d097b5b15092f9818fded1f1338ed96
* partition_hard 81068dae04bc43caad4829873add3b61bf5564023021b964e8b50e1c3851c870

TDT：Piper clean29/48→white5 23/48，Kitten38→21/48；成对同时正确8→6/24、15→8/24。每组192 body forwards和4实际连续流，共576 body、12 stream；每组372.75925s / 96 nominal intent；无真实产品 FAR。固定条件分数 bg_phone：

| 组 | .1 正/误 | .15 正/误 | .2 正/误 | .275 正/误 | .4 正/误 |
|---|---:|---:|---:|---:|---:|
| 基线 | 12/13 | 8/7 | 7/5 | 4/1 | 2/0 |
| raw hard | 4/13 | 4/6 | 3/3 | 2/2 | 2/0 |
| partition hard | 5/12 | 4/5 | 5/2 | 2/0 | 0/0 |

固定.2，新组相对基线误触5→2，召回7→5，FRR94.8%；相对raw训练3→5正、3→2误，但基线同分数召回更高，无法证明稳健正向晋升。.1 同cut12→5正，13→12误；不能靠调阈值制造成功。固定raw .2正误22/167、25/208、23/225；bg_frame .2为16/41、9/32、11/26；候选 raw 误触增加。名义 body .2 raw clean31/36/33 of96，noise18/15/11；条件 clean5/3/4，noise1/0/0。全部候选拒绝晋升，仅保存结构和失败证据。

## 实际梯度饱和诊断
固定 TRAIN schedule 每隔24步抽4批，每模型64条，上述条件实际 hard-window 执行192次 forward、30052共享分区；在各自相同选中物理窗上计算 raw 与条件负损失 score 方向导数 sigmoid(6(score−log(.12)))，不声称完整梯度范数。基线443、raw组445、条件组445负项；低于.001 raw slope205/209/189，条件 slope436/439/436（98.4%/98.7%/98.0%）。条件组负损失末16均值 .001975 vs raw .118229；强烈提示统一门限配尺度使负项失去训练信号。条件组正条件均值 -3.625，绝大多数负项已经极低；固定导数压缩不能被解释成场景误触已经解决。下代优先显式同 query/同长度正负配对及数据内校准的两类别损失，保持绝对 raw 正证据与开集背景，长度分层；不是放宽 V3 或在 CHECK 选门。

实际稀疏回放 .1/.15/.2 共享分区基线2175/848/380、raw组2152/974/403、条件组2511/1165/514，完整49498/49246/50278；普通/-O/-OO 共108次 fixed-cut callback 等价验证。仅低于门的 raw 上界裁剪，模型没有获得新部署资格。

## 资源与复现
同20秒 Piper prefix、12 query、x86 单线程 3次中位进程 CPU：基线/原始/条件模型 encoder 0.864/1.497/1.333 ms/s，raw+删除 9.003/9.928/9.421，完整分区 51.995/51.952/57.304，固定 .2 sparse 0.357/0.372/1.147。所有模型参数量相同；process RSS 含 Python/Torch/ONNX，不等同嵌入式内存。不同模型胜出时长分布与活跃窗不同，未见资源优化结论；ARM 真机未测试。

重现：将当前语义目录代码恢复为本地 v1358_partition，沿既有归档恢复 V1352 真实 TRAIN 与 V1356 frozen baseline、V1353 pinned observer、V1357 partition 代码及先前生成器。先 select_check.py、render_check.py piper/kitten、prepare_check.py，冻结新板；test_partition.py 普通/O/OO，mine_all.py；observer.py；evaluate_fresh.py baseline/raw_hard/partition_hard；aggregate.py 与 verify_fresh.py 同三组；compare.py、gradient_audit.py、bench.py 同三组。保存实际原 PCM/模型/逐条 trace 的私有归档，公共 GitHub 只有复用源码、聚合、基线及候选哈希、淘汰原因。Kitten 原图 stochastic，重渲染不可保证原 bytes，按冻结归档验证。
