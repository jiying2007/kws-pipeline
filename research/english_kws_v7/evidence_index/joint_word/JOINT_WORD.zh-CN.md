# V1337：完整词查询、五状态边界辅助与同时间窗负例

- Base（research staging）：`1331dbf3eb5774e7969d2cf869ed921ac665e10e`；冻结 main：`6d61f15b1b9898f27c29a2e86303d8f8624db8a6`。
- 非商业、普通词纯合成研究；没有真实目标词或人声训练，不改变 V3 或真实产品/SSC305 暂缓验收。预训练观察器只做推理。
- 参考：[Learning Audio-Text Agreement](https://arxiv.org/abs/2206.15400)、[No Word Left Behind](https://arxiv.org/abs/2602.08930)、[Sequence Discriminative Training](https://arxiv.org/abs/1808.00639)。借鉴完整序列和部分重叠负例，不复用论文声学训练数据，也不引用其结果为本项目能力。

## 实验设计
V1335/V1336 的 192 个普通合成原音形成 576 个 TRAIN 条件（clean/white5/white10）；125736 个 TRAIN 因果特征帧拟合均值方差。冻结新词6族、不同 voice/carrier，两 TTS 根共享历史模型，96原音/192条件、466.694秒。新同词控制6族、不同 voice/carrier，另96原音/192条件、463.8725秒。原始 PCM/hash/载句/名义音素与配对同噪声保留在私有证据。TRAIN/CHECK 音频 SHA、声线 ID、整词不相交。不把发生过的词尾融合认作声学上的确定边界。

48,630 参数、40维因果 25ms/10ms logmel，6层左填充深度卷积（dilation 1,2,4,8,16,32），每帧 LayerNorm，完整有序音素查询及其后缀、期望角色；共享音频特征和音频/查询乘积，输出独立匹配 logit 及五状态辅助。查询角色是期望而非实际；辅助同一真值训练在正负两个查询上，避免单边角色泄漏。对于真正相邻重复辅音，词尾归属未决，MATCH 正/邻词负监督在名义词体附近掩蔽、辅助记为 unresolved；无关查询仍为负，评估保持完整分母。词末元音/辅音标签为生成器名义标签，非物理真值。

前三臂同训练计划、初始化、384 updates/4608 clip instances each，3 queries/instance；固定 logit≥0 连续3帧，不调整 CHECK 门槛。模型只知道注册查询，不知道载句、声线、实际角色和后词。原指标首回调处于名义词起点到词末+500ms（宽窗口，仅对照）；补充严格词末释放和全暖流，无隐藏 warmup。全12查询首次释放同时并列判未决；任何无关触发单独计数。

## 前三臂与有界修复

|模型|新词正确查询命中/192|邻词误触发|无关单查询误触发|三查询严格成功|5状态名义正确|12查询首判正确|12查询无关触发/1920|同词新声源首判正确|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|whole_only|167|171|172|1|25|1|1738|1|
|whole_boundary|134|175|178|0|140|0|1755|1|
|energy_boundary|83|187|185|1|127|0|1869|0|
|hard_window（曝光修复）|124|137|136|1|147|11|1333|5|

边界辅助名义正确从25提高到140，但全词开放身份失败；能量对照127，真实重复64/64只证明学会名义未决类别。正确查询高触发不是准确率：whole-only 首选查询并列166/192，错误查询181/192有回调。seen词换声线/载句依旧只1/192首次正确，因此不能归因于新词单因素。
曝光后同样本时间负例独立加权，74,546正帧与149,092同时间负帧，384次真实额外训练；新词首判0→11相对边界臂，但无关触发仍1333/1920，邻词137/192，严格词末正确64/192。淘汰四个候选，不把修复当独立确认。

## 复现与保留

公开只保留算法、协议、聚合、测试及权重哈希；原音、完整帧特征、查询逐行输出、权重和教师缓存留在 owner-private 证据包。复现目录按私有 ZIP 中的工作区相对目录恢复两个历史来源及本轮两个目录；使用历史已冻结模型/依赖（Piper 10bb85e0…、Kitten a5632dea…、TIMIT 1a75f424…、Parakeet c71fb9dd…），不联网重新选择权重：
```sh
# 在工作区根目录，恢复 V1335/V1336 和固定模型依赖后
PYTHONPATH=deps:v1319_lexical/deps python v1337_joint_word/design.py
PYTHONPATH=deps:v1319_lexical/deps python v1337_joint_word/render.py piper
PYTHONPATH=deps:v1319_lexical/deps python v1337_joint_word/render.py kitten
PYTHONPATH=deps python v1337_joint_word/prepare.py
# 同样命令路径替换为 v1337_known_control （冻结独立种子）
PYTHONPATH=deps python v1337_joint_word/dataset.py
PYTHONPATH=deps python v1337_joint_word/train.py
PYTHONPATH=deps python v1337_joint_word/eval.py
PYTHONPATH=deps python v1337_joint_word/open_board.py
PYTHONPATH=deps python v1337_joint_word/control_eval.py
PYTHONPATH=deps:v1329_native_tdt/deps python v1337_joint_word/check_tdt.py
PYTHONPATH=deps python v1337_joint_word/check_timit.py
PYTHONPATH=deps python v1337_joint_word/teacher_aggregate.py
PYTHONPATH=deps python v1337_joint_word/stream_eval.py
PYTHONPATH=deps python v1337_joint_word/resource.py
PYTHONPATH=deps python v1337_joint_word/hard_train.py
PYTHONPATH=deps python v1337_joint_word/hard_eval.py
PYTHONPATH=deps python v1337_joint_word/test_joint.py
```

下一阶段更优方案：不是再增加整体查询 MLP 宽度或阈值扫描。采用有序每音素匹配+位置等权且带绝对证据的单调对齐；合成器时间信息仅作为带容错的训练监督，先在广谱普通音素路径训练、明确每位置缺失/互换/截短负例，再组装完整词 proposal，独立未决边界辅助仅用于已存在候选，不替代完整身份。位置证据与真实开放拒绝同时评估；使用真正新词、不同载句/声线以及更独立的根，冻结阈值和候选前再测试。不要重走仅裸 CTC/固定整体编码的已否决路线。

## 暖流严格时间审查（曝光补充）
24 条连续流总 515.36 秒、192 个名义 intent，8 条原音拼接+250ms gap，不重置中间状态，不隐藏启动回调。所有合格上升 run 都记账；没有人为冷却或提高阈值。词末至+500ms匹配、重复及早触发独立计数。

|模型|冷首个严格词末|冷任意后续run词末|暖流匹配|重复|提前|其他错误|总回调|
|---|---:|---:|---:|---:|---:|---:|---:|
|whole_only|53|124|124|84|153|4289|4650|
|whole_boundary|26|128|126|82|187|4967|5362|
|energy_boundary|23|139|134|136|199|7545|8014|

首回调只用词起点作命中会夸大完整词检出；不能把后续正确run当作首次正确。暖流其他误报极多，不可外推自然语音 FAR。hard_window未做暖流，单独标记 NOT_RUN。初次聚合字典键冲突导致 TypeError；修复后仅重跑该验证，原始失败日志保留。

## 资源与因果证据

每模型 48,630 FP32 参数/194,520 B；理论 acoustic 16,608 MAC/frame + 7,200/query/frame，双查询约 3.101 M MAC/s 不含 LayerNorm/激活/前端，历史状态仅卷积 24,192 B（不是峰值RAM）。单线程 Torch 100帧两查询整块读出 50 次：whole-only/whole-boundary/energy 中位 2.310/2.263/2.006 ms/audio秒，P95 3.713/3.871/3.574 ms，存在计算竞争；没有 C11 导出、硬件实测或发布。三个模型对 16 个实际特征前缀逐臂计算 max logit error 0、符号一致；32 个真实 PCM 前缀重新提取 bitwise 相同。测试6项普通、-O、-OO各通过。真实前端和 SSC305 仍 NOT_RUN。

## 双独立观察器实际回放

192 TDT encoder、23,990 joiner、1,056 固定格；192 TIMIT encoder、8,704 精确音素路径。共享名义两词窗口、TDT 已知载句、TIMIT 全句双向和全句归一化，均不是因果定位或真值。全部新 CHECK 原行保留，不以观察器结果删除难负例。

|条件|元音后续 TDT/TIMIT/双共同（24对）|相邻真重复（16对）|音节重叠（8对）|
|---|---:|---:|---:|
|clean|24/24/24|7/2/1|8/8/8|
|white5|23/13/13|1/0/0|8/6/6|

白噪真正重复对的 TDT 自由整词两角色正确0/16；同首音、融合和完整词身份不等价。保留未决类别，不把这一研究诊断设为 V3 产品同音规则或修改既有验收。

**阶段决定：四候选全部拒绝晋升。** 研究代码及证据 append-only 保存，main 不变。不能把局部名义标签或高正触发率当模型落地。下一阶段必须改变声学/查询连接方式及独立数据来源，而不是重复 MLP 训练。
