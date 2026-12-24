# 英文 KWS 统一研究证据索引

本目录是既有英文研究的**公共聚合导航与离线复现入口**，不是第二个数据 catalog、模型 registry、训练准入器或产品发布流程。它接续原有研究地图、R35、E1、G3/G4/G5 及 W11；历史原文、已有门禁和拒绝判定不可覆写。正式双唤醒模型仍独立；目前纯合成训练研究，产品及真机验收暂缓。

## 保留边界

- [index.json](index.json) 按科学假设和结果把 V8–V263 合并为 166 条记录（256 个阶段编号），而不是创建 256 个目录。明确的版本覆盖不等于逐份原始实验重新验收。仅存档及尚未核对的组保留 `INVENTORY_ONLY` / `UNREVIEWED`，不能推知成功或失败。
- `RESEARCH_BASELINE` 仅表示普通词研究比较基线；`RESEARCH_ONLY`、`DIAGNOSTIC` 不代表训练准入或模型晋升；`REJECTED` 保留明确负面结果，避免重复相同假设。所有历史声学样本均按已暴露开发证据处理。
- 公共索引只放阶段、聚合观测数、结论、下一具体操作、公开源码入口及 SHA。原始声源、音频、逐条转写、目标/近音逐条数据、私有回执、缓存、权重、完整运行记录、私有资产定位和许可材料**不进入 Git**。权利待确定资产仍只保留既有私有证据。
- 私有资产目录以不可变文件版本和 SHA-256 绑定，缺 SHA 时只能称已登记，不能声明字节已验证；文件名版本提示不是科学证据。原始 ZIP 无需复制到 Git；保留可复用脚本与试验、原始清单及恢复配方。历史归档不得删除或被新名称代替。

## 公共确定性核验

从 repo 根目录执行：

```sh
python3 -B research/english_kws_v7/evidence_index/verify.py index
python3 -B research/english_kws_v7/evidence_index/test_verify.py
python3 -B -OO research/english_kws_v7/evidence_index/test_verify.py
# 按现有 numeric-requirements 锁定 NumPy 的研究环境
python3 -B research/english_kws_v7/evidence_index/test_qbye.py
python3 -B -OO research/english_kws_v7/evidence_index/test_qbye.py
```

索引验证无网络、无模型、无私有数据。验证严格覆盖范围、完整阶段 ID、边界状态、公共链接和字段白名单；不验证历史实验结论为真。仅格式/字节/数值护栏通过，不能转为训练或产品许可。

## 私有复现工作流

1. 在有权限的私有工作环境中恢复原始档案和私有资产清单。使用实际已有的 `kws-private-archive-inventory-v1` 记录（每个 archive key、大小、SHA），不使用猜测的路径或当前最新版替换不可变版本。
2. 调用 `verify.py archive --manifest <private-inventory.json> --key <archive-key> --file <local.zip> --crc`。工具验证选择的本地字节、可选 ZIP 安全成员/CRC；不下载、不解包、不执行。没有 SHA、缺失/重复 key、错误大小或哈希均失败。
3. 保持原始计划/输入/weight SHA、环境/工具版本、运行输出、负面样本与分母；从合格原件恢复已有脚本或采用下方通用缓存回放。不得自动执行归档中的不明命令。没有真实结果则保留 NOT_RUN，已暴露回放不能称为新盲测。
4. `qbye.py` 用于重新计算冻结隐表示的相对 DTW 证据。输入是**私有** `kws-qbye-private-replay-v1` manifest，`features` 每项固定 opaque id、相对 .npy 文件位置、SHA；`comparisons` 每项固定 query、等量 own/alternate 参考、region（full/first/mid/last/duration）。工具独立校验特征维度、有限数值、SHA、路径、重复/同字节及自引用，使用与原 QbyE 诊断一致的最小累计代价路径与路径长度归一化方法。时长只代表帧数，等分窗口并非音素边界。它不加载模型、不生成音频、不做阈值校准、不输出训练 labels。
5. 回放必须显式提供私有 manifest、恢复根和**新的私有输出文件**，不允许写入已有结果。示例：

```sh
python3 -B research/english_kws_v7/evidence_index/qbye.py \
  --manifest <private-manifest.json> --root <recovered-private-root> \
  --output <new-private-result.json>
```

本轮用通用实现重新计算 V138 已保存的 24 个特征、180 行比较、600 个不同 DTW/时长对比，900 个距离/差值与原结果完全一致、180/180 相对排序一致（最大绝对差 0）。这是**缓存特征算术复现**，不是新前向、音频生成或独立声学验证。可移植的原始证据和该次命令回执仍在同一私有交付。

### 多层对比和单条诊断（V139–V142）
   
`contrast.py` 是新增通用研究数学模块：固定帧归一化、DTW 配对有向差、等渲染器权重、单条特征中心、训练内估计来源/声线扰动子空间、按普通词汇组平衡的渲染器截距。实际私有研究以冻结 WavLM-large checkpoint（SHA-256 `fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d`）为教师，新增 188 次真实前向、8208 帧。候选算法源码 SHA-256 `0be28188ff1b332255471801ec6daad9cc441d20ecbc90a1f4ac56a85d9b7`。相同 checkpoint/普通样本固定最终层+完整句基线。V139 48/48 跨渲染器相对配对及 16/16 新词汇对照，但单条绝对证据 V140–V142 均未达预设门槛。保留全部负面结果；私有原始输入与缓存/代码/精确报告身份分开归档。既有确认 V139 相同模型最终层与原 32 目标诊断缓存比较最大差 1.51e-4，非位级等价。无正式训练、无晋升、无 SSC305 实机。
   
仅允许已明确同源同内容的配对方向诊断，不是可运行的单条 KWS。所有例程接受特征，不读取原始音频或启动模型。对照层及音素目标标签必须来自显式私有 roster；源平衡不等于真实发音、独立数据或商业许可。

### 配对关系知识蒸馏及其反证（V143–V146）

`relational.py` 格式化跨渲染器、跨词汇的无自引用配对掩码、冻结序列长度的有向特征、显式停止梯度的 teacher Gram 损失。NumPy 为干净夹具 oracle；Torch 版实际用于普通 CTC 学生训练，显式执行 `python -B relational.py --self-test`（使用已安装的研究 Torch 环境）验证数值一致、padding 无梯度及教师 detach。主 CI 的现有 NumPy-only 环境运行同一模块 oracle 测试，不冒充完成 PyTorch 模型训练。

从 V102+24 25181参数原权重出发，3 臂固定 680 TRAIN 和额外96现有普通配对、264步/臂、11648呈现/臂、1079808帧/臂。Teacher WavLM 前向88次、8次复用，相对预检48/48；同预算控制 vs 硬与教师 Gram，普通304条开发错误1217 vs 1221/1221，严格完整序列均0。无声学晋升。32历史目标近音仅用于冻结回读，非目标训练；教师关系迁移和梯度投影预先门槛均失败，及时停止。

| checkpoint | SHA-256 (私有权重摘要，权重本体不公开) |
|---|---|
| Frozen V102+24 | `804c314959cbb4f772ecaf8bbf7df4b0af11893837c369a37c497b510776cd35` |
| CTC control | `113791829c9631d3ea37599a633909372681800305e203ff835b6ac1e0fd4e22` |
| Hard Gram | `937f27b616551b0bc5f8c86c00b0bce4456ab8378ae78401f8ea168a9bb8dc59` |
| Teacher Gram | `9abc00186a8e549dabde5f4d17f5e610e31fd99cede8af556e547b25c3e5c706` |

论文背景：[Relational Knowledge Distillation](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html)、[CTC segment KD](https://www.isca-archive.org/interspeech_2019/ding19b_interspeech.html)。本研究独立适配有向音素对比，不等同论文模型或效果。 

### 不允许悄然改写失败研究

`history-pins.json` 固定早先已公开的 V8–V142 的45项记录/135阶段规范化 JSON 前缀哈希和完整 Git commit。默认 `verify.py index` 检查所有前缀。添加新阶段时，同时从确切上一公开 HEAD 取旧 index，使用 `verify.py append --previous <previous-index.json> --index index.json`。原前缀必须完全一致，开头不能移动、拒绝不可改成通过，历史公共链接不可删除；新证据纠正旧研究时追加新的、有来源绑定的 superseding 记录而非擦除历史。当前真实从37cc622ecea3eb2145d3adb4841bb461d6eb5dc2的45项到49项，只添加4项。 
   
### 匿名声学单位与不确定性保留（V147–V154）

`acoustic_units.py` 提供源/utterance等权球面聚类、CTC去重复序列、同文本DTW中位时长参照、帧残差主子空间、固定排名后验，以及只接受确切官方量化器字节的无反序列化中心提取。V147直接聚类未达门槛，V148未运行；V149 38组×3渲染器规范表示通过普通开发筛查，原始同roster也有13/16，不能将扩展roster收益全归为对齐。V150完整三臂顺序预训练实际876更新，无候选晋升。

| V150 checkpoint | 25181参数 SHA-256（仅私有权重摘要） |
|---|---|
| frozen V102+24 | `804c314959cbb4f772ecaf8bbf7df4b0af11893837c369a37c497b510776cd35` |
| phone pre-CTC control | `1d1a84f6625390d38980658a6107595a9e18822c9f50c7f33903bc5131b4d182` |
| unit pre-frame | `c790a899dd78424fc76cb9d3af19dbc88e17368f79ea292607b32d36f6a851f8` |
| unit pre-CTC | `2d6e7340ff78fb9ae074849e03f477ac565c3476c4dc0df9943cd94b7fdaa21d` |

V151 官方公开 HuBERT 转换模型 SHA-256 `062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad`、官方中心文件 SHA-256 `4450dcbc90aa7d0553306a4b0fafef35c9b3c840468f02969273dfbb9db89a23`，精确128次真实前向，仅7/16完整离散序列，无晋升。native fairseq 与转换特征未独立做位级回读。原始资产不发布至本仓库。

V153相对开发证据显示保留 top4 不确定性可改善固定DTW。新增 `lattice_ctc.py` 实现确切加权 CTC 目标格，教师每个目标位置权重仅在新发射时计入一次，支持 blank 和重复标签，含独立小规模穷举 oracle、硬CTC数值与梯度核验。显式执行 `python -B lattice_ctc.py --self-test` 使用现有 Torch 环境。8个真实普通合成训练clip的有限梯度检查通过，0优化更新；仅数学工程预检，不代表软单位训练有效。候选代码 SHA-256 `7ae5d598f68d6903fc7a6ed412a4be7320925594125fceda961fe82b9d433a4c`。公开 CI 中 NumPy oracle 与 fixture tests，不冒充 Torch 实际微调。

参考：[HuBERT](https://arxiv.org/abs/2106.07447)、[CTCBERT](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/11/icassp23_ctcbert.pdf)、[官方 HuBERT 量化资源](https://github.com/facebookresearch/fairseq/tree/main/examples/hubert)。本轮独立数学实现、因果学生及弱标合成实验并非这些论文系统。

今后新阶段在同一 `index.json` 追加或按原证据补全 metadata-only 项；公共树不创建每轮目录。私有清单补实际归档、版本、hash、运行收据，合格的代码复用或修复才随独立 PR 进入仓库。确保完整历史拒绝原因及原件不丢失；不凭索引的新名字重复已完成实验。

### 加权备选格与共享规范序列的等预算反证（V155–V159）

新增通用 `batched_lattice.py`：不同输入/目标长度的精确稀疏加权 CTC，填充不贡献梯度、重复目标需正确 blank 分隔、不可行路径拒绝。真实8条原TRAIN标量与批处理的前向差0、logit梯度最大差1.192e-7；单次测量0.684秒对2.512秒，只代表主机训练损失，不代表设备推理。 `lattice_diagnostics.py` 提供独立 NumPy 前后向路径后验质量，穷举校验；其固定rank权重是路径先验，不等于教师校准后验。 `shared_units.py` 提供固定码本的同文本共享序列、排除query源的检索筛查，拒绝不完整roster。真实114目标和114检索结果完全复现 V158。

| 相同预算对照 | 普通开发错误（2088参考phone） | 双向配对（152） | 完整词（304） | 独立权重SHA-256摘要 |
|---|---:|---:|---:|---|
| V150 普通phone预训练 | 1207 | 120 | 0 | `1d1a84f6625390d38980658a6107595a9e18822c9f50c7f33903bc5131b4d182` |
| V150 帧单位CE | 1194 | 121 | 0 | `c790a899dd78424fc76cb9d3af19dbc88e17368f79ea292607b32d36f6a851f8` |
| V150 硬单位CTC | 1229 | 117 | 0 | `2d6e7340ff78fb9ae074849e03f477ac565c3476c4dc0df9943cd94b7fdaa21d` |
| V155 软备选格 | 1229 | 119 | 0 | `734bde3fb5d9ba8d4e92ad3749306f298339a0c6c7c0a671aebc3d872e81cead` |
| V159 共享规范序列 | 1222 | 114 | 0 | `ab8f1fe6f6bdca8eccc91808ceaabd1a49eb5f80a2611d04ce9766757c22ec36` |

冻结开始权重 V102+24 SHA-256 `804c314959cbb4f772ecaf8bbf7df4b0af11893837c369a37c497b510776cd35`。本轮两臂实际584更新、24,496训练呈现、2,274,776帧；各114原始普通预训练+680普通微调，无新的原始音频、目标/近音TRAIN或教师前向。两臂对照严格同初始化、mask、presentation SHA `0f0674e1c595af55afd314ba2190acf31d85917419208b5548d4b21d6509268f`，保持25,181参数和原phone head复位。V155、V159候选皆未晋升；历史目标意图零散结果不足以取代完整词门槛。

V156发现38组同文本三源硬run数全部不一致，32/38跨度≥2；训练后rank1条件路径质量仅42.19%，rank2不低于rank1的位置470/1733，说明优化格似然不保证复制教师秩。离线均匀重加权不是匹配训练对照。独立完整序列监督仍缺失。V158共享规范序列在固定码本的TRAIN传导型检索由78/114到86/114，114/114可行，38/38唯一；真实V159仍未达到普通DEV晋升门槛。这是不同假设的否证，不是再次扫描rank权重或仅改解码阈值。

方法背景：[Graves 等 CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf)、[Moritz 等 Graph-based Temporal Classification](https://arxiv.org/abs/2010.15653)、[Graph-based sequence transduction](https://arxiv.org/abs/2111.01272)。GTC的整序列标签图与本轮每硬位置备选格/单共享硬序列并不等价。论文结果不替代本项目实验。

复现：从所有者私有归档恢复精确V149 114条特征、候选/冻结权重、680 TRAIN及304 DEV清单与WAV；使用归档内计划、训练脚本、两臂原始日志、六组逐条结果及SHA-256清单。在公共统一目录运行 `python -B -m unittest discover -p 'test_*.py'`；Torch可用时包含批处理loss/梯度测试，否则只运行NumPy及其余工程测试并显式skip Torch。已在本地主机正常、-O、-OO各63测试通过。独立原始输入、具体行级诊断、私有归档定位符和候选权重不上公共GitHub。最新历史pin来自 #948 精确HEAD，57记录原前缀不得修改，追加5记录。实际产品验收保持DEFERRED，SSC305未运行；结束匿名单位微调分支，恢复到独立完整词声学标签可靠性主问题。


### 稠密音素观察器与冻结语音大模型直接全序列音素读出（V160–V167）

真实接入官方 [MBFA-Latin](https://huggingface.co/Tabahi/mbfa-latin) 14,870,965 参数、AGPL-3.0 技术研究；公开模型 revision `9d2f33865b9b101e9f17792f1ebb0b33940ecf18`、safetensors SHA-256 `82be1de02af4430cd5358ee290424252e3a3f35a366cc05ebabdcd83b22f2d05`，源码 [c703cf08fd8a33112eecda2871aba6a03a0a655c](https://github.com/tabahi/bfa_models/tree/c703cf08fd8a33112eecda2871aba6a03a0a655c)。原生窗口和有效帧，160次真实前向，25,744个5ms帧；无强制文本对齐用于开放结果。V160初始复合双元音映射不符作者英语 [dictionary](https://github.com/tabahi/Standard-G2P/blob/00eaa210d58645635461ddbd1de5f0501b262c54/dicts/eng-us.tsv) 和 [segmenter](https://github.com/tabahi/Standard-G2P/blob/00eaa210d58645635461ddbd1de5f0501b262c54/standard_g2p/gold_g2p.py)，V161仅按实际分词定约对同批精确后验读回，保留先前诊断不改写。修正后开放完整普通0/128、配对20/64，未过门槛。原作者对齐边界指标不是开放音素串真值。未将第三方权重、源码或商业使用许可引入产品。

新增可复用 `dense_phone.py`（不含CTC blank的开放最短段Viterbi、完整候选条件分数），`open_ctc.py`（完整标签表、无LM固定宽度CTC开放prefix beam），`phone_probe.py`（offline frozen-feature线性/MLP头、变长输入及CTC完整目标损失）。穷举校验、无有效路径失败关闭、重复标签、padding梯度。V162两臂320行原缓存公开工具读回的预测与margin完全一致。正常、-O、-OO各70项真实本地测试通过；Torch缺失时显式跳过Torch专属测试。

#### 同一普通DEV原始音频（128行、824 ARPAbet参考音素、64双向配对）

| 模型/读出 | 训练普通语料数 | 错误↓ | 完整词↑ | 双向配对↑ | 权重SHA-256 |
|---|---:|---:|---:|---:|---|
| 冻结小学生 V102+24 | 历史 | 549 | 2 | 50 | `804c314959cbb4f772ecaf8bbf7df4b0af11893837c369a37c497b510776cd35` |
| V162 WavLM L24 线性 | 202 | 358 | 10 | 64 | `f06e029ebb3c68a925a8302382a7fd5cfb51e2c3719f9faa609fc608d723ad47` |
| V162 WavLM L24 MLP | 202 | 344 | 6 | 62 | `ce3f6e3f9390d163c1a38bb00a7dfcd3f9f60ffda014820a62f790491a17e926` |
| V165 WavLM L24 线性扩展 | 552 | 324 | 7 | 64 | `ad408991113bbba0b592d698ce22595ab0f26aab326d20ef5953ccfa43c10a37` |
| V166 WavLM L12 线性 | 96 | 752 | 0 | 57 | `9d15c1675f7a80b1ce5afdba011fe75faaca5e8cddbb24e11ab852b560a3cc3d` |
| V166 WavLM L24 线性 | 96 | 935 | 0 | 51 | `2412d55f06d733040a593e31610b76f90c0a76d73982d8f04b9aaaca9413b944` |

V162 202条（50尾词）两臂各432优化更新、9696呈现、438336帧，冻结原WavLM最后层、仅学习完整phone readout。普通DEV尾词与TRAIN互斥；Flite/VITS渲染器互斥，Magpie源/声线并非完全互斥，不能称独立产品验收。V163无LM固定beam32线性greedy→beam完整10→9/128，119/128参考路径确切概率低于beam最佳；MLP6→6、122/128参考路径低于最佳，排除greedy搜索为主要问题。不调阈值或降低原准入门槛。

V164扩展552条、70个普通尾词，实际350新冻结WavLM前向（16455帧），202精确缓存复用。V165固定V162线性初始化/归一化、每轮源数70/70/62、432优化步骤/9696呈现；实际444972帧（不是完全相同帧预算），循环覆盖552真实原始TRAIN，16–20次/样本。V166层12/24固定96条、相同seed/更新和帧，分别训练严格96/96及84/96，开放开发严格均0。两层失败并未证明前者无局部声学信息。

V162/V165/V166预登记：完整普通至少64/128且每源12/32，双向配对至少48/64且每源12/16；所有真实结果按原标准解释。V165门槛未通过；不将目标近音意图结果视为KWS事件/自然FAR或合格模型。完整词真值仍需要独立发音和声源资格。物理SSC305与真实产品验收保持DEFERRED_NOT_RUN。

调研比较：[An Empirical Recipe for Universal Phone Recognition](https://arxiv.org/abs/2603.29042) 与 [PhoneticXEUS model card](https://huggingface.co/changelinglab/PhoneticXeus)（CC-BY-NC-SA-4.0，不用于当前产品相关候选；未下载/未运行），[KoelLabs English XLS-R](https://huggingface.co/KoelLabs/xlsr-english-01)（访问受限，未请求/未运行）。公开大模型基准不能代替当前完整词、跨源独立证据。

所有者私有归档保存新160个稠密后验、350个冻结WavLM特征、完整原始日志、固定输入清单、训练权重、SHA、每项拒绝原因和复现脚本；公共仅聚合及自研通用代码。固定上一公开62条历史前缀，追加V160–V167八条。公共测试在此目录 `python -B -m unittest discover -p 'test_*.py'`，含可选Torch测试。新结果不得追认缺失的真实语音、产品资格或真机性能。

V167扩大普通读出后的固定开放beam32复验：普通完整7→7/128，参考完整序列低于开放最佳121/128；32目标近音意图完整10→7/32，参考低于开放最佳25/32。V165目标意图相对配对16/16，greedy严格目标正类5/8和2/8，近音严格2/8和1/8；不是实际唤醒事件或独立标签真值。

### 完整词退化与重复音素首进入状态核验（V168–V169）

V168 对同一 128 条普通词按原始波形哈希与完整参考序列精确匹配。3 条保持完整、7 条从完整退化、4 条恢复完整、114 条仍错误；61 条编辑改善、32 条退化，净减少 34。退化的 7 条全部位于两个 VITS 开发组。固定读出 116 次、精确 CTC 序列评分 5,010 次：7 条退化全部存在优于参考的开放路径，5 条重复反事实优于参考，焦点替换反事实 0 条，不能把相对配对等同于完整词识别。

V169 在全部 16 条末尾单 T 的普通开发样本上进行 48 次 WavLM 实际编码与 160 次固定读出，0 次优化。原始缓存复现最大偏差 0。采用固定 3200 样本右侧零填充，分别锁定原始输入归一化与重新归一化，在原始帧计数/全长上独立计算精确参考与重复序列质量。候选原始重复更高 9/16、固定归一化原始帧 9/16、全长 8/16，生产归一化原始帧及全长均 8/16。四条已曝光末尾重复退化中三条补零仍无法逆转，第二个 T 首进入分布的中位数位于原始结束前 6–7 帧。不是统一的尾部附加帧错误；禁止直接禁止重复音素或根据已曝光样本调补零。

`ctc_entry.py` 使用合法 CTC 状态图的前向与后向质量计算首次进入，排除自循环重复计数；精确质量对照独立穷举短序列、真重复的数学控制及确定 blank 尾控制。运行 `python -B -m unittest discover -p 'test_*.py'`；本地 74 测试通过。原始权重、缓存和逐行诊断仅在所有者私有精确归档；公共索引保留聚合、权重 SHA、报告 SHA 和否决理由。未建立实际真重复独立声学控制，未改变门槛，未晋升教师或模型。下一步为新词汇、新声线和新渲染器的独立普通完整词对照，不在曝光数据上修正输出。

### 训练成熟度、额外词汇/声线评测及同文本跨源统计正则（V170–V172）

V170 从 V162/V165 已冻结读出续训，重置相同优化器并匹配每个追加批次声源位置、700 更新与 16800 呈现。宽组 552 条每条累计恰 48 次，窄组 202 条累计 117–138 次，训练完整序列提高但跨源开发错误变差：358→432 和 324→387；否决用增加训练轮数解决泛化。

V171 独立于两组训练与 V139 的历史普通 VITS 词汇、声线（不表示项目级盲测或独立音素真值），256 个精确输入、8 声线、64 尾词、128 配对，256 实际编码及 1536 固定读出。完整序列分数 V162/V165/V170窄/V170宽/V172控制/V172正则 13/28/12/24/26/35，配对 119/124/118/121/122/125，均未达门槛。

V172 采用与 [MixStyle](https://arxiv.org/abs/2104.02008) 机制相关、但限制供体为相同完整文本及标签、不同渲染器的声学特征训练增广。两臂同初始权重和相同 230 更新、5520 呈现、255870 有效帧，候选恰 2760 变换，无额外参数；不对评测特征操作。V139 候选完整 9 对控制 5，错误 371 对368；V171 完整35对26，错误644对657，但 V165 的627仍更少。未过预登记无退化门槛。保留 feature_style.py 与独立均值、方差、有效帧和异常控制测试；本地统一测试77通过。方法背景见 [Synth4Kws](https://www.isca-archive.org/syndata4genai_2024/zhu24_syndata4genai.html)、[TTS数据与真实分布差异](https://www.isca-archive.org/interspeech_2023/minixhofer23_interspeech.html)。以上研究原始输入、权重、逐行指标及缓存仅私有归档，公共索引保存聚合及SHA；未晋升模型。

### PhoneticXEUS 非商业隔离音素观察与开放序列核验（V173–V174）

仅在独立非商业科研范围内开展：[PhoneticXEUS 官方模型卡](https://huggingface.co/changelinglab/PhoneticXeus) 指明 CC BY-NC-SA 4.0；固定 revision ed64f14aeb0e903a80a825cf67a079aa8f93d3ac。Bharadwaj 等，[An Empirical Recipe for Universal Phone Recognition (arXiv:2603.29042)](https://arxiv.org/abs/2603.29042) 的 SelfCTC 架构、PFER 论文指标不等于本项目的完整词计数。官方安全张量 2,300,089,432 字节 SHA-256 ad58bf20a60e9d0380327bd8b2d0e8e90a9b8de2adccbfb479f9b21ea85eda18；校验完整来源文件、严格装载 574,999,596 参数，禁用远程自动代码执行和不安全 pickle。32 条普通历史合成样本、8 声线、4 组，共 1305 帧。两种 IPA 映射在实验前冻结，规范完整4/32、编辑96/254、相对14/16；备用完整0/32、相对14/16。均未过预登记门槛。V174 对原始后验全 428 类开放 beam32：规范完整不变 4/32，编辑90/254，28/32 的参考精确分低于已找到的开放候选；备用完整0/32。仅为历史开发声学诊断，不是独立发音真值，不用于监督标签、蒸馏或产品模型。未引入模型权重、上游源码、后验或逐条诊断到公共仓库；仅保存归属、许可和可复现聚合结果。商业化须另行确认所需授权，不因当前为科研而推定获得商业许可。

### 发音特征观察、粗细路径监督与条件证据融合（V175–V180）

V175 非商业隔离诊断使用显式 24 维 PanPhon 特征编辑（未知 token 不删除、单位插删），参照 [PRiSM](https://arxiv.org/abs/2601.14046) 和 [PanPhon](https://github.com/dmort27/panphon)，不等同其人工标注外部基准。V173贪心/V174开放/V165的同意图特征错误率21.57%/16.88%/21.64%；Flite开放44.90%远高于神经源。核对细音素和发音属性不同指标，不能以属性距离替换完整词门槛。

V176 本地安全张量严格加载 [PhonoQ-2.0 English](https://huggingface.co/abnerh/phonoq-2.0-english)（MIT，revision 1f106640a00bbaa935d9c7f9115016f5c8d4d7f2），328,098,198参数，1,312,453,688字节权重 SHA-256 acd29802882f353c035c12441ebe015649959b5b7d29f2b99cf953e73bae738d。对应 [Multilingual Phonological Feature Recognition with Self-Supervised Speech Models](https://arxiv.org/abs/2605.25596)：Hernandez, Arias-Vergara, Liu, Maier, Pérez-Toro。仅下载并核验架构与安全张量，不加载 pickle、远程执行代码或额外底座权重；底座配置精确固定。普通32预筛方式完整23/32、相对15/16；延伸64方式完整47/64、相对32/32。96实际前向3725帧。该研究只支持方式辅助证据，不是完整音素真值；谱系为XLSR eSpeak CV，不能把源和观察器独立性夸大。

V177 以细音素CTC为主，辅助确定路径语言在去blank后合并连续相同方式类别，用实际24条训练样本验证路径质量上界并保证全批次不反转。230次真实优化与V172控制匹配5520呈现、255870有效帧；两开发面板均未达完整词门槛。无观察器后验或非商业资产蒸馏。V178和V180固定跨帧几何下两种条件融合：保留CTC blank概率，再分别保持所有方式类总概率，使用部位/清浊/元音高低前后条件证据；每轮192实际读出，未调权重或使用目标标签。V179证明在独立方式完整70/96中61条仍有细音素错误，融合令方式正确数20→30但细音素完整仍9。V180 V165细音素错误236→220，完整9→11/96；辅助候选次要诊断错误259→234，完整8→12/96，未过主研究门槛。禁止用细音素/方式签名碰撞创造独立真值。

复现通用代码和独立数学测试在统一目录；92项完整本地自动测试，新15项在正常、-O、-OO通过。原始权重身份、准确后验及逐行证据按许可范围隔离私有存档；GitHub保留本项目原创通用算法及聚合报告、不上传上游模型代码、参数、训练目标文本或后验。所有产品及端侧模型硬门槛不变。

### 新物理合成原始元音对照、局部读出与CTC对齐锚点（V181–V189）

V181 核对 23 个普通合成语料清单及 1768 个本地唯一精确波形，没有同上下文主重音 IY/IH 最小对照。对照项目中的融合归一化数学回归也证实：同方式同特征因子不改变逐帧相对赔率，但仍可改变完整 CTC 路径排序，不能以全词波动宣称元音身份学习。

V182–V183 获取既有公开 MIT 原始物理合成材料，不重新合成、不导入真人语音。出处：[VTL Speech Landmarks Dataset](https://huggingface.co/datasets/mcamara/vtl-speech-landmarks)，发布方 mcamara，revision 6d817cc306af2f511c443fa49282476f6c2a6e77；[Pink Trombone English Phonetic & Landmark Dataset](https://huggingface.co/datasets/mcamara/all-words-in-english-with-pink-trombone)，同发布方、revision 6dd4f88871a3668668b19c36fa1906591d08efae。VTL 初始候选资源缺失，按公开元数据锁定可用13个紧松元音词对及2个非碰撞控制，共30原始。Pink 只读16个分片公开元数据和词/声线列，共1915013字节，选一个分片807496841字节，父 SHA-256 4baef16f0041543d7ace026cf6d3919d640c08c2180d2993205777d1ef17f514，严格验证后取28个嵌入无损原始，两配置共14词对。未访问真人录音或重新生成音频。

V184 两个物理合成源共58音频，固定音频自身区域及双LPC阶数多位置测量，盲式方向对照27/27 IY/IH及2/2非碰撞控制；时长仅10/27方向一致。V185 两固定细音素读出在23个可评分碰撞对上仅4/23、6/23；V186隔离非商业PhoneticXEUS 58实际前向，碰撞1/27，未准入。

V187 实际用6词对、12个VTL音频训练三个固定岭回归局部读出，另外VTL7对和Pink14对均词汇独立于训练；Pink亦渲染器独立。冻结WavLM局部特征真实训练模型在两留出组均逐对且双侧正确7/7与14/14。F1/F2对照相对7/7与12/14，时长对照0/7与9/14。这是局部普通元音科研模型达标，不代表完整词或唤醒模型达标。V188 在不改变IY/IH总质量及其余概率的前提下引入局部赔率，完整序列仍不稳定。V189 条件路径精确诊断：36可评分留出音频使用局部读出替代赔率，V165锚定相对18/18、无限制相对4/18，目标音素触及独立区域的条件质量总体中值约0.00155；正确局部表示与完整词CTC时间对齐之间存在差距。约束路径不是开放识别，不用于阈值优化或晋升。

通用盲式测量、质量守恒细音素对修正和精确锚定路径算法及测试已入统一框架。99项本地自动测试通过，新测试正常、-O、-OO通过。原始音频、精确缓存、权重、失败获取及元数据/逐行证据保留私有可复现归档，非商业模型输出单独隔离；GitHub仅公开聚合与通用原创代码。当前阶段真实完整唤醒模型仍未晋升，产品验收保持暂缓。

### 条件锚定训练与新物理合成源反事实（V190–V193）

`batched_ctc_anchor.py` 提供可微、变长批次的双标志 CTC 路径子集精确概率；参考总质量与 Torch CTC 一致，子集不超过参考总质量，padding 梯度为零；真实训练用于验证条件锚定损失，而不是修改开放解码。运行 `python3 -B test_batched_ctc_anchor.py`（需要已安装的 Torch，缺失时明确跳过）。V190 两臂同 V165 父、100 更新/臂，普通 2400 + 局部 400 呈现；V190 控制和额外锚损失各新源相对10/18，完整0/36，额外损失迅速趋零、无净增益。

V191 复用精确同一 MIT Pink Trombone 分片（无新音频生成），独立词汇和音素掩码11组22条中9组18条获固定盲式元音方向支持并执行18次 WavLM 推理639帧。V192 同100更新与相同普通/局部呈现数，将每步一个VTL配对替换为新男性Pink配对；相对10/18→7/18，Pink4/12→7/12、VTL6/6→0/6，尽管新留出编辑147→105，完整均0。旧组损失亦增加，不晋升。Pink同渲染器男性是留词、女性另有渲染配置变化，不能声称全新引擎。V193 对同36留出行执行三头108前向，独立区域锚定相对皆18/18，但无约束完整相对10/10/7，混合头条件锚定质量中值约0.000043，而控制约0.928。证据表明局部音素身份已改善、跨源完整时序未解决。参考 [Constrained CTC alignment](https://www.isca-archive.org/interspeech_2022/teytaut22_interspeech.html)、[Less Peaky CTC](https://arxiv.org/abs/2406.02560)、[W-CTC KWS](https://www.isca-archive.org/interspeech_2025/kim25d_interspeech.html)，数学实现独立于论文，实验不宣称复现论文效果。

原始计划、输入哈希、精确控制及候选模型摘要、逐行证据与复现脚本保留在私有证据目录对应档案；统一索引新增4条且历史92条原文不变。所有实际拟合仅普通合成词，不是正式唤醒训练与产品验收。

### 独立时间预测及完整序列的边界（V194–V199）

V194 三个实际岭回归区域读出（相位、VTL-only、VTL+Pink），保持词汇留出不变。混合特征区域 IoU 在 VTL/Pink 为0.849/0.705；使用预测区域、不使用测试真值，借助 `region_gate.py` 质量守恒门控固定 0.01 衰减，V190控制相对10/18→15/18；真实区域oracle为16/18，仅说明反事实空间，完整0/36。V195 同宽且两个参考路径皆可达的错移窗口对照支持真正区域的相对作用（35可比条中控制33、混合31）。V196 对历史完整载句832真实头前向：普通编辑部分下降，但含IY/IH载句严格完整从22→18和19→14；拒绝直接上线。
V197/V198 分别在完全相同V192调度下各100实际更新；外区间质量惩罚降低相对区分，全音素弱事件辅助提高7/18→11/18但完整0/36，已有载句退化。事件预筛保留7组14条，2组量化帧碰撞对称排除事件辅助；发布方合成事件不是独立真值。V199 对四个固定研究头原36留出行的非焦点投影仅0/1/1/0完整，证实完整词失败并非焦点元音的单一问题。
`batched_ctc_anchor.py` 修复连续重复标签的总参考及锚定子集可达性检查；增加714种单帧锚点组合与标量DP对照、2个明确不可达反例。没有证据表明此前实际实验被边界bug影响。新增通用 `region_gate.py` 及独立数值测试；本地完整107项用Torch研究环境在正常、-O、-OO均通过。保留前96条原始记录，增加6条聚合记录。文献参照 [Less Peaky CTC](https://arxiv.org/abs/2406.02560)、[Guiding CTC Spike Timings](https://arxiv.org/abs/1904.08311)、[Transitional Objective Learning](https://www.isca-archive.org/interspeech_2026/krysinska26_interspeech.pdf)，未宣称复现其数据、模型或指标。私有精确模型、计划、逐项回执和复现命令按旧归档索引保留；无正式目标训练、无晋升、无产品验收。

### 多相位时间栅格与独立释放事件证据（V200–V206）

V200 对64个既有合成音频执行192次额外冻结WavLM编码，2517个原生帧、7636新相位帧；`phase_grid.py` 将实际偏移输入与等长最近原生帧控制裁切到相同5ms中心格（9876帧）。不改变原25ms感受野，无设备实时性含义。V201 四旧头768实际前向；多相位直接开放解码显著退化，弱事件时间碰撞减少不等于新声学可分性。V202 两臂各100实际更新、2400普通和400局部呈现；帧率与弱事件预算相同，真实相位相对7/18对重复6/18、编辑131对111，原生回退相对0/18，完整0/36，否决。V203 42个Pink原始音频中62个弱发布塞音释放，独立波形谱通量检测62/62、等宽错位45/122，真实峰60/62优于所有错位。V204 同密度、同预算100更新，仅校正22个训练发布释放事件的瞬态位置，其中17个5ms栅格变化，仍无完整词晋升。V205 全波形检测676候选、62匹配，位置误差中值2.98ms但匹配比例9.17%；其余为未知而不是已证实误检。新增 `event_match.py` 最大基数、最小时间误差有序一对一算法及测试；不能把声学瞬态当音素真值。V206 同原生长度池化288实际头前向，四头完整/相对无一致增益。113项本地测试正常、-O、-OO均通过。参考 [wav2vec 2.0](https://arxiv.org/abs/2006.11477)、[Lower Frame Rate Neural Network Acoustic Models](https://www.isca-archive.org/interspeech_2016/pundak16_interspeech.pdf)、[Time-Resolved Probing](https://arxiv.org/abs/2611.11249)，本项目是独立反事实实验。所有缓存、逐项回执和权重保留私有，公开仅通用原创代码、数学测试及聚合科学证据。未训练目标/近音，未达正式模型晋升或真实设备验收。

### 核心辅音物理证据、跨渲染器参考辅助与完整CTC反证（V207–V216）

V207 在固定已验证的 Pink 分片恢复92原始波形46匹配对，VTL精确路径取得45个原始WAV、14组完整配对，伴随时序零整对；未获取的文件保留负回执。V208 以固定弱事件中心独立测量3个25ms窗，R/M物理方向15/16、V/B30/30；`consonant_cues.py` 通用能量归一化与数值测试。V209/V211 120次真实冻结编码5250帧；Pink训练16普通男性配置、44词汇家族留出，VTL10词汇与渲染器留出，无完整独立时序。V210 16分片元数据仅约1.41MB，初始V/B 22、R/M16词汇×配置单元，原件未取；首选V/B两分片16单元1.573GB。V212 Pink局部两岭探针绝对44/44、VTL参考辅助时间绝对3/10和双侧0/5；V213 两同预算候选实际200更新，Pink相对10/22→12/22、VTL4/5不变，严格0/54。V214 新 `paired_timing.py` 固定谱包络有序DTW，仅同词参考辅助时间映射，非独立检测；VTL5/5物理方向对比例映射3/5。V215 两原有冻结头108次实际完整序列前向，严格0/54。V216 不使用评估数据调阈值，训练类均值固定中点，活跃窗口中位数源归一化在VTL小规模参考辅助面板10/10绝对、5/5双侧，Pink38/44；WavLM探针在VTL仅3/10。此为有价值的有限源物理因子实验，不是完整词或真实唤醒晋升。118项本地测试正常/-O/-OO全过。参考 [Acoustics of American English /r/](https://pmc.ncbi.nlm.nih.gov/articles/PMC7297543/)、[labial consonant identification](https://pmc.ncbi.nlm.nih.gov/articles/PMC3356321/)、[Pink Trombone Dataset](https://huggingface.co/datasets/mcamara/all-words-in-english-with-pink-trombone)、[VTL Dataset](https://huggingface.co/datasets/mcamara/vtl-speech-landmarks)。公开仅通用算法、聚合结果与摘要，原始音频、精确实验记录、训练权重和逐行证据均在私有证据清单。无真人、目标近音拟合或产品/板端验收。

### 初始核心辅音、时间捷径及开放完整词（V217–V229）

V217/V220 两次各两份官方 MIT Pink 完整父分片SHA核验，64条原始初始R/M与V/B普通合成波形（每组8词汇家族、16声线对）；不是两个渲染器。V218 三窗覆盖32/32、三参考量相对皆13/16；仅分母减半使相同样本提高约3.01dB，非声学改善。V219 对称修剪弱持续摩擦/闭塞（排除释放）16/16；V222 R/M名义保持0/16、定宽转换中点16/16、前元音4/16，名义时长R短于M16/16。新增通用 `onset_cues.py` 负责明确边缘覆盖、活跃样本参考、区间谱带能量；离线非因果，不生成语音。V221/V222 64次真实冻结编码2512帧。V223 独立音频活跃后固定窗初始留出16/16相对，但弱中心偏差大；V226 +80ms仍16/16、+160ms13/16，不能声称准确定位。
V224 两局部岭拟合32/32，时长单阈值同样32/32。V225 从V165三臂各100更新相同帧和呈现数，弱整词CTC / 同权硬局部标签 / 同权固定物理软目标对照；32初始留出相对均16/16、严格0/32、错误111/110/116，物理无额外完整词收益。V227 两旧头64前向严格0/32；V228 固定60ms原始片段48真实前向144帧，两拟合相对16/16、绝对30/32；消除整词长度但不排除局部合成时序捷径。V229 三头96实际前向无目标词词典beam32，完整均0/32，三头各32/32参考概率低于竞争序列，删除焦点类别的诊断投影仍0/32完整。122项本地测试正常/-O/-OO全过。参考 [nasal manner cues](https://bpb-us-e1.wpmucdn.com/blog.umd.edu/dist/c/619/files/2019/11/journal_pruthi_espy_sc_04.pdf)、[labial consonant identification](https://pmc.ncbi.nlm.nih.gov/articles/PMC3356321/)、[multi-task CTC feature reconstruction](https://www.isca-archive.org/interspeech_2019/kurata19b_interspeech.html)。此为独立适配的合成科研，不等同论文数据或真实发音验证。原始波形、精确缓存、权重和各失败回执留私有，公开统一索引仅聚合及原创通用代码。无目标/近音拟合或真实产品门槛变更。

### 可变时长完整分段模型、全音素身份及覆盖（V230–V239）

新增 `segmental_readout.py` 采用1至12帧固定均匀时长先验、段均值logits、完整参考路径边缘化并按所有时长分割质量归一化；blank段空输出、重复相邻非blank段独立发符号。数学穷举及梯度、变长padding、重复完整输出、开放segment prefix beam均有自动测试。V230 复用已真实训练的CTC控制，分段与等权混合两臂各100新增更新、2400普通/400局部呈现完全匹配。分段头初始32 Viterbi错误54，严格2/32（CTC控制111、0/32）；历史载句严重欠输出（V231）和完整回归，不能晋升。V234 固定分段beam32初始50错误、2/32严格，VTL29错误、0/10，42真实前向；非解码宽度即可解决。
`ordered_pool.py` 提供弱事件时间最小平方偏差有序互异栅格与固定分段池化。V232 32训练词134音素/76留出308音素，两个实际岭拟合，弱时间参考及参考段数已知的定时读出218/308、15/76严格；均匀段对照204/308、11/76。V233 参考辅助跨VTL10定时正确2/44、严格0；V235逐词归一化最佳仅3/44定时或5/44均匀。V236 同词跨源18额外替换，两臂50词、同音素标签与计数：VTL参考辅助3→21/44、严格0→1/10，但Pink20→12/76严格；V237已知源偏移6/44、对角尺度5/44。仍然不构成独立开放识别。V238 从已核验公开父分片补16原始普通对照，缺失类别OW/SH与已见类各8词配对，真实16前向670帧。V239等量40词162音素训练，Pink未见类别12参考0→10正确，总223→227/308、严格16→17/76；VTL4缺失类别不再未见然而0正确。跨渲染器完整声学监督与实际时序仍是主障碍。129项本地测试正常、-O、-OO全通过。参考 [Segmental RNN](https://arxiv.org/abs/1603.00223)、[Frame and Segment Level Phone Classification](https://www.isca-archive.org/interspeech_2017/ratajczak17_interspeech.pdf)、[Sequence Segmentation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5638122/)。原始音频、精确权重、逐行结果和失败证据保留私有；无目标/近音拟合或真实产品验收。


### 计数后验与类别时长全局归一化（V240–V242）

参考 [Segmental RNN, Interspeech 2016](https://www.isca-archive.org/interspeech_2016/lu16b_interspeech.html)、[CTC 与 segmental CRF 联合训练，Interspeech 2017](https://www.isca-archive.org/interspeech_2017/lu17_interspeech.html)。新增 `duration_segmental.py`：从均值帧logits和blank/phone独立时长表构造势函数，所有标签与分段全局归一化；穷举校验空、重复、可变帧和填充零梯度。精确计数边缘化的后验众数再分段是零阶研究算法，而不是精确序列MAP或端侧实时实现；参考计数只用于显式oracle，不进入部署路径。

V240 100真实更新、2800呈现、126558帧；候选参数规模为原线性头29725+24时长表，严格初始2/32降至0/32，旧普通和扩展错误持平，淘汰。V241 固定冻结头的无参照计数边缘化，旧普通451→291错误/824参考，扩展849→570/1568，初始54→58/116，VTL34→33/44，均未解决跨源严格整词。V242 568普通训练缓存前向与502评估前向、两固定岭拟合：帧时长单特征与后验特征联合；扩展526/594错误，VTL45/40错误，旧Pink195/162错误，均不能晋升。保留源内及源外反证，禁止以长度项改善取代完整词证据。

私有原始计划、训练表、脚本、权重SHA及逐条报告可由相应私有归档复现；V240 使用归档中的 `duration_segmental_original.py`（精确训练模块SHA），V241/V242 使用扩展计数模块。公共源码与测试可独立验证，无私有数据。运行 `python -m unittest discover -s research/english_kws_v7/evidence_index -p 'test_duration_segmental.py'`（需Torch），无Torch时明确跳过。已有公开门禁、主线权重不变。


### 冻结层级身份、匹配源替换及真正开放分段（V243–V248）

V243/V244 同头零假设及弱边界反证：588 次缓存读出；平坦声学计数先验可独立改善旧载词的长度估计，VTL参考辅助边界开放标签仍仅5/44正确，±1帧7/4正确，完整0/10。停止重复调整计数。

参考 [Comparative layer-wise analysis](https://arxiv.org/abs/2211.03929)、[WavLM](https://arxiv.org/abs/2110.13900)。V245 对152原始普通合成波形实际冻结编码6396帧，保存L6/12/18/24，同网格L24最大浮点差0.000144。V246仅40训练词内部留一词汇家族交叉验证选 L6（124/162），L24为112/162；同40训练词弱边界留出Pink L6 270/308及40/76严格，对L24 227/308及17/76。VTL源留出L6仅4/44、严格0。相同标签18源替换，L6混合Pink255/308、VTL20/44；秩8匹配差异投影259/308、21/44；固定同秩随机256/308、20/44。混合源已见且边界为参考辅助，不能晋升。通用 `paired_phone_projection.py` 保留匹配差异SVD及随机秩对照，训练期拟合，不需要推理源标签。V247原始谱和时长单项同预算9拟合均不足以支持完整识别。

V248 训练内部选择L6，两个58词同标签源臂各150真实更新，使用全音素弱段与训练外包络伪blank。新 `segment_emission.py` 精确全路径归一化和开放Viterbi，无参考边界、目标词典或参考计数；固定均匀时长 vs 训练期平滑时长。Pink对照开放196→96/308错误、严格0→14/76；混合190→104/308、严格0→8/76，VTL30→26/44、严格0/10。历史同波形V230自由路径Pink201错误/严格2，VTL34错误/严格0。不同训练方案不应混同为单因素因果结果；当前无跨渲染器完整词和目标准入，未晋升。全部权重、计划、缓存、逐条回执私有存档；公共代码仅复用算法和数值测试。


### 广词汇完整序列反证与同词渲染器置换（V249–V253）

V249 相同弱分段、分类权重、150步各臂新L24头，与冻结L6逐条复现；严格固定均匀/臂内经验/共享Pink经验时长交叉。共享Pink时长混合L6/L24在Pink 91/124错于308、严格15/2于76；VTL21/20错于44、严格皆0。臂内时长表不同（最大绝对差0.11958），源替换效果必须固定同表归因。新增 `segment_sequence_mass.py` 精确边缘化一个完整发射序列的所有分段（空白删除，同相邻非空符号均发射），与全路径配分归一化不同；两帧反例说明最佳路径不等于最佳序列，VTL 10/10或9/10存在概率优于参考的输出证据，非搜索单因。

参考 [早层音素与语音区别研究](https://arxiv.org/abs/2306.06232)、[跨模型层级分析](https://arxiv.org/abs/2211.03929)。V250 全部552固定普通三个渲染器训练波形，552实际L6提取25587帧，另6完整教师对照L6逐元素一致；原L24最大缓存数值差0.000102。通用 `early_hidden.py` 仅用于 eager eval 的中间block提取，必须核验其与完整模型 hidden-state 合同；不宣称设备性能。

V251 两头同552 roster、相同9696呈现/444972帧/432更新，独立训练期标准化。L24/L6普通开放greedy错310/776于824参考，严格5/1于128；历史意图51/108错于208，严格8/5于32；物理Pink453/542错，VTL33/93错，严格均0。早层局部弱边界优势不能直接转为CTC整词。V252 同76词和标签共享TinyVoca，另76 eSpeak或Magpie，四头210更新4560呈现；未见Magpie训练臂L6训练152/152整词却留出0/128、错误977（L24 385错、严格1）；同标签换Magpie后L6 591错、严格0，L24 509错、严格2。持出源和原始时长差完整记录，无晋升。V253 两头各246真实冻结读出beam32，早层普通greedy776→778错误、严格1不变；参考序列127/128低于输出证据。应拒绝直接扩大L6线性CTC训练或搜索宽度，保留有条件的弱身份优势，未来优先有界局部身份/深层时序组合。正式双模型准入、SSC305/产品验收不变。

### 深层时序与早层身份分解、联合实训与独立观察器准入（V254–V258）

参考 [Factorized and progressive knowledge distillation for CTC-based ASR](https://www.sciencedirect.com/science/article/pii/S0167639324000438)、[Intermediate CTC prediction conditioning](https://www.isca-archive.org/interspeech_2021/nozaki21_interspeech.html)。V254 552普通训练参考后验25587帧与Torch CTC最大差7.591e-6；四臂各216真实更新，在固定深层blank与非blank质量的身份残差框架里训练早层/深层CTC、早层参考后验CE与无约束早层CTC。普通冻结310/824错误；四臂347/361/359/347，严格5→6/5/5/6于128，VTL仍0严格。保留通用 `ctc_identity_residual.py`：逐帧blank质量固定不代表折叠长度固定，训练期参考位置后验不可用于部署。

V255 `ctc_segment_factor.py` 定义段内0/1次CTC发射精确路径质量、条件化与身份分解；9臂738真实冻结特征读出、2214开放解码。深层单独普通420/824错、Pink278/308、VTL33/44；早层mixed单独普通715/824、Pink91/308严格15/76、VTL21/44严格0；固定深层时序与早层身份替换普通721/824、Pink163/308严格2/76、VTL24/44严格0。等权或反向也不能兼顾跨源。公开版修复单非blank字母表，原版本SHA归档。V256 `segment_identity_objective.py` 完整全局配分与精确标签/分段边缘化，两臂各108实际更新：普通深/早433/421错于824，基线420；VTL35/36错于44，严格0。V257 `ctc_position_pool.py` 76同文本三渲染器训练，三臂各240实际更新，固定深层时序，CTC/位置CE/位置CE+JS普通错误384/376/378于824，VTL均32/44严格0。总1800更新、40656普通训练呈现。拒绝固定深层时序下重复身份残差/匹配一致性，不降低门禁。

独立观察器方向： [Whistle 原始论文](https://arxiv.org/abs/2406.02166)、[官方Whistle-small模型](https://huggingface.co/THU-SPMI/whistle-small)、[非官方INT8转换](https://huggingface.co/khoben/whistle-small-int8)。V258固定转换 revision 962072eb5c0f9d4d77fa61165a215d3ad3f1bf89，100234902B 已字节核验；上游固定tokenizer静态字面解析75类（不执行pickle），官方recipe 16kHz/80mel，前端数值对齐仍待验证。ORT CPU1.23.2 初始化报告ConvInteger(10)未支持，0音频前向，不能宣称观察器声学通过。优先恢复官方FP32/受支持算子及真实普通声学对照，模型权重和许可材料不发布本仓库。

### Whistle 官方 FP32 独立观察器真正接通（V259–V263）

参考 [Whistle 官方论文](https://arxiv.org/abs/2406.02166)、[官方small模型](https://huggingface.co/THU-SPMI/whistle-small)、[PyTorch weights-only序列化](https://docs.pytorch.org/docs/stable/notes/serialization)、[Torchaudio Kaldi fbank](https://docs.pytorch.org/audio/stable/generated/torchaudio.compliance.kaldi.fbank.html)。V259官方固定360194567B FP32 checkpoint SHA cc9f3afad4d6ce75dfadcda2b14fd884d72485fbaa1b30c85daeb4fb476b757d；严格weights-only，历史typings容器别名仅替换为标准OrderedDict，不执行pickle任意类。官方训练commit 1b77bc21... 精确审查源码Conformer 89997323参数、488状态项目严格匹配。官方词典只静态解析字面容器/字符串/整数，不执行原始序列化对象，796768词条；原生英语en_词典含发音约定及错漏，不是声学标签。

V260固定8文本×3渲染器24条普通原音频，主PCM16 dither0、归一化负对照和确定性dither1共72真实前向；canonical错误67/185/63于186原生参考，严格1/0/2。主前端按事先方案保留PCM16，公开 `kaldi_pcm_frontend.py` 与原实际3条特征逐元素相同。V261同前端502真实原音频前向、10453输出帧、554.63s离线CPU，并非端侧性能。原生canonical（明确IPA构成，不同于ARPABET参考单位）：128普通严格14、相对59/64；256扩展严格26、相对123/128；32历史目标/近音意图严格3、相对15/16；物理86完整0。固定beam32不改变前三组严格数。V262有限预先记录的IPA token约定变体，关键R/M/V/B/S/Z不折叠，普通128严格17、扩展256严格42（beam44），物理仍0，目标仍3；仅诊断而非放宽验收。

V263 `focal_edit_bounds.py` 枚举所有最优编辑路径的焦点匹配边界；物理86缓存真实观察器概率回读，Pink相对13/38对，绝对焦点强制19/76（R/M12/36、V/B7/40），VTL 3/5对、绝对6/10，完整皆0。特别Pink V/B相对1/20对。官方FP32工程已接通，不能作为正式目标训练准入；继续识别真实独立声学差异，禁止复用目标意图替代发音证据。全部权重、音频和逐条私有处理记录不进入Git；公开算法、测试、聚合指标和哈希用于复现。
