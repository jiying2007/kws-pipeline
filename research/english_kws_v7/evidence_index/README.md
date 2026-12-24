# 英文 KWS 统一研究证据索引

本目录是既有英文研究的**公共聚合导航与离线复现入口**，不是第二个数据 catalog、模型 registry、训练准入器或产品发布流程。它接续原有研究地图、R35、E1、G3/G4/G5 及 W11；历史原文、已有门禁和拒绝判定不可覆写。正式双唤醒模型仍独立；目前纯合成训练研究，产品及真机验收暂缓。

## 保留边界

- [index.json](index.json) 按科学假设和结果把 V8–V154 合并为 57 条记录（147 个阶段编号），而不是创建 131 个目录。明确的版本覆盖不等于逐份原始实验重新验收。仅存档及尚未核对的组保留 `INVENTORY_ONLY` / `UNREVIEWED`，不能推知成功或失败。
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
