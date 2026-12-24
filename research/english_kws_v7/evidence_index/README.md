# 英文 KWS 统一研究证据索引

本目录是既有英文研究的**公共聚合导航与离线复现入口**，不是第二个数据 catalog、模型 registry、训练准入器或产品发布流程。它接续原有研究地图、R35、E1、G3/G4/G5 及 W11；历史原文、已有门禁和拒绝判定不可覆写。正式双唤醒模型仍独立；目前纯合成训练研究，产品及真机验收暂缓。

## 保留边界

- [index.json](index.json) 按科学假设和结果把 V8–V142 合并为 45 条记录（135 个阶段编号），而不是创建 131 个目录。明确的版本覆盖不等于逐份原始实验重新验收。仅存档及尚未核对的组保留 `INVENTORY_ONLY` / `UNREVIEWED`，不能推知成功或失败。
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

今后新阶段在同一 `index.json` 追加或按原证据补全 metadata-only 项；公共树不创建每轮目录。私有清单补实际归档、版本、hash、运行收据，合格的代码复用或修复才随独立 PR 进入仓库。确保完整历史拒绝原因及原件不丢失；不凭索引的新名字重复已完成实验。
