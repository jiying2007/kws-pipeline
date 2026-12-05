# 合成来源的单音素干预控制

本模块是新的纯数据实现，不改写 R35/R40 协议，也不调用合成器或观察器。
它把“同声源、同 seed、只改一个原生 token”的研究要求变成执行前、执行后的输入检查。
输入控制通过不能证明音频发音正确，不能证明观察器独立，也不能授予训练或晋级资格。

## 接口

`EnginePolicy` 固定引擎、checkpoint（或完整 checkpoint 清单）的 SHA-256、原生词表及一个统一 suffix。
词表采用规范 JSON 的 SHA-256；它不等同于上游词表文件的字节哈希。
`build_block` 对每个传入原生程序追加同一个 suffix；它不接收类别或目标词字段，因此名称、近音、
部分词和普通控制都必须使用同一策略。空 suffix 是合法的统一策略。已带相同 suffix 的程序会被拒绝，
不会自动删除标点或重复追加；原始程序与策略都应在新研究首次调用前冻结。

每条记录将 `row_id`、`role`、`parent_id`、`intervention_block` 与 `actual_native_request` 分开：

- `row_id` 对每条语句独立；一个干预块内的 native seed 相同。
- actual request 绑定 engine/checkpoint/vocabulary/SID/seed/suffix 策略及全部其他实际模型参数。
- 类别、生成意图与公开/私有分区描述不属于原生参数；另存设计表，不能通过静默忽略字段来清除差异。
- `tokens`、`explicit_ipa` 仅在和词表及 `input_ids` 严格 round-trip 一致后，才作为音素的派生表达。

`verify_minimal_pair` 检查两个真实请求只有指定位置的指定 token 替换；等长、插入、删除、
多处变化、seed/SID/checkpoint 不同、结尾策略不同或任何未知非音素参数不同都不能通过。
函数只接受已编译的实际请求，不根据设计意图自行构造一个“应该相同”的请求来覆盖真实返回。

`verify_design` 检查完整队列：同块共享 native seed，块间 seed 不重复；同一物理声源只能处于一个
role，外部保留声源与 seed 不得复用。同一声源可在同一 role 的多个引擎/多个块中使用，但每块使用新 seed。
同一 engine/SID 必须始终对应同一 canonical parent，同一 parent 在同一 engine 中也必须保持 SID；
不能通过换一个 parent 字符串让相同原生声源跨 role。跨引擎、跨语料的物理 donor 对应仍需要外部
来源证据，模块不能从两种 SID 或两个 parent 名字推断物理身份独立。
它不保证块内任意两行都是最小对；每条声明的最小对仍需单独调用 `verify_minimal_pair`。

## 实际来源接入

新实验 controller 在首次模型调用前保存 `build_block` 的完整设计和哈希，并运行队列与最小对检查。
adapter 应将真正送入 native forward 的 token IDs、SID、seed 与采样参数重新记录为 actual request；
执行后再次校验该请求，并用调用收据绑定请求字节、checkpoint、原始 PCM 及首次 native 返回。
这些调用边界绑定由 controller/adapter 负责，本模块不会声称自己观察到了实际函数参数或波形。

相同 seed 只是输入控制要求：确定性推理可能完全不受 seed 影响，而依赖输入的随机数消耗顺序
又可能使相同 seed 产生不同实际 latent。模块既不能把 seed 不同解释成声学误差成因，也不能把
seed 相同解释成随机张量相同；需要这些因果结论时应另行记录原生随机实现并执行受控声学比较。

R40 每条语句 seed 唯一的历史规则与共享 seed 最小对不同，不能直接把此设计传给 R40 的校验器；
必须注册新的研究协议。R40 已失败的校准状态保持不变。新的配对输入还需实际声学和跨声源评测。

测试仅用构造请求，覆盖单替换、seed 混杂、非音素参数变化、类别专属 suffix、词表 round-trip
和跨分区声源泄漏，不进行音频生成、神经网络推理或拟合。
