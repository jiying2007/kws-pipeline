# 固定保存 logits 的整句 CTC 数学读取

本目录提供纯标准库读取与统计组件。输入为已登记的完整帧 logits，以及十四个唯一、可达、单 variant 的 token 序列，其中十三个非空，恰好一个空串。它复用相邻 R41 exact CTC 实现，不运行声学模型，不生成音频，不改变解码器工作点。

## 接口

```python
from research.english_kws_v7.sequence_readout import (
    ReadoutError, read_f32_verified, evaluate_stream,
)

rows = read_f32_verified(
    {"path": "/absolute/registered/logits.f32",
     "sha256": "<64 lower-case hex digits>", "bytes": expected_frames * 26 * 4},
    expected_frames=expected_frames,
    classes=26,
)
result = evaluate_stream(
    rows,
    hypotheses=[{"id": name, "token_ids": token_ids} for name, token_ids in frozen_hypotheses],
    family_ids={"FAMILY_A": ["NAME_A", "NAME_B"]},
)
```

`read_f32_verified` 只接受绝对路径 `logits.f32`、精确三个 pin 字段、正帧数及词表宽度。它只执行一次 payload 读取，先校验字节数和 SHA256，再按 little-endian float32 解码并检查有限值；不自动重试。返回 `list[tuple[float,...]]`，每个 binary32 标量被精确表示为 Python float。允许目录与 once claim 必须由调用方的已冻结执行协议管理。

`evaluate_stream` 不打开任何 payload。logits 必须为矩形 list/tuple，元素为有限且落在 float32 范围内的原生 int/float。每条假设的 `token_ids` 只能是 list/tuple 中的原生 int；blank ID 固定为 0，不得出现在目标序列中。假设 ID 与完整 token tuple 均必须唯一。所有假设须在当前完整帧数内可达；不允许事后截帧或添加 variant。family 必须包含至少两个不同、已登记的非空假设 ID。

## 输出

顶层 schema 为 `kws-fixed-sequence-readout-v1`，包含：

- 完整帧数、词表宽度和 blank ID。
- 全部十四个假设的原始自然对数概率、token 数 U、相邻重复数和 CTC 最小可达帧数。
- 十四个互斥完整 CTC transcript 的概率质量和其补集；空串只代表没有输出 token，不代表背景或任意其他语音。
- 每个 family 的全部成员、strict rank、tie count、unique top 和相对最强其他成员的原始对数概率差。
- 实际 helper 调用计数和已完成递推的状态更新数。
- 固定 `decision=null`、`threshold=null`、`speech_evidence_status=UNKNOWN`、`promotion_allowed=false`、`qualification=false`。

排名定义为 `1 + 严格更高分数的成员数`；tie count 包含自身，采用 binary64 精确相等，不设 epsilon。margin 为本成员 logP 减去其他成员最大 logP。正差只是一条数学比较，不是接受阈值。

`preference_defined` 表示数值比较有定义，不表示存在唯一偏好；有限分数完全平分时，tie count 保留全部并列，unique top 均为 false。内部 family 函数对全负无穷的防御分支返回 null rank、null margin，不制造胜者。正式入口要求当前可达 f32 输入的 logP 为有限值，因此此分支只用于数学边界测试。

不输出小词表内部 softmax 或闭集置信度。完整输入上有限集合的排名不能证明自由转录 MAP、真实发音、在线触发能力或模型资格。

## 概率质量及补集数值语义

覆盖质量使用去重完整 transcript 分数的 log-sum-exp；不会把 variant log-mean-exp 当作集合概率。

补集用稳定的 `log1mexp` 两分支计算，并保留特殊数值状态：

- 有限 log coverage 对应的线性概率下溢到 0，标记 `linear_underflow`，原始 log 值仍保留。
- 补集在线性浮点中舍入到 1，标记 `rounded_to_one`。
- 计算得到 log coverage 恰为 0，补集为 0，log 补集用 null 和 `zero_at_computed_precision` 表示；这不宣称浮点舍入之外的精确零。
- 极小的正 log coverage 保留原值，标记 `positive_rounding_residual`，补集留 null；不默默截断或重新归一化。
- 明显超过数值一致性容许量则失败。容许量固定为 `64 * ulp(1) * (frames+1) * max_CTC_states`，仅用于概率质量的数值校验，从不用于排名、并列或决策。

成功入口的结果可用 `json.dumps(result, allow_nan=False)` 序列化。

## 精确计算预算

一次 `evaluate_stream` 通过局部 globals 的 `FunctionType` 适配，复用 R41 `sequence_evidence` 原函数代码。适配只包装该调用使用的 softmax 与概率 helper；不修改 R41 模块全局变量，不复制 CTC 递推，不影响并发调用。

| 计数字段 | 每流成功执行 |
|---|---:|
| sequence_evidence_calls | 1 |
| log_softmax_calls | 1 |
| ctc_probability_helper_evaluations | 14 |
| nonempty_forward_dp_evaluations | 13 |
| empty_all_blank_direct_sums | 1 |
| unreachable_shortcuts | 0 |
| forward_backward_calls | 0 |
| new_neural_calls | 0 |

非空递推状态更新数为 `(T-1) * Σ(2U+1)`，求和覆盖十三个非空假设。调用计数在入口增加；状态更新数在对应 DP 返回后增加。如果 R41 或后处理失败，`ReadoutError.counts` 保留已知计数；失败中的部分递推不能被误报为完整返回。

零 alignment/NN 的声明依赖当前纯标准库调用图。真实执行协议应同时绑定 R41、读取组件及控制层文件哈希，并单独记录每个 input 的一次读取与首次返回；本组件不替代 once claim 或预算登记。

## 构造测试

```bash
python -I -S -B tests/test_english_kws_v7_sequence_readout.py -v
```

测试只使用内存构造 logits 和临时目录中现场生成的 f32 文件。包含：

- 独立枚举全部 CTC 路径验证十四个原始分数、去重质量和补集。
- Python profiler 实际观察 1 次原 R41 入口、1 次 log-softmax、14 次概率 helper、0 次 alignment；核对重复标签及状态更新预算。
- 严格并列、相邻浮点差值、margin 方向和全零概率边界。
- near-one 补集、线性下溢、正舍入残差及不截断守卫。
- 唯一假设、空串、原生整数标签、可达性和 family 成员契约。
- payload 一次读取、SHA256、字节数、little-endian、有限值，以及拒绝音频/权重路径。

这些测试不读取任何项目真实 logit、音频、模型权重或保护集，也不表示科学模型通过验收。

