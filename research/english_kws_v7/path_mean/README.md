# CTC path-mean 数学校正组件

本目录是独立的 `ctc-path-mean-score-v1` 数学组件。它只修正合法 CTC
路径数量带来的基准项，不加载音频或模型，不改旧 decoder、模型权重、
弱监督协议、绑定格式或既有实验结果。它没有经过声学校准，也不提供
词选择性、误唤率、漏唤率或可部署资格。

## 明确的分数定义

词表固定为 `blank, 1, 2, 3`，目标固定为不同的三标签序列 `1,2,3`。
每帧维护相对 blank 的 logits，`relative[k] = logits[k] - logits[0]`。
原有七状态 CTC 递推累加所有合法路径，记完整目标的相对 log 路径和为
`full`，空序列、一标签前缀 `1` 和二标签前缀 `1,2` 的相对 log 路径和
为 `partial`。

长度为 `n` 的目标路径数与前缀联合路径数是：

\[
A_3(n)=\binom{n+3}{6},\qquad
A_{<3}(n)=1+\binom{n+1}{2}+\binom{n+2}{4}.
\]

对由 `k` 个互不相同标签组成的固定目标，每个标签的非 blank 连续段至少
占一帧。扣除这些必需帧之后，额外的标签帧和前后/中间 blank 帧共有
`2k+1` 个可取零的长度槽；因此路径数量是 `C(n+k,2k)`。空序列只有
一个全 blank 路径。计数针对当前三个不同标签成立，不应直接用于含
重复标签的其他词表。

新分数与完整性 margin 严格定义为：

\[
\operatorname{score}={full-\log A_3(n)\over n},
\qquad
\operatorname{margin}=(full-\log A_3(n))
 -(partial-\log A_{<3}(n)).
\]

这里减去 `log A` 得到的是**相对路径权重的算术平均，再取对数**，不是
平均 log 路径分数，也不是已校准的目标概率。两个路径集合分别除以各自
数量，避免直接比较集合大小不同的路径总和。

所有类别 logits 相等时，每条相对路径权重均为 1，数学上的 score 与
margin 都为 0。每帧 blank 都不小于其他类别时，完整路径的相对权重
均不大于 1，score 不会为正。测试以显式 `1e-6` 正门槛覆盖有限精度。
这个测试门槛不是声学工作点。

逐帧给四类同时加一个共同常数，数学上的相对 logits 不变。测试使用
平移前后可精确表示的 float32 数值；输入量化已经丢失的差值不能由
解码器恢复。

**不保证任意 constant nonblank 偏置被拒绝。** 例如三帧恒定
`(0,3,3,3)` 在极小正门槛下仍可触发；测试明确保留这个反例。路径数
校正没有创造新的声学信息，也不能证明目标与近音、普通语音可分。

## 独立身份及显式工作点

Python 参数字典必须恰好包含下列六个字段，没有默认校准数值：

| 字段 | 要求 |
|---|---|
| `decoder` | 精确为 `ctc-path-mean-score-v1` |
| `min_window_frames` | 整数，至少 3 |
| `max_window_frames` | 整数，不小于最短窗口，最多 256 |
| `cooldown_samples` | 整数，0 到 `UINT64_MAX//2` |
| `score_threshold` | **显式、有限、严格大于 0** |
| `min_complete_margin` | 显式、有限、不小于 0 |

若从完整工作点提取参数，其 schema 必须为
`english-kws-v7-path-mean-working-point-v1`。旧
`ctc-sequence-score-v1` identity 与旧工作点 schema 均被拒绝。

C 初始化也必须显式提供 identity 字符串。新接口符号、state magic 和
头文件独立；旧 state magic 不被接受。此目录没有新增或转换模型/设备
绑定，也不让历史绑定隐式载入新语义。

## 保留的流式状态语义

- 输入始终是四个有限 float32 logits，类序为 `blank,1,2,3`。
- 所有以当前帧结尾、位于登记长度范围的窗口都参与；最多保留 256 帧。
  同分时保留较短窗口。它不增加历史 greedy 的逐 token gap 规则。
- 相邻合法帧的绝对 sample clock 相差 160。真实断流须先显式声明；声明
  后第一帧必须晚于声明位置，之后恢复 160 的步进。
- 只有完整性 margin 达到登记的非负门槛，窗口才有可用 score；再要求
  score 达到登记的严格正门槛。事件时立即清除所有窗口。
- cooldown 内的帧不生成窗口，不能成为下一事件的前缀。每个工作点必须
  独立执行完整状态机，不能从另一工作点事件表过滤得到。
- reset 清空路径、时钟及 cooldown，保留累计 event count；断流也清除
  路径与 cooldown。事件计数和 cooldown 截止位置按 uint64 饱和。
- 无效参数、非有限 logits、非法时钟或断流声明不改变 state；C 的输出
  event 也保持不变。`available_after_sample` 是信息可用时刻，窗口起点
  是证据时钟，两者都不是声学词尾/词首标注。

C11 实现没有动态分配、I/O 或前视。状态包含固定 `256 × 7` 个 double
及参数/计数器，实际大小由 `en_v7_ctc_path_mean_state_bytes()` 返回。
路径计数先以 uint64 精确计算，再转 double 取 log；`n≤256` 时最大完整
计数是 `C(259,6)`，组合数递推的中间乘积也在 uint64 范围内。

## 仅数学验证

从仓库根目录执行：

```sh
python3 -m unittest discover -s tests -p 'test_english_kws_v7_path_mean.py' -v
```

测试独立枚举短序列的 `4^n` 条类别路径，验证完整/前缀数量与加权
算术平均；C 对所有 `0≤n≤256` 的整数计数逐项核对。测试还覆盖均匀与
blank 占优 logits 不触发、有序 `1→2→3` 触发、逐帧共同常数不变、
触发清窗、cooldown、断流、reset、非法输入不变、uint64 饱和、身份隔离，
以及 Python/C 分数和事件一致性。

编译仅使用本目录的 `v7_ctc_path_mean.c` 与系统数学库。测试数据只由
数学 logits 产生，不读取真实音频、保存的模型输出或模型文件，不执行
神经网络、声学 native、训练或校准。
