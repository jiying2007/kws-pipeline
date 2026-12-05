# ordered-posterior-v1：全帧有序后验开发模型

本模块实现一个可独立核验的数值模型。它接收已冻结观察器的逐帧后验；不载入神经网络，不产生音频，不读取实验身份，也不授予正式 G1、训练或端侧资格。真实数据选择、整人/整引擎划分、样本权重和执行次数由独立冻结的 runner 负责。

## 数学定义

生产开发配置是 13 类、每类 5 个状态、每帧 392 维后验；接口允许更小的维度用于独立合成测试。输入保留每一帧、每一个通道，包括 blank；不池化、不裁剪、不重采样时长，也不按序列长度平均分数。

每条合法状态路径从状态 0 开始，在状态 4 结束。每帧只能停留或前进一状态，因此所有状态至少占据一帧，整句每帧恰好被消耗一次。对类别 c，发射分数为该类该状态权重与当前帧后验的内积；整句分数是全部合法路径总分的 log-sum-exp。各类拓扑相同，长度 T 的路径数均为 C(T−1, K−1)。`predict` 减去该共同路径数的对数以便读回，分类 softmax 保持不变。

参数只有 `W[class, state, feature]`，无显式 class bias。因为后验各维总和为 1，每个 class/state 权重在 feature 维上的常数分量仍会产生隐式状态截距。本模型额外约束每个 class/state 权重向量的维度均值为 0；梯度采用同一投影。**这是明确的模型约束，不是声源不变性的证明，也不声称与无约束 latent CRF 表达能力相同。**

优化目标是：总和归一为 1 的样本权重乘交叉熵，加 `0.001 / 2 * ||W||²`。样本权重必须由 runner 传入，并由 runner 冻结具体的 group/class 均衡规则。模型不接收这些 group 身份，也不把 group 身份作为预测特征。

## 接口

```python
result = fit(sequences, labels, sample_weights,
             class_count=13, state_count=5, batch_size=32)
if result.model is None:
    # 数值失败，保留 report 并停止；不重试。
    ...

prediction = predict(result.model, sequences)
# prediction["scores"], prediction["probabilities"]: [N, C]
# 若直接传单个 ndarray[T, D]，两个输出形状均为 [C]。

save_model(result.model, "candidate.npz")
restored = load_model("candidate.npz")
```

`forward_backward(emissions, lengths)` 接收 `[batch, padded_frames, classes, states]` 发射数组，返回逐类 log partition 和同形状条件状态 occupancy。padding 的 occupancy 与梯度为零。此 occupancy 描述给定类别的路径后验，不能作为独立声学真值。

`Objective` 在初始化时验证逐帧概率、标签和样本权重，并按长度稳定排序后打包。每个 batch 用矩阵乘法计算所有帧的发射和参数梯度；前后向递推只在时间轴循环，批量和类别/状态维使用 NumPy 运算。预测输出根据索引恢复原顺序。

## 固定优化与数值边界

- 全部计算使用 float64；输入后验须有限、非负、每帧总和在 1e-6 内等于 1。不会静默重新归一、丢弃行或修补短序列。
- 参数从全零开始。算法固定为 L-BFGS-B，最多 100 次迭代、150 次实际目标函数调用；`maxls=20`、`maxcor=10`、`ftol=2.220446049250313e-9`、`gtol=1e-5`。
- 逐类 softmax、状态递推在 log 域计算。所有参数、分区函数、目标和梯度均检查有限性；不裁剪权重，不替换非有限值。
- 目标函数调用数单独计数，防止优化器在一次 line search 中超过 `maxfun`。到达上限时保留最后完成的优化迭代，明确报告未收敛；不取最佳留出结果，不重启，不重新拟合。
- 严重数值失败返回 `model=None`。报告保留已尝试/完成调用数、实际迭代数、最后完成迭代的目标/梯度范数与失败原因。
- 优化器终态的参数、目标和梯度必须逐项绑定已完成的原始调用；不能用终态声明拼接另一个参数点的证据。ABNORMAL/line-search 失败与正常耗尽预算分开报告，前者返回 `model=None`。
- 正常退出报告同样保留 `converged`、`status`、`message`、`nit`、`nfev`、目标和梯度范数；达到预算不等于收敛。

## 保存与复核

保存文件包含固定时间戳的 `metadata.json` 与无 pickle 的 `weights.npy`；相同权重产生相同字节。保存拒绝覆盖已有文件。载入检查精确成员、元数据、权重 SHA-256、float64、有限值以及每个 class/state 的维度均值为 0。此处的冷读回验证可复现性，不验证音频发音或新声源识别能力。

## 独立构造测试

测试文件为 `tests/test_english_kws_v7_ordered_posterior.py`，只使用构造输入。测试包含完整路径枚举、条件后验枚举、中央差分验证精确梯度、端点与全部帧覆盖、padding 隔离、样本权重归一、参数零均值约束、批处理顺序、相同帧集合不同顺序的区分、13 类零权重均匀输出、无效输入、固定优化预算、数值失败停止及保存/载入后的新进程重放。优化器集成测试只拟合两个构造的四帧序列，不接触真实存档或实际实验。

```bash
python3 -I -B tests/test_english_kws_v7_ordered_posterior.py -v
python3 -I -B -OO tests/test_english_kws_v7_ordered_posterior.py -q
```

运行依赖 NumPy、SciPy；不能使用禁用 site-packages 的 `-S`。实际验证环境为 NumPy 2.3.5、SciPy 1.17.0。

## 独立优化完成审计

`optimization_audit.py` 和 `run_optimization_audit.py` 实现另行封存的优化审计，用于区分原预算不足与其他模型问题。审计是 **9 次新的 warm-start 拟合**：分别从原 9 个保存模型的精确权重开始，清空 L-BFGS 历史；不声称恢复了原优化器状态。原始模型、首次返回、训练权重与输入合约均绑定到源文件哈希和原始 `RETURNED.json`。

目标函数、训练行、划分、样本权重、零均值约束、`l2=0.001` 和接受规则沿用原封存定义。每次新拟合固定 `maxiter=1000`、`maxfun=1500`，最多 1500 次实际目标函数调用（包含首次 warm-start 核验）；`maxcor=10`、`maxls=20`、`ftol=2.220446049250313e-9`、`gtol=1e-5`。`stationary` 仅表示最终梯度无穷范数不超过 `1e-5`，与优化器成功标志、`ftol` 停止或正常预算耗尽分别报告。数值失败或 ABNORMAL 返回 `model=None`，不重试。

worker 只记录训练目标与梯度的原始调用、接受迭代和最终返回，不预测留出行。orchestrator 按固定队列安排最多 3 个单线程 worker；全部 9 次正常返回后才一次性评估最终模型，再进行独立进程冷回放。技术失败停止整个队列；科学指标不改变调度，不选择中间模型或调整阈值。减少训练目标或达到驻点均不能单独证明跨声源泛化、完整发音、错误拒绝或产品资格。本节仅定义程序和执行边界，不报告实验结果。

以下测试只使用构造数组、优化器返回和进程替身，不读取真实快照或执行实际数据拟合：

```bash
python3 -I -B tests/test_english_kws_v7_optimization_audit.py -v
python3 -I -B -OO tests/test_english_kws_v7_optimization_audit.py -v
python3 -I -B tests/test_english_kws_v7_optimization_orchestrator.py -v
python3 -I -B -OO tests/test_english_kws_v7_optimization_orchestrator.py -v
```
