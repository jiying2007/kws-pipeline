# W3 原生请求长度归一化候选臂

`W3-target-normalized-native-request-ctc-v1` 是与已关闭 W2 分开的新实验身份。实现本身不会冻结真实协议、登记 fit 或构造模型；是否执行取决于后续的独立 GO 决策、精确协议和预算登记。

## 唯一优化变量

W2 每条语音的 CTC 标量除以输入帧数 `T`。W3 改为除以实际原生请求目标中的音素单元数 `U`：

```text
W2: 0.5 * (CTC(request) / T + 0.35 * noise_mean_negative_log_blank)
W3: 0.5 * (CTC(request) / U + 0.35 * noise_mean_negative_log_blank)
```

因此，同一条样本的语音损失及其未裁剪梯度相对于 W2 乘以 `T/U`。这也改变了语音项相对于程序噪声项的权重；该变化必须作为实验变量报告，不能描述为数值上无影响的整理。它是否改善完整请求学习，需要新的有界实验验证；更强的请求监督也可能放大原生请求与真实发音之间的不一致。

所有其他设置与 W2 精确配对：原始 TRAIN96、25 音素加 blank 的词表、40 Mel 前端、46,010 参数因果 FSMN、固定 decoder、AdamW、学习率、梯度裁剪、2,048 次更新、来源轮转、语音增广、程序噪声、MERO seed 76001 和 VOSEN seed 76002 均不变。两个 W3 模型从头初始化，不加载 W2 权重，也不延长旧训练。

另有明确独立的诊断记录补全：W3 保存全部 2,048 步已经算出的 loss、CTC/U、noise loss、row ID、source ID、输入帧数和目标单元数，并逐步写入持久 journal。这不增加任何模型 forward、CTC 求值、更新或随机数抽取。W2 每 64 步的稀疏记录只覆盖固定轮转中的部分来源/条件，不能被当作完整 TRAIN 学习曲线；旧记录保持原样。

## 身份和预算

新协议必须 pin 原 W2 协议作为 `paired_w2_protocol`。`protocol.py` 独立验证 W3 身份，并核对配对字段；除了损失分母和必要的实验身份、输出位置、预算与代码登记，不能改变另一项训练设置。

`budget.py` 在同一全局 ledger 下保留原来的 4 次 fit、8,192 次更新及原有非 fit 记录。新臂最多增加 2 次 fit、4,096 次更新，达到 6 次 fit、12,288 次更新；全局上限仍是 16 次 fit、32,768 次更新。相同 seed 是配对设计，不是重开旧 fit。新臂每个 candidate 仍只可登记一次，失败不释放名额。

`loss.py` 是独立的新损失实现。`train.py` 有新 worker、run 和模型 manifest 身份，调用新预算接口；它只复用冻结 W2 的纯模型、codec、decoder、计数、PCM 读取和导出核验 helper，不调用旧 `run` 或旧协议准入函数，也不修改它们。

模型继续使用 candidate、词表和协议三者绑定的 `KWSPH001` 26 类格式，header 中保存新的 W3 协议哈希。只保存最终第 2,048 步 checkpoint，原实例重新载入实际保存的权重后才导出和做全 TRAIN96 的 Torch/C11 核验。

## 证据范围

监督仍是实际合成请求的噪声音素序列，全部语音证据保持 `UNKNOWN`。语音目标必须非空且无 blank ID，CTC 不可达或非有限结果会失败，不通过 `zero_infinity` 静默清零。CTC 的排他梯度和潜在 blank 对齐仍明确披露。程序非语音独占 blank 损失分支。

没有 teacher/KD，没有旧 HOLDOUT 声学调用，没有来源资格、真值 FRR/FAR 或产品资格承诺。已暴露的开发输入不能被重新命名为独立确认。

## 无模型合同测试

在仓库根目录运行：

```bash
python -I -S -B tests/test_english_kws_v7_request_normalized_contract.py -v
```

测试只用标量假运行时和元数据，核对 `T→U` 的实际函数差异、其他 CTC 参数不变、非空/可达/有限性要求、配对字段约束、新入口身份以及原 W2 文件字节未改。它不导入神经运行时，不执行真实 CTC、模型构造或 forward。
