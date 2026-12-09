# W4 固定学习率对照臂

`W4-frame-ctc-lr10-native-request-v1` 是相对于 W2 单独登记的实验，采用原始帧数归一化 CTC，只有 AdamW 学习率由 `0.00012` 改为预定的 `0.0012`。该值在任何 W3、W4 fit 之前固定；W4 不根据 W3 结果决定公式，也不采用 W3 权重或组合其目标长度归一化。

## 配对设计

```text
W2: AdamW learning_rate = 0.00012
W4: AdamW learning_rate = 0.0012

两者: loss = 0.5 * (CTC(actual_native_request) / speech_frames
                   + 0.35 * procedural_noise_mean_negative_log_blank)
```

W4 直接复用冻结的原 W2 `model.request_ctc_loss`，包括非空、非 blank、CTC 最少帧数和非有限结果检查。这里没有新的 loss 实现。提高学习率改变每步参数更新尺度；在 AdamW、自适应矩估计和梯度裁剪下，不能把它与把语音 CTC 除数从 `T` 改为 `U` 当成等价操作。这个实验测试一个事先固定的步长，不进行学习率扫描。

配对验证器要求与原 W2 完全相同的 TRAIN96、实际原生请求投影、26 类词表、40 Mel 前端、46,010 参数因果 FSMN、固定 decoder、优化器规则、增广、程序噪声、来源轮转、运行时和 C11 二进制。除指定学习率外，整个 `training` 字典必须与 W2 相同。每个模型仍是最终第 2,048 步 checkpoint，MERO seed 76001、VOSEN seed 76002，从头初始化；不继续旧 checkpoint，不选择最佳种子。

与 W3 相同，W4 额外保存每步已经算出的 loss、CTC/T、noise loss、row ID、source ID、帧数和目标单元数。该诊断记录独立列在 `reporting` 中；不新增 forward、CTC 求值、optimizer update 或随机数抽取。W2 每 64 步记录只覆盖固定轮转的部分来源和条件，不代表全 TRAIN 学习曲线。

## 独立身份和执行边界

`protocol.py`、`train.py` 和 `budget.py` 均使用新的 W4 身份。协议中的 `paired_w2_protocol` 绑定原 W2 协议 SHA；配对参考只用于核对固定控制变量，不调用旧协议准入函数或旧训练入口。实际语音目标逐行来自原生请求 token，不根据 condition 名称补写。旧 W2/W3 文件、实验身份和记录保持不变。

执行前必须精确 pin 新代码、原数据清单、词表、运行时、原配对协议、原全局 ledger 审计和现有预算基线。W4 预算保留 W1R、W2、W3 共 6 次 fit、12,288 次预留更新及原来的两份非 fit claim；本臂最多增加 2 次 fit、4,096 次更新，达到 8 次 fit、16,384 次更新。全局上限仍为 16 次 fit、32,768 次更新，每个 fit 最高 2,048 次更新和 7,200 秒。失败不返还名额、不自动重试。

导出继续使用 `KWSPH001`、160 字节 header、225,640 字节 pack；candidate、词表 SHA 和新的 W4 协议 SHA 全部绑定。只保留最后 checkpoint，保存后重新载入同一个模型实例，再进行全部原 TRAIN96 的 Torch/C11 数值核验。现有固定 greedy phone decoder 不调 margin、窗口或 cooldown。

## 证据解释

全部研究语音继续保持 `UNKNOWN`。监督是合成时实际发出的噪声请求音素序列，不能把请求一致性当成真实发音正确性。非空 CTC 仍包含排他音素梯度和潜在 blank 对齐；程序生成的非语音独占 blank loss 分支。这里没有 teacher/KD、没有新的 TTS 或旧 HOLDOUT 声学使用。

既有 Mike13 及固定程序控制只用于已经暴露的开发读出。结果必须报告两个 candidate，不选择有利种子；不得据此声称独立确认、真值 FRR/FAR、词尾延迟或产品资格。

## 无模型合同测试

在仓库根目录运行：

```bash
python -I -S -B tests/test_english_kws_v7_learning_rate_contract.py -v
```

测试使用标量假运行时，验证原 `/T` CTC、实际 worker 的唯一固定学习率、配对字段拒绝 `/U` 组合或新增更新、全步记录不增加计算调用、新入口身份及旧 W2/W3 源码的精确哈希。测试不导入神经运行时，不冻结真实协议，不登记 fit，不构造模型或执行真实 CTC/forward。
