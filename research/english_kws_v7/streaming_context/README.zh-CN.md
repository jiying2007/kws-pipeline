# W7/W8：固定前置上下文与内容区请求 CTC

本目录实现两项共同预定的弱请求研究。它使用原 TRAIN96 的实际原生请求序列作为噪声监督；语音证据仍为 `UNKNOWN`。它不将未知语音标为负例、空转录或真实发音，不调用 teacher/TTS，不读取旧 HOLDOUT 或保护的 G5 payload。

## 科学身份与准入

共同协议为 `kws-streaming-context-training-protocol-v1`，study arm 为 `W7-W8-streaming-context-native-request-ctc-v1`。

| 对照 | arm | 目标 |
|---|---|---|
| W7 | `W7-content-window-native-request-ctc-v1` | 在真实因果 warmup 后，仅用原内容帧计算非空请求 CTC |
| W8 | `W8-known-prefix-blank-native-request-ctc-v1` | 在 W7 基础上增加已知精确静音前缀的 blank 损失 |

准入检查绑定实际完成的 W4-only 边界诊断、诊断前登记的条件设计及四 fit 联合计划。诊断只建立 reset 依赖的存在性证据，不证明开发失败的普遍根因，也不构成发音真值或资格认证。

W7 与关闭的 W4 相比同时改变因果上下文、CTC 支持区间以及由更长序列带来的 dropout 随机数消耗，因此不把它称作仅改变损失的逐更新配对。W7/W8 使用同样的初始化 seed、输入长度、采样、增强和噪声；两者之间只改变前缀 blank 目标的固定权重。W8 的执行不依赖 W7 声学结果。

## 固定计算

保持 40 Mel、96 hidden、4 个 left4 因果块、26 类输出、46010 个参数。优化器沿 W4：AdamW，LR `0.0012`，weight decay `0.001`，梯度范数上限 `5`。每 fit 从头训练 2048 更新，仅保留 final-2048；MERO seed 为 76001，VOSEN 为 76002。

先对原完整 PCM 应用原 gain/noise 增强，再前置 **16000 个精确零样本**。这使帧数从原 `T` 变为 `T+100`。均值、标准差及 floor 全部由未前置的原 TRAIN96 计算；不把额外静音帧加入统计。

模型一次处理完整前缀和内容，边界处没有 reset、detach 或额外 forward：

```text
content_request = CTC(full_logits[:, 100:, :], nonempty_request) / T_original
noise_blank = mean(-log P(blank)) on the independent procedural-noise forward
prefix_blank = mean(-log P(blank)) on full_logits[:, :98, :]
W7 = 0.5 * (content_request + 0.35 * noise_blank)
W8 = W7 + 0.5 * 0.35 * prefix_blank
```

W7 也计算并保存 `prefix_blank`，优化权重为零；这是同一个完整语音 forward 的标量读出，没有增加模型调用。内容 CTC 的梯度仍可经过因果计算图传播至前缀产生的隐藏状态。

FFT512 中的 Hann400 支持区间为 56..455。前缀帧 0..96 的整个 buffer 为零；frame97 的 buffer 虽跨界，其有效窗口仍完全为零。frame98/99 混入原内容，**绝不**由此前缀 blank 项监督。完整真实语音不获得空目标；普通 CTC 仍包含互斥类别梯度和潜在 blank 对齐，不能描述为没有排他性监督。

## 计数、保存与双视图导出

每 fit 最多且完整成功时恰好执行：

- 1 次模型初始化，2048 次 optimizer update。
- 2048 次完整前缀请求 forward，2048 次独立程序噪声 forward。
- 保存 final-2048 checkpoint，再将该真实保存的状态重载至同一个模型实例。
- 192 次 Torch 导出 forward、192 次原 C11 native replay：两个视图各含全部 96 个原请求。

`operations.Counts` 是独立的新计数器；它不修改旧 W2 的 96 次导出限制。任意失败保留首返和消耗的预算，不重试、不替换、不退款。导出失败后保留全 192 个计划位置，后续未运行位置明确标记。每次 native 首返先持久保存，再进行数学比较。

视图顺序固定为：

1. `whole_original`
2. `16000_zero_prefix_plus_whole_original`

逐行路径为 `TRAIN96-TWO-VIEW-EXPORT-PARITY/<view>/<row_id>/`。保存 `input.pcm`、`torch-first-return.f32`、`logits.f32`、`native.json`、调用收据与 `PARITY.json`。所有原内容完整保留，不截断或补尾。

`EXPORT_PARITY.json` schema 为 `kws-streaming-context-two-view-export-parity-v1`，`rows` 平铺 192 项。每项绑定原 PCM SHA、实际视图 PCM 的完整 pin、原/实际样本数和帧数、view、row_id 及两份数值首返。容差固定 `atol=rtol=0.0002`；C 报告的事件、clock、span 和完整 CTC 序列另作严格数学核验。两个视图都从整流输出解码，不用局部重置的内容转录代替真实事件。

`MODEL_MANIFEST.json` schema 为 `kws-streaming-context-model-v1`。pack 继续采用原 160-byte `KWSPH001` 头及 225640-byte 格式。两个 arm 共享 study protocol，所以头本身不能区分同 candidate 的 W7/W8；消费者必须同时验证完整 pack SHA、manifest 的 arm/contrast/candidate 及 fit reservation。

## 配对证据

首次 optimizer update 前保存 `INITIALIZATION.json`：实际初始化参数的确定顺序、shape、dtype、逐数组 SHA 及整体 SHA；同时保存原 unpadded normalization 的数组摘要。该记录不新增模型初始化。

完整 2048 步 TRACE 记录原增强 PCM SHA、前置后的 PCM SHA、程序噪声 PCM SHA、row/source、noise seed、原/总帧数、实际 LR 及全部已有损失项。`pairing-check` 只读取这些 JSON：要求 W7/W8 的初始状态和 normalization 完全一致，所有 2048 步输入与身份字段完全一致，并核对第一次更新前的共享损失项。由于首次更新后的目标不同，后续 loss 不要求相等。

## 命令与边界

```bash
python -m research.english_kws_v7.streaming_context.train check \
  --protocol PRIVATE_PROTOCOL.json --protocol-sha256 EXPECTED_SHA

python -m research.english_kws_v7.streaming_context.train run \
  --protocol PRIVATE_PROTOCOL.json --protocol-sha256 EXPECTED_SHA \
  --contrast W7 --candidate MERO

python -m research.english_kws_v7.streaming_context.train pairing-check \
  --protocol PRIVATE_PROTOCOL.json --protocol-sha256 EXPECTED_SHA \
  --output-json NEW_PAIRING_RESULT.json
```

`check` 和 import 不预留 fit、不构造模型；只有 `run` 经新 shared-ledger guard 后启动唯一 worker。每 fit 7200 秒上限，单线程 CPU。四次新 fit 合计 8192 更新；保留此前 12 次 / 24576 更新后，全局达到 16 次 / 32768 更新的既定上限。

所有四个最终模型及失败都报告。固定 decoder 仍为 margin1、span160、cooldown16000；不根据结果重新选 threshold、prefix 长度、seed 或 checkpoint。两视图 TRAIN、既有单根开发语音及程序控制均不能推出真实 FRR/FAR、实际音素时长、未见说话人泛化或实板资格。
