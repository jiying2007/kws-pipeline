# W2 原生请求音素弱监督研究组件

本组件建立新的 `W2-native-request-phoneme-ctc-v1` 身份。原 W1/R 的实验、语音证据身份、关闭状态及预算记录保持原样。这里的监督是合成器实际收到的原生音素请求，不是已经核实的发音真值。全部研究语音继续标记为 `UNKNOWN`。

## 数据和监督

新协议只采用原始 TRAIN 的全部 96 条记录，8 个来源各 12 条。`protocol.py` 将新目标清单逐行与原 TRAIN 元数据、实际请求审计和原生请求/首返回执哈希核对，验证完整名册和音频身份；元数据检查不会打开 WAV 内容。真实训练在预算登记之后才读取这些 TRAIN WAV。

目标从原生 token 推导，条件名称不参与目标构造。FastPitch 请求的 IPA 字符只合并事先指定的 `eɪ`、`oʊ`、`uː`，去除词边界空格，并使用 `r→ɹ` 别名；Paddle 请求使用显式且保留重音区别的 ARPAbet 对照表，尤其 `AH0→ə`、`AH1→ʌ`。原始 token、重音和边界记录仍保留在目标清单。25 个音素加 CTC blank 构成固定的 26 类词表。

每条语音的目标必须非空、没有 blank ID，并满足 CTC 的最低帧数要求：目标长度加相邻重复音素数。训练不会把任何语音变成空转写或二分类负例。CTC 仍包含排他的音素梯度和潜在 blank 对齐；这些弱监督效应是方法的一部分。

每一步另生成一条明确来自程序的 2 秒非语音，用于 blank 损失。真实语音不能进入这个损失分支。没有 teacher、KD 或旧 HOLDOUT 声学调用。已暴露的新单源 pilot 只能作为 development，不能提供来源资格或真语音指标。

## 固定训练

两个独立模型均从头初始化：MERO 使用 seed 76001，VOSEN 使用 seed 76002。每个模型严格执行 2,048 次更新，按来源和 row ID 排序后，以 8 来源 × 12 行轮转；每个来源贡献 256 次，每行出现 21 或 22 次。

采用原 40 Mel、96 隐单元和 4 个因果记忆块，输出层改为 26 类，参数总数为 46,010。前端为 16 kHz PCM16、FFT512、periodic Hann400、hop160、`center=False`，不补尾帧。均值和标准差只由完整 TRAIN96 计算。

每一步调用一次语音网络和一次程序噪声网络，损失固定为：

```text
0.5 * (CTC(native_request) / speech_frames
       + 0.35 * mean(-log P(blank | procedural_noise)))
```

`zero_infinity=False`；非有限损失或梯度会使这一已登记 fit 失败，不能删行重训。优化器为 AdamW，学习率 0.00012、weight decay 0.001、梯度范数上限 5。语音使用固定的 W1 gain/noise 增广，长度不变。

只保存和导出第 2,048 步的最终 checkpoint，不选最佳 checkpoint。实际保存后，以 `weights_only=True` 和严格 state dict 校验重新载入同一个模型实例，再生成 pack 并执行 TRAIN96 的 Torch/C11 完整输出核验。

单个 fit 的上限为 1 次模型初始化、4,096 次训练 forward、96 次 Torch 导出核验 forward、96 次 C11 完整回放，单线程 CPU，父进程限制总时间为 7,200 秒。两个新 fit 最多增加 4,096 次更新；预算继续使用已有共享 ledger，原来的 2 次 fit 和 4,096 次更新不会清零。`budget.py` 的登记在任何模型构造之前完成，登记后失败不释放名额。

## 新模型格式

`format.py` 定义与旧四类格式不兼容的 `KWSPH001`。总长度为 **225,640 字节**，含 160 字节头和 56,370 个 little-endian float32。

头布局为 `<8s15I32s32s28x`。15 个无符号整数按顺序为：版本 1、头长 160、candidate ID、类别数 26、blank ID 0、参数 float 数 46,010、payload float 数 56,370、采样率 16,000、FFT512、window400、hop160、Mel40、hidden96、blocks4、left4。candidate ID 1 绑定 VOSEN，2 绑定 MERO；后面分别保存词表文件和训练协议文件的完整 SHA-256，最后 28 字节必须为零。

payload 顺序为输入线性层、4 个记忆块的线性层和 depthwise memory、26 类输出层、257×40 Mel bank、40 维均值与 40 维标准差。C loader 必须同时核验 candidate、两个哈希、几何、全长、有限数值和正标准差。

## 固定研究解码点

Python 参考实现在 `decoder.py`。所有帧先取 argmax，连续相同 ID 按 CTC 合并，blank 不发音素并重置重复缓存。低 margin 的非 blank 音素仍然进入序列，不能被过滤后跨过去拼出关键词。

每个音素连续 run 保存首次帧、最新帧以及 `top1-top2` 的峰值。完整目标序列的每个 run 峰值都必须达到 1.0；最后一个 run 可以在后续帧首次达到门槛时触发。跨度为“触发当前帧 − 第一个目标音素首次帧 + 1”，上限 160 帧。cooldown 为 16,000 样本。

每个末尾 run 的完整匹配机会只消费一次，包括被 cooldown 抑制的情况。窗口过期只清理匹配历史，保留上一帧 argmax，避免将长音素拆成虚构的新 run；显式断流重置全部状态。样本钟为 segment origin + 512 + 160×frame index。这是输出可用时刻，不是词尾时刻。该点没有经过 FAR/FRR 校准。

## 检查与执行接口

在仓库根目录运行纯数组/序列测试：

```bash
python -I -B tests/test_english_kws_v7_weak_phone_python.py -v
```

测试需要 NumPy，但不会导入 Torch、ONNX Runtime 或 Transformers，不构造模型、不读取研究音频。`-S` 会禁用 site packages，因此不用于这个数组测试入口。

前瞻协议使用 `protocol.py` 的 `DEFAULTS`，另提供所有数据、代码、runtime、C runner、原预算审计、预算 baseline 和两个输出目录的精确 pin。

```bash
python -m research.english_kws_v7.weak_phone.train check \
  --protocol PROTOCOL.json --protocol-sha256 EXACT_SHA256
```

`check` 只做元数据和文件哈希校验，不登记 fit、不打开 WAV、不导入神经运行时。只有协议冻结、预算及执行授权齐备后才使用 `run --candidate MERO` 或 `run --candidate VOSEN`。

真正执行时，父进程完成一次登记并启动一个 worker；完整 forward/update journal、最终 checkpoint、原始 Torch/C11 logits、pack、parity 和模型 manifest 均保留。成功状态仍是弱监督研究模型，不能据此声称语音真值、来源资格、产品资格或已校准的误触发/漏检性能。
