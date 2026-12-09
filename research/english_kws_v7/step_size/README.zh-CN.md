# W5 / W6 固定步幅与末段步幅对照

这是一组事先同时固定的四次从头训练：两个配方，每个配方各有 MERO、VOSEN 两个独立 candidate。它延续已经暴露的弱请求拟合研究，不构成独立确认。所有语音证据仍为 `UNKNOWN`。

## 两个具体问题

W5 相对于已关闭的 W4 只把恒定 AdamW 学习率从 `0.0012` 改为 `0.0036`，检验固定 2,048 次更新内的拟合效率。W6 相对于 W5 只在最后 512 次更新把学习率降为 `0.00036`，检验预定末段较小步幅的影响。W6 的配方在任何 W5 结果出现之前固定，其执行和公式不取决于 W5 好坏。

| 配方 | 更新 1—1536 | 更新 1537—2048 | 对照 |
| --- | ---: | ---: | --- |
| W4 已关闭参考 | 0.0012 | 0.0012 | 原固定参考 |
| W5 | 0.0036 | 0.0036 | 相对于 W4 仅恒定学习率变化 |
| W6 | 0.0036 | 0.00036 | 相对于 W5 仅末段学习率变化 |

W4 后期完整轮转块的损失仍下降；这不证明原步幅发生末期失稳。两个新配方都可能变差。这里只测试事先固定的具体值，不在结果出现后选择另一学习率、切换时刻、checkpoint 或种子。

## 保持不变的训练内容

继续使用原 `CTC / T`：

```text
loss = 0.5 * (nonempty_native_request_CTC / speech_frames
              + 0.35 * procedural_noise_mean_negative_log_blank)
```

40 Mel 前端、46,010 参数因果 FSMN、26 类词表、原始 TRAIN96、实际原生请求投影、来源轮转、增广、程序噪声和 seed、AdamW 规则、weight decay、梯度裁剪、CPU 单线程运行时以及固定 decoder 均与 W4 相同。MERO seed 为 76001，VOSEN seed 为 76002。每次 fit 从头创建一个模型和一个 optimizer，最终第 2,048 次更新保存 checkpoint，不加载或继续旧模型。

两个配方都直接复用原 `weak_phone.model.request_ctc_loss`，不与 W3 的目标单元归一化组合。非空、非 blank、CTC 可达性与有限性要求保持不变；CTC 的排他梯度和潜在 blank 对齐明确保留。程序非语音使用 blank loss，但不把任何 UNKNOWN 语音强标为二元负例。

## 从已有 trace 检查配对实现

每步记录原已计算的 loss、CTC/T、noise loss、row/source、帧数和目标长度，另外记录实际赋给 optimizer 的学习率及本步原有 noise seed。记录不增加模型 forward、CTC 求值、梯度、更新或 RNG 调用。

同一 candidate 的 W5/W6 前 1,536 条完整记录必须逐项相等。第 1,537 步第一次使用不同学习率更新参数，但该步 forward/loss 发生在更新之前，因此该步已有 loss 和身份字段仍应相等，仅学习率不同。更新前 loss 最早可在第 1,538 步分离；这里不要求它必然立即分离。

`prefix-check` 在四个最终返回之后只读已保存的 manifest、fit reservation 和 trace JSON，核对全部 2,048 条记录的来源轮转、noise seed 和 LR schedule，再比较预定前缀。它不打开 pack、音频或 logits，不影响任一训练过程。若配对失败，报告实施配对未建立；不重试 fit、不选择有利模型。

## 协议、预算和 pack 身份

单一协议 schema 为 `kws-step-size-training-protocol-v1`，共同研究身份为 `W5-W6-step-size-native-request-ctc-v1`。实际 fit 分别使用：

- `W5-frame-ctc-lr30-native-request-v1`
- `W6-frame-ctc-lr30-stepdown-native-request-v1`

协议精确 pin 已关闭 W4 协议和新的共同前瞻 plan；验证器重复验证新研究身份与固定条件，不调用旧 arm 的训练入口或准入 guard。共享代码通过原参考协议的源文件 SHA 链核对。输出按 `W5/W6 → MERO/VOSEN` 分别绑定，四个目录不可重合。

同一全局 ledger 保留此前 8 次 fit、16,384 次预留更新和原有非 fit claims。本研究最多增加 4 次 fit、8,192 次更新，达到 12 次 fit、24,576 次更新；全局上限仍为 16 次 fit、32,768 次更新。每次 fit 最高 2,048 次更新、7,200 秒，失败不返还名额，也不自动重试。

pack 继续使用 160 字节 header 和 `KWSPH001` 26 类格式，大小 225,640 字节。header 绑定 candidate、词表 SHA 和共同研究协议 SHA。同一 candidate 的 W5/W6 header 本身不能区分配方；必须核对完整 pack SHA、含 contrast 的 manifest 和相同 contrast 的 fit reservation。训练 manifest 还绑定实际保存的完整 TRACE。保留原格式不等于允许交换实验身份。

## 序贯探索与解释范围

完整的学习率探索顺序必须保留：W2 恒定 `0.00012`，W4 恒定 `0.0012`，本次 W5 恒定 `0.0036`，W6 从 `0.0036` 固定降至 `0.00036`。另一个已关闭 W3 对照只改变 CTC 的 `T→U` 分母，不能被隐去，也不能与本组更大学习率事后组合。

全部四个最终模型均报告，包括失败或效果变差的结果。请求 exact、请求编辑数、own/other 请求事件和完整来源细表用于弱请求拟合诊断；它们不是发音真值、FRR/FAR、真实词尾延迟或部署资格。既有单根开发输入不能被重新命名为独立确认。剩余预算不是必须用满的指标。

## 命令

在仓库根目录，执行前先使用 root 冻结的实际协议及 SHA：

```bash
python -m research.english_kws_v7.step_size.train check \
  --protocol /absolute/STUDY-PROTOCOL.json --protocol-sha256 FROZEN_SHA

python -m research.english_kws_v7.step_size.train run \
  --protocol /absolute/STUDY-PROTOCOL.json --protocol-sha256 FROZEN_SHA \
  --contrast W5 --candidate MERO

python -m research.english_kws_v7.step_size.train prefix-check \
  --protocol /absolute/STUDY-PROTOCOL.json --protocol-sha256 FROZEN_SHA \
  --output-json /absolute/NEW-PREFIX-CHECK.json
```

只有 `run` 登记 fit 并启动 worker。`check` 和 `prefix-check` 不初始化模型；后者要求真实最终返回已经存在。

无模型合同测试：

```bash
python -I -S -B tests/test_english_kws_v7_step_size_contract.py -v
```

测试使用假 optimizer、标量假 CTC 和临时 JSON，检查 schedule 边界、实际 worker 调用范围、完整 trace、前缀配对、shared-header 的 manifest 归属、独立入口与旧源码哈希。它不导入 NumPy/Torch/ORT，不调用真实模型、CTC、音频或 ledger reservation。
