# PCR02 长上下文 DS-TCN 研究记录

## 复现边界

实验使用固定的 kws-data 合成开发归档。catalog.json 的 SHA256 为 `4074de3086a7b31367dcc2de965d5541c2417cdaf116366d25cd6d726364e4d8`。工具先校验清单、切分、审核收据、WAV 与解码 PCM，再调用 training/audit_dataset.py 的 audit_splits 核对 PCM、声线和来源。未知的会话、设备和房间身份没有补填。20 条经人工审听，22 条经 ASR 一致性筛选，按合成弱标签处理。训练集 30 条，开发 A 7 条、B 5 条。两个开发集均已观察，反复用于实验诊断。

这是独立的研究脚本。生成的 .pt 只保存模型参数和语料身份，不适用于 direct_fit、产品导出或续训。保留原有 [137 帧主机对照](NPU_TCN_RESEARCH.md) 和 R1 CPU 代码。全程使用 Python 3.8.10、PyTorch 2.4.1+cpu、NumPy 1.24.4、ONNX 1.16.2、ONNX Runtime 1.19.2。

## 命令

在仓库根目录的隔离环境执行，每次实验使用全新的输出目录。只加载本机可信实验生成的 ONNX。文件哈希可检查意外混用，无法认证不受信任的外部制品。

```sh
rtk python3 -B tools/codex_assets/npu_pair.py --data build/data-publish/kws-data-20260930 --dry-run
rtk python3 -B tools/codex_assets/npu_pair.py --data build/data-publish/kws-data-20260930 --recipe contrast --seed 2346 --steps 100 --output build/replica-pair
rtk python3 -B tools/codex_assets/npu_ptq.py --data build/data-publish/kws-data-20260930 --pair build/replica-pair --packed --stride 1 --output build/replica-qdq
rtk python3 -B tools/codex_assets/npu_events.py --data build/data-publish/kws-data-20260930 --packed build/replica-qdq --output build/replica-qdq/events.json
rtk python3 -B -m unittest discover -s tests -p 'test_npu*.py' -v
```

- 训练对照使用 1212 和 2346 两个种子。每组配对初始化共享主干，分别做 100 步全批 AdamW。baseline 使用片尾交叉熵和标准 CTC。contrast 加入训练集归一化、通道丢弃以及 CTC 的四种完整序列对比损失。导出前把归一化折入第一层。
- Direct 可加 `--continuous-background`，只拼接 16 条训练负例，中间隔 1 秒数字静音，加入权重 0.3 的逐帧背景损失。再加 `--terminal-span 5` 时向末尾五帧施加同一弱标签。该假设可能引入标签噪声，没有真实词尾标注。
- 64 通道、7 层、核宽 3，膨胀率从 1 到 64 逐层翻倍。覆盖 255 帧或 5.105 秒。输入 [1,32,1,2]，每 40 ms 一次。打包后第二输入及第二输出是 [1,64,1,254]，依次串接宽度 2、4、8、16、32、64、128 的历史。FP32 每方向 65024 字节。端口从 8 入 8 出减至 2 入 2 出，传输量未减少。逐块对照原图的 logits 与各层历史。
- PTQ 用训练音频和浮点反馈状态采样，stride 12、4、1 对应 170、424、1550 个块。16 个 Conv 使用逐通道权重及 INT8 激活的 QDQ，状态端口仍为 FP32。可用 `--float-head` 保留分类头浮点。检查时量化图独立反馈自己的历史。目标 SDK 的 Split、膨胀卷积、状态布局、算子映射和量化方案仍需核验。
- pair.json 中混淆矩阵按背景、你好小窝、小窝小窝排列，行是真实弱标签，列是预测。补齐末个分析窗后，Direct 取末帧，CTC 合并重复再去 blank，要求整条序列完全匹配。ptq.json 记录这套口径下的帧与片段变化。
- events.json 另用完整分析窗，不补原始 PCM。Direct 阈值 0.5，连续 3 帧。CTC 用最多 150 帧的贪心后缀，阈值 0.5。每词冷却 50 帧。单条正例只有恰好一次正确事件才计为严格命中。6 条近音负例按 A 再 B 的归档顺序拼接，每条之间隔 1 秒静音，全流 597 帧。该探针仅暴露跨片段行为，不能折算每小时误唤醒率。

## 已观察结果

两批开发数据合计 6 条正例、6 条负例。基线在两种子下 Direct 片尾命中 2、4 条，CTC 均为 0。contrast 下 Direct 片尾命中 3、2 条，CTC 命中 1、4 条。2346 的 CTC 每 12 块采样校准时在开发 A 丢失一个“小窝小窝”。逐块采样恢复开发集判定，但训练集仍改变一个片段。保留浮点分类头也未消除所有差异。不能据此宣称量化等价或跨声线稳定。

实验目录在 build/npu-r2-1212-*，a/d 为基线，b/c 为 contrast，e/f 增加连续背景，g/h 再增加末五帧监督。斜杠两侧分别对应种子 1212 和 2346。后缀 -dense 为逐块校准，-packed 为间隔 12 块，-four 为间隔 4 块，-mixed 为间隔 12 块且保留浮点分类头。每组训练的源码摘要以其 pair.json 为准。

下表只列连续解码实验。命中分母为 6 条正例，误触发按一条连续负流上的事件总数统计。两列种子使用同一批数据。

| 方案 | FP32 严格命中 | 逐块校准 QDQ 严格命中 | FP32 连续误触发 | QDQ 连续误触发 |
|---|---|---|---|---|
| Direct 对比组 | 1 / 2 | 1 / 2 | 6 / 4 | 4 / 4 |
| Direct 加背景 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 |
| Direct 加背景及末五帧 | 1 / 1 | 1 / 1 | 1 / 2 | 1 / 2 |
| CTC 对比组 | 1 / 4 | 1 / 4 | 0 / 0 | 0 / 0 |

Direct 背景损失压低了正例响应，末五帧监督只恢复少量命中。CTC 在相同种子下的 b/e/g 和 c/f/h 图分别相同，不重复计算独立实验。保留 CTC 做下一批跨声线验证。当前不替换 R1。无真人或板端性能结论。
