# PCR02 双唤醒词静态 DS-TCN 实验

新增的 [255 帧训练、量化和事件对照](NPU_TCN_PAIR.md) 使用独立的合成弱标签实验入口。下面的 137 帧转换对照、检查点格式和数据准入保持原样。

保留 R1 CPU 基线。使用已有 direct_fit 配对训练接口，分别导出 Direct 三分类与 CTC 五符号网络。两者使用相同结构，分别训练、分别推理。不得将两组 logits 混用或套用 R1 的词表、前端和阈值。

## 主机复现

在仓库根目录使用隔离环境。本次测试使用 Python 3.8.10、torch 2.4.1+cpu、numpy 1.24.4、onnx 1.16.2、onnxruntime 1.19.2。命令需使用新的输出目录。缺少 ML 依赖时单元测试会跳过相应项，必须确认两项 HostTest 实际运行。

```sh
rtk python3 -B tests/test_npu_tcn.py -v
rtk python3 -B tools/codex_assets/npu_tcn.py --smoke --arm direct --frames 2 --output build/tcn-direct
rtk python3 -B tools/codex_assets/npu_tcn.py --smoke --arm ctc --frames 2 --dry-run
```

加 `--wav-dir` 指向只含回放样本的目录，逐文件读取单声道 16 kHz PCM16 WAV，每条从零状态开始。报告包含两条软件测试流，合计 162 帧。随机权重仅供转换测试。每个输出目录的 research.onnx 与 report.json 通过 graph_sha256 绑定。

## 接入配对训练

沿用 [direct_fit](../research/direct_fit/README.md) 的数据准入、源代码绑定和运行入口。将配置的 direct_spec 设为 `tools.codex_assets.npu_tcn.candidate().to_dict()`，window_frames 设为 137，chunk_frames 设为 2。只使用可以完整容纳的音频，不截断长样本。导出时将 `--smoke` 换成 `--checkpoint <run>/direct.final.pt` 或对应的 ctc.final.pt，匹配 --arm。仅在可信本地环境使用来源已核实的检查点。报告保留数据证据范围和覆盖类别。人工张量、单类拟合、同源回放都不能证明声学提升。

## 图和流式接口

- 80 通道，8 个因果残差块，时间卷积核宽 3，膨胀率依次为 1、2、4、8、16、32、4、1。覆盖连续 137 帧，最大输入跨度 2745 ms，无未来帧依赖。感受野不等于触发延迟。
- CPU 使用训练仓 logmel32，400 点窗、320 点步进。NCHW 输入为 [1,32,1,T]，T 可选 1、2、4。2 帧时每 40 ms 调用一次，首个完整块依赖 45 ms PCM。连续输入缓存不足整块的特征，仅文件结束可右补零，丢弃额外输出与结束状态。
- 每层 history_i 输入对接上一块 next_i，形状见报告。首块、断流及切换会话时清零全部历史。每方向共 10880 个 FP32 元素，即 43520 字节。设备量化后需检查进出状态的 scale 和 zero point，不能假定量化字节可直接回送。
- 输出 [1,C,1,T]。Direct 依次为背景、你好小窝、小窝小窝。CTC 按现有五符号解码。离线检查用整段 PyTorch 对比每个有效帧的 logits 和 argmax，分块 PyTorch 对比每层状态，浮点绝对与相对容差均为 2e-5。

## SSC305 验收顺序

1. 在目标 SDK 核对 opset 13、九输入九输出、分组膨胀卷积、Concat、Slice 和端口布局。先转换 smoke 图，记录工具版本、图摘要及编译报告。若状态端口受限，评估合并历史张量后重新做逐层对照。
2. 用获准训练集的连续流及非零历史做量化校准，保留独立测试集。对比 FP32、目标模拟器和设备输出，定位首次状态偏差及解码事件变化。
3. 将两条候选与 R1 置于相同真人、近音、播放干扰和长时背景条件下比较分词漏唤醒率、每小时误唤醒和词尾延迟。记录 YOLO 空闲与并发下 CPU、IPU 排队、MMA、功耗、积压和休眠恢复。完成这些验证前保持研究用途，现有产品入口保持不变。
