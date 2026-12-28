# F20 单帧有状态 R1

F20 A123X 已用 ADLA 执行单帧有状态图。声学权重沿用冻结 R1。每层 FSMN 有 12 个因果抽头，NPU 对 11 帧历史和当前投影求和。每次调用返回 2601 个 logits 和四层当前投影。宿主按流维护历史，在启动、复位和断流时清零。紧凑 Mel 前端、30 ms 模型帧间隔和贪心解码沿用窗口版。板端运行时核对模型摘要以及五组输入输出的名称、数据类型、形状和布局。

## 构建和部署

工具路径按 [F20 构建说明](README.md) 配置。使用独立的构建目录，用实际 ADLA 摘要构建配套程序。CMake 的 `R1_ADLA_STATEFUL` 默认关闭。下列命令在仓库根目录执行，使用已生成的 `build/r1-borrowed-sdk`。

```sh
rtk python3 tools/codex_assets/amlogic_r1_export_onnx.py \
  --stateful --model models/registry/zh-cn/xiaowo-fsmn-r1-20261107/model-int8.r1hq8 \
  --output build/r1-stateful.onnx
rtk python3 tools/codex_assets/amlogic_r1_compile_adla.py \
  --stateful --onnx build/r1-stateful.onnx --compiler-core "$AML_CORE" \
  --output-dir build/r1-stateful-adla
rtk cmake -S integration/amlogic -B build/r1-stateful-f20 \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER="$F20_CC" -DCMAKE_BUILD_TYPE=Release \
  -DFSMN_SDK_SOURCE="$PWD/build/r1-borrowed-sdk" \
  -DNNSDK_INCLUDE_DIR="$F20_NNSDK_INCLUDE" -DNNSDK_LIBRARY="$F20_NNSDK_LIB" \
  -DR1_ADLA_MODEL_SHA256="$R1_ADLA_MODEL_SHA256" \
  -DR1_ADLA_STATEFUL=ON -DR1_ADLA_BUILD_CONTRACT_TEST=ON
rtk cmake --build build/r1-stateful-f20 --parallel
```

F20 隔离目录中的模型和程序须配对使用。已安装的科研制品位于板端持久数据分区 `/data/kws-r1-stateful.AzNdIP`，包含模型、前端表和三个执行程序。安装回读校验五个文件的 SHA-256，并从该目录加载 ADLA 回放两个词。安装记录为 `f20-stateful-install.json`。

```sh
./r1_adla_stream --research r1-c5_0.adla frontend.f32le --pcm input.pcm
./r1_adla_test_stream r1-c5_0.adla frontend.f32le screen32-001.pcm screen32-010.pcm
```

| 本轮制品 | SHA-256 |
| --- | --- |
| 有状态 ONNX | `a67c63c455a9b5ffd4e5d52d13d326fd3dcbff793e8ccc675e4f4a167ddd0d45` |
| 有状态 ADLA | `0cf788a0f95f8f7d9f0e11582fb384f08e8737b0d3c183c3d07ec540e16ad7a1` |
| 有状态流工具 | `58c8551f3a60b398121c2a66d66afe832f00fc1adbc11e65f5920cd9b6d9e25d` |
| 前端表 | `49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49` |

## 同 PCM 回归

主机 ONNX FP32 的 7,735 帧中，两个图的最高分词元逐帧一致，logits 最大绝对差约 0.00061。F20 两种图在 146 条输入上完成回放，最高分词元变化 2 帧。同一触发的词号、末帧和依赖采样点全部一致。唯一已报事件中的首字帧变化是 `train-21` 的第 43 帧变为第 44 帧，约 30 ms。GROS 若使用首字帧做录音截取，需要涵盖这类量化差异。

| 130 条合成开发片 | 窗口 R1 | 有状态 R1 |
| --- | ---: | ---: |
| 你好小窝，恰好命中一次 | 24/35 | 24/35 |
| 小窝小窝，恰好命中一次 | 16/35 | 16/35 |
| 负例发生触发 | 1/60 | 1/60 |
| 无逐帧回调时宿主每流状态 | 95,464 B | 47,408 B |
| 逐片板端计算及输入输出耗时中位数 | 0.701 ms/帧 | 0.705 ms/帧 |

状态缩减 50.3%，ADLA 磁盘制品从 1,626,056 B 增至 1,641,048 B。两词在按 20 ms 送入 PCM 的试验中，输入管道关闭前均触发。该试验的观测时间包含 SSH 缓冲，词尾到事件的设备延迟仍需带时标的录音。两种图均通过板端双流交错、模型生命周期、回调失败、断流和显式复位后首帧 logits 一致、奇数 EOF 限制。实板有状态程序拒绝加载窗口模型。

把 6 次合成唤醒插入 30 条真人近音短片，组成 57.095 秒连续输入，中途不复位。两种图都得到 6 次预期唤醒，触发词号、末帧和依赖采样点一致，无额外触发。

F20 另按说话人拼接 7,006 条 HI-MIA-CW 真人短片，覆盖 15 人、10,105.503 秒。每位说话人重新开流，流内不复位。两种图都无触发。这是给定词表的连续回放，现场每小时误触仍需自然长录音估计。[HI-MIA-CW](https://www.openslr.org/120/)

回放日志位于 `build/amlogic-r1-stateful/`，`stage-evidence.json` 汇总板端安装、成对回放及各制品摘要。临时回放脚本同目录保留，以核对输入摘要和设备路径。

## 声学升级

三相位开发试验将输入起点错开 0、10、20 ms。任一副路补报使两词各多命中一条，同时在 60 条开发负例中多触发一条。两副路一致才补报时，「你好小窝」只多命中一条，「小窝小窝」无收益。两个现成 Zipformer 也未同时提高双词召回并压低负例触发。历史 PCR02 上，替换一级网络的 S02 和第二词补报融合均出现新的板端或连续负例反例。采用单路有状态 R1 完成当前 F20 部署，近音分差维持实验用途。[声学开发对照](ACOUSTIC-EVALUATION.md) · [PCR02 一级替换](../iford/BOARD-57.md) · [PCR02 第二词融合](../pcr02/R4-K2-FUSION.md)

F20 给同一批 130 条短片追加 250 ms 的真人语音，后缀取自 HI-MIA-CW 的 15 位说话人并轮换使用。「你好小窝」从 24/35 增至 29/35，「小窝小窝」从 16/35 增至 26/35，负例触发维持 1/60。主机冻结 R1 在同 PCM 下逐条复现触发词号、末帧和依赖采样点。主机补等长静音时恢复了同一批正例，其中两条的触发帧相差一帧。后缀来自其他录音，这组对照用于定位音频在唤醒字结束附近被截断的影响。F20 接入应让 AFE 后的音频持续进入模型，并以实际词尾时标测响应。[HI-MIA-CW](https://www.openslr.org/120/)

下一代声学候选复用冻结的小型流式编码器，优先验证两个词各自的四音节序列评分。训练与评测纳入真人口音正词及同一说话人的近音短语，将可区分的音节差异和听审仍歧义的样本分开记录。对每个音节的候选分数、顺序和持续性做短序列汇总，先验证一个小型词级确认头，再决定是否重训编码器。对低置信的正词直接套固定「窝」分差会压掉真实变体。需要使用独立说话人及场次分别核对两词漏检率、自然连续流每小时误触和词尾延迟。TTS、双路盲转写及对齐提供诊断样本和复核窗口，人工复听确定近音与口音的评测标签。[WeKWS](https://arxiv.org/abs/2210.16743) · [两阶段唤醒研究](https://arxiv.org/abs/2605.22120) · [短语位置均衡](https://arxiv.org/abs/2602.08930) · [口音成对评估](../../docs/XIAOWO_ACCENT_RECALL.md)

KeSpeech 可用于预训练或检查口音覆盖，公开的多人群标签包括说话人和官话口音。WenetSpeech 适合按转写定位自然语音候选，原音须按数据集的授权路径取用，再核对是否真的说出了完整目标。HI-MIA-CW 的读词设计围绕「你好米雅」，现有回放仅用于指定负例压力测试。F20 目标词的口音覆盖最终以真人及实际 AFE 为准。仓库已有评测配置要求每词至少 600 次、40 位说话人和 24 小时负例，还需按现有置信区间约束核验实际暴露量。[KeSpeech 论文](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract-round2.html) · [WenetSpeech 获取说明](https://openslr.org/121/) · [现有真人评测配置](../../configs/research/real-human-coverage-v1.json)

已扫描 icefall 引用的 WenetSpeech 校订转写快照 `c101510e85a9244e22f91e44bc736118e2e484b4`。14,639,063 条转写行中，两条完整目标词的文本命中均为零。「小屋小屋」有一处句内候选，尚无原音核验。统计保留在 `wenetspeech-transcript-search.json`，这批数据可作为自然语音负例的筛选来源。[icefall 数据入口](https://github.com/k2-fsa/icefall/blob/master/egs/wenetspeech/ASR/prepare.sh)

## GROS 接入边界

已审查本机 `modules/ai` 的 `origin/f20` 提交 `41f4ead8172288661b8df742bef2b95627c19209`。该分支的 `f20/modules/wakeup/wakeup_stub.cpp` 只提供占位实现。传给现有 ASR 会话的 PCM 发布在 `VoiceAdapter::pushAudio` 中受 `AiAudioCapture::isCapturing()` 控制，唤醒检测要从同一个已有的上行采集入口取唤醒前的 PCM。建议在语音应用的现有 PCM 入口把一份采样送给 NPU 检测器，通过现有语音调度处理候选事件。丢帧或采集源变化使用 `r1_adla_notify_gap`，需要将采集序号或时钟传给该调用方。该分支上行回调当前丢弃 PCM 元数据，缺口检测和真实格式需要用对应 sensor 固件联调。保持采集实现、IPC 和原有会话控制职责。

当前 GROS sysroot 的 `nnsdk2.h`、`libnnsdk.so` 与本轮所用 BSP 文件分别逐字节相同，实板 `/usr/lib/libnnsdk.so` 摘要也相同。窗口版使用此 sysroot 的 NN SDK 头和库重新交叉编译，并通过 F20 流合约。独立 C++17 探针链接 GROS sysroot 的 `libnnsdk.so` 与有状态 SDK 静态库，在 F20 实际回放触发「你好小窝」。新图现已在 F20 隔离目录落地。GROS 驻留进程内接入、实际麦克风/AEC 输入口径、视觉并发占用、现场声学校准与常驻稳定性还要通过同一固件核验。[Amlogic NNSDK C/C++](https://github.com/Amlogic-NN/amlnn-toolkit/blob/main/amlnn_runtime/nn_runtime/readme.md)
