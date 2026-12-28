# A123X F20 的 R1 NPU 验证入口

使用晶晨 NNSDK2 在 ADLA 上运行冻结 R1 的声学网络。前端默认复用紧凑 Mel 表和原位 FFT，保留原始运算顺序。模型窗口为 45 个声学帧，冷启动用有效帧掩码，流重置时清空窗口。输入是单声道 16 kHz PCM16LE，输出是未校准的研究候选事件。模型使用范围见 [R1 权重说明](../../models/registry/zh-cn/xiaowo-fsmn-r1-20261107/rights/NOTICE.md)。

## 生成模型和板端程序

1. 安装 Python 的 NumPy 和 ONNX 1.19.1。准备晶晨 [固定提交的 x86_64 Compiler Core](https://github.com/Amlogic-NN/amlnn-toolkit/tree/a1e625f9c842cff3949b036deb85b2570022bbea/amlnn_runtime/nn_runtime/aml_compiler_core/libs/linux/x86_64)，目录中应有 `libaml_compiler_core.so` 和解开 Git LFS 指针后的 `libcompiler_adla.so`。转换脚本校验两个文件的 SHA-256。
2. 在仓库根目录运行以下命令。设置 `AML_CORE` 指向上述 x86_64 目录，`F20_CC`、`F20_NNSDK_INCLUDE` 和 `F20_NNSDK_LIB` 分别指向 F20 BSP 的 AArch64 GCC、`nnsdk2.h` 所在目录和 `libnnsdk.so`。确认生成的 ADLA 制品身份后，把它的 SHA-256 填入 `R1_ADLA_MODEL_SHA256`。两次编译的模型即使回放相同，也可能有不同的字节和哈希。

```sh
mkdir -p build
python3 tools/codex_assets/amlogic_r1_export_onnx.py \
  --model models/registry/zh-cn/xiaowo-fsmn-r1-20261107/model-int8.r1hq8 \
  --output build/r1-w45.onnx
python3 tools/codex_assets/amlogic_r1_compile_adla.py \
  --onnx build/r1-w45.onnx --compiler-core "$AML_CORE" --output-dir build/r1-adla
python3 -I -S -B research/r1_stream_c/borrowed_weights/materialize.py \
  --repo . --output build/r1-borrowed-sdk
cmake -S integration/amlogic -B build/r1-f20 \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER="$F20_CC" -DCMAKE_BUILD_TYPE=Release \
  -DFSMN_SDK_SOURCE="$PWD/build/r1-borrowed-sdk" \
  -DNNSDK_INCLUDE_DIR="$F20_NNSDK_INCLUDE" -DNNSDK_LIBRARY="$F20_NNSDK_LIB" \
  -DR1_ADLA_MODEL_SHA256="$R1_ADLA_MODEL_SHA256"
cmake --build build/r1-f20 --target r1_adla_replay r1_adla_stream
```

## 板上回放和流输入

使用 F20 固件已安装的板端运行库。把生成的程序、ADLA 模型和前端表放进板端测试目录。SDK 在初始化时验证两份文件的 SHA-256，并用校验过的同一份模型内存创建 ADLA 上下文。声学前向全部交给 ADLA。

```sh
./r1_adla_replay r1-c5_0.adla frontend.f32le input.pcm
./r1_adla_stream --research r1-c5_0.adla frontend.f32le \
  --pcm - < input.pcm
```

流入口收到管道中当前可读的 PCM 就会送入处理，`--chunk-bytes` 是单次读取的上限。解析唤醒事件时选取 `type=research_greedy_proposal` 的 JSON 行，晶晨运行库可能在同一输出流记录初始化信息。可为单次回放设置 `R1_ADLA_PROFILE_DIR` 为独立目录，采集最后一帧的硬件和软件算子时间。

应用可直接链接 `r1_adla_sdk`，通过 [r1_adla_stream.h](r1_adla_stream.h) 使用每流独立的上下文。可在切换采集源或丢帧时调用 `r1_adla_notify_gap`，真实 EOF 用 `r1_adla_finish`。同一实例由调用方串行使用。要构建交叉喂流、回调失败、断流重置和奇数 EOF 的 F20 验证程序，可在配置时加 `-DR1_ADLA_BUILD_CONTRACT_TEST=ON`，用两条有预期事件的开发 PCM 在板上运行。

旁路处理可用 [r1_adla_capture_push_with_span](r1_adla_capture.h) 获取这次成功送入的 PCM 半开样点区间 `[begin_sample, end_sample)`、所属分段和该段起点。辅助模型重置后可按同一段起点将局部样点映射到原生流时钟。重复帧和送入失败保留调用方原有输出值。F20 合约测试覆盖了序号断点、时间断点、重启以及两条唤醒词在五种分块大小下的结果一致性。

构建 Sensor 半包试验可设置 `-DSENSOR_F20_WAKEUP_SCHEDULED_FEED=ON`，并使用包含 `r1_adla_capture_push_scheduled` 的 SDK。原生引擎在段内第 4160 样点及随后每隔 2560 样点按需分开送入 PCM。拍点落在实际包边界时整包送入。采集序号和时间戳按原包检查，辅助线程仍收到原始整包及其完整样点范围。原生回调发生在包已抵达之后，业务实时时延应以板端接收时钟为准。默认 16 kHz、320 样点的采集配置已对齐这些切点。

多路采集可以用 `r1_adla_model_load` 读取并校验一次模型，再用 `r1_adla_create_from_model` 分别建立流。调用方在创建完流后可以释放自己的模型引用，SDK 在最后一路流销毁后释放模型快照。每路流持有自己的 NPU 上下文、前端状态和时间线。

构建时设置 `-DR1_ADLA_COMPACT_FRONTEND=OFF` 可得到稠密前端对照版。紧凑版启用验证目标后，可在板上用 `r1_adla_test_frontend FRONTEND.f32le INPUT.pcm` 检查两种前端全部中间数组、最终特征和分段 CPU 时间。

本入口用于文件回放和 PCM 管道联调。GROS 采集接入、长期运行和真人声学验收属于后续集成。

双词命中、近音误触、预训练模型对照和实验开关见 [F20 声学对照](ACOUSTIC-EVALUATION.md)。

### 锁定 QIVW 工作点对照

`python3 -m tools.codex_assets.pcr02_operating_point --receipt RECEIPT.json --far-budget 1 --recall-floor .70 .50` 对预先冻结的一对工作点重新评分。误唤预算单位为次/小时。两个召回下限依次用于「你好小窝」「小窝小窝」，示例数值用于说明参数格式。等召回的判定要求两个系统均达到同一个预先声明的召回下限，再判断逐词误唤是否更低。

如果误唤预算和召回下限使用两个预先冻结的 QIVW 工作点，在同一命令增加 `--recall-receipt RECALL.json`。工具按 PCM 摘要配对两份收据，核验封存标识、样点数、标注、自然负例审阅以及 R1 工作点和回调完全一致。逐词摘要从 `--receipt` 取相同误唤预算下的召回判定，从 `--recall-receipt` 取相同召回下限的误唤判定，各自附完整统计和收据摘要。

收据 `schema` 为 `pcr02-r1-frozen-point-v1`，`scope` 为 `development` 或 `sealed`。`points.qivw` 携带 `library_sha256`、`resource_sha256` 和 `point_sha256`，`points.r1` 携带完整运行配置的 `point_sha256`。每个 `recordings` 条目记录 `pcm_sha256`、`samples`、`kind`、`targets`、`qivw` 和 `r1`。目标用 `[词号, 起始样点, 结束样点]`，事件用 `[词号, 交付样点]`。两个系统须对同一份无补造尾音的 PCM 执行，收据生产者负责核对真实输入和制品身份。结果 `[]` 表示已执行且零回调，`null` 表示缺少结果。自然负例还需 `source_sha256`，同一源录音不能重复累计时长。

封存比较须传入 `--seal-manifest SEAL.json`。准备评测时独立冻结该清单，把原始文件字节的 SHA-256 写入两份收据的 `seal_sha256`。清单 `schema` 为 `pcr02-r1-sealed-cohort-v1`，`recordings` 包含下列字段。

| 条目 | 字段 |
|---|---|
| 全部 | `kind`、`pcm_sha256`、`samples`、`source_sha256`、`targets`，与收据逐条一致 |
| 正例 | `labels_sha256` 与收据一致，另有按 `targets` 顺序排列的 `speaker_sha256` 摘要数组 |
| 自然负例 | `negative_review_sha256` 与收据一致，`targets` 为空 |

同一录音的派生 PCM 继承原始录音摘要。两类录音合并核验，重复原始来源或 PCM 会使清单无效。一个原始录音可以在同一条目中标多个唤醒窗。同一说话人在不同录音里的摘要保持一致。清单绑定标注和审阅证据，素材及说话人身份由封存方核验。

工具按原有 300 ms 标注窗计算正确单次召回，并报告错词、重复和窗外事件。Wilson 区间继续作为逐窗诊断。封存召回判定用说话人分组的加权 Hoeffding 界，允许同一说话人内部的目标彼此相关，同一人的重复片段无法带来等量的独立证据。自然负例继续用 Poisson 界，只有独立审阅过的录音才进入正式曝光。机器转录筛查另计诊断时长。缺失封存清单或共同曝光时仍可查看诊断统计，优于基线的判定位为未建立。板端资源与业务交付由实测核对。

若回放保留了引擎报告的区间，正例录音可附 `r1_spans` 或 `qivw_spans`，每条为 `[词号, 交付样点, 区间起始样点, 区间结束样点]`。区间与原回调列表逐条绑定。报告在正式正确单次的基础上列出区间相交、区间不相交和区间未提供的计数，并给出不相交事件的 PCM 身份和样点位置。辅助路径应从复核候选读取实际区间，Sensor 业务消息里的辅助依赖样点记录复核就绪时间。引擎报告区间用于错位诊断，正式交付评分沿用原规则。

融合回放可加 `--separated-words` 评估双词合并策略。已通过复核的「小窝小窝」候选在原生同词之后间隔大于 280 ms、候选跨度至少 600 ms、发布时距候选词尾最多 300 ms 时，可以越过 1.5 秒同词抑制。「你好小窝」沿用原独立短语策略。实验入口在打开合并回调后、喂入 PCM 前选择策略。应用 Sensor 融合补丁后可用 `-DSENSOR_F20_WAKEUP_SEPARATED_WORDS=ON` 构建该试验版本，此选项依赖 `SENSOR_F20_WAKEUP_FUSION`，默认关闭。

需要减少每路流的宿主状态内存时，可选择 [单帧有状态 R1](STATEFUL-R1.md)。该入口包括匹配的 ADLA 图、运行库开关、制品校验和 F20 成对回归记录。

F20 的采集帧适配、GROS 影子接入和第二词解码实验见 [四音节补报与采集接入](PHRASE-AND-CAPTURE.md)。

### 共享 Zipformer 编码器的双词复核

研究回放使用 Sherpa-ONNX v1.13.8 和 ONNX Runtime 1.28.2。在 v1.13.8 源码根目录依次应用 [分段时钟补丁](sherpa-v1.13.8-reset-clock.patch) 和 [复核接口补丁](sherpa-v1.13.8-review-io.patch)，然后构建 Sherpa C API。两条唤醒词共用候选生成器已经算出的编码帧，以及同一个模型实例的 decoder 和 joiner。复核会缓存每四个编码帧的受限路径证据，分数落在不确定区间时再运行开放束搜索。校准系数和词元 ID 对应验证使用的 FP32 模型和 263 词元表。

在上述 F20 构建目录开启下列选项。`R1_SHERPA_INCLUDE_DIR` 指向含 `sherpa-onnx/c-api/c-api.h` 的源码根目录，两项库路径指向调用方本次交叉构建所用的 AArch64 制品。

```sh
cmake -S integration/amlogic -B build/r1-f20 \
  -DR1_ADLA_RESEARCH_TRANSDUCER_REVIEW=ON -DR1_ADLA_RESEARCH_SHERPA_REVIEW=ON \
  -DR1_SHERPA_INCLUDE_DIR="$SHERPA_SRC" -DR1_SHERPA_LIBRARY="$SHERPA_C_API" \
  -DR1_SHERPA_ORT_LIBRARY="$F20_ONNX_RUNTIME"
cmake --build build/r1-f20 --target r1_sherpa_review_replay
```

在 F20 测试目录加载匹配的 Sherpa 和 ONNX Runtime，执行 `./r1_sherpa_review_replay encoder.onnx decoder.onnx joiner.onnx tokens.txt < input.pcm`。回放每次输入 160 个原始 PCM 样点，并将 Sherpa 时间戳恢复到 40 ms 编码帧网格。事件行依次记录候选标识、起止样点、候选可用样点、决定、是否运行开放束、声学分数、该批解码与候选复核的毫秒数。决定为 `1` 时接受，为 `0` 时拒绝，为 `-1` 时本次候选无法评估。可加 `--terminal-pcm`，用原始 PCM 审核声学阶段已接受的「你好小窝」，事件行在成功评分时附带词尾分数。末行给出消费样点、解码批次数、候选数、接受数、累计解码和复核毫秒数、峰值 RSS（KiB）。本工具用于共享模型和采样时钟验证，生产验收还需要实时工作队列及 `sensor` 最终的业务事件。

启用 Sherpa 复核时可加 `-DR1_ADLA_RESEARCH_LAZY_PATHS=ON`，让固定路径的 Joiner 在候选窗口复核时取用原编码批次，并在环形缓冲内复用已算批次。开关默认关闭。对比时保留候选分数和交付样点，同时测首次复核的耗时和队列积压。持续读取固定路径分数的重复词试验需要单独验证其输入批次与交付预算。

[PCM 会话接口](r1_sherpa_pcm.h) 接收原生采集已提交的 PCM 区间。它保留跨包的真实短尾，在新分段清除旧上下文。会话回调报告声学起止和复核所用的 PCM 就绪点。启用 `R1_ADLA_RESEARCH_CANDIDATE_MERGE` 后，采集 owner 可在原生送音后调用 `r1_adla_publish_reviewed`，按实际提交时钟交付，通过最大等待样点限制迟到结果，并丢弃已切段结果。一次送音产生多个复核结果时，应按声学结束样点排序后交付。

同时启用两项 Sherpa 复核选项和事件合并选项即可构建 `r1_sherpa_fusion_replay`。传入 `native.adla frontend.f32le encoder.onnx decoder.onnx joiner.onnx tokens.txt`，从标准输入送入 PCM16LE。该工具使用真实的采集和事件合并接口串行运行两路，供同 PCM 回归。主机上的 ADLA 记录回注只证明事件路径，F20 实时验收需要设备上的 ADLA、并发调度和实际业务回调。

[辅助线程](r1_sherpa_worker.h) 在独立线程调用模型，输入和结果各有 16 个预分配槽。采集 owner 只复制已经提交的 PCM。输入发生溢出时，复核从下一段实际收到的连续 PCM 重新开始，唤醒事件仍映射到原生分段和全局样点。[交付接口](r1_sherpa_delivery.h) 由原生 owner 调用，处理结果排序和迟到丢弃。可选通知只唤醒 owner，模型线程不发布业务事件。

在 `r1_sherpa_fusion_replay` 的模型参数后加 `--paced` 可按采集速度送音，并在包边界取辅助结果。`--paced-notify` 同样按采集速度送音，在包间收到通知时也会按已提交样点交付。两种方式均以 120 ms 作为该回放所用的就绪后等待预算。`queue` 行依次记录入队、完成、输入溢出、结果溢出、重启和迟到丢弃。使用 `r1_sherpa_worker_test encoder.onnx decoder.onnx joiner.onnx tokens.txt screen32-001.pcm` 验证溢出恢复、切段、通知和关停。

`--packet-20ms` 可在该回放入口使用 F20 的默认 320 样点送音周期。`--packet-10ms` 用于按 160 样点送音的回放对照。未指定时使用 640 样点。

完整次词词汇试验需开启 `R1_ADLA_RESEARCH_K2_LEXICAL`、Sherpa 复核和复唤复核。词汇分支消费同一编码批次的固定路径分数。在已确认同词前后词段分离的情况下，`R1_ADLA_RESEARCH_K2_LEXICAL_RELEASE` 可试验独立证据的复唤放行。`R1_ADLA_RESEARCH_K2_LEXICAL_ANTECEDENT` 可进一步要求同段、最近的已接受前序事件是「小窝小窝」。使用开启词汇分支的 SDK 时，消费者使用配套事件头文件和公开编译定义。可选的 `R1_ADLA_RESEARCH_K1_HAO_RIVAL` 在原生首词交付前检查「好」附近的竞争音节。

`R1_ADLA_RESEARCH_K1_SHORT_SEPARATION` 试验放行已通过 Sherpa 复核的短「你好小窝」复唤。它要求复核分数至少 0.80、词尾 PCM 分数至少 0.20、声学跨度至少 480 毫秒且短于 600 毫秒，以及与前一次同词结束点的间隔超过 280 毫秒。复用既有重叠检查、采集段和候选时效规则。该开关默认关闭。

`R1_ADLA_RESEARCH_K1_SHORT_CHAIN` 在前述规则放行一个短复唤后，对后续独立首词继续复核。后续首词须先通过原 Sherpa 与 PCM 复核，复核分数至少 0.90、词尾 PCM 分数不低于 0，且满足相同的分离、跨度与时效要求。按此条件补报的候选要凭自身证据重新通过短复唤规则，才能给之后的候选提供相同的前序条件。该开关默认关闭。

`R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK` 为已经确认的短首词保留一个 20 毫秒业务交付周期。复核必须在声学词尾后 300 毫秒内就绪，实际回调仍使用业务线程的 PCM 样点时钟。该试验要求启用 `R1_ADLA_RESEARCH_K1_SHORT_CHAIN`，默认关闭。

`R1_ADLA_RESEARCH_K2_LEXICAL_FRESH_FIRST` 试验在常规 Sherpa 复核后先提交声学跨度至少 600 毫秒、词尾证据年龄在上限内的完整次词候选，再执行复唤扫描。年龄上限由 `R1_ADLA_RESEARCH_K2_LEXICAL_FRESH_MAX_AGE_SAMPLES` 指定，单位为 16 kHz 样点，默认 3200 点（200 毫秒）。其余完整词汇候选仍在复唤扫描后提交。提交继续经过工作线程和业务仲裁，并要求启用次词前序条件。该开关默认关闭。

`R1_ADLA_RESEARCH_K2_SHARED_SHADOW` 默认关闭。试验构建在复核接口补丁之后应用 [共享编码补丁](sherpa-v1.13.8-shared-shadow.patch)，重新编译 Sherpa C API，并将同一批头文件和库提供给 R1 SDK。16 路主搜索和 8 路补充搜索使用同一批编码输出，补充分支只提交「小窝小窝」，声学跨度为 600 至 1000 毫秒，复核分数至少 0.60。如果同一编码批次已有通过复核的次词，且两个候选的起点和终点分别相差最多一个编码帧，补充分支会跳过重复候选。搜索状态按采集段创建和释放，与主链同步处理编码器重置。候选继续使用已交付 PCM 样点时钟，经常规复核和业务仲裁。

`R1_ADLA_RESEARCH_K2_COMPACT` 将轻量因果确认接到同一个编码器的帧回调，默认关闭。开启时在原有 Sherpa SDK 构建参数中加入 `-DR1_ADLA_RESEARCH_K2_COMPACT=ON` 和 `-DR1_ADLA_K2_COMPACT_WEIGHTS=/path/to/compact-weights.inc`，并提供与目标架构匹配的 C++17 编译器。构建核对已评估系数的 SHA-256 并将系数编入静态库。模型和词表使用评估时的同批 Zipformer 资源。采集换段或辅助输入缺口重新初始化确认状态，候选仍由业务所有者应用现有的采集时钟、截止和仲裁规则。

开启紧凑确认后，可另设 `-DR1_ADLA_RESEARCH_K2_COMPACT_PREFIX_PEAK=ON` 评估「小窝小窝」补召回。候选需在此前 220–320 ms 的已提交编码帧上观察到前缀峰值，并通过更高的完整词确认门槛。该选项默认关闭。

此选项的开发工作点使用 F20 的 320 样点分包。连续双词回放中，改用 640 样点可能让同一个已确认候选晚到下一词的接收窗口。对照其他分包时应固定 PCM、模型和仲裁配置，并分别记录每种分包的回调结果与交付时钟。

`R1_ADLA_RESEARCH_SHARED_COMPACT_K1` 默认关闭。启用紧凑确认后，可在同一个编码器回调上评估「你好小窝」的四位置路径和 77 维线性确认。采用 `--greeting-receipt` 导出已评估的拟合回执，通过 `-DR1_ADLA_K1_COMPACT_WEIGHTS=/path/to/greeting-weights.inc` 提供系数。构建核对系数 SHA-256。首词和第二词共用编码器及业务工作线程，并各自保留候选与分段状态。

`R1_ADLA_RESEARCH_SHERPA_K1_WU_VETO` 默认关闭，需要启用 Sherpa 共享模型复核。对普通、重扫和紧凑路径中已接受的首词候选，复用候选就绪时已到达的编码帧及 `iǎo w` 解码上下文。只有候选末端附近的 `ū` 明显领先、且稍宽的时间窗内缺少可信的「窝」类元音时才拒绝。单次复核最多评分 13 个编码帧。

`R1_ADLA_RESEARCH_NATIVE_TERMINAL_PREVIEW` 默认关闭，需要原生词路径和统一候选仲裁。空白类领先时，只有完整前缀、连续末音与近音对照同时支持目标词，才尝试早报。早报先通过当前流的声学否决和仲裁预检，预检通过才更新原生词路径的抑制状态。

当前首词系数在片段隔离回放中增加正确单次命中。完整混合开发流却出现了更多窗外回调和第二词召回下降，启用此选项仅用于复现和定位这些差异。

评估目录包含 `v323-position-ctc/context-5.pt`、同名 JSON、`v325-student.npz`、同名 JSON 和 `v325-causal-prelaunch-config.json` 时，可在 NumPy、PyTorch 环境中导出 SDK 系数。

```sh
python -m tools.codex_assets.amlogic_r1_export_compact \
  --evaluation-dir /path/to/evaluation \
  --output /path/to/compact-weights.inc
```

在共享编码补丁之后可叠加 [双路批处理补丁](sherpa-v1.13.8-batched-shadow.patch)。两路继续使用各自的候选数限制和搜索状态，每一帧共用批量解码器与连接网络。同一帧中，最后两个词元相同的路径可共用声学分数，路径各自累计历史分数。该补丁沿用共享编码 C API。

快速回放丢弃过期辅助结果后继续处理 PCM。发生丢弃时，标准错误输出 `fast-stale` 及累计次数。

#### Sensor 试验接入

[Sensor 融合补丁](f20-sensor-fusion.patch) 适用于 `modules/sensor` 的 `7300a0ec830e` 工作树中已有的原生唤醒实现，请先在隔离副本运行 `patch -p1 --dry-run`。补丁新增默认关闭的 `SENSOR_F20_WAKEUP_FUSION`。选用融合时还需启用 `SENSOR_F20_WAKEUP`，把 `SENSOR_F20_WAKEUP_SDK_DIR` 指向同批交叉构建的 ADLA、复核、交付及受限搜索 SDK，连同匹配的 Sherpa C API 和 ONNX Runtime。包内头文件需包含改版 Sherpa C API 头。融合构建以之前同 PCM 验证使用的 ADLA 研究开关与词表为配套输入。

试验编译打开 `R1_ADLA_STATEFUL`，并打开下列带 `R1_ADLA_RESEARCH_` 前缀的选项。`BU_VETO`、`CANDIDATE_MERGE`、`K1_FORWARD`、`K1_GREETING_GAP`、`K1_WEAK_HAO`、`K2_REPEAT_PENDING`、`K2_REPETITION_GAP`、`K2_SOFT_PATH`、`PHRASE_POLICY`、`SHERPA_REVIEW`、`TERMINAL_PCM`、`TRANSDUCER_REVIEW` 和 `WORD_PATH`。运行时启用原生词尾特征缓存与分离首词的合并规则。此组合对应带完成通知的同 PCM 开发回放。

试验布局将 `zipformer/{encoder.onnx,decoder.onnx,joiner.onnx,tokens.txt}` 放在原生模型所在目录，运行库与目标机加载路径配套。辅助线程通知 Sensor 的现有采集 owner，owner 在媒体租约内交付 `AudioWakeEvent`。辅助事件的依赖样点取实际参与复核的 PCM 就绪点，原生事件继续报告原有的词尾 logit 分差。缺少辅助模型时，仍由原生检测发布。此布局需先在 F20 测试环境完成加载、真实事件和端侧开销验证，待验证后再决定业务切换。

[F20 业务事件观察器](f20-observer) 独立构建。用 F20 C++ 交叉编译器配置该目录，`GROS_RELEASE` 指向配套 GROS 发布目录，`GROS_SYSROOT` 指向 A123X 目标 sysroot。板端执行 `./f20_wakeup_observer SENSOR_PID SECONDS SENSOR_SHA256`，最后一个参数填待验收 Sensor 制品的 SHA-256。观察器通过 GROS 进程传输订阅 `sensor/audio/wakeup`，输出 JSONL，包含进程制品身份、真实业务事件、约每秒一次的进程 CPU ticks 和 RSS 页数，以及所收到事件之间的序列缺口。采集时保留完整的 `begin` 至 `complete` 记录和进程退出码，确认该采集窗口只有一个 Sensor 发布者。业务词尾延迟需将同会话的人工标注 PCM 词尾对齐到事件时钟；依赖样点用于检查决定所用音频，包时间戳用于追踪采集路径。

AArch64 仿真已用实际 Sensor 唤醒目标文件和隔离的 GROS 进程通道，核对两词的原生消息与首词的辅助消息。40 ms 节奏下，主采集队列零丢包时，辅助队列仍有过载丢包。放慢送音后，辅助结果可以因采样交付点超过 1920 点等待预算被丢弃。实机验收应把两路队列和超期结果与同会话业务回调一起核对。仿真使用固定的原生声学推理轨迹和文件 PCM，设备侧时延与资源使用设备实测。

主机执行 `python -m tools.codex_assets.amlogic_f20_session --pcm session.pcm --observer observer.jsonl --marks annotations.json --sensor-sha256 SENSOR_SHA256` 汇总同会话证据。输入为连续 16 kHz 单声道 PCM16LE，采集前预留观察器订阅建立的时间，采集后预留最后一条回调的交付时间。标注文件使用下列字段。

| 字段 | 内容 |
| --- | --- |
| `schema` | `f20-timed-pcm-v1` |
| `pcm_sha256`、`observer_sha256` | PCM 文件与完整观察日志的 SHA-256 |
| `sample_rate_hz` | `16000` |
| `sample_zero_monotonic_ns`、`max_clock_error_ns` | 通过独立校准得到的样本零点在板端 `CLOCK_MONOTONIC` 上的估计值及整段最大误差。保留原始校准记录，覆盖时钟漂移和时间戳测量误差 |
| `windows` | 按样点排序且不重叠的半开评分窗口。各窗口包含 `start_sample`、`end_sample` 和 `word`（0 负例、1 你好小窝、2 小窝小窝），正例另含人工标注的 `word_end_sample` |

报告按词保留正确单次、漏唤醒、错词、多个事件及窗口外事件。词尾到回调接收的延迟以校准误差区间报告。`latency_by_word` 汇总每词正确单次唤醒的样本数及最近秩 P50、P95 区间，无有效样本时分位数为 `null`。时钟误差可能改变窗口归属时拒绝评分。CPU 是观察期间的 Sensor 进程占用，RSS 是定期采样的最大值。应保留独立自然负例和锁定 QIVW 的同 PCM 评分报告作为工作点对照材料。

### 可选 PCM 词尾复核

研究构建可设置 `-DR1_ADLA_RESEARCH_TERMINAL_PCM=ON`。需要显式调用
`r1_adla_enable_terminal_pcm` 启动每流一个工作线程。上游提议器通过
`r1_adla_offer_terminal_pcm` 提交已输入当前流的 PCM 片段及对应的首词事件身份。
片段使用 16 kHz 单声道 PCM16，`observed_end` 是当前流的绝对样点，
声学词尾是片段内的相对样点。调用遵循同一流串行、回调不可重入的约定。

回调只采纳同一段、同一首词起止帧及同一依赖样点的就绪结果。工作位忙、结果
未就绪、段号变化或身份不匹配时，按原送音时间交付原回调。状态统计中的增量
包括评分工作区、单个 PCM 快照和同步状态，线程栈另有 256 KiB 的配置上限。
同时启用 `R1_ADLA_RESEARCH_K1_FORWARD` 时，可用
`R1_ADLA_FORWARD_TERMINAL_PCM=1` 启动 `r1_adla_stream` 的原生提议模式。
它在首词前向路径进入待确认状态时提交复核，只采用当前模型帧依赖点之前的
PCM，并且仅对下一帧真正由该路径确认的首词生效。常规首词和第二词继续按
原规则交付。该模式为 PCM 历史另分配 64 KiB，CLI 完成时报告提议、提交、
确认、就绪和拦截计数，并记录最后一次提交的排队、评分开始、结果发布和
最后一次确认检查的单调时钟纳秒值。分析时先核对两个记录的段号及模型帧，
零表示该阶段尚未到达。提交时钟在 PCM 快照复制之后记录。未设置环境变量
时，研究 CLI 沿用原有行为。时延测量应使用 Release 构建，并记录输入块长度。

`R1_ADLA_FORWARD_TERMINAL_PCM=cache` 启用另一种试验方式。它在送音入口先
准备已完整到达的能量和频谱帧，前向候选仅合并截止到当前依赖采样点的缓存。
仍只复核确认身份完全匹配的首词。该模式没有评分线程，CLI 分别报告连续
准备阶段的帧数、累计耗时与单块最大耗时。准备阶段占用送音线程时间，
原回调的采样时间一致性需与实际墙钟时延分别验证。

### 可选双路候选合流

`R1_ADLA_RESEARCH_REPEAT_MIDGAP=ON` 打开「小窝小窝」中间间隔复核试验，需同时
启用 `R1_ADLA_RESEARCH_REPEAT_FALLBACK`。只有原候选和同批替代都未通过，且原候选
恰好在两次「小窝」之间多出一个 40 毫秒编码帧时，才使用这一试验路径。它同时要求
较强的逐音素声学证据、目标与竞争发音的分差以及已经收到的低能量词尾。候选仍经
PCM 连续性、回声和合流检查，在本次输入包交付。此路径复用已有编码与复核结果。

`R1_ADLA_RESEARCH_REPEAT_SCORE_SLOPE=ON` 打开第二词紧凑发音的分级置信门限，需启用
`R1_ADLA_RESEARCH_REPEAT_FALLBACK`。当原发音已过复核但低于交付置信门限、同批替代
提议也未通过时，它只在最长音素间隔不超过 4 个编码帧、最弱音素证据和目标竞争分差
均合格的短发音上，在现有 0.72 和 0.80 门限间按路径分数过渡。候选继续经过原 PCM
连续性、回声和合流检查。研究开关默认关闭。

`R1_ADLA_RESEARCH_SHORT_REPEAT=ON` 打开短第二词复核，需启用 `R1_ADLA_RESEARCH_REPEAT_FALLBACK`。
时长为 520 毫秒至不足 600 毫秒的候选须满足更强的音素路径条件，并达到 0.95 的复核置信门限。
合流只在前一次第二词由主识别链交付、两次发音相隔至少 280 毫秒、且间隔中检出真实静音时，
使用这条短发音证据放行。原有重叠、回声、交付时效和重复检查仍生效。研究开关默认关闭。

`R1_ADLA_RESEARCH_GREETING_RESCAN=ON` 打开首词拒绝回看，需启用 `R1_ADLA_RESEARCH_REPEAT_REVIEW`。
只在原首词候选被声学复核拒绝的当前输入包内，顺序复用同一搜索工作区复核三个发音路径。
替代候选与原候选必须显著交叠，并通过词尾及重复保护。已有的词尾近音拒绝不会触发回看。
研究开关默认关闭。

`R1_ADLA_RESEARCH_SHERPA_K1_NEAR=ON` 打开 Sherpa 首词近音保护试验。当近音路径明显
强于「你好小窝」、原词尾评分为负且仍在原接纳范围内时，检查词尾前后 40 和 80 毫秒
位置的评分。只有四个位置都能用当前已收到的 PCM 评分、且评分都为负，才拒绝候选。

设置 `-DR1_ADLA_RESEARCH_CANDIDATE_MERGE=ON` 构建研究 SDK。创建流时将
原 `event_fn` 设为 `NULL`，在首次送音前调用 `r1_adla_enable_candidate_merge`。
合流回调提供词号、候选来源、声学起止样点、交付样点和段号。

辅助提议器先复核候选，再在对应 PCM 块送入后调用
`r1_adla_publish_secondary`。候选的交付样点须等于当前流已消费的绝对样点，
同一块内按声学结束样点提交。相同交付样点由原生候选先处理。
断流或重置会清除合流历史，辅助提议器也须丢弃上一段的待提交候选。
同一实例由调用方串行使用，回调内不可重入。

45 组合流参数在 12 路锁定开发 PCM 的回放中均未让两词在 300 ms 间隔组
同时超过 QIVW 且守住三区组的正确单次、错词、窗外和重复计数。
该开关沿用已有研究合流窗口。AArch64 三段前缀验证覆盖新版回调接口，
声学前向来自 CPU ONNX 回放桩，辅助候选使用已有离线复核结果。

### 辅助候选的发现与交付时钟

辅助提议器可以用较细的 PCM 块发现新候选，在既有 F20 送音边界提交结果。
候选的实际可用样点约束复核可读的 PCM。如果复核头按 640 样点块训练，
其中的时序特征仍按该训练口径取值，回调交付样点按真实完成和送音边界记录。
断流后两路共同切换段号，并以新的段起点计算块边界。

在 12 路开发 PCM 上，10 ms 检查使 647 个辅助候选均比 40 ms 检查早
10 ms 就绪，候选词号和声学区间逐条一致。20 ms 检查没有提前，5 ms
检查与 10 ms 的逐事件时钟相同。冻结原训练口径并按拆分的主机服务时间
重建队列后，300 ms 间隔组达到首词 76、次词 59，错词 4、窗外 17、
重复 0。

AArch64 仿真中，两个同 PCM 前缀复现了辅助候选提前发出的结果，F20 软件
回调探针在其中一个前缀把首词的交付样点从 105600 提前至 104960。
探针由 CPU ONNX 前向桩提供原生事件，并按已核对的复核结果提交辅助事件。
设备侧仍需用实际采集、编码、复核与交付时间核定能否兑现这一时序。

主机按墙钟送音时，原 10 ms 提议仍可能错过期望的交付块。研究构建将编码器
就绪检查改为达到所需帧数即可运行，在同一组 12 路 PCM 上进一步提前 10 ms，
647 个提议的词号和声学起止样点保持一致。首词的目标交付块在主机
F20 SDK 加 NNSDK 轨迹桩的联调中得到复现。让复核器读取提议器输出的
同一批编码帧，可避免重复运行编码器。长静音导致的提议器内部重置需核对
全流词时钟后再启用复核或合流。

[Sherpa-ONNX v1.13.8 时钟补丁](sherpa-v1.13.8-reset-clock.patch) 在自动重置
解码器时保留特征流已处理的帧数。已知会议误触的原始相对区间为
1.760–2.320 秒，修正后为全流样点 21137920–21146880。复核可从正确的
PCM 和编码帧读取该窗口，实测首词复核分数 0.135，低于冻结门限 0.5。
该会议片段用于回归已知反例。

在启用合流后、送入 PCM 前调用 `r1_adla_enable_separated_first_word`
可复现实验性的首词同词冷却豁免。新的辅助首词已经通过复核，同时要求它
的声学起点落在前一原生同词的结束样点至少 280 ms 之后，其声学时长至少
600 ms，且声学尾点到交付的间隔不超过 300 ms。其他候选继续接受已有的
重叠和冷却检查。此选项默认关闭，距离均以 16 kHz 样点计算。

12 路开发回放启用该策略后，300 ms 间隔组的正确单次为 77／59，
锁定 QIVW 为 76／52。错词、窗外、重复分别为 4／17／0 和 1／16／0。
在 45.2 秒主机同 PCM 联调中，已经通过复核的首词于 704000 样点进入
F20 SDK，默认策略抑制该次事件，试验策略在同一交付边界发布。
两个原生流均由同 PCM 的 NNSDK 轨迹桩提供声学分数。

随后在 F20 真实 ADLA 上用同一 45.2 秒 PCM 和同一辅助候选表复跑，默认合流
产生 10 条回调，启用试验策略产生 11 条。新增回调在样点 704000 交付首词，
其他回调逐条一致。两轮处理 1506 个声学帧，分别耗时 1.316 秒和 1.300 秒。
这是独立进程的文件回放耗时，辅助复核已事先计算。运行的业务
`sensor` 仍使用现有原生唤醒入口。
