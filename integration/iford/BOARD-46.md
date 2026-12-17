# PCR02 第 46 轮研究机记录

2026-12-16 香港时间。范围为非商业研究、单进程测试，仅更新 研究机 C 的 /customer/bin/prog_pcr02，无回滚副本。未录现场音频。未改 对照机 A、一级 NPU、窗口 FSMN、增量 L5 镜像和热阈值。运行 SHA256 8d548d9a04d404fa966973aea2db42bbaed1280697d92ae3fc6ae6c2bab7c251，BuildID d1ff15eb18d5481451a44102cab6d4069bdb390d。PID 331 持有 IPU 通道 0–3，工作线程 528，分区恢复只读。隔离构建目录没有 Git 元数据，链接时 Git 版本查询提示失败，程序身份按 SHA256 和 BuildID 核实。

## 拆分实验

1. 修正连续训练视图的时间偏移。拼接背景后实际只存在前段和间隔，旧标签还计入了未写入音频的 0–4799 样本。保留旧训练入口便于复现。新训练用发音末端和教师监督共同校正。附加弱读组加入整音节衰减。
2. 冻结原 426 条训练输入，另用本地中文 CTC Zipformer INT8（351 MiB，散列见 iford_teacher46）取 CTC 前 768 维输出，训练集 PCA 压到 320 维，配合原 FSMN 音节后验蒸馏。大模型仅离线使用，未增加板端通道。未扩大原始训练说话人覆盖。
3. 浮点对齐、整音节衰减、大教师、实际 L5 S02 特征和混合五组各五个头。每头在七组固定输入上比较 3 种组合及 18 个门槛。另试大教师直接替换旧连续头，未找到满足预算的增益。S02 组为 852 个视图上的冻结量化特征训练，未端到端微调 FSMN 主干。混合组也未优于基线。
4. 两个一级 29513 参数学生采用双词事件损失、连续困难负窗、蒸馏和末段模拟量化。240 步房间增强组和 160 步轻叠加组都通过 200 步 PyTorch 与缓存 ONNX 对照。仅测浮点一级直通 0.50/0.70，混合命中旧 37+39，新 49+30、49+28，误触 16→25、27。弱重复 27→24、25。均不替换。
5. 同一 L5 校准从 265 扩展至 490 块，增加保持反馈的弱音、噪声、反射和短停顿。829 帧开发集五列平均绝对误差 0.007020→0.004882，类别改变 16→11，最大差超过 0.1 的帧 28→19。160 帧探针峰差 0.803→0.956。新镜像 56a6c3ef3bf5ee241dfb123ca6c6093fdba9fd46bb50609fb571728e84862991。完整回放混合 54+56→51+56，语音和跨声线误触分别 12→13、4→5。拒绝此镜像。

## 实际上板选择

第 45 轮原判决优先。第 46 轮只在未输出的块引入 large-45，阈值 0.999，打印 word46，随对应热阈值提高而禁用。该值是模型分数，未校准为实际正确率。七组开发回放使用原 QDQ 一级与 L5 S02 以及冻结的窗口请求。混合问候 54→55/64，重复维持 56/64，弱重复 41/57，跨声线 22/24，干净 23/24，播放重叠 10/24。混合、普通语音及近音、跨声线、背景误触仍为 12、12、4、1。未改善弱重复。15 个留出说话人组共 7006 条近音负样本，2.807 小时，浮点流式下新增头两词最高 0.95845 和 0.07066 以下，无该头触发。未测完整业务全天误触。

复核直接分段读取 PCM 环，去掉 77280 字节快照，跨回绕保持同一特征状态。ARM 模拟比对 28 组起点及延迟逐字节相同。NEON 按 16 元素整组排除低于既有截断的 logits，保留求和顺序。63 项主机测试通过，含新增头七组逐块分数及判决比对。ARM 模拟生命周期、时限与归一化边界通过。

11:47:49–11:48:49 无唤醒判决，唤醒线程双核口径 348/12036 = 2.89%，业务总 RSS 73864→74388 KiB。前 2250 块全部送入，gaps=0、errors=0、队列峰值 2、最大 89036 us、over40=40。300 次增量推理延后 4 次。只覆盖一次业务启动，不证明消除冷启动问题。参考机 ADB 不可达，缺同场双机回调、独立试次、频繁试喊 CPU、现场打断、长时自然误触及商业许可。

## 复现入口

沿用 [第 45 轮](BOARD-45.md) 研究环境及输入。以下模块均用 python3 -m tools.codex_assets.模块名。OUT 为新目录，BASE 指向第 45 轮输出，R1 指向原 block4 包。

- iford_teacher46 --package R1 --model 中文CTC模型 --root OUT，需 kaldi_native_fbank。iford_train46 --package R1 --root OUT --mode 分别取 fp、weak、large、s02，最后 mixed。iford_select46 --root BASE --models 同组五个模型路径 --output 新文件。用 --replace 评估替换。
- iford_negative44 --package R1 --extra-heads OUT/large-45.json OUT/large-462.json OUT/fp-45.json --shard N --output OUT/negativeN.json，N 为 0、1、2。iford_export46 --root OUT --baseline BASE。沿用第 45 轮编译参数，加 IFORD_GATE46 和 OUT 头文件目录。测试须用 IFORD_PARITY45 和 IFORD_PARITY46 指向对应 parity.so 所在目录。
- 一级在 CASCADE-35 的 continuous 命令上加 --both-words，分别用 --steps 240 --qat 90 --room --overlap 0.18 和 --steps 160 --qat 60 --overlap 0.06。iford_word_ipu --mixed 导出缓存图后用 iford_primary46 --model 缓存图 --output 新文件。
- iford_stream_s02 --level L5 --continuous-calibration 配合 --calibrate，按第 44 轮 S02 流程编译。iford_incremental43 --l5 新镜像 --candidate-digest 新散列，依次执行 mixed、speech、transfer、playback、repeat，随后 iford_calibration46 --traces 镜像目录 --digest 新散列 --root BASE。
