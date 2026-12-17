# Gate45 研究机选型与复现

仅限研究。测试机更新单业务程序，参考机只读。保留 L5 流式 NPU、一级、原窗口和所有 44B 判决。新路径只补充原路径未输出的块。模型头编入程序，未添加进程或通道。

## 训练

iford_temporal45 使用 426 条固定训练视图，含背景 286、问候词 45、重复词 95。提取 6 个连续 300 ms 时间块，每块 128 维 FSMN 投影及两个 150 ms 区间四音节峰值的平方根，逐块共享 24 维投影，按时间拼接后 32 维隐藏层预测背景及两词。仅缓存投影。损失包含三分类、双词交叉熵、最难的 32 个背景样本。蒸馏变体以已有中文 Zipformer 3.3M 隐状态和 FunASR FSMN 后验为辅助监督，按输入位移和语速映射，未改 NPU 主干。

用 SDK 24091114 和已有研究环境，在仓库根目录以 python3 -m tools.codex_assets.模块名运行以下参数。OUT 是新的空目录，R1 是已校验的 block4 包，需保留第 43 和 44 轮构建及数据缓存。

- iford_temporal45 --package R1 --out OUT
- iford_temporal45 --package R1 --out OUT/continuous --continuous
- iford_temporal45 --package R1 --out OUT/continuous --reuse --mask 0.5 --models OUT/mask，另以 1.0 和 OUT/phone 重跑
- iford_replay45 --out OUT --prepare，随后去掉 --prepare，对每个目录使用 --models。加 --select 导出 weights45.h 和 selected.json
- iford_negative44 --package R1 --temporal OUT --shard 0 --output OUT/neg0.json，另跑分片 1、2

首组 1978 条变换输入。连续组 3408 条，统一八种变换并加入随机前段负语音、噪声、反射、变速和按音节中心弱化。每组包括无蒸馏对照和三个蒸馏种子。四种设置共 16 份候选。整词头直接替换原头会使混合集命中下降，故保留原头。选择首组 control 配合一级连续帧峰值取几何均值，门槛 0.70。连续组 seed2（2346）独立判决门槛 0.999。强音节路径 0.70 时允许独立输出，避免被整词冲突否决。顺序为原路径、强音节、连续头、一级和短片段头。提高对应热阈值后禁用该词新增路径。分数不代表真实概率。

## 开发集与验证

同一 PCM、一级 QDQ、L5 S02、原窗口冻结结果。44B 基线逐组复算一致。混合问候 53→54/64，重复 56→56/64，弱重复 41→41/57，干净 22→23/24，重叠 9→10/24，跨声线 22→22/24。混合、语音、跨声线、背景误触 12、12、4、1 均持平。开发集用于选型，不能据此推断现场提升。15 组留出说话人的 7006 条负样本约 2.807 小时，浮点流式加一级 QDQ 的两个新增时序分支各 0 事件，未计完整业务。

编译 shared_kws.c 时在 Gate44B 宏基础上加 IFORD_GATE45、IFORD_HDI45 和 OUT、业务 HDI、common 头文件目录。后者只读音频状态。测试用 tests/iford_temporal45.c 编译 OUT/parity.so，设置 IFORD_PARITY45 为 OUT 绝对路径运行 iford 测试，60 项通过。逐块检查两个头误差在 2e-5 容限内且分类事件一致。ARM 模拟生命周期及单独算子测试通过。2601 类归一化按最大值减 20 截断分母，理论忽略质量至多 2600 exp(-20)，未对目标分子截断。

程序 SHA256 322107fd10e73d6120e6ab64c0842de0034cbc39d5afeb89cc6dac51544d0c5e，BuildID ca894b0410ff9ace4501c97d572e11cbc37ffdd7。切换前核实原 44B、L5 与固定合成探针散列，切换后核对运行制品、四通道、前端状态、双机事件和线程负载。无现场录音。
