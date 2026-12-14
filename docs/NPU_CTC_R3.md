# PCR02 NPU KWS R3 迭代与 IFORD 交接

本轮在 [R2](NPU_TCN_PAIR.md) 的 64 通道、255 帧、双帧推理 CTC 上调整训练。保留原来 30 条训练样本与 12 条已观察开发样本，禁止将重复试验增加到独立样本数。仅限合成弱标签开发研究。没有更新 PCR02 业务入口、设备镜像或 R1 默认模型。

## 同条件事件对照

固定 GreedyKeywordDecoder 阈值 0.5、最大跨度 150 帧、冷却 50 帧，逐条复位时只接受恰好一次正确事件。每格左、右数字分别是种子 1212 和 2346 的命中条数，各自分母均为 6。片尾 CTC 分类与连续解码的结果应分开看。

| 实验 | 步数 | FP32 严格命中 | 主机 QDQ 严格命中 | 观察 |
|---|---:|---|---|---|
| R2 contrast | 100 | 1、4 | 1、4 | 本轮重新回放已有的 b、c |
| mean4 | 100 | 2、2 | 2、2 | 1212 的 QDQ 连续负流触发 1 次 |
| aug1 | 100 | 3、3 | 3、2 | 1212 只有第二词命中 |
| aug4 | 100 | 3、3 | 3、3 | 2346 的 QDQ 连续负流触发 1 次 |
| aug2 | 150 | 3、2 | 3、2 | 第一词表现不稳 |
| long | 220 | 2、4 | 2、4 | 2346 的单条负例触发 1 条 |
| control150 | 150 | 3、4 | 3、4 | 2346 的单条负例触发 1 条 |
| hint | 150 | 5、4 | 5、4 | 两种子均无单条及连续负流触发 |

训练时 mean4 将四帧的有效 logits 求均值，最后不足四帧只计有效位置。aug 系列叠加相邻频带插值和特征噪声，数字指时间分组宽度。long、control150、hint 的分组宽度为 1。推理图和解码器均不做时间降采样。

hint 只在训练时使用原始训练 WAV。按每帧能量不低于峰值的 0.001 筛出活跃帧，按目标音节数等分活跃帧序列，在每段中心附近三帧施加弱标签交叉熵，权重从 2 衰减至 0，最后四分之一训练不加提示。相对位置是先验，不能当作人工标注的词边界。控制组和实验组使用同种子、同数据增强、同训练步数。两组重复使用相同开发样本，结果无法证明真人泛化。

### 固定参数后增加的种子与扰动复核

使用 2026、3407 复跑 150 步的 control150 和 hint，其他训练和事件参数不变。四个种子的主机 FP32 和 QDQ 在原始开发集上的严格命中数分别一致。下表为主机 QDQ 结果，扰动只作用于回放音频，未用于训练选参。

| 种子 | control150 | hint | 前补 510 ms 静音 | 0.95 倍速 | 1.05 倍速 | 20 dB 白噪声 | 加噪后负例触发条数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1212 | 3 | 5 | 5 | 6 | 6 | 4 | 1 |
| 2346 | 4 | 4 | 4 | 5 | 3 | 4 | 1 |
| 2026 | 1 | 5 | 4 | 6 | 6 | 4 | 1 |
| 3407 | 3 | 6 | 6 | 6 | 5 | 5 | 0 |

每行复用相同 6 条正例和 6 条近音负例。增补种子只能评估对初始化的敏感性。速度扰动用线性重采样，同时改变音高。噪声按整段波形能量缩放，裁剪在 PCM 范围内。原始音频、变速、补静音和加噪条件均不能当作新增独立样本。3407 可优先用于设备联调，但不能从中估计真人唤醒率。另三个种子在加噪后出现近音误触发，后续应扩大背景及跨声线覆盖。

## 复现训练和校准

主机环境沿用 R2。以仓库根目录为起点，每次用新的输出目录。下列命令用 1212，第二组将种子与目录后缀换成 2346。去掉 --hints 可复现 control150。

```sh
rtk python3 -B tools/codex_assets/npu_ctc_r3.py --data build/data-publish/kws-data-20260930 --seed 1212 --width 1 --augment --steps 150 --hints --output build/replica-r3-1212
rtk python3 -B tools/codex_assets/npu_ptq.py --data build/data-publish/kws-data-20260930 --pair build/replica-r3-1212 --packed --stride 1 --output build/replica-r3-1212/dense
rtk python3 -B tools/codex_assets/npu_events.py --data build/data-publish/kws-data-20260930 --packed build/replica-r3-1212/dense --output build/replica-r3-1212/dense/events.json
rtk python3 -B tools/codex_assets/npu_stress.py --data build/data-publish/kws-data-20260930 --packed build/replica-r3-1212/dense --output build/replica-r3-1212/stress.json
rtk python3 -B -m unittest discover -s tests -p 'test_npu*.py' -v
```

## IFORD 工具链

本机 SDK 的 doc/SDK_Doc_Release/readme.txt 将 305 与 308 映射到 IFORD S02。使用 SGS_IPU_SDK_24091114，运行时报告 S02.0.5_verified_24091114。设备只读检查发现 ARMv7、IFORD SSC029A-S01B、mi_ipu、/dev/mi_ipu、/config/lib/libmi_ipu.so 和运行中的 prog_pcr02。设备树板名不足以区分 305 与 308，设备侧库与工具链的兼容性仍待实测。

使用独立 Python 3.8 环境。除 R2 的主机包外，本次 SDK 路径使用 torchvision 0.19.1+cpu、protobuf 3.20.3、joblib 1.0.1、scipy 1.10.1、onnxoptimizer 0.3.13、onnxsim 0.4.36、PuLP 2.7.0、flatbuffers 23.5.26、Pillow 10.4.0 及已有 OpenCV、PyYAML。转换器及厂商库来自本机 SDK，不随工程分发。只接受可信 SDK 与本地训练产物。

```sh
rtk python3 -B tools/codex_assets/npu_iford_build.py --sdk /absolute/path/SGS_IPU_SDK_24091114 --data build/data-publish/kws-data-20260930 --packed build/replica-r3-1212/dense --output build/replica-iford-1212 --dry-run
```

替换 SDK 路径，确认预检输出后去掉 --dry-run 执行。预检核对文件与模型绑定，不启动厂商编译器。脚本在新目录内运行，保存局部日志、float.json、offline.json、artifacts.json。直接转换原图时即使返回码为 0，模拟器仍可能报 3022 Dilation limit。不可使用未改写的旧 ctc_float.sim。

完成后运行 `rtk python3 -B tools/codex_assets/npu_r3_verify.py --run build/replica-r3-1212 --build build/replica-iford-1212` 只读检查制品摘要、开发音频身份、浮点参考事件和离线模拟统计。对照已有结果时分别使用 build/npu-r3-hint-种子 和 build/npu-r3-s02-种子。该检查能发现意外混用，无法验证外部文件的可信来源。返回码 0 只表示证据链通过校验，仍需检查 changed_frames、changed_traces 与负流结果。

- npu_lower.py 固定双帧 ABI。对间距 d 大于 2 的三点时间卷积，按起点 0、d、2d 各取连续两帧，串接后使用间距 2 和原权重。历史缓存仍从原输入更新。对照 160 块非零初态及后续反馈，比较每层合并状态和分类输出。
- 使用 compact.onnx 浮点图做厂商转换，主机 QDQ 是单独的数值对照。输入 features 与 history 分别为 NHWC FP32 [1,1,2,32]、[1,1,254,64]，输出 logits 与 next 分别为 [1,1,2,5]、[1,1,254,64]。状态每方向 65024 字节。零初态，随后回送实际输出状态。仅末块允许丢弃多余 logits。
- 先校验浮点仿真，随后以训练集 1550 块及其非零反馈进行厂商 L1 校准，生成 compact_fixed.sim 和 compact.img。后者是 IPU 离线网络文件，不能作为设备固件烧写。厂商量化精度由工具决定，不能根据主机 QDQ 推断设备采用同样的逐层位宽。
- 离线模拟器使用 12 条开发音频及 597 帧拼接负流，共 1413 有效帧。报告中的 actual、reference 事件为零起点的 [帧序号, 关键词 ID]，每帧 20 ms。事件时间差只描述两条软件路径的相对差异，不能推算设备词尾延迟。

## IFORD 离线模拟结果

同一版本的厂商离线模拟器对四个 hint 种子逐一加载 compact.img。每次都包括 6 条正例、6 条单条负例以及同一条拼接负流。四组均未触发负例。下表最后两列以各自的未改写浮点 ONNX 为参考。

| 种子 | 你好小窝 | 小窝小窝 | 1413 帧中类别变化 | 事件变化 |
|---|---:|---:|---:|---|
| 1212 | 2/3 | 3/3 | 7 | 一次晚 20 ms |
| 2346 | 1/3 | 3/3 | 7 | 一次晚 20 ms |
| 2026 | 2/3 | 3/3 | 1 | 无 |
| 3407 | 3/3 | 3/3 | 7 | 无 |

联调首选 build/npu-r3-s02-3407/compact.img，SHA256 为 `f76d8a55972b12f7f0bde959f113c4b59008c49c038c5162ae338a6d08b8156d`。这是从观察过的开发集选择的候选。不能将同一组 6 条正例跨种子或跨后端相加，也不能据此推断真人效果。主机 QDQ 的扰动结果无法代替厂商离线或设备的扰动结果。

## 设备验收边界

设备端未上传模型、创建通道、调用 IPU 或改变业务。实际联调仍需核对目标料号、运行时版本和输入输出描述，隔离回放后对比逐层状态及事件，再测 YOLO 并发下的排队、CPU、MMA、功耗、音频积压与休眠恢复。没有独立真人、长时自然负音频和设备结果前保留 R1。
