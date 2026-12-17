# PCR02 单进程双模型离线研究

仅供项目所有者非商业研究。权重范围见 R1 来源包 notes/WEIGHT_SCOPE_NOTICE.md。保留 NOTICE.md、MODEL_CARD.json 与 core 的归属文件。原输入没有 MODEL_CARD.json 引用的 weights/NOTICE.owner-research.md。禁止将权重和评测明细随源码公开。分词阈值优化版已在授权测试机切换业务，未更新固件或 OTA。

## 第 29 轮连续流复核

[连续流、历史状态和低电平对照](CONTINUOUS-AUDIT.md)显示，逐条重置的回放不能预测真实连续运行性能。第 29 轮候选在部分场景新增误触，未替换板端第 28 轮。

## 第 28 轮整词候选和序列复核

### 现场对照基线

第 26 轮与 QIVW 并排测试，在同一段四分钟业务回调日志内，按相同词、时间差不超过 1 秒、一对一匹配。小窝小窝 4/11，你好小窝 1/3。缩至 500 ms 结果相同，5 对的时间差均小于 240 ms。QIVW 独有 9 次，其中自研端 1 次有 timing、2 次有 no_match、6 次没有相应候选打印。候选日志有限频。自研机另有两次建会前联网超时，联网失败不等于识别未命中。没有试喊总数，也没有录音或核对每条事件的真实标签，不能当成唤醒率或误触率。

tools/codex_assets/iford_events.py 接受 qivw 与 kws 两个数组组成的 JSON，每项为相对同一起始时刻的毫秒数及词槽号。0 为小窝小窝，1 为你好小窝。--tolerance-ms 默认 1000。只读本地事件，不连接设备。更换版本后请重新截取同一时间段，勿跨版本汇总。

### 声学与计算路径

保留六类 NPU 和预训练 FSMN 两张图，未改 55 50 60 50 预置。IFORD_ACOUSTIC_TRIAL 在一级 NPU 输出之后，缓存 48 个 20 ms 步长的 4 个目标类相对最大值，分 12 个时间段池化。新增 48→24→3 整词分类头在 CPU 运行，仅在末音有支持时参与候选提议，不直接唤醒。一级时序未通过但音节分数够高时也可请求复核。额外提议不覆盖已排队的普通复核，并有 20 个音频块的间隔限制。

IFORD_SEQUENCE_TRIAL 从 FSMN 输出对两词计算 CTC 前向概率，汇合不同对齐路径。仅在原解码未命中、首尾保留且缺失一个中间音节的情况下补偿，不能覆盖插入竞争音节的路径。基于训练集校准的分数对你好小窝和小窝小窝分别使用 -0.35 和 +0.52 的开发集对数几率偏移。分数未做真人校准。初版直接开放两词软匹配在主集新增 2 次误触，放宽重复词后又在 transfer 新增 2 次，均未选用。开发集用于筛选，不能视作独立验收。

从第 26 轮的主机编译选项增加 IFORD_SEQUENCE_TRAIN 构建 train28.so。用 tools/codex_assets/iford_acoustic.py --package <block4> --lib <train28.so> --student <s0c> --graph <adapt.onnx> --output <新目录>。训练集为 528 个负例、24 个你好小窝和 96 个小窝小窝视图，含同源增强。对重复词和替换近音的中段同步做时长变化和衰减。部署编译使用 IFORD_ACOUSTIC_TRIAL、IFORD_SEQUENCE_TRIAL 和生成的 acoustic_weights.h，保留第 26 轮原有宏及 repeat_weights.h。运行 iford_cascade.py --thresholds 55 50 60 50 --trace-onsets --ablate-lib final26.so --ablate-lib proposal28.so，对照第 26 轮和仅增加候选的版本。

### 受控回放与替换

一级主机 QDQ、二级 S02 模拟回放九组配对，未丢原有命中且没有新增误触。主集正例出现事件或进入复核的条数从 321/334 至 322/334，命中 281→282，复核 386→408 次，误触 4/385。混合加噪命中 104→106/128，误触 0/112。重复词弱读 47→48/57，transfer 8→12/24，后者仍有 12/72 误触。speech 与 contrast 分别为 0/72 和 0/48。仅增加一级候选时，加噪多命中 1 条，transfer 多命中 3 条。其余提升来自二级。双 S02 最终版抽查主集、加噪、重复词及 transfer 共 26 个开发样本，找回 6 条，没有新增误触或命中损失。未将中间版全组双 S02 结果当作最终版结果。

关闭复核的原始一级直接命中 215/334，弱音 24/57。既有 128 通道五类候选弱音 44/57，speech 误触 16/72，架构及训练数据也有差异，不能将退化归因于宽度本身。复查较大的 Zipformer 中文 CTC 模型，合成训练声线上两词逐字转写正确 0/24 和 3/24，不采用其硬转写当标签。此项未评估隐层迁移效果，未完成 Zipformer 蒸馏。仍保留两级。

主机 ASan/UBSan 定向用例通过，因运行环境限制禁用 LeakSanitizer。78 项 Python 测试与 ARM QEMU 桩回归通过。测试机 /customer/bin/prog_pcr02 已切换至 acoustic28，SHA-256 为 b7815d192bb2954eebbab9aae691bc3787c1bd49c44e27b8616c16d7cabc1b88。持久预置和 NPU 图未变，板端没有新增回滚副本。仅用于非商业研究。

## 第 26 轮重复音节与弱音复核

第 24 轮程序配第 25 轮灵敏预置作为对照。保留 55 50 60 50 和两个 NPU 图，增加 IFORD_RECALL_TRIAL 与 IFORD_SOFT_TRIAL。前者把长“小”后孤立的“窝”送入可取消的复核窗口，并在“小好小窝”歧义路径允许二级核对两个完整词。一级不直接放行这些残缺序列。

后者只在原解码无结果时使用。两个分离的“小”和末尾“窝”之间，检查第一个“窝”相对空白和其他语音的分差。若第一个“窝”已胜出，仍由原插音规则处理。强竞争音节阻止补偿。分数由训练得到的单调逻辑回归给出，受末音节分差限制，沿用二级阈值。此分数未经真人校准。

在工具环境运行 tools/codex_assets/iford_repeat.py --package <block4> --lib <word24.so> --graph <adapt.onnx> --output <新目录>，编译 fsmn_window.c 时把输出目录加入头文件路径。训练只使用训练声线，正负样本同施加 0%、65%、90%、97% 局部衰减。筛选后有 24 个目标和 91 个替换音节视图，存在同源增强。权重编入业务，板端不需要训练环境。沿用第 24 轮编译选项，加上述两个宏。用 iford_cascade.py --thresholds 55 50 60 50 --trace-onsets --ablate-lib word24.so --ablate-lib proposal26.so 比较完整版本和仅开一级扩召回的版本。

一级 QDQ、二级 S02 同音频回放。候选覆盖按正样本出现直接事件或进入复核统计，不代表正确唤醒。主集覆盖 317→321/334，最终 281/334，误触 4/385，复核 370→386 次。重复词弱音覆盖 53→56/57，仅一级变更仍命中 45/57，叠加二级后 47/57，新增命中为索引 47、51。加噪 104/128，误触 0/112。speech 0/72、contrast 0/48、unseen 1/48、transfer 12/72 次误触。九组逐条未发现新增误触或命中损失。各组有重叠，不合并计数，不能据此推断真实误唤醒率。

### 播放打断与重唤醒

同词防重复按 50 个 20 ms 解码步或 25 个 40 ms 音频块计，两个词独立。tests/iford_ablation_test.c 覆盖直出与复核互相防重，960 ms 拒绝、1000 ms 接受。candidate 的 timing 表示音节时序限制，cooldown 表示防重。候选日志按阶段与词掩码限频。callback returned 只表示本地回调返回。

PCR02 业务 ai_websocket_api.cpp 的 onWakeupDetected 在 PLAYING 调用状态机停止播放并请求新会话，ACTIVE 通过已连接的 WebSocket 发送 wake_up_word 续会话。PROTECT 等待 session_begin 回执期间忽略重唤醒，发出请求后回执超时为 5000 ms。DISABLED、SLEEP 不接受。未修改业务状态机，未验证实际播放打断。

### 双 S02 与测试机

双 S02 弱音回放中，候选覆盖从 54/57 提升到 56/57，复核 28→30 次。对照、仅改一级、完整版本命中依次为 45、46、48 条。一级找回索引 6，二级找回 47、51。仍漏 9 条。该组仅含合成正例。ARM QEMU、主机 ASan/UBSan 定向用例及 76 项 Python 测试通过。

测试机 /customer/bin/prog_pcr02 已换为 recall26，运行文件 SHA-256 为 0b6a2eb6195d52c4c56d5fd96cf5675b52c14133153d83e9cb45416d13b74309。同进程 IPU 通道 1 和 FSMN 通道 2 就绪，持久预置未改，启动打印 profile=recall26。清理本轮暂存、恢复 /customer 只读，无新增回滚副本。仅重启测试业务，未整机重启、未发布。

## 第 24 轮程序持久部署与灵敏预置（第 25 轮测试）

测试机已解除临时挂载，/customer/bin/prog_pcr02 为第 24 轮业务程序。/customer/kws-ipu-1214 含 compact6.img、fsmn.img 和 r1_frontend.bin。分区已恢复只读，旧模型和回滚程序、/data/kws-r24 暂存副本已清理。第 24 轮临时挂载说明及更早的回滚说明只描述当时状态。未更新 OTA 或固件包，未做整机断电重启。

持久预置 /data/pcr02-kws-thresholds 为 55 50 60 50，顺序为你好小窝一级、小窝小窝一级、你好小窝复核、小窝小窝复核。原来为 60 53 60 50。业务重启后打印 thresholds source=data direct=0.55,0.50 verify=0.60,0.50，profile=word24，一级和 FSMN 分别在通道 1、2 就绪。编译默认值未改，/tmp 同名配置仍优先。

同音频配对，一级为主机 QDQ，二级为 S02。九组回放仅主集索引 684 新增一次你好小窝命中。主集从 280/334 到 281/334，385 条负例误触仍 4 次，复核次数从 375 到 370。小窝小窝 145/167、弱读 45/57 不变。原预置下弱读 12 条漏检中 4 条未发起复核，另 8 条复核无完整事件。不要将阈值调整解释为已解决弱读问题。

双 S02 对边界样本抽测，主集 684 的最低分约 0.5302，55% 仍漏检。一级降至 53% 可命中，但 speech 8 的普通对话分数约 0.54975，53% 和 54% 均误触，55% 拒绝。二级降至 55% 会放过 voices 94 的近音。保留二级 60%。开发样本已用于选参，不能代表真人唤醒率。

复用第 24 轮输入和 word24.so，回放参数 --thresholds 60 53 60 50 --also-thresholds 55 50 60 50。可以重复给出 --also-thresholds，每组用相同图和解码库重新运行判决，写入以四个阈值为前缀的新报告。

## 重复词整词评分（第 24 轮，非商业测试）

在第 23 轮 s0c 图、二级 FSMN 和 60 53 60 50 上验证。主机和 ARM 在第 22 轮六类宏基础上加 IFORD_WORD_TRIAL，不能同时开 IFORD_BURST_TRIAL。保留“你好小窝”、普通语速、竞争类别、完整词、最短时长、风险、冷却和用户阈值检查。只对原有短时序门覆盖的完整“小窝小窝”评估重复音节。先要求原始最低分满足用户阈值，每对同音节取 75% 较弱分加 25% 较强分，两个结果取几何平均，再按两组“小”到“窝”的间隔一致性折减。仅在比原分数高时采用。内部 0.75 保持不变。没有增加逐帧神经网络调用。置信度是解码分数，未按真人唤醒概率校准。

主机一级 QDQ、二级 S02 的九组配对回放逐项核对 PCM、标签、起音分数和竞争判定。主集 135/167 与 145/167，385 条负例 4 次误触。普通对话 0/72、困难近音 0/48、未见近音 1/48。唯一恢复的弱读样本为 repeat 38，弱读由 44/57 到 45/57，复核 30 到 29 次。其他八组无事件得失。transfer 仍误触 12/72。两张 S02 定点图覆盖完整 repeat 组，亦从 44 到 45，复核 29 到 28 次。第 38 条的有效起音分数约 0.612、0.980、0.873、1.000，整词 0.817 直通。该组用于开发，不代表真实人群泛化。

另以 iford_six.py --prototypes --full-qat --steps 24 训练，覆盖 TCN 的 16 个线性和卷积层以及学习的竞争头。使用逐输出通道权重及动态批次激活模拟 int8。固定保护分支和残差运算未逐算子模拟 S02，仍需 SDK 独立定点校准。一级 QDQ 主集 134+143，误触 5，transfer 误触 8。未采用此候选。

复现沿用第 23 轮训练环境与本轮研究包。六类对照库为 six22.so，整词库为 word24.so。以下命令在仓库根、已配置 SDK 的环境运行，输出使用新路径。

```sh
rtk python3 tools/codex_assets/iford_cascade.py --package "$BLOCK4" --lib "$SRC/word24.so" --image "$SRC/fsmn.img" --student-ipu "$SRC/s0c" "$SRC/s0c-ipu" --suite repeat --thresholds 60 53 60 50 --trace-onsets --ablate-lib "$SRC/six22.so" --output "$OUT/dual0c-repeat.json"
```

测试机通过原守护程序运行，日志标记 profile=word24。/customer 原分区只读且剩余约 2.1 MiB，程序和模型暂存 /data/kws-r24，通过两处临时 bind 挂载映射到 /customer/bin/prog_pcr02 和 /customer/kws-ipu-1214。未写启动配置。重启后恢复原业务，暂存文件不会自动删除。维护窗口内手工恢复时先核验挂载来源、进程与制品，停止测试业务及其守护，再卸载这两处子挂载，核对原程序及模型后通过原 /customer/prog_application.sh 启动，避免重复实例。不要卸载 /customer 或 /data 分区。

## 六类网络的噪声保护（第 23 轮，离线研究）

保留单进程双 NPU、六类接口和 60 53 60 50 阈值。主候选 s0c 用原来的线性头及学生参数，零步融合。以 12 个单位原型的均值作为第二个 1×12 卷积方向。竞争分差扣除 5 × ReLU(6.5 − 投影)，减少低支持度时错误拒绝“窝”。6.5 和 5 是开发实验参数。该近似不等同于逐个余弦匹配。第一版完整原型计算在 QDQ 出现竞争分差归零，S02 编译未生成可用镜像，已排除。没有新增 CPU 原型搜索或 NPU 通道。

| 一级与解码 | 主集你好小窝 / 小窝小窝（各 167） | 负例误触（385 条） | 复核 | 弱读（57 条） | 未见近音误触（48 条） |
|---|---:|---:|---:|---:|---:|
| 21 轮 class | 135 / 145 | 4 | 374 | 44 | 1 |
| 22 轮 v8d | 135 / 137 | 5 | 381 | 45 | 2 |
| q0c 零步 | 135 / 145 | 4 | 375 | 44 | 1 |
| q8 联合训练 8 步 | 135 / 144 | 5 | 374 | 45 | 2 |
| q24q 竞争头模拟 int8 训练 24 步 | 135 / 143 | 5 | 381 | 44 | 1 |
| b0c 零步加短时序实验 | 135 / 145 | 4 | 375 | 45 | 1 |

上表一级为主机量化图，二级为 S02。q0c、b0c 的主集相对 class 无逐条得失，均恢复第 22 轮丢掉的 7 条噪声正例。b0c 的普通对话 72 条、困难近音 48 条均无误触。仅将第二词直接阈值从 53 调到 52 的 t0c 未改善弱读。q24q 将完整余弦原型当作训练教师，增加特征噪声，对竞争滤波器做模拟量化，不是全网 QAT。其跨声线 transfer 误触从 class 的 12 降到 8，正例均为 8/24，主集仍退化。8 步模型一级浮点主集为 262/334、4 次误触，切到主机量化后恢复 18 条、损失 1 条、增加 1 次误触。不能把精度变化归结为单一因素。

IFORD_BURST_TRIAL 仅用于六类实验，将已有的短间隔重复词内部置信度限制从 0.75 调为 0.70，默认关闭。b0c 满足主机离线目标，但第 38 号弱读的首个有效“小”在主机为 0.708，在双 S02 为 0.612，后者送复核仍失败。没有继续针对该条降低阈值。0c 两种解码在双 S02 上均直接命中第 22 轮丢掉的 7 条噪声正例，另测 pair 14 命中。选定近音索引 30、33、37、40、41、45、46 有 2 次误触，与第 21 轮补齐 40 后逐条一致。短时序改动未在定点抽测上体现收益，保留为对照。主候选 S02 镜像 164928 字节，13 条校验共 1413 帧有 4 帧最高类变化，事件轨迹一致。未做全量双 S02、实机负载、真人口音或长时误触验收，不替换设备。

复现沿用第 22 轮 SDK、语料与命令。训练入口增加 --prototypes --steps 0 生成 s0c，--prototypes --steps 8 生成 s8，--prototypes --head-qat --steps 24 生成 s24q。每次使用新输出目录。主机回放 --student 可加 --float-student，定点回放使用 --student-ipu 指定学生和转换目录。--trace-onsets 记录帧号、五类标记、起音分数和竞争标记，分数不能当作整词概率。iford_compare.py --compare-students 对齐相同解码库、阈值、二级镜像、PCM 和标签后比较两个主机图。

## 六类一级网络（第 22 轮，离线研究，未晋级）

维持单进程两张 NPU 图，阈值 60 53 60 50。第 21 轮的 CPU 分类头改成一级图内的可学习 1×12 卷积，用原线性权重初始化，去掉 12 个 CPU 原型及其相似度保护。第六项为“窝”分数加竞争差值。六类参与联合训练，业务解码仍用前五项产生候选，连续“窝”的起音由第六项竞争，避免中途拆分音节。此设计针对“窝”的混淆，尚未覆盖任意音节的独立拒识。CPU 取消原型检索，但每两帧的特征输入由 256 增至 1664 字节，状态仍为 254×64。不能据此推断整机 CPU 达到 4%。

426 条训练素材含 96 条替换音、32 条弱读变速增强。对齐 22286 帧，把 FSMN 2601 类后验按空白、你、好、小、窝及其余概率质量聚合。联合优化教师 KL、隐层关系、原模型锚定、352 个困难帧的对比项及第二词 CTC。8 步为短程试验，零步仅融合。两次导出完整浮点图 SHA256 一致。仅采用按两帧步进校准的 1550 块结果。

一级 QDQ 与二级 S02 模拟器同音频回放。单元格为正确整词条数 / 负例误触事件数。各组单独看，部分为开发数据，不能累加或换算每小时误触。

| 组别（正、负条数） | 21 轮两级 | 融合零步两级 | 联训两级 | 联训单级 |
|---|---:|---:|---:|---:|
| all 334、385 | 280 / 4 | 273 / 4 | 272 / 5 | 204 / 5 |
| mixed 128、112 | 104 / 0 | 104 / 0 | 103 / 0 | 75 / 0 |
| repeat 57、0 | 44 / 0 | 44 / 0 | 45 / 0 | 24 / 0 |
| speech 0、72 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| contrast 0、48 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| unseen 0、48 | 0 / 1 | 0 / 1 | 0 / 2 | 0 / 2 |
| transfer 24、72 | 8 / 12 | 8 / 11 | 9 / 9 | 5 / 4 |
| voices 24、72 | 10 / 7 | 10 / 7 | 10 / 7 | 6 / 7 |
| holdout 16、48 | 4 / 1 | 4 / 1 | 3 / 1 | 3 / 1 |

主集你好小窝 135/167，小窝小窝 137/167。相对第 21 轮丢 9 恢复 1，新增误触 1。索引 61、214、227、253、266、370、544 都从直接命中变成竞争后复核失败。零步已回退，尚不能分离去掉原型保护与量化的各自影响。主集复核 374 增至 381。弱读有事件或发起复核的覆盖仍是 53/57，不能称一级候选召回提升。下一步先蒸馏原型相似度和噪声正例，再分开验证浮点与定点。

逐项关宏，其他设置保持。DIP 使弱读少 1，ORDER 使 voices 少 3，K2_RISK 使 speech 新增 3 次误触，WO_HEAD 使 mixed 新增 1 次误触，WINDOW 使主集少 3，ROUTE 使 mixed 和弱读各少 1，K2_REPEAT 连带停用依赖它的 DIP，主集少 3。没有无损删除项。保留二级。

S02 定点对浮点参考 13 条 1413 帧有 3 帧最高类变化，事件轨迹一致。另用两张定点图跑 pair，11/12 命中、14 条负例零误触，前版 12/12。以上均非板端。仅限非商业研究，不部署。

复现需要原仓库语料、R1 block4、训练环境和 S02 SDK。以研究包为 SRC，OUT、IPU 为新目录。s8d/ctc.onnx 仅为主干，完整网络在 s8d/dense/ctc.packed.onnx。主机和 ARM 按第 19 轮七宏加 IFORD_SIX_TRIAL，关闭 IFORD_COMPETITION_TRIAL 和 IFORD_K2_ONSET_TRIAL。ARM 在共享级联模式使用 compact6.img，不混用旧图。

```sh
rtk python3 tools/codex_assets/iford_six.py --source "$SRC" --package "$BLOCK4" --lib "$SRC/class21.so" --steps 8 --output "$OUT"
rtk python3 tools/codex_assets/npu_iford_build.py --sdk "$SDK" --data build/data-publish/kws-data-20260930 --packed "$OUT/dense" --output "$IPU"
rtk python3 tools/codex_assets/iford_cascade.py --package "$BLOCK4" --lib "$SRC/six22.so" --image "$SRC/fsmn.img" --student "$OUT" --suite all --thresholds 60 53 60 50 --also-direct --ablate-lib "$SRC/offDIP.so" --output "$OUT/all.json"
```

## 一级近音声学分类（第 21 轮，离线研究）

保留两张 NPU 图和 60 53 60 50 阈值。关闭第 20 轮的 IFORD_K2_ONSET_TRIAL，在第 19 轮七宏基础上增加 IFORD_COMPETITION_TRIAL。其他历史规则仍启用。原 5 类 NPU 继续输出两帧分数，新增“其他语音”由同进程 CPU 侧的一级分类头判别。无需额外 NPU 通道。请勿将权重和评测明细公开。

训练以 64 通道学生的训练集回放为基础，从“小×小窝”替换音和正例、末音等处抽取 365 个竞争帧和 3430 个参考帧。模型输入为当前及前 11 帧的 32 维 log-Mel。训练类别平衡的线性分类器和 12 个球面聚类中心，仅对“窝”的起音判断。线性分数至少 5 且最大余弦相似度至少 0.86 才判为其他语音。这两个操作点用开发数据选定，分数不代表概率。分类器不读取词号、词长或音节间距。

同一段连续发音只分类一次。保持原始起音顺序用于 FSMN 提议，竞争类不提供直接唤醒置信度。早期逐帧替换空白方案改变解码路径，出现新增误触，未采用。直接将竞争投影减入“窝”的 64 个输出权重也做过对照，强度为 1 时弱音组纯 CTC 命中从 26 降至 9，未使用该权重。

|合成近音组|纯 CTC 词匹配前后|一级直接误触前后|完整两级误触前后|二级调用前后|
|---|---|---|---|---|
|contrast，48 条负例|3→2|1→0|0→0|21→21|
|unseen，48 条负例|7→2|6→1|5→1|19→23|
|transfer，72 条负例|15→9|13→7|17→12|47→52|

纯 CTC 仅合并重复帧、去空白并查找完整词序列，每个词每条最多计一次。一级直接对照两边均关闭二级与第 20 轮起音规则，保留其他相同解码设置。完整两级与第 20 轮相比。上表分别计误触事件，各列口径独立。前两组已用于开发。transfer 使用 m5、f5 合成声线，其中一个近音文本与其他套件重复。其数据也用于诊断早期候选，不能视为独立产品验收。双 S02 对 6 条选定近音复查，误触从 5 次降到 1 次，另测“小猪小窝”两版均拒绝。

模型数组 19968 字节，另有偏置，流状态 1552 字节。额外计算主要在“窝”起音，最坏每个起音 384 维线性打分加 12 次 384 维相似度和范数计算。两次训练生成的头文件 SHA256 均为 ee9b5211d1049fcd8d92b541e117733088e3e547cd8b707463e5a61a358b01c9。未测试板端 CPU、真人口音和长时自然负音频。

从仓库根使用原训练环境，STUDENT 指向第 20 轮 student 目录。生成权重后在主机库及 ARM 编译时使用以下选项。保留原有头文件、SDK、训练语料和编译依赖。

```sh
python3 -B tools/codex_assets/iford_competition.py --student "$STUDENT" --output "$OUT/acoustic2"
```

```text
-DIFORD_COMPETITION_TRIAL -I$OUT/acoustic2 -ffp-contract=off
-DIFORD_DIP_TRIAL -DIFORD_ORDER_TRIAL -DIFORD_K2_RISK_TRIAL -DIFORD_WO_HEAD_TRIAL
-DIFORD_WINDOW_TRIAL -DIFORD_ROUTE_TRIAL -DIFORD_K2_REPEAT_TRIAL
```

完整两级主集 280/334、误触 4/385，弱音 44/57，加噪 104/128、误触 0/112，普通对话及近音误触 0/72。调参声线 10/24、留出声线 4/16、transfer 8/24。双 S02 小集 12/12、误触 0/14。上述命中数均保持不变。

## 起音冲突复核与中间特征蒸馏（2026-12-15，离线候选）

仅限非商业研究。沿用第 19 轮的一级 64 通道和二级 hao4 权重，阈值为 60 53 60 50。主机及 ARM 在第 19 轮七个宏基础上增加 -DIFORD_K2_ONSET_TRIAL，依赖 -DIFORD_K2_RISK_TRIAL。

“小猪小窝”在一级出现“小、你、小”的短时竞争，随后识别为 3434。第二个“小”起音到首个“窝”相隔 15 帧，完整路径跨度 34 帧。仅当首个“小”存在原有竞争标志、首段至少 14 帧且总跨度至少 30 帧时，将第二词直接放行改为等待原有 434 复核。每帧 20 ms。无阈值调用及干净起音不受影响。

|合成组|原命中或误触|新命中或误触|复核次数|
|---|---|---|---|
|已知近音 contrast 误触|1/48|0/48|20→21|
|新增近音 unseen 误触|6/48|5/48|18→19|
|弱音第二词命中|44/57|44/57|30→30|
|主集命中及误触|280/334、4/385|280/334、4/385|374→374|
|加噪命中及误触|104/128、0/112|104/128、0/112|128→128|
|对话近音误触|0/72|0/72|50→50|
|调参声线命中及误触|10/24、7/72|10/24、7/72|48→48|
|留出声线命中及误触|4/16、1/48|4/16、1/48|25→25|

上表用一级 QDQ 和二级 S02。移除的误触分别是 contrast 索引 47 和 unseen 索引 33，未新增漏检或误触。双 S02 定向复查索引 47 也从误触变成拒绝，双 S02 小集保持命中 12/12，误触 0/14。unseen 使用不同句子和语速，与 contrast 共用合成引擎和两种声线。剩余五次误触均未调用二级。没有真人或板端 CPU 结论。

训练新增 96 条“小×小窝”类负例，目标音节为 334。对照和蒸馏均使用 394 条，末两层及输出共 9157 个可训练参数。取固定 hao4 输出层前 140 维特征，按原有延迟对齐 22803 帧，以同句帧间余弦相似度矩阵的均方差作为蒸馏损失，权重 20，排除无效帧和对角线。对照不加该损失。两组都按训练集校准 QDQ。困难声线对照命中 15/24、误触 23/72，蒸馏命中 16/24、误触 22/72。两者在 contrast 均误触 6/48，均未选用。

在仓库根使用下列训练入口，B 为授权 R1 目录，LIB 为主机复核库，PREV 为第 19 轮研究包，OUT 为新实验目录。对照去掉 --hidden-kd 并指定另一输出目录。

```sh
python3 -B tools/codex_assets/npu_r7_train.py --profile broad --adapt 24 --distill fsmn --fsmn-package "$B" --fsmn-lib "$LIB" --fsmn-graph "$PREV/adapt.onnx" --repeat-base "$PREV/student" --voice-depth 2 --substitutions --hidden-kd --output "$OUT/kd"
python3 -B tools/codex_assets/npu_ptq.py --pair "$OUT/kd" --data build/data-publish/kws-data-20260930 --packed --stride 1 --output "$OUT/kd/dense"
```

## 第一个“窝”弱读与 96 通道对照（2026-12-15，离线候选）

保留上轮的 64 通道一级和 hao4 二级权重，在六宏基础上追加 -DIFORD_DIP_TRIAL，维持 60 53 60 50。仅供非商业研究。

二级常规路径和原有恢复路径均未命中时，若最后三个起音为“小、小、窝”，要求两次“小”间隔 8 至 20 帧，第二个“小”与“窝”间隔 3 至 12 帧，末音连续两帧有较强证据。在两次“小”之间距边界至少 3 帧的位置，仅考虑空白胜出且“窝”落后不超过 1 的帧。“窝”还须领先其他非空白音节至少 1。取该差值与三个起音分差中的最小值做 sigmoid。分数用于解码，未校准为正确概率。错词号复核仍须达到 0.95。无额外模型调用。

96 通道训练以 c96 为起点，保留原 64 通道蒸馏学生作冻结参考，使用 298 条训练数据。只惩罚负例有效帧中参考空白概率至少 0.95 时最突出的多余激活。训练入口沿用 npu_r7_train.py，增加 --voice-base96 指定 c96 目录，--repeat-base 指向原 student，--profile broad --adapt 48 --distill fsmn --voice-depth 分别取 2、7。使用现有学生的软标签，未重新运行预训练声学模型。npu_ptq.py 使用 --packed --stride 1，iford_cascade.py 使用 --capacity。以下两列误触分别统计 72 条困难声线负例与 72 条对话近音。

|一级与复核方式|困难声线命中 /24|误触|弱音命中 /57|困难声线复核次数|
|---|---:|---:|---:|---:|
|96 通道起点|20|18、10|39|49|
|末两层适配|21|22、20|41|31|
|全七层适配|18|20、12|40|33|
|全七层且强制复核|8|1、1|37|67|
|保留 64 通道并增加弱读复核|10|7、0|44|48|

96 通道仅主机评测，均未选用。64 通道弱音由 43/57 增至 44/57，30 次复核不变。新增命中为 repeat 索引 8，双 S02 同条从未命中到命中，分数 0.96448。双 S02 小集保持 12/12 与 0/14。主集 280/334、误触 4/385，加噪 104/128、误触 0/112，留出声线 4/16、误触 1/48 均保持。新增 --suite contrast 使用两种合成声线和两档语速测试 12 种缺字及替换发音。前后均误触 1/48，来自“小猪小窝”的一级直通。各组不合并计算。

ARM 编译器报告 window_scored_tail 静态栈从 760 增至 776 字节。未测板端 CPU 或真人唤醒率。

## 多声线训练与有序复核（2026-12-15，离线候选）

以 wo4 五宏版为对照，保留一级 64 通道、单进程双模型、balanced.txt 的 60 53 60 50。未加载配置时仍为 60 50 60 50。仅限非商业研究，未部署。

训练新增 eSpeak NG 普通话 m1/m4/f1/f4 三档语速共 192 条，含两词各 24 条及 144 条负例。与七组评测无相同 PCM 摘要。独立 Zipformer 转写与两词目标文字完全一致的仅 0/24、3/24，同音及缺字使文字核查存在局限。训练使用合成目标标签，转写仅供审计。调参和留出声线均来自同一合成引擎。

一级在 298 条上尝试蒸馏约束下的末 4 层和 7 层适配。另以 96 和 128 通道进行主机量化对照。四项在调参声线组分别命中 17、15、20、19 条，但 72 条负例分别误触 23、15、18、22 次，均淘汰。前两项搭配旧复核，后两项搭配新复核，不能据此单独归因于宽度。

二级从 wo4-parent.onnx 出发，在 222 条共 12948 帧中筛得 5 帧弱监督，仅调整“好”的 140 个权重，其他参数冻结。两次训练 ONNX SHA256 均为 90b571c958fd4ed68afaed4ceefabde4bb17481bb06d8081bf6755f83fc210bf。主机与 ARM 同时启用以下选项。

```sh
-DIFORD_K2_REPEAT_TRIAL -DIFORD_ROUTE_TRIAL -DIFORD_WINDOW_TRIAL -DIFORD_K2_RISK_TRIAL -DIFORD_WO_HEAD_TRIAL -DIFORD_ORDER_TRIAL
```

新增有序复核仅在无待处理候选、尾部为 134 且非 2134、“你”到“小”小于 8 帧时检查最近七个音节。要求能追溯四个有序起音，相邻间隔 4 至 30 帧，总长 30 至 75 帧，每帧 20 ms。仍需二级确认。放宽约束的早期版本在主集新增三次误触，已舍弃。

沿用下节环境与转换步骤，PARENT 指向 wo4-parent.onnx，LIB 使用上述六个宏。

```sh
python3 -B tools/codex_assets/iford_adapt.py --package "$B" --lib "$LIB" --graph "$PARENT" --hao --bound 4 --output "$OUT/hao4"
python3 -B tools/codex_assets/iford_verify.py --package "$B" --lib "$LIB" --graph "$OUT/hao4/adapt.onnx" --parent "$PARENT" --adapt-report "$OUT/hao4/train.json" --report "$OUT/hao4/float.json"
```

一级 QDQ 加二级 S02 的逐条对照如下。各组独立统计，误触列为事件数。

|分组|命中前后|误触前后|复核前后|
|---|---|---|---|
|主集|280→280 /334|4→4 /385|374→374|
|弱音小窝小窝|43→43 /57|无负例|30→30|
|加噪|104→104 /128|0→0 /112|128→128|
|对话与近音|无正例|0→0 /72|45→50|
|调参声线 m3/f3|6→10 /24|7→7 /72|36→48|
|留出声线 m2/f2|4→4 /16|1→1 /48|19→25|

调参组仅换二级权重为 7/24，仅改路由为 8/24，合用时“你好小窝”0→2/12，“小窝小窝”6→8/12。双 S02 小集保持 12/12 与 0/14，定向复查新增四条从 0/4 到 4/4。定向复查不计入独立测试。留出组未改善，部分组复核增加，尚无真人、板端 CPU、长时误唤醒或 QIVW 同源对照结论。

## 受限微调与缓存量化对照（2026-12-15）

以 tight16 为对照，一级保持原 64 通道 student。训练集 176 条下，--weak-xiao 加 --repeat-blocks 1、2、4 分别开放最后 4546、8962、17794 个参数，新增 0.1 倍整词 CTC 损失，保留蒸馏和原分布约束。1 层与 2 层 8 步主集分别丢失一条。2 层与 4 层 24 步弱音各找回一条，但主集各新增三次误触。4 层 8 步初筛弱音持平，对话复核额外增加一次。均不选用。数据规模尚不支持更大模型一定更好的判断。

二级仅训练 R1 输出层 2093（窝）的 140 个权重。训练 30 条原样本和 70 条重复词增强，共 7844 帧。两个“小”都有证据时才选择中间弱“窝”，得到 20 个监督帧。其余帧约束漂移。--bound 4 仅限制训练集上该类分数的最大绝对变化。二次训练 ONNX 摘要一致。--bound 2 在主集丢失 3 条，未选用。验证器核查其余参数与原图一致，微调类以 ONNX 为数值参考，其他类用 R1 C 参考。

候选在 tight16 的四个宏上追加 -DIFORD_WO_HEAD_TRIAL。仅在第二词已有四音节、尝试跳过干扰时，允许末音由后续两个强帧支撑。第一词末音孤立且较弱时，另有弱起音会拒绝该次匹配。二级网络形状不变。与原始微调权重单跑相比，两项修正保护了一个原本命中的弱音样本并拦截一个新增的近音误触。阈值采用 balanced.txt 的 60 53 60 50。未加载配置时程序默认仍为 60 50 60 50。

从仓库根调用以下入口。B 为原授权 R1 目录，OUT 为实验目录，LIB 为按下文编译并启用五个宏的主机库。依赖相同的开发语料、SDK 及 Python 环境。不要将权重、语料或评测明细公开。

```sh
rtk proxy python3 -B tools/codex_assets/iford_adapt.py --package "$B" --lib "$LIB" --graph "$OUT/fsmn.onnx" --bound 4 --output "$OUT/wo4"
rtk proxy python3 -B tools/codex_assets/iford_fsmn.py --package "$B" --chunk 10 --output "$OUT/stream10.onnx"
```

固定窗口沿用下文转换命令，输入换成 wo4/adapt.onnx，iford_verify.py 两次均加 --adapt-report "$OUT/wo4/train.json"。回放使用 --student 或 --student-ipu 保持原一级，用 iford_compare.py --image 原镜像 --candidate-verifier 新镜像 原报告 新报告 --output 新文件 逐条核对。--suite voices 用两种 eSpeak NG 合成声线、三档语速，独立进程运行各套件，同一合成器不代表独立真人说话人。

流式图为独立实验，使用 configs/research/iford-stream.ini 和 iford_stream_s02.py。输入 --model float.sim --calibrate fixed.sim --level L1 或 L2，在不同目录分别校准，再按下文用对应配置编译，传入 --model stream.img --offline。两步均需要 --package、--lib 及不同的 --report。校准只取训练组 265 块。四层历史状态逐块反馈，每个音频片段清零。两种镜像在 12 条共 829 帧上均与浮点事件一致，最高分类分别改变 16 和 19 帧，最大 logit 差约 110 和 40。五进五出的流式图与在用单进单出窗口接口不兼容，未用于业务。

## 高风险直通复核与单级流式对照（2026-12-15）

离线候选 tight16 延续 combo15 的三个试验宏，另加 -DIFORD_K2_RISK_TRIAL。一级仍为原 64 通道 student，二级仍为原 80 帧 FSMN。复现时给主机库与 ARM 业务的 KWS 对象统一传递四个宏，使用 balanced.txt 的 60 53 60 50。缺少配置时编译默认值为 60 50 60 50。试验宏默认关闭。

对第二词，四个起音跨度不超过 160 ms 且中间两音仅隔 20 ms 时，交给既有候选机制复核。保留分裂首音、持续起音的直通机会。另对首个“小”前 60 ms 内出现“小、你或好、小”的混淆且中间间隔至少 240 ms 的情形复核。没有降低全局阈值，未引入新模型调用线程。此规则针对开发集误触，仍有过拟合风险。

| 同 PCM 对照 | 前版命中 | 候选命中 | 误触事件变化 | 二级调用变化 |
|---|---:|---:|---:|---:|
| 主集 | 279/334 | 279/334 | 4 → 4（385 条） | 374 → 374 |
| 加噪 | 104/128 | 104/128 | 2 → 1（112 条） | 127 → 128 |
| 小窝小窝弱音节 | 41/57 | 41/57 | 无负例 | 30 → 30 |
| 合成对话及近音 | 无正例 | 无正例 | 3 → 0（72 条） | 42 → 45 |

主集两词分别 135/167 与 144/167。上述各集分别核对事件，无新增误触和正例丢失。一级 QDQ、二级 S02 模拟。样本有重叠，不汇总为现场唤醒率。复核次数不能替代 CPU 实测。

一级训练在原 repeat-base 命令上加 --weak-xiao，使用 broad、8 步、固定 seed 1212。弱化第二个“小”并做快读、慢读加噪，教师在增强音频上重新定位，仅接受起点偏移不超过 5 个学生帧的完整路径，否则沿用投影。以相邻起点中点分隔监督区。176 条含 70 条重复词增强，54 条成功重新定位，28 个弱峰参与训练。使用 npu_ptq 的 --packed --stride 1 做训练集校准。相同早期路由 risk16 下，new16 主集、加噪和弱音节命中均无净收益，二级调用分别增加 1、2、2 次。故未采用新权重。早期路由误拒了两条分裂首音，已从候选排除。

单级研究图缓存四层各 11 帧的 128 通道投影，FP32 历史状态共 22528 字节。每 10 帧处理一次，末块补零后只计有效输出，每条音频清空缓存。用 44 帧左上下文整窗逐块复核 81575 帧，最大绝对 logit 差 0.000794 以内。主集 234/334、负例 5 次，加噪 86/128、负例 0 次，弱音节 32/57，合成负例 0 次。此为主机 FP32 对照，保留整窗校验开销。暂未转换成 S02 多输入模型，不能替换在用 fsmn.img。

```sh
rtk proxy python3 -B tools/codex_assets/iford_fsmn.py --package "$B" --chunk 10 --output "$OUT/stream10.onnx"
rtk proxy python3 -B tools/codex_assets/iford_stream.py --package "$B" --lib "$OUT/cascade.so" --chunk 10 --output "$OUT/stream16.json"
```

仅限非商业研究。未进行板端切换、录音、真人测评、长时自然环境误触测试或 QIVW 同口径 CPU 对照。

## 分级消融与离线候选（2026-12-15）

单进程内一级 CTC 连续处理，高置信完整词直通，残缺候选触发二级 FSMN。两级的价值是按需补召回，直通误触不会自动被二级拦截。当前研究版沿用权重，调路由和解码，未改设备默认值。

同一组按 PCM 摘要与标签逐行对齐。回放用 --direct-only 只保留一级直通，用 --periodic-only 每 600 ms 及尾窗单独判 FSMN。后者不代表有状态流式 FSMN 的上限。只统计 cascade 字段，baseline 是额外计算的旧参考，不能拿工具运行时间推算板端 CPU。

| 数据 | 一级直通 | 定时 FSMN | 前版两级 | 只改路由 | 只改 FSMN | 两项合用 |
|---|---:|---:|---:|---:|---:|---:|
| 弱音节“小窝小窝”命中 /57 | 23 | 34 | 39 | 40 | 40 | 41 |
| 主集命中 /334 | 211 | 未跑 | 278 | 278 | 279 | 279 |
| 加噪命中 /128 | 75 | 未跑 | 101 | 102 | 103 | 104 |
| 双 S02 小集命中 /12 | 11 | 8 | 12 | 未跑 | 未跑 | 12 |

主集、加噪集和弱音节使用一级 QDQ 与二级 S02 模拟。主集两词按“你好小窝”“小窝小窝”分别从 134、144 到 135、144，各 167 条。加噪从 49、52 到 52、52，各 64 条。禁止跨集合相加。主集误触事件维持 4 次（385 条负例），加噪维持 2 次（112 条，一级单跑 1 次）。合成对话 36 条误触 1 次、近音 36 条误触 2 次，均为第二词，与一级单跑同样本。定时 FSMN 在这 72 条上零误触。双 S02 小集 14 条负例无误触。

前版 blend15 开启 IFORD_K2_REPEAT_TRIAL。ctc15 追加 IFORD_ROUTE_TRIAL，允许受时序约束的 2324、344 触发复核。单词路由失败时复用已算出的另一个完整词高分，仍检查阈值和冷却。fsm15 在前版上追加 IFORD_WINDOW_TRIAL，利用下一帧强证据补弱起音，并在重复词中间受限跳过分裂的“窝”。combo15 同时开启三个宏。实验宏默认关闭。

弱音节复核 30 次不变，定时 FSMN 207 次。主集复核 372 → 374，加噪 126 → 127，对话与近音 40 → 42。新增复核没有在主集和合成负例带来净收益。仅保留为研究候选，建议下轮优先验证高风险直通转复核的召回损失。

## 置信度与在线调节

对“你好小窝”增加节奏复核。按 20 ms 的一级帧计算相邻音节起点间隔 a、b、c。当 b+c 至少 24 帧且 b、c 各自至少为 a 的 1.5 倍时，即使分数很高也交给 FSMN 确认。此时一级记录 timing，不占用该词冷却。均匀的快语速和慢语速不触发这条规则。“小窝小窝”和无阈值的旧对照接口保持原行为。规则来自开发集误触分析，带停顿的真人正例可能增加等待或漏检。

业务回调 JSON 的 confidence 使用 0 到 1 之间的模型分数，保留六位小数。一级 direct 取四个音节分数的最小值，通常每个音节使用起始帧的五分类 softmax 最大值。仅对“小窝小窝”的第一个“小”，若起始分至少 0.50 但低于一级该词阈值，且连续三帧最高分音节都是“小”、第三帧得分至少 0.90，则以第一、三帧均值作为该音节分数。中途出现空白或其他音节即中断。该规则不改变起始时刻，仍需满足配置阈值。调阈值可能改变是否采用均值。

二级 verify 用 FSMN 完整事件对应的四个起始帧，取最小的第一名与第二名 logit 之差，再应用 sigmoid。两个阶段分数定义不同，不能把它们直接相加、横向比较或解释成真人正确率。R1 备用路径保留原有接口。日志 decision 代表算法判定，实际业务接收还要查看 detected 和 callback returned。

文件为一行四个 50 到 100 的整数，内置值为 `60 50 60 50`。从左到右依次为一级“你好小窝”、一级“小窝小窝”、二级“你好小窝”、二级“小窝小窝”。每项除以 100 后作为下限，等于下限可以通过。调高一级可能增加二级调用与等待，调高二级只收紧复核。100 仍可能被饱和分数达到。每次只建议改一项并对比同一批录音。

单进程在打开通道时和每 25 个音频块检查配置。/tmp/pcr02-kws-thresholds 优先，其次为 /data/pcr02-kws-thresholds，两者均不存在时恢复内置值。格式或权限异常保持当前有效值，首次加载异常使用初始值。只接受业务用户所有且组和其他人无写权限的普通文件。临时文件可在重启后消失。持久文件应位于设备的持久数据分区。配置按判定时生效，已挂起的候选可能用到新复核阈值。

在交付包目录中编辑 trial.txt，临时应用示例如下。要保存配置，将两条命令的配置路径均改到 /data，先确认没有需要保留的同名文件。用 default.txt 替换 trial.txt 可重设为内置数值。移走临时配置文件后才会读取持久配置。

```sh
rtk proxy adb -s "$IFORD_ADB_SERIAL" push trial.txt /tmp/pcr02-kws-thresholds.new
rtk proxy adb -s "$IFORD_ADB_SERIAL" shell 'chmod 600 /tmp/pcr02-kws-thresholds.new && mv /tmp/pcr02-kws-thresholds.new /tmp/pcr02-kws-thresholds'
rtk proxy adb -s "$IFORD_ADB_SERIAL" shell 'tail -f /tmp/pcr02-kws.log'
```

离线脚本支持 `--thresholds 60 50 60 50`，按上述顺序输入。更新 shared_kws.h 时同步应用 pcr02-shared.patch 并重编 wakeup_test.cpp，否则旧适配层仍会填入 -1。

用业务的 PCR02_NATIVE_KWS 编译参数编译 tests/iford_callback_check.cpp，包含路径优先指定打过补丁的 wakeup_test.cpp 所在目录。测试编译单元本身已经包含业务实现。静态链接时加 -Wl,--gc-sections -Wl,--wrap=_ZN6common13ShmSubscriberD1Ev -lpthread，使用 ARM QEMU 验证两个词的回调 JSON、分数精度和过期事件拦截。该测试只传入固定测试分数，不拉起共享内存订阅。

## 候选诊断

在 /tmp/pcr02-kws.log 中按顺序查看 candidate、decision、detected 和 callback returned。candidate 仅描述当时未直通或复核未通过的原因，后续仍可能复核成功。mask=1 为“你好小窝”，2 为“小窝小窝”，3 表示允许二级复核任一完整词。仅当音频形成可识别的候选时才有记录，不能用缺少日志判断麦克风是否收到声音。

|字段|解释|
|---|---|
|direct low|一级完整词分数低于直通下限，可比较 confidence 和 threshold|
|direct timing|音节跨度异常，检查后续复核结果|
|direct partial|仅有部分音节证据，partial_min 为观测到的三个音节的最低分，不与完整词阈值比较|
|verify low|二级完整匹配但分数不足|
|verify no_match 或 other_word|没有找到完整匹配，或近期事件只匹配到候选范围外的词|
|verify expired|候选词的二级事件已超出最近 20 帧|
|cooldown|同一词触发后仍在冷却期|

confidence=na 表示没有可比较的当前完整词分数。每阶段、每个 mask 最多每秒记录一次候选，下次日志的 suppressed 显示期间省略的条数。不要将单次候选数作为误唤醒统计。诊断不保存录音或完整音节序列。

## 启动和自检

业务补丁调用 shared_kws_poll_open，在同一进程用短时线程创建 IPU 通道。返回 -2 时由 R1 沿用已有门控处理音频，下一块再检查，成功后回收加载线程并切换 IPU。返回 -1 时按原策略等待约 125 块重试。关闭时等待未完成的加载并释放通道。仅同步接口 shared_kws_open 继续使用超过 100 ms 延迟接管的旧逻辑。160 ms 过期条件保持不变。在 /tmp/pcr02-kws.log 中查看 FSMN ready 和 IPU1212 ready。刚启动时 IPU not ready, R1 active 可表示加载进行中。切换时模型历史不共享，横跨边界的唤醒词可能漏检。

异步加载时自动进行一次满窗静音预热，不分发事件，随后清空历史。同步打开仅在 /tmp/pcr02-kws-selftest 存在时执行预热。chunk_peak 表示预热时最慢的前置特征分块，silence 为最后一个分块和复核耗时。预热增加后台加载时间，期间仍使用 R1。业务侧仅在当前帧排队不超过 80 ms 时轮询加载状态并切换，避免将积压旧帧作为首帧交给 IPU。持续积压时会延后切换。

真实候选在等待尾音的 8、10 或 12 块内按最终窗口起点分摊前端计算，保留 160 ms 单块时限。提前直通或流重置会丢弃暂存进度，不跨块持有 IPU 张量。FSMN verify 打印首次复核、每 64 次复核、匹配和错误，耗时仅包含最后一块的剩余工作。checks 和 matches 仅统计真实二级复核，重新打开通道后清零。一级直通仍使用原业务回调日志。

测试机使用 /customer/bin/prog_pcr02，保留 /customer/kws-ipu-1214/rollback-1212 作为单模型回滚点。回滚前核对 [旧版摘要](PCR02-SHARED.md)，在维护窗口内用备份建立临时硬链接并原子替换业务程序，恢复只读挂载。确保旧进程及其守护进程退出后再由 /customer/prog_application.sh 启动。不得重复拉起。复核运行中 exe 和 IPU 通道归属。

## 业务路径

沿用 [单进程入口](PCR02-SHARED.md)，仅新增编译宏 IFORD_RESEARCH_CASCADE。未定义时保留 1212 原解码。视觉模块仍持有设备，唤醒线程占用两个推理通道。现有日志中的 1212 表示一级，需另核对二级两个张量的形状。共享目录为 /customer/kws-ipu-1214，文件为 compact.img、fsmn.img、r1_frontend.bin。依赖既有 R1 备用路径和运行库。装载前需校验模型摘要，程序只对前端表做 SHA-256 校验。

- 一级处理每个 40 ms 块。四个起始 token 均满足对应 softmax 阈值且通过序列和跨度检查时直接触发。“你好小窝”末两个音节起点相距不足 60 ms 时转入复核。阈值根据开发集现象选取，没有做真人校准。
- 符合三 token 后缀的候选收集 10 块后续音频，124 缺少倒数第二个音节时收集 12 块，期间合并候选。取最多 38640 个采样点，按 R1 规则从窗口起点重新计算特征。IFORD 输入 FP32 NHWC 1×1×80×400，输出 1×1×80×2601，剔除尾部无效帧。仅取最近 20 帧中与候选词匹配且满足分数下限的完整事件。首个候选额外等待 400 或 480 ms，后合并的候选等待较短。按词冷却 1 秒，流中断清空历史。
- “你好小窝”的不完整候选 124 和 134 要求缺失音节两侧起点至少相距 160 ms，234 的前两个起点至少相距 40 ms。出现 2334、4434 或 4334 且跨度不超过 75 帧时，重复音节可能遮蔽前缀，允许二级确认两个词中任一完整匹配，按词独立检查阈值和冷却。完整 3434 仍只对应“小窝小窝”，四个音节首末起点相距不足 100 ms 时转交复核。规则来自开发集反例，需用独立快语速、口音录音复测。

- 4234 可能来自 3434 的第一个“窝”末尾混入短促的“好”。若 4 到 2 的起点间隔小于 5 帧、2 到 3 至少 2 帧、整体跨度不超过 75 帧，允许 FSMN 复核两个完整词。每帧 20 ms。该规则不产生直接唤醒。

## 连续音节与短干扰

一级对“小窝小窝”的前三个音节起点检查总跨度。第一声“小”到第二声“小”小于 100 ms 且整词分数低于 0.75 时交给二级复核。四个音节起点的总跨度下限仍为 100 ms。0.75 只用于判断这类短促候选是否需要复核，直接唤醒仍需满足用户配置的阈值。未开启级联时保持原有直接解码。

二级在整个窗口没有完整匹配时才尝试容忍单帧干扰。只处理非空白、非目标且与相邻帧不同的类别，要求该帧前两名的 logit 差小于 2。每次仅将一个这样的帧按空白处理，沿用原有 CTC 检测器。四个目标音节必须完整有序，干扰位于首末音节起点之间，每个相邻起点间隔至多 12 帧（360 ms），目标起点的最小 logit 差至少为 1。最终仍检查候选词、最近事件、阈值和冷却。只重放最多 80 帧的类别编号，不重复运行 IPU。未评分的 R1 对照接口保持原行为。

在两版回放命令中分别指定对应的主机库，使用相同的一级模型与阈值。选项 `--suite mixed` 将原始开发样本分别变速至 94% 和 106%，再叠加 18 dB 的滑动平均滤波噪声，排除重复尾部补齐样本。随机种子固定，录音来源与原开发集重叠。选项 `--suite all --cases 26 73 127 310 314 391 541 555 624 646` 用于复核筛选出的易错样本。相同一级镜像的解码对照使用 iford_compare 默认模式。

## 弱前缀复核

一级仍按原有最高分音节进行直接解码。以下线索只为“你好小窝”增加二级复核机会，必须由 FSMN 确认完整词并通过配置阈值。音节编号 1、2、3、4 依次表示你、好、小、窝。

- 空白帧得分最高且与“你”或“好”的 logit 差不超过 1 时，保留一个弱前缀标记。4 至 45 帧后出现“小”，再过 4 至 25 帧出现“窝”才提议复核。要求“小”前没有其他有效音节起点，或上一音节起点距它超过 75 帧，避免覆盖现有候选。弱标记本身仍按 CTC 空白处理。
- 对 2134 和 1224 的短片段，允许一次插入或重复音节。首末起点跨度至多 75 帧，1224 从第一个“好”到“窝”至少 8 帧。
- 对 424 要求两个相邻起点间隔都至少 8 帧，总跨度至多 75 帧。以上一级帧均为 20 ms。

用 `--suite all --cases 22 389 408 432 433 438 451 456 457 474 532 631 694` 对照易错样本。该列表基于旧版开发集现象筛选，不能用来估计真实唤醒率。一级容量对照见 [容量实验](../../docs/NPU_IFORD_CAPACITY.md)。

## 尾音补验

首次 FSMN 复核未匹配完整词，且解码序列以“你好小”或“小窝小”结束、最后一个“小”的起点位于末六个特征帧内时，仅对一级候选允许的相应词补验一次。补验等待 8 个真实 PCM 块（320 ms），继续使用同一个滚动窗口。直接命中或流重置取消等待，补验自身不能再次触发补验。没有补齐最后一个音节就不能唤醒。首次已命中时不增加等待，阈值、冷却和窗口长度保持不变。

主机脚本通过 `cascade_replay_tail` 识别支持补验的库，结果中记录 `tail_retry`。旧库仍调用 `cascade_replay_scored`，不执行补验。比较两个库时要检查输入、模型和阈值一致。选择 `--suite all --cases 16 24 32 407` 可复核从原开发集中筛选出的四个窗口末尾有前缀的例子，不能当成独立验收集。离线脚本保留原先的模拟静音尾段，设备不会生成静音补帧。

## 离线前缀蒸馏实验

在仓库根目录运行以下命令。PKG、LIB 和 GRAPH 分别指向研发用 R1 包、主机级联库和固定 R1 ONNX。OUT 为新目录。训练只读取训练分组及其增强样本生成监督信号，使用窗口内“你”和“好”的峰值后验，屏蔽补齐帧。仅更新一级输出层这两个音节对应的权重和偏置。模型选择需要额外的独立录音。

```sh
python3 -m tools.codex_assets.npu_r7_train --profile broad --adapt 24 --distill fsmn --fsmn-package "$PKG" --fsmn-lib "$LIB" --fsmn-graph "$GRAPH" --output "$OUT"
python3 -m tools.codex_assets.npu_ptq --pair "$OUT" --data build/data-publish/kws-data-20260930 --packed --stride 1 --output "$OUT/dense"
python3 -m tools.codex_assets.iford_cascade --package "$PKG" --lib "$LIB" --image "$IMAGE" --suite all --thresholds 60 53 60 50 --student "$OUT" --output "$OUT/result.json"
```

最后一步需使用 S02 模拟器环境，IMAGE 指向二级 FSMN 镜像。一级运行主机 QDQ，不能直接部署到 IPU。候选权重与报告限本地研究。

## 一级 IFORD 镜像对照

SDK 指向 IFORD S02 SDK，IPU 为新输出目录，BASE 为原 1212 镜像。用同一解码库可隔离模型差异，对比整版时分别指定对应的 LIB 并记录摘要。下列命令在已安装 SDK 依赖的环境中执行。

```sh
python3 -m tools.codex_assets.npu_iford_build --sdk "$SDK" --data build/data-publish/kws-data-20260930 --packed "$OUT/dense" --output "$IPU"
python3 -m tools.codex_assets.iford_cascade --package "$PKG" --lib "$LIB" --image "$IMAGE" --suite pair --thresholds 60 53 60 50 --first-image "$BASE" --output base-pair.json
python3 -m tools.codex_assets.iford_cascade --package "$PKG" --lib "$LIB" --image "$IMAGE" --suite pair --thresholds 60 53 60 50 --student-ipu "$OUT" "$IPU" --output candidate-pair.json
python3 -m tools.codex_assets.iford_compare --image "$IMAGE" --compare-images --output diff-pair.json base-pair.json candidate-pair.json
```

将两条回放命令的 `--suite pair` 同时替换为 `--suite all --cases 8 417 425 464 515 534 584 643 645 692`，并选用新的输出名，可对照此前 QDQ 变化的十条样本。序号从零开始。此子集经过筛选，不能估算整体表现。省略 `--cases` 可运行所选套件的全部样本。
- window_bank.h 在每个窗口开始时定位每个 Mel 滤波器的非零范围，沿用 R1 双精度常数和求和顺序。编译 fsmn_window.c 时指定 -ffp-contract=off -fno-fast-math。在仓库根执行以下命令核对 256 帧与原 R1 的逐字节一致性。

```sh
rtk proxy gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -I"$B/core" tests/iford_bank_test.c "$B/core/reference64_fbank.c" -lm -o "$OUT/bank-test"
rtk proxy "$OUT/bank-test" "$B/weights/frontend.f32le"
```
- 业务回调复用原 slot 映射。二级时间戳取复核块末端。160 ms 超时检查以当前处理块为准，不含等待后续音频的时间，无法抢占阻塞的 SDK。通道创建、张量或推理失败沿用原回退逻辑。上板前需确认视觉共存、内存、实际线程栈、超时与降级频次。前端重算在 CPU 上执行。

## 离线复现

从仓库根执行。ROOT、B、OUT、SDK、FIRST 分别设置为仓库绝对路径、原 R1 block4 输入目录、空输出目录、已配置的 IFORD S02 SDK 目录、1212 compact.img 绝对路径。依赖原开发数据 build/data-publish/kws-data-20260930、R7 bridge.so、1212 QDQ、ONNX Runtime、Torch、ONNX、NumPy 和 SDK 的 calibrator_custom。SDK 工具请在隔离输出目录运行，避免覆盖中间文件。

```sh
rtk proxy gcc -Isrc -Iinclude -std=c11 -O2 -ffp-contract=off -fno-fast-math -fPIC -shared -Wl,-z,defs -I"$B/core" -I"$B/include" integration/iford/fsmn_window.c integration/iford/cascade_host.c "$B"/core/{r1d_stream,r1dfsmn,r1d_pcm,reference64_fbank,sha256}.c "$B/src/fsmn_detector.c" -lm -o "$OUT/cascade.so"
rtk proxy python3 -B tools/codex_assets/iford_fsmn.py --package "$B" --output "$OUT/fsmn.onnx" --frontend "$OUT/r1_frontend.bin"
```

以下从 OUT 执行，使用匹配的 Python 3.8 环境。量化只用训练组的 30 条。重建后复核摘要和逐帧报告。

```sh
rtk proxy python3 -B "$SDK/Scripts/ConvertTool/ConvertTool.py" onnx --soc_version iford --model_file "$OUT/fsmn.onnx" --input_config "$ROOT/configs/research/iford-fsmn.ini" --output_file "$OUT/fsmn_float.sim"
rtk proxy python3 -B "$ROOT/tools/codex_assets/iford_verify.py" --package "$B" --lib cascade.so --graph fsmn.onnx --sim fsmn_float.sim --calibrate fsmn_fixed.sim --report float.json
rtk proxy python3 -B "$SDK/Scripts/calibrator/compiler.py" --soc_version iford -m fsmn_fixed.sim --input_config "$ROOT/configs/research/iford-fsmn.ini" -o fsmn.img
rtk proxy python3 -B "$ROOT/tools/codex_assets/iford_verify.py" --package "$B" --lib cascade.so --graph fsmn.onnx --sim fsmn.img --offline --report offline.json
rtk proxy python3 -B "$ROOT/tools/codex_assets/iford_cascade.py" --package "$B" --lib cascade.so --image fsmn.img --first-image "$FIRST" --suite pair --output timed-pair.json
rtk proxy python3 -B "$ROOT/tools/codex_assets/iford_cascade.py" --package "$B" --lib cascade.so --image fsmn.img --suite all --output timed-all.json
```

最后两条分别加 --strict 并换新输出名可复测全量复核。两种策略在每条音频后统一补 720 ms 静音并按 40 ms 对齐，逐条重置。仅完整匹配且只触发一次计命中。负例按事件累计。开发集与衍生扰动样本存在相关性，不能估计真人唤醒率或每小时误触发次数。

## “小窝小窝”离线复核实验

在编译主机回放库或隔离 ARM 试验程序时，给所有包含级联头和解码器的编译单元统一追加 `-DIFORD_K2_REPEAT_TRIAL`。默认关闭，测试机上的分段预热版没有启用此规则。其余模型、阈值和音频保持一致。比较前先检查主机库哈希、样本哈希、标签和阈值。

一级发现孤立的“小窝”、两个起点相隔 10 至 20 帧，且“窝”起始帧比“小”的 logit 高不到 2 时，可在没有其他待复核候选时提出第二词复核。新音节出现时取消该推测并清除对应的分段特征进度，保留更完整路径的正常等待时间。两个“小窝”的起点间隔明显失衡，或两段都过短且中间停顿过长时，交给二级复核。以上规则不允许两个音节直接唤醒。

标准匹配和单帧插入恢复均无事件时，实验允许“小、弱竞争音节、小、窝”。两次“小”的第一、二名 logit 差均至少为 2，相邻起点间隔 3 至 12 个二级帧，其中竞争音节到第二个“小”允许缩短到 2 帧。竞争音节不能是“小”或“窝”，且起点分差小于 1.5。最后一个“窝”必须实际出现。实验分数取 sigmoid(min(1.5 减竞争音节分差，末尾“窝”的分差))，仅用于排序和阈值，未经概率校准。若只出现前三个音节，沿用现有尾音补验次数和时间限制。该规则仍受一级候选掩码、冷却和最近事件限制。

第一声“窝”位置的其他弱音节也可能通过此规则，应补测“小某小窝”类近音词和日常对话。不能用困难样本恢复数量推断现场命中率。

### 重复音节训练和独立回放

在原 FSMN 蒸馏命令中使用 `--profile broad --adapt 8 --distill fsmn --repeat-base "$STUDENT"`，保留原始 R1 包、前端库、图参数并使用新输出目录。先用 `--dry-run` 检查来源和增强条数。24 步实验使用另一个目录。只接受固定的 64 通道初始检查点。训练时用干净音频的 FSMN 四音节路径，将 30 ms 帧换算到 20 ms 帧，按训练集观察值补偿 16 帧发射延迟。将四个起点投影到增强音频，在局部窗口选择弱峰。该映射是近似监督。仅更新输出层“小、窝”两行，保留原有类别分布的 KL 约束。变速采用重采样，会同时改变音高。局部衰减和压缩只是吞音、连读的近似模拟。

沿用下方回放命令，另加 `--suite repeat` 和 `--suite speech` 分次运行。前者在去重后的第二词评测音频上按有效幅度区域进行局部衰减和三档变速。后者需要系统提供 libespeak-ng.so.1 和 cmn 声音，在内存合成 12 句日常表达和 12 句近音短句，各三档速度。按 PCM 摘要检查两端输入一致。合成对话不确定性、同音词和有限声线限制了外推，只计数，不折算为实际每小时误触率。

## ARM 验证

按单进程入口构建说明给 shared_kws.c 和 fsmn_window.c 同时追加 -DIFORD_RESEARCH_CASCADE 和 B/core、B/include 头文件目录。与 frontend.o 一起置于隔离 gen_exe 链接的 LIBS 最前，复用已集成 shared_kws 的 libai.a、R1 静态库和 shared.mk。核对链接映射中的 shared_kws_open、window_decode、window_features 和两个包装符号。不要重复链接旧 shared_kws.o。测试时以 tests/iford_shared_arm.c 替换 shared_kws.c，静态链接上述依赖与 -lm -lpthread，在有 r1_frontend.bin 的目录用 qemu-arm-static -cpu max 运行。模拟张量仅验证控制流程。
