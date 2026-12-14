# PCR02 KWS R8 近音联合训练与在线补报

保留 R1 和 1212。四个单模型未通过 [R7](NPU_IFORD_R7.md) 的主机筛选。附加的三模型研究方案只补回一条播放干扰正例，暂不建议部署。本轮两次 ADB 检查未发现设备，未采集麦克风、写设备或发布。所有新增结果均来自主机。

## 数据边界

- 原始训练集 30 条，含“你好你好”9 条和“窝小窝”7 条。用这 16 条训练负例交叉拼接 16 条，间隔为 0、80 或 240 ms。首版按索引拼接触发 255 帧上限，改为长短配对，保留完整语音。检查目标序列中不含两种唤醒词。拼接标签为弱标签，未重新听审。
- HI-MIA 候选材料标记 ctc_training_allowed=false，未作为训练输入。R7 的“你好小吴”“你好亚”仅用于回归。没有找到新增且获准用于本轮 CTC 训练的这两种近音录音。拼接增加了组合，没有增加独立说话人或近音词种类。
- media 加 36 条场景，broad 加 60 条。计入拼接后各 82 和 106 条。对照 174 段常规回放和 97 段补充压力测试，共 263 个不同 PCM 哈希，均与四臂训练 PCM 无精确交集。衍生音频和尾静音复用同一来源，已观察开发结果，不能视作独立盲测。
- 基于 1212，保留原始训练帧 logits 约束，增加负例目标相对两条整词 CTC 路径的代价间隔约束。head 仅训练输出层 325 个参数，tail 同时更新最后一个残差块，共 4741 个参数。沿用 R7 的原始训练集校准和 C 解码器。

## 主机 QDQ 严格命中

每条正例只报一次且词号正确才计入。最后两列按迁移集无尾静音统计，追加 250 ms 静音的分组计数一致。

| 方案 | 原声 /4 | 反射 /4 | 电机 /4 | 后方播放 /4 | 中距媒体 /4 | 迁移 /32 | 迁移负例事件 /22 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1212 | 4 | 3 | 3 | 1 | 1 | 21 | 0 |
| head24-media | 4 | 4 | 1 | 0 | 2 | 16 | 2 |
| tail24-media | 4 | 3 | 2 | 1 | 3 | 16 | 1 |
| tail8-media | 4 | 4 | 2 | 1 | 2 | 20 | 1 |
| tail8-broad | 4 | 4 | 2 | 1 | 2 | 20 | 1 |
| 三路补报 | 4 | 3 | 3 | 1 | 2 | 21 | 0 |

R5 原声与白噪声正例各臂均为 6/6。head24 在加噪连续负例上还出现一次误触。四个新模型都在第 95 段误报词 2，head24 还在第 107 段“你好小吴”误报词 1。不能依据这些观察认定独立近音问题已解决。

## 三路验证

1212 保持优先，R7 broad 和 R8 tail24-media 仅在相差至多 5 帧（100 ms）且词号相同时补报。以后一条事件的帧号为准，不查询未来帧。同一词有 50 帧冷却，同帧冲突保留基线。换代清空历史，三路独立维护模型和解码状态。此规则在观察单臂结果后设计，不能用这组样本证明泛化。

174 段中仅零起算第 34 段有变化，中距媒体下的词 1 在第 36 帧补报。额外四个近场与风扇场景合计 16/16，五轮新种子 20 dB 白噪声合计 29/30，额外负例无事件，均与基线分组计数一致。补充条件仍引用同一组开发音频。

## Q7 主机在线时序

使用 C 生产者、队列和独立消费者，通过主机回调按顺序执行 ONNX Runtime CPU。R5 同源 26 段单路 2852 包、1426 对照块，与 R7 QDQ 事件和位置逐段相符。40 段场景另用单路和三路分别定时回放，各 3348 包、1681 对照块。第 34 段补报在段内第 11920 个采样点。下面是同场景两轮的主机观测，包含 Python 回调开销，不能推断 ARM 或共享 IPU 实时性。

| 路径 | 推理调用 | 单核 CPU | P99 / 最大 ms | 投递前 P99 ms | 交接 P99 ms | 超 40 ms |
|---|---:|---:|---:|---:|---:|---:|
| 1212 | 1667 | 3.08% | 1.75 / 2.88 | 0.120 | 0.071 | 0 |
| 三路 | 5001 | 7.48% | 4.00 / 5.84 | 0.148 | 0.078 | 0 |

两轮队列峰值均为 1/4。末包不一定产生有效特征帧，所以对照块数不等于模型调用数。三倍推理仅补回一例，尚无部署收益证据。三路只在主机测试桥启用，ARM 单路重建 SHA-256 与 R7 一致。34 项回归通过，含随机事件序列 C 与 Python 一致性测试，FramePool 和消费失效场景另跑 ASan/UBSan。下一轮优先获取独立审核的竞争词训练来源，并用独立说话人验证。

## 复现

依赖 R7 已验证的开发集、参考报告、C 前端桥接库和本地研究依赖。训练输出、报告、回放 trace 使用新路径。四臂选择 head 或 tail、8 或 24 步和 media 或 broad。PTQ 参数为 --packed --stride 1。三路脚本使用 build/npu-r8/joint-tail24-media 等本轮目录。验证用主机桥接库编译时只有三路版本定义 IFORD_HOST_VOTE。

```sh
rtk python3 -B tools/codex_assets/npu_r7_train.py --profile media --joint tail --adapt 24 --output build/npu-r8/joint-tail24-media
rtk python3 -B tools/codex_assets/npu_ptq.py --data build/data-publish/kws-data-20260930 --pair build/npu-r8/joint-tail24-media --output build/npu-r8/joint-tail24-media/dense --packed --stride 1
rtk python3 -B tools/codex_assets/npu_r7_eval.py --model build/npu-r8/joint-tail24-media/dense --report build/npu-r8/joint-tail24-media.json
rtk python3 -B tools/codex_assets/npu_r8_consensus.py --out build/npu-r8/consensus.json
rtk gcc -DIFORD_HOST_VOTE -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared -Iintegration/iford -Isrc -Iinclude -Ibuild/npu-r5-pcm/generated tests/iford_q7_host.c integration/iford/observer.c src/frontend.c -lm -pthread -o build/npu-r8/triple.so
rtk python3 -B tools/codex_assets/npu_q7_host.py --bridge build/npu-r8/triple.so --trace build/npu-r8/triple.trace --scene --vote
rtk python3 -B -m unittest discover -s tests -p 'test_npu*.py'
```
