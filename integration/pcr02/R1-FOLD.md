# 多场景分类头合入独立研究模型

“小窝小窝”在模拟远场有改善，但“你好小窝”新增一次漏检。保留实验开关，默认仍用原包。仅供非商业研究。本次没有运行 QIVW、访问设备或切换业务。

## 制品与复现

沿用 [R1-VOICE](R1-VOICE.md) 的 19 条合成训练原音和 varied 全量训练配置。训练与评估有重叠音色。此处只评估固定参数，不能沿用音色隔离四折的成绩。小端主机使用 PyTorch 2.4.1+cpu，单线程确定性拟合。仅将第 1462 和 2093 行及偏置合入 FP32，重新生成 INT8 行、比例和精确行。不增加运行时分类分支。仅在构建目录中更新 SDK 副本的模型身份检查。

| 对象 | SHA256 |
| --- | --- |
| 训练残差 | bf9af1381282a9c658408e443aa17e7462ab684ee6f51a5a9902cd68e9c5fc61 |
| 派生 FP32 | 195ddefa2622c87ab37231853718584a2679c664ccb03238d9e487c13c8cb82a |
| 派生包 1960140 字节 | ccf833d469973d6d1b15d5c3939d02a80afd1bf15be725bf2e4777e14067c658 |
| 主机回放程序 | 841cb942f95c8a583f437b1e88385c0e4583ed1f839bd7f543815d74c942f220 |
| ARM 回放程序 | 485ae860fdf1baf8d20bfc8c29ee9c1a6ff52b1dd932a06d8341fa60b3555aea |

PROBE 指向 R1-VOICE 的 r1_head_study。PRIVATE 为私有空目录，输出文件必须不存在。先生成模型，再按 [R1-INNER](R1-INNER.md) 使用独立 Release 构建目录，开启 I16 和主机 TRACE，追加 `-DPCR02_R1_VARIED_MODEL:FILEPATH="$PRIVATE/varied.r1hq8"`。关闭 HEAD_STUDY 和 REUSE_BODY。FOLD 指向新的主机 pcr02_replay，INNER 指向原包回放程序。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_fold.py --root build --probe "$PROBE" --output "$PRIVATE/varied.r1hq8"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_fold.py --root build --probe "$PROBE" --output "$PRIVATE/repeat.r1hq8" --verify-replay "$FOLD"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_longpair.py --root build --replay "$FOLD"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_longpair.py --root build --replay "$FOLD" --junction 128
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$FOLD" --details
```

## 连续流

两版 longpair 的三条流逐条核对 PCM SHA256 一致。20 位说话人 9337 条近音负例连续拼接约 3.84 小时，均无事件。另组 15 人 7006 条约 2.81 小时，派生包无事件。混合流复用第一组负例，同一批 10 条合成正例各插入 15 次，两个场景各约 3.94 小时，均无额外事件。不能将重复背景累计为独立负例时长，也不能据此推算现场误唤醒率。

| 场景 | 你好小窝 原包 → 派生包 | 小窝小窝 原包 → 派生包 |
| --- | --- | --- |
| 干净插入 | 75 → 75 | 70 → 72 |
| 远场电机声 | 60 → 59 | 21 → 37 |

每格分母为 75。远场 K2 的 16 次恢复全部来自索引 0 和 8，分别由 2 到 14、4 到 8。索引 6、10 的 K2 和索引 5 的 K1 仍各为 0/15。

## 新增漏检与回归

远场零基插入序号 128 对应源索引 9。用 INNER 和 FOLD 分别运行上面的 junction 命令。原始对齐下保留前句时原包命中，派生包漏检，移除前句则两者都漏检。将窗口平移 0 至 29 ms，保留上下文原包和派生包分别命中 28、29 次，单独目标分别为 29、28 次，移除目标两者均为 0。该例同时受前文和帧位置影响，不能归因为前句单独误触发。后续同时保留完整流和切窗回归。

两次独立拟合得到相同包摘要。对比内存双精度残差和派生 C 程序，64 条不补尾音频共 20 个事件，完整拼接与裁剪拼接各 600 条均无事件，1264 次回放的事件与边界输出逐条一致。此检查不证明全部网络分数相等。原包和派生包主机 CTest 各 11 项通过，PCR02 Python 测试 167 项通过。原包冒充派生包、缺 SDK 两项均被配置拒绝。

## 资源与 ARM

派生包主机负例、干净和远场三次连续流进程 CPU 时间分别为 122.61、125.63、125.89 秒。各自 RSS 采样为 3632、3668、3616 KiB，匿名内存均为 168 KiB。完整块 CPU 超时均为 0。未控制主机负载，不能从单次差异推断加速。

沿用 [ARM 模拟](R1-ARM-EMU.md) 环境，repair 和 policy 测试通过。按 pcr02_r1_adapt.inputs 的顺序在每条后附一秒静音连续拼接，PCM SHA256 为 e9081729edfb8a84992c834be3111f1be2412b692c497f95776079da5592b94e。两端以 --delivery 输入 4643200 字节，35 条事件标准输出逐字节一致。ARM 原包和派生包程序的 size 均为 text 2075366、data 428、bss 8024 字节。静态段大小和模拟器结果不代表设备 CPU、峰值内存或业务延迟。仍需独立真人双词、真实环境长时负例、隔离 QIVW 实例及设备验证。
