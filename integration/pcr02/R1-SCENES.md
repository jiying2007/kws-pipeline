# R1 双词场景配对回放

非商业主机研究。七种模拟环境共用同一批 20 条合成源录音，两个词各 5 条，另有 10 条近音负例。派生标签未经独立听审。使用项目已有 scene-probe-v1 和 scene-v2，校验三份清单及 WAV 的 SHA-256，按 clean_sha256 配对，拒绝重复 PCM 和缺失场景。所有场景使用模拟房间和代理前端。距离、噪声和混响同时变化，不能分离各因素的因果效应。

## 复现

D 为 R1-F32.md、R1-LEVEL.md 和 R1-PAIR-GAP.md 的主机构建根目录。一次最多并发三个独立进程，每条从空状态开始。每次输出回放程序 SHA-256。正例严格要求只触发一次且词号正确，负例出现任一事件即计为触发。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --dry-run
rtk python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --replay "$D/host-f32/pcr02_replay" --replay "$D/host-level/pcr02_replay" --replay "$D/host-pair/pcr02_replay" --replay "$D/host-pairlevel/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --replay "$D/host-f32/pcr02_replay" --highpass
rtk python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --replay "$D/host-f32/pcr02_replay" --phase far_motor
rtk python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --replay "$D/host-paths/pcr02_replay" --phase far_motor --paths
rtk python3 -B -m unittest discover -s tests -p 'test_pcr02*.py'
```

## 无额外补零的场景结果

每种配置使用 20 份原声、140 份派生音频、140 份控制音频。控制音频只在原声末尾补零至派生文件等长，未模拟传播延迟。下表中两列词命中来自 F32 基线。增益列与高通列各自仅改变一种处理。每个场景四种原有配置及高通探针的 10 条负例均未触发。

| 场景 | 距离 m | SNR dB | 你好小窝 /5 | 小窝小窝 /5 | 增益合计 /10 | 高通合计 /10 |
|---|---:|---:|---:|---:|---:|---:|
| near_clean | 0.5 | 30 | 4 | 4 | 8 | 8 |
| near_clean_v2 | 0.7 | 25 | 4 | 4 | 8 | 9 |
| mid_fan | 2.0 | 15 | 4 | 5 | 9 | 9 |
| mid_fan_v2 | 1.5 | 18 | 5 | 5 | 10 | 10 |
| mid_media_v2 | 2.3 | 12 | 5 | 5 | 10 | 10 |
| rear_playback | 2.0 | 10 | 4 | 5 | 9 | 9 |
| far_motor | 4.0 | 5 | 3 | 2 | 4 | 5 |

F32 原声 10/10，等长控制 70/70，场景合计 59/70。打开 LEVEL 后依次为 9/10、63/70 和 58/70。两组分别打开 PAIR_GAP 后按场景汇总不变。离线高通探针从 PCM 减去上一时刻的 Q8 指数均值，均值每个样本更新差值的 1/16，输出限幅。与原始场景逐条比较只新增一次 near_clean_v2 的 K1 命中，没有挽回 far_motor 漏检。保留现有默认配置。

## 4 米电机场景的偏移与词元

每条前补 600 至 629 ms 静音，后补 250 ms。每个偏移重复使用同一份音频。每词 5 条 × 30 次，近音 10 条 × 30 次。等长控制 K1 为 146/150，K2 为 144/150。场景 K1 为 118/150，K2 为 38/150，两组近音均 0/300。按原声清单零基索引，0、5、6、10 四条场景正例在全部偏移上漏检。

R1-PATHS.md 的峰值跟踪构建在每条正例上的命中次数与 F32 相同。场景 144 次漏检中，143 次的逐帧最佳词元经去空白、合并连续重复后不含连续完整目标序列，只有索引 9 的 1 次漏检仍有完整序列。索引 8 另有 1 次命中没有完整贪心序列。以上无法排除次优路径，不足以支持单独放宽峰间距。优先检查真实设备远场电机噪声下的声学输入和 K2 输出。

Python PCR02 单测 38/38，非仓库工作目录帮助及 dry-run 已核对。未取得新的真人正例、自然环境长录或独立 QIVW 事件。此处没有 NPU 实测或比较，不能推算现场召回或每小时误唤醒。
