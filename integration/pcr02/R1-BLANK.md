# 远场第二个“小”缺峰和近音回归

非商业离线研究。沿用 [R1-FOLD](R1-FOLD.md) 的固定派生包。新解码选项默认关闭。远场改善只出现在一个合成源，且派生包已有“你好小吴”触发 K1 的回归，保留原模型作为默认值。

## 分帧训练和逐帧诊断

单起点训练复现全量残差 bf9af1381282a9c658408e443aa17e7462ab684ee6f51a5a9902cd68e9c5fc61。多起点实验将补静音的干净和两个变化场景按 0、10、20 ms 展开，未补尾原音同步重复三次，维持样本权重和原有 KL 约束。训练输入由 76 增至 228，残差为 f3d87de1ea08688dc96d73a0de6e811e6807cb660a637b75083be89e0d5588c4。仅在主机内存评估。远场每条前补 600 到 629 ms，尾补 250 ms，分片复位。

| 拟合范围 | 你好小窝 /150 | 小窝小窝 /150 | 近音触发 /300 |
| --- | --- | --- | --- |
| 全量单起点 → 多起点 | 118 → 119 | 70 → 66 | 0 → 0 |
| 排除同音色四折汇总 | 118 → 119 | 71 → 71 | 0 → 0 |

全量 K2 在源 0 和 8 分别丢掉 3 和 1 次。两种范围都未恢复源 5、6、10。后续解码实验全部使用单起点派生包。

开启 PCR02_R1_PEAK_TRACE，在派生包上用 pcr02_r1_paths.frames 和 greedy 读取峰。按 reviewed 的原音 ASR 结论，5 和 10 未通过复核，统计继续包含这两条。5 在 30 个偏移中有 29 次缺少首选的末尾“窝”，10 在末尾“窝”之前均夹入类别 1932。通过复核的索引 6 在所有偏移的首选序列都是 1462、2093、2093，即“小、窝、窝”。索引 9 则 30 次均有完整 K1 峰但仅 29 次触发，不能单靠首选峰判断漏检。

## 解码与反例

PCR02_R1_K2_BLANK 只检查“小、窝”后的空白帧。第一个“窝”后 6 到 16 帧内，若“小”落后空白不超过 4、落后其他非空白类不超过 2 且超过“你、好”，在该“窝”上记录最后一次符合条件的偏移。两次“窝”均须领先词外竞争类超过 4。第一组间隔 4 到 10 帧，末峰距弱“小”3 到 5 帧，总跨度不超过 40 帧。只在第二个“窝”首选峰上允许触发，沿用原有复位、消费和冷却。

初版允许末段 3 到 10 帧。在首个半句末尾追加其最后 240、360、480 ms，间隔为 0 或 90 ms，每条测试 30 个偏移。初版在源 0、360 ms、间隔 90 ms 的 4、5、6 ms 偏移新增三次触发，对应末段间隔 7、7、6 帧。收紧到 5 帧后 900 次与派生包基线逐条一致。两版仍各有 231 次触发。切分按中间三分之一的最低能量点，可能包含完整音节，不能把这些触发都标成误唤醒。

| 派生包对照 | 关闭 | 修订版 |
| --- | ---: | ---: |
| 远场 K2 分片 /150 | 70 | 72 |
| 交叉房间 K2 /600 | 351 | 368 |
| 远场连续 K1 /75 | 59 | 59 |
| 远场连续 K2 /75 | 37 | 38 |
| 干净连续 K1、K2 各 /75 | 75、72 | 75、72 |

分片恢复源 6 的 4、5 ms，交叉恢复也都来自源 6。连续流只恢复零基序号 115，未修复 K1 序号 128。三条连续流 PCM 摘要与 R1-FOLD 一致，均无额外事件。9337 和 7006 条近音负例两组均无事件。两组人工拼接共 1200 次无事件。145 条开发片段各 30 个偏移的事件及边界与派生基线一致。

**单独的近音回归**。ASR 接受的开发负例 1140 次中有两次 K1 触发，均为 near-words 索引 5 的“你好小吴”。原包 9、27 ms 偏移均不触发，派生包开启和关闭新解码都触发。末尾“窝”相对最强词外类 1600 和 1479 分别领先约 1.654、4.150。整段近音长流的零事件不能排除此风险。后续需在固定这两个反例的同时保留 K1 正例。

## 复现与验证

沿用 R1-FOLD 构建。PROBE 为原包 r1_head_study，INNER 为原包回放，FOLD 为派生包回放。BLANK 为另一个构建目录仅增加 `-DPCR02_R1_K2_BLANK=ON` 的派生回放。主机关闭该开关时复现 R1-FOLD 程序摘要，开启为 a1d3c6e4bc81613ddfe3d0234fe520b47ebd9a54c3054582b5b433bd6f791ec6。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_shiftfit.py --root build --probe "$PROBE" --mode full
rtk proxy python3 -B tools/codex_assets/pcr02_r1_shiftfit.py --root build --probe "$PROBE" --mode folds
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$INNER" --candidate "$FOLD" --to-folded --near
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$INNER" --candidate "$BLANK" --to-folded --near
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$FOLD" --candidate "$BLANK" --folded
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$FOLD" --candidate "$BLANK" --folded --repeat-tail
rtk proxy python3 -B tools/codex_assets/pcr02_r1_longpair.py --root build --replay "$BLANK"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$BLANK" --details
```

把 --repeat-tail 分别换成 --cross、--splice、--trim 复现其余组。主机 CTest 11 项、PCR02 Python 170 项通过。主机三条长流匿名内存采样为 172 KiB，上轮 168 KiB。单次采样差异不能确定分配增量。

ARM 程序 SHA256 为 663f2e36efd9541135421ca396becc608d25a99aa06e7e5aeecfe078d08ecc6f，text 较 FOLD 增 640 字节，data 和 bss 不变。QEMU 下 repair 和 policy 测试通过。索引 6 的 30 个补静音片段逐条再加一秒静音连续输入，PCM SHA256 为 a95d7796e980491901629850c446448973fd75ab33dfcfa62f1f2b067e6cdc47。主机和 ARM 模拟 --delivery 的 3 条事件及交付位置一致。连续拼接会改变帧对齐，不能与逐条复位的 2 次命中混算。未在设备上测量，未运行 QIVW。
