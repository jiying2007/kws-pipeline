# R1 双唤醒词漏检与近音诊断

仅限非商业研究。保留全部 130 条开发样本，按原始 WAV SHA-256 关联机器 ASR 复核，未匹配 0 条。每条前补 600 至 629 ms 静音，后补 250 ms。30 个偏移复用同一条音频。下表沿用 R1-SINGLE-GAP.md 的 3900 次主机结果，按 group、index、label 与 reviews-only 输出关联。正例列计正确事件，负例列计触发。不能用这些计数推算真人召回或每小时误唤醒。

| 机器复核 | 你好小窝 | 小窝小窝 | 负例触发 |
|---|---:|---:|---:|
| accepted | 386/390 | 712/810 | 5/1140 |
| rejected | 512/660 | 155/240 | 0/660 |

## 本轮主机复测

用 R1-F32.md 的主机参数、同一 block4 SDK 和独立 host-paths 构建目录，额外打开 PCR02_R1_PEAK_TRACE。仅主机调试构建输出 blank、四个词元和最强其他类的逐帧分数。沿用 R1-SINGLE-GAP.md 的 phase 命令可重建全量事件表。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_paths.py --root build --replay "$D/host-paths/pcr02_replay" --reviews-only
rtk python3 -B tools/codex_assets/pcr02_r1_paths.py --root build --replay "$D/host-paths/pcr02_replay"
rtk python3 -B -m unittest discover -s tests -p 'test_pcr02*.py'
```

本次主机回放程序 SHA-256 为 7e60ab66c8ca07f5d59600540b25a01db414ea309da1cb92de3f69d84d12a9fd。10 条定向样本共 300 次事件分类与上轮一致。开发集 0 和 1 两条对照共 60 次完整命中。词元来自随包 vocabulary.json。逐帧取最高分，先折叠重复再去 blank。span 为完整目标连续出现时首末峰起点的最短帧距。loss 为整段强制匹配目标的 CTC 最小累计分差，允许空白、停留及不同词元间跳过空白。它受片段中额外词元影响，不能视为概率或业务阈值。

| 组与零基索引 | 目标 | 逐帧贪心解码 | 最小 loss |
|---|---|---|---:|
| development64 24 | 你好小窝 | 小窝 ×30 | 9.37 |
| development64 44 | 小窝小窝 | 窝手 ×14、窝小 ×15、窝 ×1 | 20.29 |
| train 9 | 小窝小窝 | 小窝小 ×30 | 1.72 |
| voxcpm 1 | 小窝小窝 | 小我小 ×25、小我小窝 ×5 | 1.01 |
| cosy 0 | 你好小窝 | 小窝 ×5、好小窝 ×25 | 2.75 |
| cosy 3 | 你好小窝 | 你好窝窝 ×30 | 1.83 |

以上只有 train 9 通过机器复核。其余五条需要独立听审。六条共 180 次均缺完整目标序列，单纯放宽峰间距无法补出缺失词元。禁止将这批观察直接用作独立验收或混入训练。

两条“你好小吴”均通过机器复核。near-words 1 有 14 次包含完整 K1，偏移 13、14 ms 触发，整段还有额外词元。near-words 5 有 20 次完整 K1，偏移 9 至 11 ms 触发，三次 loss 都为零。现有解码能拦截部分完整贪心序列，仍需在独立语料比较近音负例训练与解码抑制的召回代价。

## 训练边界

R1 包三段 model.pt 按序拼接为 6813941 字节，SHA-256 为 99ac2239807ce5a93c8723a01df2e53c446f868245caccb2e7809deb6e943571。ZIP 64 项 CRC 校验通过，未反序列化或执行权重。当前工作树未找到 KWS_V3_FSMN_R1_DEV_20261107.md 所列私有 checkpoint-99399e8c75808d4b4f74b15d.zip。推理可继续复用 R1，原训练复现仍缺源数据包。未执行训练、板端回放、业务切换或厂商引擎对照。
