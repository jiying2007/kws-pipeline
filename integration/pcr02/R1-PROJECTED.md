# 带近音约束的 K1 末音权重投影

非商业独立研究。沿用[八分之一候选 E](R1-EIGHTH.md) 和 R。P 使用 E 的模型与解码设置，只改“你好”后的“窝”分类行及偏置，共 141 个 FP32 数。未改业务默认配置。

## 动机和方法

E 在 fresh92 中少了三次“你好小吴”触发，但丢失了一个电机声场正例。该条原始 R 的 K1 峰从 47 到 69 帧，69 帧“窝”的分数从 R 的 17.9423 降为 E 的 17.8778。前一轮标量缩放试验没有兼顾全部四条。本轮以 R 的首个且唯一 K1 事件末峰为基准，读取当帧 140 维隐藏向量并追加常数 1。正例要恢复 R 的“窝”分数，三条近音保持 E 的分数。把正例向量在三个近音向量的正交补上投影，再沿该方向求满足分差的最小范数修正。双精度计算后仅最终行舍入至单精度。运行时无需额外运算。

仅用正例单独校正时，原近音 113 前补 358 点再次触发。加入三条近音约束后该窗口恢复安静。四条拟合 PCM 按摘要固定。fresh92 从本轮起包含拟合样本，不能作为未见数据。projection 组使用与 anchor、fresh、depth 不同的 12 个房间种子，仍复用相同源音频与音色，只检验改变声场的影响。

## 复现

STUDY 是 early155 的 r1_secondary_study，FRESH 为 fresh92，E_ROW 是 E 的私有权重。ROW 和 ROOMS 均为尚不存在的私有路径。先生成新行。沿用 E 的独立 Release 目录构建方法，将 PCR02_R1_PROTECTED_WO 指向 ROW，主机保留 TRACE、ARM 关闭 TRACE。P 指主机回放。工具核验研究程序、权重和拟合 PCM 身份。不要提交权重和音频。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_projected.py --root build --fresh "$FRESH" --eighth "$E_ROW" --study "$STUDY" --output "$ROW"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_projected.py --root build --fresh "$FRESH" --eighth "$E_ROW" --study "$STUDY" --verify-replay "$P"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --subset projection --output "$ROOMS" --feed-only
rtk proxy python3 -B tools/codex_assets/pcr02_r1_onset_pair.py --root build --baseline "$R" --candidate "$P" --fine --projected
rtk proxy python3 -B tools/codex_assets/pcr02_r1_margin.py --root build --baseline "$R" --candidate "$P" --ffmpeg /usr/bin/ffmpeg --projected
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$R" --candidate "$P" --feed-only --reviews
```

投影行 SHA256 `6ab089739c6a1b94b0f1092e0061ecac9c62a16cee222908dd740c688ce60368`，事件标识 `3dc8e6a9e680f217303aa09beaff6e372f44723f0a2c949ca2bfe2588222f6c1`。新组 1008 个窗口，独立对照计划摘要 `67688d99710895e9d295115d00e14dc9e406409a9596254335151dab5fc9c871`。未取得独立 QIVW 结果。

## 配对结果

按 early_wo.cases 分别取正负例，逐个窗口调用 weak_repeat.replay 的 --live-delivery。模型标识分别为 PACK、identity(EIGHTH)、identity(PROJECTED)，每次只允许无事件或一次 K1。下表各格为命中或触发次数，同一录音多次偏移重复使用。

| 条件 | 输入 | R | E | P |
|---|---:|---:|---:|---:|
| fresh 正例 | 720 | 611 | 610 | 611 |
| fresh 近音 | 288 | 30 | 27 | 27 |
| depth 正例 | 360 | 316 | 316 | 317 |
| depth 近音 | 144 | 15 | 15 | 15 |
| projection 正例 | 720 | 642 | 639 | 639 |
| projection 近音 | 288 | 35 | 32 | 32 |

- 对原电机正例 93c6d34698a6 只改变前导零，移动 −240 至 +239 点。P 和 R 均 424 次命中、56 次未命中，恢复了 E 丢失的 0 至 4 点。按 PCM 摘要重渲染核对全部 1008 个新窗口，projection 中 3 次损失均在种子 1487703900。Vivian 68 的纯房间 5、10 ms 附加偏移和 Dylan 84 的电机声 5 ms。三次减少的干扰触发来自 Vivian 113，分属三个种子。此处的偏移以固定 600 ms 前导为基准。P 未改善 E 在这些新房间中的差异，保留 R 对照。
- 8640 个定向窗口，113、117 共 1920 个近音窗口 P 零触发，R 为 6。相对 R，61 增加 70 次命中，43 和 72 分别丢失 7 和 2 次。三者都未通过既有机器复核。慢速 73 仍然全漏。1596 个变速配对中 P 增加 8 次命中、没有新增漏检，28 次回调提前 640 点，9 次近音触发不变。
- 15 人 7006 条真人近音负例拼接约 2.807 小时，R 与 P 均无事件。混合流均为两词各 33/35，漏检 12、25、43、68，未发现额外事件。严格比较返回 1，负例模型身份不同，混合流事件和峰摘要也不同。按回调顺序从零计，第 6、28 个 K1 事件各提前 640 输入点，不能推断墙钟延迟。并发回放下主机 P 分别用 141.85、144.68 CPU 秒，RSS 采样分别稳定在 3532、3648 KiB，完整块 CPU 耗时均在 40 ms 内。未据此比较性能优劣。

## 工程验证

主机 CTest 13/13，PCR02 Python 共 399 项，395 通过、4 跳过。研究程序覆盖行与编译版本核对 399 组，事件正文、首末峰和回调位置一致。P 模式拒绝 E 程序，导出拒绝覆盖已有权重。主机和 ARM 的 research-model.json 字节相同。ARM text、data、bss 与 E 相同，分别为 2085834、432、8024 字节。

| 研究制品 | SHA256 |
|---|---|
| 主机 | `b095c44ebde2f8ebaa6fc7a2e96adaae6670fd137a4845cfd82a043b05a95595` |
| ARM | `4c2f32c84523d120e98f922f02ecccec49d70950b78c5d60e7fdd37d27bc8950` |
| ARM 业务驱动 | `0a86569b12490f0c146a03a91d488ab9a569ca44df741ce82d6a30e58684bfc6` |

按 E 的方式从 source158nt 对象重链，公共头目录相同。三程序的 pcr02_link_audit.py 检查通过。未从头重建业务，未执行安装或启动完整业务。

| 未剥离程序 | Build ID | SHA256 |
|---|---|---|
| prog_pcr02 | `16fef9e4205426a36a58929f96f22487ba255ccd` | `c59ff79dac08ddd07ee0f15832850f956f247f3288846abf6dea0a7ea333d91e` |
| prog_product_test | `6b67dea8a0dd81cba15a4e0c2b6dee22784a769b` | `a0c4496a188a4e30eb304c904a32c05e8532432584778315fe16680360f6dc18` |
| prog_tool | `36822a38108c417aa2aea8f6bad119c73f591993` | `a7aabf521c8a7c31514b19b0772786448bfaa101c1b9350eaed87d3d1a6d3409` |

ARM QEMU max 业务驱动核对回调块、词号、槽位和送入长度。上轮 98 个未补尾近音窗口保持无事件。另测电机正例 −1 到 +5 点及三条拟合近音，36 个变速变化窗口和 7 个新房间及 depth 变化窗口，均与主机一致。包含复现的漏检。设备 ADB 列表为空，指定目标连接返回拒绝。未进入设备会话、覆盖业务或发布。仍需稳定设备、真人双词及自然环境长录、独立厂商对照和产品授权。
