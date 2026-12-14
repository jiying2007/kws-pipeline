# K2 前置我或窝的对照

保留 [Z](R1-ZERO-NATIVE.md)。研究候选 L 在特定拼接顺序上削减了额外触发，也会拦截带语音前缀的“小窝小窝”。默认关闭，不进入业务构建。仅限非商业独立研究。

## 实验条件

沿用 [Z 的回放配置](R1-ZERO-MEL.md)，只为 L 加 `-DPCR02_R1_K2_LEADING_WO=ON`，依赖 K2_CONSUME。精确 K2 命中时，检查首个 XIAO 前 8 帧以内相邻的未消费峰是否为 1600 或 2093。若是，首对间距至少 11 帧且比末对多至少 3 帧，或两对之间至少 21 帧，就撤销命中、恢复原冷却截止帧并消费历史。每帧 30 ms，无额外等待。

| 回放 | SHA-256 |
|---|---|
| 主机 Z 和关闭开关的重建版 | 951ab596fcbc023cfa07e878ea416f27cec853ed5e3d11ef8914e0ed81d08349 |
| 主机 L | dd83c36a2ad649a8c572b254230abc23756d04b714345f371c1c0db58ab4a8e8 |
| ARM L | 8dfcb87f28d0d1531186ed5f642d064f599232b93c7d3e23eccbdec076e9f951 |

ARM text 增加 136 字节，data 和 bss 不变。两版主机 CTest 各 13/13，PCR02 Python 测试 297 项通过。ARM L 在 QEMU 上直接回放 130 条开发片段，与主机一致，K1 和 K2 分别触发 31 和 32 次。

## 接缝与事件窗口

复用[负例有序对](R1-NEIGHBORS.md)。60 条负例构成 3600 对，每条流两次正控均命中。种子 130 的额外事件由 8 降到 1，剩余 K2 末峰在采样点 11418000。种子 131 由 6 降到 5，仅去掉采样点 2507760 的 K2。拼接可能形成目标读音，不能用这些计数推算现场误唤醒率。

取种子 130 的 8 个基线事件，每个保留截至末峰所在片段的最近五段，保持 120 ms 时钟相位。下表为整窗事件数 Z → L。

| 插入位置 | 无停顿 | 120 ms | 240 ms | 480 ms |
|---|---|---|---|---|
| 倒数第二段前 | 8 → 1 | 2 → 0 | 2 → 0 | 1 → 1 |
| 最后一段前 | 同一组 | 5 → 1 | 5 → 1 | 5 → 1 |

最后一段前加 480 ms 时，以原末峰平移后的 ±300 ms 计数得到 0 → 0，遗漏了整窗仍存在的事件。QEMU 对 L 复核 8 个原窗和第一个窗口末段前的三种停顿，词号与交付位置均与主机一致。

## 正例回退

35 条开发 K2 分别接在片段 45、57、42、126、26、75 后，起点相位 0、10、20 ms。每种处理共 630 次，要求首依赖位于目标内、末峰不晚于目标结束后 280 ms，满足条件的事件恰为一次 K2。重复使用同一批语音，各窗并非独立样本。

| 处理 | Z 命中 | L 命中 | 丢失 | 新增 |
|---|---:|---:|---:|---:|
| 原速 | 540 | 518 | 22 | 0 |
| 中部低能量处加入 360 ms 静音 | 284 | 262 | 22 | 0 |
| 两半分别按 80% 和 125% 变速 | 479 | 473 | 6 | 0 |

50 个丢失窗口均在 ARM QEMU 上逐条复现 Z 交付一次 K2、L 无交付，交付位置与各自主机一致。原速丢失涉及九条目标，片段 25 的四窗来自 ASR rejected，其余 18 窗来自八条 accepted。ASR 标签未经人工确认。将每个丢失窗口起点前的 PCM 换成等长零值，Z 和 L 各自命中原速 22/22、停顿 5/22、变速 5/6。原速回退依赖前缀内容。停顿组有 17 窗连 Z 在静音前缀下也未命中，不能把全部差异都解释为目标自身的节奏变化。

独立变速 1155 窗结果不变。30 条顺序流和 12 条打乱流的命中分别保持 1019/1140 和 383/456，负例窗口触发仍为 15 次。HI-MIA-CW 开发负例 9337 条约 3.838 小时未触发，插入合成正例后的近场 K1、K2 分别为 75/75、72/75，远场为 60/75、43/75，与 Z 一致。上述检查未覆盖真实用户和 QIVW 同源对照。未连设备，未测板端 CPU 或内存。

## 复跑

在仓库根执行，Z 和 L 分别指向表中主机回放，使用相同开发集。带前缀的 1890 个 PCM 摘要按生成顺序拼接后再取 SHA-256，结果为 `9dc8d91c32b08645237bae12596e41facea0dd0ace3a8d544cbee6dd68ab268f`。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$Z" --replay "$L" --negative-pairs --pair-seed 130
rtk python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$Z" --replay "$L" --negative-pairs --pair-seed 131
rtk python3 -B tools/codex_assets/pcr02_r1_leading.py --root build --baseline "$Z" --candidate "$L"
rtk python3 -B tools/codex_assets/pcr02_r1_leading.py --root build --baseline "$Z" --candidate "$L" --ffmpeg /usr/bin/ffmpeg
rtk python3 -B tools/codex_assets/pcr02_r1_rhythm.py --root build --baseline "$Z" --candidate "$L" --ffmpeg /usr/bin/ffmpeg
rtk python3 -B tools/codex_assets/pcr02_r1_rhythm.py --root build --baseline "$Z" --candidate "$L" --ffmpeg /usr/bin/ffmpeg --extra
rtk python3 -B tools/codex_assets/pcr02_r1_neighbors.py --root build --baseline "$Z" --candidate "$L" --streams
rtk python3 -B tools/codex_assets/pcr02_r1_longpair.py --root build --replay "$L"
```

## 仅保留首对条件的实验 A132

从 L 仅移除两对之间至少 21 帧的拒绝条件。K2 首对间距仍须至少 11 帧且比末对多至少 3 帧，并满足相邻前置峰要求。原速、变速回退窗和接缝窗的峰值领先分数有重叠，未据此追加阈值。保留 Z 为基线，A132 只作非商业研究候选。

### 构建与复现

沿用 Z 的主机或 ARM 参数，明确指定 `-DPCR02_R1_K1_LIMIT=16`。L 启用 `-DPCR02_R1_K2_LEADING_WO=ON`，A132 在 L 上增加 `-DPCR02_R1_K2_LEADING_FIRST_ONLY=ON`。第一次重建漏传 K1 限制，默认值 20 帧，已排除该批结果。新生成的 research-model.json 记录 k1_limit_frames。--check-build 读取回放旁的 CMakeCache.txt，比较 PCR02_ 选项，允许两个实验开关由关到开，旧缓存缺少这两项或 K2_WEAK_X 时按关闭处理。实测能够拒绝 20 帧混入 16 帧的对照。该检查无法单独证明缓存与二进制一致，需同时核对 SHA-256。

重建 Z、L 与上表逐字节摘要一致。主机 A132 的 SHA-256 为 `f7beaa9bd5c579d55003de3996d9bfce4169c85fc6d68136a4e249a3860d89a9`，ARM 为 `9d824a8e5b76435882b405b048c3b6c05a7e004c14da762267f6c24e0625ed7f`。相对 ARM Z，text 增加 120 字节，data 432、bss 8024 字节不变。三个主机构建各通过 13 项 CTest，PCR02 Python 回归通过 299 项。未测板端 CPU 和运行时内存。

下列 A 指向主机 A132。连续流命令依次使用 130、131、132、133 作为种子。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_leading.py --root build --baseline "$Z" --candidate "$A" --check-build
rtk python3 -B tools/codex_assets/pcr02_r1_leading.py --root build --baseline "$Z" --candidate "$A" --check-build --ffmpeg /usr/bin/ffmpeg
rtk python3 -B tools/codex_assets/pcr02_r1_leading.py --root build --baseline "$Z" --candidate "$A" --check-build --first-gap
rtk python3 -B tools/codex_assets/pcr02_r1_stream.py --root build --replay "$Z" --replay "$A" --negative-pairs --pair-seed 130
rtk python3 -B tools/codex_assets/pcr02_r1_neighbors.py --root build --baseline "$Z" --candidate "$A" --streams
```

### 带前缀正例与连续流

原速、中部停顿、变速的命中分别为 540、284、479，每组 630 次。A132 与 Z 的 1890 窗事件完全相同，恢复 L 丢失的 50 窗。新增 --first-gap 将目标中间三分之一的最低能量窗中心作为分界，再在前半段用相同方法选插入点。仅近似首音节边界。插入 120、180、240 ms 静音时，分别命中 412、332、313 次，每组 630 次，两版事件仍完全相同。新增输入摘要为 `8fd45b102fa2ff5c064b1d205a3177f09f82204b1f1b40428465265393a67c3e`。ARM QEMU 复核 A132 的 50 个恢复窗、8 个原接缝窗、首个接缝末段前三种停顿，与主机词号和交付位置一致。

| 负例拼接种子 | Z 额外事件 | A132 额外事件 | 两版正控 |
|---|---:|---:|---:|
| 130 | 8 | 3 | 2/2 |
| 131 | 6 | 5 | 2/2 |
| 132 | 11 | 6 | 2/2 |
| 133 | 7 | 3 | 2/2 |

共减少 15 次 K2，无新增事件。四种顺序共享素材，接缝读音可能构成目标词。混合流的 30 次顺序回放和 12 次打乱回放均无事件变化，正例分别为 1019/1140 和 383/456，打乱流仍有 15/312 个负例窗口触发。不能据此认定真实误唤醒下降或替代 QIVW。后续应先核实接缝语义并对照独立真人语音。
