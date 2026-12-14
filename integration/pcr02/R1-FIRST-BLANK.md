# K2 首个“窝”落在空白帧的补救

非商业研究。B 为[双路径组合](R1-K2-ROOMS.md)，C 仅增加 `-DPCR02_R1_K2_FIRST_BLANK=ON`，要求 K2_BLANK。默认关闭。存在未核实的截断新增触发，未接入业务。

## 规则

在最后一个峰为“小”且当前首选为空白时，记录距该峰 5 至 10 帧的“窝”候选位置。要求空白领先窝不超过 4 分，最强词外类别及小各自领先窝不超过 2 分，且窝严格高于你、好。分差均为模型输出差。一个掩码保留全部满足条件的位置，随所属峰消费或复位失效。

只有“小、小、窝”三个首选峰且已有规则未命中时才检查。末峰窝领先最强词外类别必须超过 4 分。两对音节间隔各 5 至 10 帧，相差至多 2 帧，候选窝与第二个小间距 4 至 16 帧。沿用原有歧义、冷却、短重复及消费规则。没有新增前瞻或分类行。

## 迭代和风险

首版两对间隔下限为 3 帧，在原 15 房间新增 46 次命中，但截断对照从 109 增至 126 次触发。新增 17 次的候选首对间隔均为 3 或 4 帧，据此将两对下限提高至 5 帧。上述样本已参与规则选择。

16 条 K2 原音按能量在中间三分之一取安静点，再对前半段重复该操作。保留第二个切点加偏移之前的片段和第一个切点之后的尾段，中间补静音。每种组合回放 30 个整毫秒偏移。切点不代表经确认的音节边界，无法判定原发音是否完整。

| 截断组 | 切点调整 ms | 中间静音 ms | B 触发 | C 触发 |
|---|---|---|---:|---:|
| 开发 | −60、0、60 | 0、120 | 109/2880 | 109/2880 |
| 追加 | −30、30 | 60、180 | 67/1920 | 68/1920 |

唯一追加触发为 development64 索引 53，切点 +30 ms，静音 180 ms，前补 609 ms。候选首对、中间、末对间隔为 9、6、7 帧。候选窝低于空白 2.19 分，低于最强非空白竞争者约 1.41 分。主机及 ARM 模拟均触发 K2。后续需用独立标注的“小小窝”等短语和保留完整发音的正例验证。

## 房间与连续流

每批 15 个模拟房间。复用同一组 16 条机器接受的合成 K2 和 8 条负例。第二批种子取 k2-transfer-v1 加单字节 1 到 15 的 SHA256 前四字节大端值，与第一批及此前 14 个种子不重叠。偏移和声学参数沿用 B。每组计数按回放次数，不能视为独立说话人数量。

| 输入 | 第一批 B → C | 第二批 B → C |
|---|---:|---:|
| 原 4 条 K2 命中 | 512 → 527 /720 | 521 → 551 /720 |
| 扩展 12 条 K2 命中 | 780 → 802 /2160 | 710 → 723 /2160 |
| 负例触发 | 31 → 31 /1440 | 24 → 24 /1440 |

两批新增 37 和 43 次命中，各涉及 9 和 6 条原音，均未丢失原有命中。第二批 28 次增益集中在 development64 索引 0。渲染摘要依次为 `dc80ba66f6a218e134b4c0eb1eb2e2cbf996a61d15b73ed45d0dc9fe73ec42f4` 和 `613778f8e6947e20da172d4ef239c900e64a4815d289879146e8015e604acb89`。

- 既有房间交叉配对 368 → 378 /600，原配对 79/150 不变。末尾重复对照仍触发 189/900 次。
- 62 条原音扩展回放逐条新增 6 次，分批连续新增 7 次，均为 ASR 拒绝组的 voxcpm 4 或 development64 47，未计入改善。1200 次拼接和裁剪仍无触发。
- 三条 HI-MIA-CW 长流与 B 的 PCM、事件、边界和漏检索引一致。3.838 小时纯近音零触发，干净混合 K1 75/75、K2 72/75，远场混合 60/75、43/75，无额外事件。背景录音复用，未验证现场误唤醒率。

## 构建与复现

主机 C SHA256 为 `ce300479d83827fc19292e53a763bcd31713958436d310d493ff40c453753bf2`，关闭重建与 B 一致。ARM C 为 `15db531595fa07b4a91a6675f25acf9a5fa7ea00df98cc36110bcb93f15b395b`。ARM text 增加 584 B，data、bss 不变。反汇编中 r1d_state_bytes 均返回 100392，fsmn_sdk_state_bytes 的附加值从 528 变为 568，单流状态增加 40 B。未测板端 CPU 或进程内存。

QEMU max 与主机的 130 条拼接语音 63 次事件及投递位置一致。按第一批 changes 输出每个来源的最后一条新增命中，九个窗口及上述追加截断样本均用 pcr02_arm_replay.check_gain 核对事件和投递位置。未连接设备或调用 QIVW。

B、C 均为 TRACE 回放程序，构建按上轮配置，A 为 C 的 ARM 版，Q、R 沿用 ARM 模拟环境。

```sh
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_k2_rooms --root build --baseline "$B" --candidate "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_k2_rooms --root build --baseline "$B" --candidate "$C" --transfer
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_first_blank --root build --baseline "$B" --candidate "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_first_blank --root build --baseline "$B" --candidate "$C" --extra
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_inner --root build --baseline "$B" --candidate "$C" --folded --cross
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_inner --root build --baseline "$B" --candidate "$C" --folded --repeat-tail
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$B" --study "$C" --decoder
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_longpair --root build --replay "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_arm_replay --root build --host "$C" --arm "$A" --qemu-arm "$Q" --rootfs "$R" --cpu max
```
