# strict107 次选分数、连续流与采样相位

非商业主机研究。仅诊断目标 r1_secondary_study 读取额外的 FP32 “窝”分类行。复用[逐帧对照](R1-WO-FRAME.md)的拟合，按原始精确行加残差再舍入 FP32。保留 strict107 的“你好”前缀原始行，其余帧只在非命令类别第一且更新不改变首选时提高窝分数。额外行通过管道传递，SHA256 为 `fdc9e861343a1e84eec6b3af1b1eb9e2041a8d22eb8cd7b88633a732d1ae3780`。普通回放及 libpcr02_wake.a 与 strict107 哈希一致。

## 扩展样本

排除原 20 条场景源、整个 train 组和 scene-derived 组，剩余 62 条合成开发原音。两组远场电机渲染、每组 6 个整毫秒偏移，共 744 次。与此前近音开发实验有素材重叠，不能推断对新说话人的泛化。另有 1200 个拼接输入和上轮唯一收益片段。逐条重置与按顺序每 32 条一批连续输入，最后一批 25 条。两版每批均核对关闭干预时的事件和边界，按末峰归属片段。

| 组别 | 重置 K1 | 重置 K2 | 重置负例触发 | 连续 K1 | 连续 K2 | 连续负例触发 |
|---|---:|---:|---:|---:|---:|---:|
| ASR 接受 | 66/84 | 32/144 | 1/96 | 66/84 | 32/144 | 2/96 |
| ASR 拒绝，仅诊断 | 49/132 | 12/72 | 0/216 | 52/132 | 11/72 | 0/216 |
| 拼接和裁剪 | — | — | 0/1200 | — | — | 11/1200 |

表内两版事件及边界完全相同。重置和连续各有 831、816 帧实际提高了窝分数。两种模式均只恢复上轮同一个参考片段，首末峰为 24240、36240 样本，该片段在连续批次开头。两次复用的 PCM 序列摘要为 `c5b45d0ee222ebd88aee78128e49a7f74cf77eccfe4d392d22b0ffd495d3f10f`。

## 相位复核

对连续批次的 13 次负例触发，前方改为 6 秒静音加上起点模 1920 的采样数，保留 480 样本网络帧移和 640 样本投喂相位，后补一秒静音。全部精确复现首末峰。不加前置静音、同样后补一秒时均未触发。各事件首峰均在当前片段内。故这些触发无需前段语音即可复现。

在 6 秒静音后逐采样点扫 0 至 479，以下区间含端点。只扫描一个网络帧移，未穷举与投喂联合的 1920 相位。

| 代表片段 | 触发偏移（采样点） | 逐样本 | 只取 16 的倍数 |
|---|---|---:|---:|
| near-words 5 第二组渲染 | 10–142、177–195、344–372 | 181/480 K1 | 11/30 |
| 拼接序号 2 | 193–199 | 7/480 K2 | 0/30 |

拼接序号 2 的连续批次中，三次触发的起点加额外静音后模 480 均为 199。原整毫秒偏移覆盖不到这 7 个位置。后续需保留这个窄区间作反例。相位命中比例不能换算为每小时误唤醒。

## 不间断长流

沿用[长流对照](R1-LONGPAIR.md)的 HI-MIA-CW 开发侧 9337 条负例。每条整流独立启动一次，流内不重置。两版事件摘要、峰边界摘要、漏检位置和额外事件均相同。

| 条件 | 时长 | 干预帧数 | K1 | K2 | 额外事件 |
|---|---:|---:|---:|---:|---:|
| 纯近音 | 3.838 h | 1684 | — | — | 0 |
| 同一负例流插入远场片段 | 3.941 h | 1727 | 60/75 | 38/75 | 0 |

纯近音 SHA256 为 `875653b365659b583e7f92b5c5205cbe550bb6ecd78644c03447e78407adef89`，混合流为 `73a97b099025dcd47dd45b908fe352f3f3903a9e97cd8ba0dd2da637d9e0485d`。两条流不能累加为独立负例时长。插入词来自重复合成源。未见扩展收益，保留 strict107。未进行 QIVW、设备或真实环境验收。

## 复现

在仓库根目录准备 CPU PyTorch 2.4.1 环境，SDK 指向 block4，VARIED 指向固定的 varied.r1hq8，PROBE 为[上轮](R1-WO-FRAME.md)原始 r1_head_study，OUT 使用独立构建目录。--context 与 --phase 只复测基线。

```sh
rtk proxy cmake -S integration/pcr02 -B "$OUT" -DPCR02_R1_SECONDARY_STUDY=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DPCR02_R1_BODY_F32=ON \
  -DPCR02_R1_COMPACT=ON \
  -DPCR02_R1_COMPETITOR=ON \
  -DPCR02_R1_DISJOINT=ON \
  -DPCR02_R1_DOT16=ON \
  -DPCR02_R1_F32_LANES=ON \
  -DPCR02_R1_FAST_BOUND=ON \
  -DPCR02_R1_FAST_REPEAT=ON \
  -DPCR02_R1_HAO_COMPETITOR=ON \
  -DPCR02_R1_I16=ON \
  -DPCR02_R1_INPLACE_FFT=ON \
  -DPCR02_R1_K1_GAP=ON \
  -DPCR02_R1_K1_LIMIT=16 \
  -DPCR02_R1_K1_ORIGINAL=ON \
  -DPCR02_R1_K1_OVERLAP=ON \
  -DPCR02_R1_K1_TAIL_LIMIT=ON \
  -DPCR02_R1_K2_AMBIGUOUS=ON \
  -DPCR02_R1_K2_BLANK=ON \
  -DPCR02_R1_K2_CONSUME=ON \
  -DPCR02_R1_K2_ECHO=ON \
  -DPCR02_R1_K2_GAP=ON \
  -DPCR02_R1_K2_INNER=ON \
  -DPCR02_R1_K2_PAIR_LIMIT=ON \
  -DPCR02_R1_K2_RAPID=ON \
  -DPCR02_R1_MEL=ON \
  -DPCR02_R1_ONLINE_HEAD=ON \
  -DPCR02_R1_PARTIAL=ON \
  -DPCR02_R1_PENDING=ON \
  -DPCR02_R1_PENDING_PHASE=ON \
  -DPCR02_R1_PENDING_STRICT=ON \
  -DPCR02_R1_PHASE_TEST=ON \
  -DPCR02_R1_REPEAT_REPAIR=ON \
  -DPCR02_R1_REUSE_BODY=ON \
  -DPCR02_R1_SDK="$SDK" \
  -DPCR02_R1_SPLIT_PAIR=ON \
  -DPCR02_R1_TRACE=ON \
  -DPCR02_R1_VARIED_MODEL="$VARIED" \
  -DPCR02_R1_VIEW=ON \
  -DPCR02_R1_WEAK_TRANSITION=ON \
  -DPCR02_R1_WU_GUARD=ON \
  -DPCR02_R1_WU_NOON=ON \
  -DPCR02_R1_WU_PAIR=ON
rtk proxy cmake --build "$OUT" -j 4
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --model "$SDK/weights/model.r1hq8" --probe "$PROBE" --baseline "$OUT/pcr02_replay" --study "$OUT/r1_secondary_study"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --model "$SDK/weights/model.r1hq8" --probe "$PROBE" --baseline "$OUT/pcr02_replay" --study "$OUT/r1_secondary_study" --context
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --model "$SDK/weights/model.r1hq8" --probe "$PROBE" --baseline "$OUT/pcr02_replay" --study "$OUT/r1_secondary_study" --phase
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --model "$SDK/weights/model.r1hq8" --probe "$PROBE" --baseline "$OUT/pcr02_replay" --study "$OUT/r1_secondary_study" --long
```
