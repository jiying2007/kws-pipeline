# “窝”的逐帧替换与首选类别保护

仅限非商业主机研究。沿用[单行对照](R1-NEGATIVE-GUARD.md)中的 varied 与只换窝，保持“小”不变。未将试验分支编入业务或 strict107。

## 逐帧干预

先回放两轮电机 K2 的 60 次音色隔离输入和 1200 次全量拟合拼接对照。对事件 ID 序列变化的 19 个片段，用原分类头程序核对两端事件输出，再对全部 1578 帧分别做两次干预。一次仅该帧换成新分数，一次仅该帧恢复旧分数。3156 次干预中，每个片段都只有一个帧同时满足正向产生和反向消除 K2。两次实验的逐帧结果一致。

| 输入 | 次数 | 零基帧 | 原分差 | 更新后分差 |
|---|---:|---:|---:|---:|
| 电机 K2，第二轮源 0、渲染 1、偏移 0 ms | 1 | 59 | −0.834346 | −0.232339 |
| 拼接与裁剪，偏移 12 ms | 9 | 38 | −0.095729 | +0.145592 |
| 拼接与裁剪，偏移 25 ms | 9 | 38 | −0.430423 | +0.089826 |

分差取“窝”减去其余类别最高分。上述帧最强竞争者均在空白与四个命令音节之外。18 次误触发只有两组重复的分差，不能视为 18 个独立说话人。

## 限制更新条件

在同一帧内，只有最强非命令类别超过空白及“你、好、小”，且旧窝分数 < 新窝分数 < 最强非命令分数时才采用新值。严格不等式保留原首选类别。此条件来自上述开发集观察。

音色隔离的 960 次场景输入中，仅上述电机 K2 从漏检变为命中，40/60 → 41/60。四场景 K1 维持 137/240，K2 从 136/240 到 137/240，场景负例 0/480。全量拟合的原始对照 K1 12/19、K2 8/19、负例 0/26，拼接及裁剪合计 0/1200。

## 单套参数复核

用 19 条训练原音拟合一套参数，音色与评估部分重叠。对照两轮原种子，再增加两轮从 840000、850000 开始的渲染种子。每批共 960 次场景回放，复用原音，额外两轮仅检验渲染变化。

| 批次 | 电机 K2 /60 | 四场景 K1 /240 | 四场景 K2 /240 | 负例 /480 |
|---|---|---|---|---|
| 原两轮 | 41 → 42 | 138 → 138 | 136 → 137 | 0 → 0 |
| 追加两轮 | 36 → 36 | 133 → 133 | 134 → 134 | 0 → 0 |

加上 64 条原始对照与 1200 次拼接，共 3184 次，唯一改变的仍为同一电机输入。尚未证明对其他原音或其他渲染有效。保留 strict107。未验证真人、长时误唤醒、QIVW 和板端资源。

## 复现

使用 CPU PyTorch 2.4.1，SDK 指向原始 block4，OUT 为独立构建目录。仅 HEAD_STUDY 构建生成额外回放程序。全量只换窝残差 SHA256 与上轮一致。逐帧程序仅通过进程管道接收参数与 PCM，不写入隐藏特征或模型。

```sh
rtk proxy cmake -S integration/pcr02 -B "$OUT" -DCMAKE_BUILD_TYPE=Release \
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
  -DPCR02_R1_HEAD_STUDY=ON \
  -DPCR02_R1_I16=ON \
  -DPCR02_R1_K1_GAP=ON \
  -DPCR02_R1_K1_LIMIT=16 \
  -DPCR02_R1_K2_AMBIGUOUS=ON \
  -DPCR02_R1_K2_CONSUME=ON \
  -DPCR02_R1_K2_ECHO=ON \
  -DPCR02_R1_K2_GAP=ON \
  -DPCR02_R1_K2_INNER=ON \
  -DPCR02_R1_K2_PAIR_LIMIT=ON \
  -DPCR02_R1_K2_RAPID=ON \
  -DPCR02_R1_MEL=ON \
  -DPCR02_R1_ONLINE_HEAD=ON \
  -DPCR02_R1_PHASE_TEST=ON \
  -DPCR02_R1_REPEAT_REPAIR=ON \
  -DPCR02_R1_SDK="$SDK" \
  -DPCR02_R1_SPLIT_PAIR=ON \
  -DPCR02_R1_TRACE=ON \
  -DPCR02_R1_VIEW=ON \
  -DPCR02_R1_WEAK_TRANSITION=ON \
  -DPCR02_R1_WU_GUARD=ON \
  -DPCR02_R1_WU_NOON=ON \
  -DPCR02_R1_WU_PAIR=ON
rtk proxy cmake --build "$OUT" -j 4
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_wo --root build --model "$SDK/weights/model.r1hq8" --probe "$OUT/r1_head_study" --swap "$OUT/r1_wo_study"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_wo --root build --model "$SDK/weights/model.r1hq8" --probe "$OUT/r1_head_study" --swap "$OUT/r1_wo_study" --secondary
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_wo --root build --model "$SDK/weights/model.r1hq8" --probe "$OUT/r1_head_study" --swap "$OUT/r1_wo_study" --secondary --full-fit
```
