# 反射增强的逐行对照与音节可分性

本轮保留原 varied 研究基线 D。重跑 [完整房间训练](R1-LATE-FIT.md)，将负例约束前后两行权重分别与 D 组合。raw 仍用相同的 133 个输入、CTC 和教师约束，仅移除训练后的负例投影约束。每个单行版本只替换名称对应的行及偏置。

## 六房间配对回放

渲染摘要与上轮一致。41 条自动接受的合成音频，每条 6 个房间、12 个偏移。所有版本 K1 均为 505/648，负例均触发 20/1152，命中与触发窗口未变。最后一列是额外的 600 个拼接和 600 个裁剪窗口，两类均为能量切分，触发不代表已标注的现场误唤醒。

| 版本 | K2 命中 /1152 | 相对 D 新增 | 相对 D 丢失 | 拼接 + 裁剪触发 |
|---|---:|---:|---:|---:|
| D |647|0|0|0 + 0|
| guard |633|0|14|0 + 0|
| guard_wo |636|2|13|0 + 0|
| guard_xiao |646|0|1|0 + 0|
| raw |648|9|8|4 + 5|
| raw_wo |645|5|7|4 + 5|
| raw_xiao |650|6|3|0 + 0|

按每个窗口同时统计七路结果。guard 的 14 个丢失窗口中 13 个只换受约束的窝即可复现，另 1 个只换受约束的小即可复现。guard_wo 独有的 2 个新增在 guard 中消失。移除约束的 raw 和 raw_wo 触发完全相同的 9 个拼接或裁剪窗口。raw_xiao 未触发这些窗口，作为探索候选继续复核。依据相同开发集选取，无法作为独立验收。

raw 在原 3.838 小时近音流零触发，干净 K1/K2 为 75/75、72/75。远场 60/75、44/75，相对 D 仅恢复第 57 号插入位置（从零计），未出现额外事件。

## raw_xiao 追加检查

- 62 条扩展原音的自动接受组 K2 在单条复位和分批连续两种模式均从 32 增至 33 /144。均来自 development64 索引 53，渲染编号 0、偏移 0 ms。两种模式复用了同一条音频。其余扩展及拼接窗口未出现事件变化。
- 三条长流与 D 的音频和漏检索引一致，无额外事件。近音流零触发，干净 75、72 /75，远场 60、43 /75。仍未解决主要远场缺口。
- 主机与 ARM 仿真串联 130 条开发原音，64 个事件及回调位置一致。对比 D 的 63 个事件，索引 32 首峰提前 480 点，新增事件覆盖索引 56 至 57。按 development_clips 顺序拼接，首末峰为 1203120、1209360 点，索引 56 结束在 1206080 点。保留从起点至 56 的全部 PCM，后面替换为 280 或 1000 ms 静音，候选仍在同一位置触发，D 均无该事件。末峰跨段 205 ms，不能直接计入准确率。
- ARM 回放 SHA256 为 `dfd3a20e6fd6225f31cdd7ecea3a69287fedc2feb1ba1facbe9bb47ef9c3a4fa`，text、data、bss 与 D 相同，未实测板端性能。
- 三组首对截断共 6720 个窗口，D 触发 265 次，候选触发 264 次。仅 development64 索引 29 的 +45 ms、150 ms 间隔、7 ms 相位加 7 个采样点这一窗口不再触发，未核听前不判定改善。

## 隐藏层检查

用原始 R1 的 r1_head_study 提取 140 维隐藏特征。只取干净音频中首选峰严格为“小窝小窝”、峰距至少 5 帧且每峰可取前后各 2 帧的原音。训练仅 2/5 条、评估仅 7/16 条满足条件。保持干净时间坐标，远场取同一窗口，未校正反射造成的时间偏移。训练和评估没有相同原音，音色可能重叠。

在每个 5 帧窗口选“小、窝”中较高者领先空白最多的一帧。用两条训练原音的干净版本和三个训练房间学习带偏置的岭回归二分类器，目标分别为 +1 和 −1，正则系数为设计矩阵 Gram 矩阵的平均对角值。六个评估房间共 168 个音节，原始 R1 二选一正确 167 次，线性探针 168 次。39 次即便两者较高分也未超过空白。这里已知存在目标语音及其大致位置，未评估背景拒识能力，不能解释为唤醒率。

再按实际研究包的精确分类行与偏置，逐帧比较目标、空白和其他类别。只要窗口内任一帧严格胜出即计一次。

| 分类头 | 小超过空白 /84 | 小全类最高 /84 | 窝超过空白 /84 | 窝全类最高 /84 |
|---|---:|---:|---:|---:|
| 基线 |79|79|52|51|
| 约束双行或仅窝 |79|79|52|50|
| 约束仅小或无约束仅窝 |79|79|52|51|
| 无约束双行或仅小 |80|80|52|51|

这批可定位音频中，窝与空白的竞争比小与窝之间的混淆更常见。窗口偏移及筛选偏差仍可能影响结论。下一轮应将空白竞争和时间偏移拆开验证，保留近音和截断对照。现有证据不能证明主干需要重训。

## 复现

沿用 [R1-LATE-FIT](R1-LATE-FIT.md) 的主机环境。V 为尚不存在的私有输出目录，B 为 varied 包，D 为基线回放。对每个名称 N 使用独立构建目录，保留 D 的开关并增加 `-DPCR02_R1_LATE_FIT=ON -DPCR02_R1_LATE_VARIANT="$N" -DPCR02_R1_VARIED_MODEL:FILEPATH="$V/$N.r1hq8"`。G、GW、GX 分别为 guard、guard_wo、guard_xiao 回放，U、UW、UX 对应 raw、raw_wo、raw_xiao。单行版本的另一行保留 varied 权重。构建逐一固定并校验模型身份。

```sh
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_late_fit --root build --probe "$PROBE" --output "$V" --ablate
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_late_rows --root build --base "$D" --guard "$G" --guard-wo "$GW" --guard-xiao "$GX" --raw "$U" --raw-wo "$UW" --raw-xiao "$UX"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_late_rows --root build --base "$D" --guard "$G" --guard-wo "$GW" --guard-xiao "$GX" --raw "$U" --raw-wo "$UW" --raw-xiao "$UX" --controls
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_longpair --root build --replay "$U"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_longpair --root build --replay "$UX"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$D" --study "$UX" --raw-xiao
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_first_blank --root build --baseline "$D" --candidate "$UX" --raw-xiao
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_syllable_probe --root build --probe "$PROBE" --baseline "$B" --variants "$V"
```

首对截断命令分别再追加 --extra、--challenge。ARM 仿真沿用上轮命令，把两端回放都替换为 raw_xiao。

六个主机构建各通过 13 项 CTest，guard 主机回放摘要复现上轮，PCR02 Python 测试 271 项通过。仅非商业主机研究，未访问设备、运行 QIVW 或切换业务。
