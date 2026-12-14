# K2 缺峰与次选组合的跨房间验证

非商业独立研究。B 为[双词近音组合](R1-K1-K2-ROOMS.md)。C 在 B 上同时启用 [K2_MARGIN](R1-K2-MARGIN.md) 和 [K2_XIAO](R1-K2-XIAO.md)。前者允许在第二个“小”缺峰时利用末音证据，后者在连续三个“小”后有“窝”时检查中间峰上的次选。均未更改默认配置。组合仅在已知房间中观察到新增命中。

## 长流与控制

三条整流与 B 的 PCM 摘要相同。远场混合 K1 60/75 不变，K2 38/75 → 43/75，无额外事件，没有原命中丢失。新增插入序号 15、25、55 来自源 6，87、127 来自源 8。相同负例背景的干净混合仍为 K1 75/75、K2 72/75。纯近音 9337 条、3.838 小时零触发。干净混合和纯近音事件摘要均不变。

按[原位裁剪](R1-FAR-K2.md)保留上述五次插入的网格、六秒前文和一秒后文。主机 B 均无事件，C 均命中一次 K2，ARM 模拟逐条匹配主机 C 事件与投递位置。130 条开发连续输入的主机和 ARM 模拟均为 63 次事件，回调位置一致。ARM text 增加 864 B，data、bss 不变。未验证实板时耗及内存。

- 五条旧源与各自房间每条 30 个偏移，K2 从 72/150 到 79/150。其余交叉配对保持 368/600。
- 扩展 62 条原音的 744 次回放、原参考片段及 1200 次拼接在重置和分批连续模式下，事件和边界均未变化。
- 尾音重复对照仍有 189/900 次触发，截断后的语义未核实。

## 新的 K2 房间对照

沿用上一轮 K1 的 15 组房间种子做 K2 检验。每个房间使用 4 m、−90°、RT60 0.7 s、5 dB 电机声。每条音频在 600 到 625 ms 之间每 5 ms 一次，另做一组追加房间序号个采样点的对照。仅选 ASR 接受的原音，排除训练组、场景派生输入和重复 PCM。原场景 4 条 K2 另列。此分组只保证残差训练原音隔离，无法证明原模型训练集或合成音色独立。

| 分组 | 5 ms 网格 | 追加 1 至 15 个采样点 | 两版差异 |
|---|---:|---:|---:|
| 原 4 条 K2 命中 | 259/360 | 253/360 | 0 |
| 另 12 条 K2 命中 | 388/1080 | 392/1080 | 0 |
| 8 条负例触发 | 16/720 | 15/720 | 0 |

4320 对重置输入未改变事件和边界。重复渲染与偏移不能当作独立说话人计数。渲染摘要 `dc80ba66f6a218e134b4c0eb1eb2e2cbf996a61d15b73ed45d0dc9fe73ec42f4`。

## 逐峰复核

对 C 和仅增加 PEAK_TRACE 的 C 复测同一批输入，渲染摘要、计数和边界一致。按完整片段的贪心路径合并连续重复类别，空白隔开的同类保留。X 表示“小”，W 表示“窝”，短横表示其他峰。峰序列是诊断信息，未对齐到逐音节真值。

- 31 次负例触发全部为 K1。near-words 索引 1 有 6 次，索引 5 有 25 次。此处为 8 条负例、仅电机房间，不能与上一轮两个声学条件的合计直接相减。
- 扩展 K2 的 1380 次漏检中，XXW 有 375 次，来自 10 条原音。development64 索引 35、50、62 分别有 113、110、80 次。其余高频形态有 -XW 109 次、X 103 次、XX 90 次。
- 原场景 K2 的 208 次漏检中，XXW 有 50 次。XWW 在原场景及扩展组分别为 37、7 次，XXXW 分别为 0、11 次。当前两条补救路径在这些房间没有带来命中增长。

优先核对 XXW 的两次 X 之间是否存在可靠的 W 次选或时序证据，保留部分音节重复与近音对照。不能仅凭三个峰恢复 K2。C 暂作研究候选，未上板或调用 QIVW。

## 复现

按 [B](R1-K1-K2-ROOMS.md) 准备独立构建，C 加 -DPCR02_R1_K2_MARGIN=ON -DPCR02_R1_K2_XIAO=ON，P 在 C 上加 -DPCR02_R1_PEAK_TRACE=ON。变量为各自回放程序路径。C 主机 SHA256 为 `63b606a90481a70f72952beda1cc696b64b6dbaf92c03cde6679cd9e5352ac92`，ARM 为 `b18ac1b0efb0e536e1af1478b40ba8b3457c2c9077a93e9f3f10d06c865fcea4`。

```sh
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_k2_rooms --root build --baseline "$B" --candidate "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_k2_rooms --root build --baseline "$C" --candidate "$P" --diagnose
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$B" --study "$C" --decoder
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_inner --root build --baseline "$B" --candidate "$C" --folded --cross
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_inner --root build --baseline "$B" --candidate "$C" --folded --repeat-tail
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_longpair --root build --replay "$C"
```
