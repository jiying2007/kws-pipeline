# 连说末音分类分数对照

仅限非商业主机研究，基线为[重复峰修复 T](R1-SUFFIX-TRANSFER.md)。在 r1_secondary_study 中增加两个默认关闭的模式。每个窗口按 640 点分块连续送入，无结束刷新。末音专用路径始终使用[保护行 G](R1-PHASE-GUARD.md)。运行时先用零偏移或原始主行重放，核对 T 的标准输出、事件交付位置、词号和声学边界。每一帧必须由两条路径之一处理。诊断程序未链接到业务库。

## 固定偏移

仅给主路径的 2093 类加分。三条合成目标各 15 个相位，每相位包含一次全静音对照和 15 条后文。结果按窗口统计。

| 主路径加分 | 128 命中 /240 | 56 命中 /240 | 9 命中 /240 | 截断 60/120 触发 /480 | 截断 45/150 触发 /480 |
|---|---:|---:|---:|---:|---:|
| 0 |175|240|208|139|0|
| 1 |207|240|208|161|0|
| 2 |226|240|208|204|0|
| 4 |239|131|208|288|101|
| 6 |176|75|208|373|150|

加 2 分时，128 号恢复 51 次，60/120 截断新增 67 次且消失 2 次。加 6 分时 128 号恢复 49 次且损失 48 次。42 条合成负样本各 15 个起始位置，包括全部六条近音及其他机器接受的负例，所有偏移均为 0/630。单独依赖这批负样本会遗漏截断回归。截断材料缺人工标签，不能计算真实误唤醒率。放弃统一加分。

## 带保护样本的拟合

用 128 号的 0 和 28 ms 相位，各取后文索引 0 至 3，在第 60 和 61 帧分别提取 140 维特征。目标是将对应帧的“窝”提高两分。保护输入取两组截断语音每隔 40 个采样点的窗口，以及 56 号在 0、12、28 ms 的静音及首条后文。对保护输入的每帧分数改变量施加 16 倍平方惩罚，权重差采用单位岭惩罚，偏置不变。计算用双精度，最终分类行舍入为 FP32。未写出音频、特征或权重文件。

每组独立重算均得到分类行 SHA256 `1c9f5c268bcf274ec2f1c1691b080829c551270654d2dc005e9176447710c4eb`。部分 K2 输入也会选用专用行。单行替换试验因覆盖检查失败而废弃，双行重放按每帧实际选择的路径使用对应权重。

| 条件 | T 命中 | 拟合后命中 | 新增 | 损失 |
|---|---:|---:|---:|---:|
| 128 号，拟合用的四段后文，全部相位 |45/60|51/60|6|0|
| 128 号，其余十一段后文 |115/165|148/165|33|0|
| 128 号，静音 |15/15|15/15|0|0|
| 56 号 |240/240|240/240|0|0|
| 其余十条 K2，各相位静音及后文 4、8、12 |592/600|592/600|0|0|
| 首组房间 K2 |348/864|358/864|14|4|
| 追加组房间 K2 |384/864|391/864|9|2|

两组房间 K1 逐条保持 297/504 和 351/504，干扰均为 0/432。两版合成负样本均为 0/630，截断条件分别保持 139/480 和 0/480，逐条触发状态相同。后文虽然不同，目标录音仍为同一个 128 号来源。两组房间复用合成录音，均为开发验证。

**结论**　保留 T 基线，拟合方案仅供研究。房间净增 17 次，仍有 6 个原有命中回退。现有报告按类型汇总，需重放定位具体回退输入，再检查与近音、长时连续流和独立真人录音的权衡。尚未将拟合行打入 ARM 模型。

## 复现

从 T 的主机构建参数出发，保留其余选项，去除 PCR02_R1_PROTECTED_WO，开启 PCR02_R1_SECONDARY_STUDY、PCR02_R1_OFFSET_STUDY，构建 r1_secondary_study 得到 OFFSET。另建目录再开启 PCR02_R1_DUAL_STUDY 得到 DUAL。两个工具均从 GUARD 读取保护行 G。PACK 为 T 使用的三分之四更新包。ROOMS 分别取前述跨来源的两组 1800 窗口目录。拟合使用 NumPy。自定义模式只编入单独的主机诊断程序。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_primary_offset.py --root build --baseline "$T" --study "$OFFSET" --guard "$GUARD" --subset speech
rtk proxy python3 -B tools/codex_assets/pcr02_r1_primary_offset.py --root build --baseline "$T" --study "$OFFSET" --guard "$GUARD" --subset erased
rtk proxy python3 -B tools/codex_assets/pcr02_r1_primary_offset.py --root build --baseline "$T" --study "$OFFSET" --guard "$GUARD" --subset negative
rtk proxy python3 -B tools/codex_assets/pcr02_r1_suffix_fit.py --root build --baseline "$T" --study "$DUAL" --guard "$GUARD" --pack "$PACK"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_suffix_fit.py --root build --baseline "$T" --study "$DUAL" --guard "$GUARD" --pack "$PACK" --transfer
rtk proxy python3 -B tools/codex_assets/pcr02_r1_suffix_fit.py --root build --baseline "$T" --study "$DUAL" --guard "$GUARD" --pack "$PACK" --negative
rtk proxy python3 -B tools/codex_assets/pcr02_r1_suffix_fit.py --root build --baseline "$T" --study "$DUAL" --guard "$GUARD" --pack "$PACK" --rooms "$ROOMS"
```

程序 SHA256 已在两份工具中固定。旧版不启用新增选项，重建摘要仍为 `be594ec9d2a55bcbdff2d6beebf76a39f17300e291f889a75c94dff2b7ae7a0f`。偏移模式四种异常头、双行模式三种异常头均被拒绝。Python PCR02 回归 430 项通过，4 项跳过。基线 T 的 13 项 CTest 通过。本轮设备 ADB 拒绝连接，未启动厂商实例或改变设备业务，未获得真人目标语音和产品授权。
