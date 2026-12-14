# K1 跨相位拟合与送入分块对照

仅非商业独立研究。延续[连续流对照](R1-TRANSFER-STREAM.md)。新候选 F 在房间组有收益，但原始近音 113 回归失败，暂不替换 N 或业务配置。

## 方法与复现

五条 K1 和三条近音均取自 transfer 分歧组。对 N 逐条前补 0 至 29 ms，另加 0、480、960、1440 点覆盖四种回调对齐方式。960 个窗口分别用 640 点、块内不等长切分、80 点送入。三种方式的事件和声学边界均一致，细粒度回调向上取整到 640 点并限制在末尾后与外部时钟一致。固定毫秒偏移，另加整帧后，扣除前导的边界也全部一致。改变毫秒偏移时，五条正例各命中 22、14、10、26、28 次，三条近音各触发 12、12、13 次。该对照只覆盖这八条输入。

每条取 0 至 440 点、步长 40 点的偏移。读取 N 触发末峰处的 140 维隐藏向量并附加常数项。对 42 个命中拟合 +0.3 分，对 13 个误触发拟合 −1 分。比较正则系数 1、100、1000 后，1 与 100 在定向扫描命中数相同，选修正范数较小的 100。双精度岭回归后一次舍入到 FP32。仅替换“窝”分类行及偏置，未重训主干。中间偏移也用于方案比较，不能作为独立验证。

STUDY 为 early155 的 r1_secondary_study，N_ROW 为 N 的私有行。TRANSFER 和 CHECK 分别为 transferRooms162 与 constraintRooms163。用新的 F_ROW 路径生成私有行。按 N 的方式独立构建 F，PCR02_R1_PROTECTED_WO 指向 F_ROW。研究回放保留 TRACE，ARM 关闭 TRACE。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_phase.py --transfer "$TRANSFER" --replay "$N"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_phase_fit.py --study "$STUDY" --transfer "$TRANSFER" --constrained "$N_ROW" --output "$F_ROW"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_phase_fit.py --study "$STUDY" --transfer "$TRANSFER" --constrained "$N_ROW" --rooms "$CHECK" --verify-replay "$F" --root build
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --variant F --replay "$F"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --variant F --replay "$F" --aligned
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_phase.py --history-root build --replay "$F" --phase-fit
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$N" --candidate "$F" --feed-only --reviews
```

## 配对结果

每格为 K1 命中和近音触发次数。房间组未用于这次拟合，但复用合成音色且已做过评估。

| 输入 | 正例 / 近音 | N | F |
|---|---|---|---|
| 拟合偏移 | 60 / 36 | 42 / 13 | 45 / 3 |
| 中间偏移 | 60 / 36 | 40 / 13 | 43 / 3 |
| CHECK 十二个房间 | 720 / 288 | 658 / 34 | 662 / 23 |
| 直接拼接 | 35 / 35 | 22 / 10 | 26 / 1 |
| 对齐拼接 | 35 / 35 | 21 / 7 | 28 / 2 |

两组拼接中 K2 均保持 31/35、33/35。F 的三次额外触发均来自 de87abc0a4f4。两条此前对齐后全漏的正例各恢复 7/7，但 df51e170e2a0 从 7/7 降到 0/7。该条零偏移在 N 第 66 帧的“窝”分数约 21.58，F 升至 21.89 仍失去事件，单帧分数不足以解释该漏检。

原近音 113、117 分别前补 0 至 479 和 9600 至 10079 点，后补 8000 点。N 零触发，F 在 113 的 355 至 360 点和 9957 至 9959 点共触发九次。ARM QEMU max 业务驱动复测两处各 16 个窗口，完全复现。再扫描 350 至 365 点加 1920 点的整数倍，保持模型帧和块的相位不变。N 全静默，F 在零周期、一个周期分别触发 6、4 次，在 2、3、4、5、10、20、50 周期均只触发 357 至 359 点。对该反例需同时控制前导长度。

F 主机 7006 段真人负样本拼接约 2.81 小时零触发，CPU 107.16 秒，107 次 RSS 采样均为 3512 KiB。约 2.84 小时混合流命中 66/70，无额外回调，漏检索引 12、25、43、68，CPU 108.44 秒，108 次 RSS 采样均为 3508 KiB。完整块 CPU 超时均为零。相对 N 第 14 次回调提前 640 点，事件和边界摘要不同，严格对齐退出码 1。

## 制品身份

- 行 SHA256 `c17ddb665f4c4aa784b68d553209dd1e2f1aca0b0c0d7e0aa922a6383d2a33d5`，事件标识 `74fe58cfbba2da3dcac9383d63696f43b2d58341e27562ceba2d731e9cdac85d`。
- 主机 SHA256 `e585877c9e0729774d739ced06112068531bddc0b14a367fbe7af6af85abb215`，ARM SHA256 `a5b1ca2cd1f78a2d80851edc6f5c523055a38ab28c2085464f330871f2cab49d`。
- 399 个研究回放与编译结果一致，CTest 13 项通过，Python PCR02 回归通过 406 项、跳过 4 项。ARM 模拟驱动与主机核对 14 条定向流共 121 次回调的词号、槽位、块及送入长度。

设备 ADB 拒绝连接。未运行完整业务、未部署。仍需真人双词、自然环境长录、独立厂商对照、实板资源及产品授权验收。
