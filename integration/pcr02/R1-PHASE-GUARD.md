# K1 末峰及前导近音保护

仅非商业研究。沿用[跨相位拟合 F](R1-PHASE-FIT.md)。固定候选 G 后再回放 18 个新房间，原业务与默认配置不变。

## 生成方法

从 F 的末音分类行出发，固定 d3113c1dd72e、e988b4a037ac 在 F 末峰处的分数。对 df51e170e2a0 在 N 命中的第 65、66 帧以及近音 113 前补 358 点后补 8000 点在 F 误触发的末峰，依次约束为 N 的分数。沿用正交投影和最终一次 FP32 舍入。测试前先固定权重，未用 guard 房间组拟合。

对 df51e170e2a0 只保护第 66 帧仍漏检，加入第 65 帧后命中。补充试验发现只保护第 65 帧也能命中。保留双帧方案作为本次固定对照。把近音 113 的前导 9958 点也加入约束未改变初始 20 个窗口的判决，故仅使用 358 点参与拟合。此处所有变体的 20 个窗口均为调参依据。

## 复现

STUDY、TRANSFER、N_ROW 和 F_ROW 与 F 相同。用新的 G_ROW 文件与 GUARD 目录。按 F 的构建方式将 PCR02_R1_PROTECTED_WO 指向 G_ROW。G 指向带 TRACE 的主机程序，ARM 关闭 TRACE。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_phase_guard.py --root build --study "$STUDY" --transfer "$TRANSFER" --constrained "$N_ROW" --phase-fit "$F_ROW" --output "$G_ROW"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_phase_guard.py --root build --study "$STUDY" --transfer "$TRANSFER" --constrained "$N_ROW" --phase-fit "$F_ROW" --verify-replay "$G"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --subset guard --feed-only --output "$GUARD"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_phase.py --history-root build --replay "$G" --phase-guard
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --variant G --replay "$G"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_transfer_stream.py --root build --transfer "$TRANSFER" --variant G --replay "$G" --aligned
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$F" --candidate "$G" --feed-only --reviews
```

新组计划 SHA256 `63262f658ab54340c5b9ff5b4599ea4d90b9ac4a98cea8f8133be3eb900a047f`。按 early_wo.cases 枚举两类窗口，weak_repeat.replay 分别核验 N、F、G 模型和前端，每窗仅允许无事件或单个 K1。七条源音频仍为合成音色，按窗口统计，无法证明真人泛化。旧房间组用 early155 的 suffix-live 复算 F 和 G。

| 输入 | 正例 / 近音 | N 命中 / 触发 | F 命中 / 触发 | G 命中 / 触发 |
|---|---|---|---|---|
| 新 18 个房间 | 1080 / 432 | 975 / 51 | 980 / 41 | 977 / 36 |
| 旧 12 个房间 | 720 / 288 | 658 / 34 | 662 / 23 | 657 / 21 |
| 直接拼接 | 35 / 35 | 22 / 10 | 26 / 1 | 25 / 1 |
| 对齐拼接 | 35 / 35 | 21 / 7 | 28 / 2 | 35 / 2 |

新房间相对 F 少命中 a485e1f4f5fc、ce2ddb6386ec、e00dd24a607d 三个正例。旧组少命中五个，含上一轮新增的四个。G 暂不提升为默认。两种拼接的 K2 保持 31/35 和 33/35。三次近音触发仍来自 de87abc0a4f4。113 和 117 各前补 0 至 479 及 9600 至 10079 点、尾补 8000 点，G 的 1920 窗口零事件。113 的九组前导长度扫描共 144 窗口同样零触发，两个测试集有重叠。

行 SHA256 `c87cf9e7fe3313d309d355407990d68fe2356119482482aff54db9a07984d2c9`，事件标识 `48cd73b1631309152f53a7ee0fa8e211efe63e12bd3f5847e5fa788ff7445483`。主机与 ARM 程序 SHA256 分别为 `1b4799d99f19fc6aa11a8e8911d728c9b532e96762439845c886abb21ae1dc28`、`a7b356a79ab946679e61d7503c89bb2742679954b21e73677e19193836c86e03`。399 组主机研究与编译回放一致，CTest 13 项通过。Python PCR02 回归 409 项通过、4 项跳过。

## 长流与业务

与 F 配对。G 主机 15 人 7006 段负样本拼接约 2.81 小时零事件，CPU 122.81 秒，RSS 3592 KiB。混合流约 2.84 小时，命中 66/70，漏检索引 12、25、43、68，无额外回调，CPU 122.42 秒，RSS 3584 KiB。两流各采样 123 次，RSS 各自不变，完整块 CPU 超时为零。严格一致性退出码 1。逐项检查发现两个模型标识不同，前端标识、事件摘要、边界摘要和回调序列均相同。该结果仅适用于这两条输入。

ARM QEMU max 业务驱动对照 G 主机，113 的 32 个定向窗口无触发。另核新组全部 27 个候选分歧窗口及 14 条拼接流，拼接流回调分别为 57 和 70 次。词号、槽位、送入长度和回调块均一致。SDK 头与 N 相同，复用 source158nt 对象重链，链接审计通过。未全量重编业务。

| 未剥离程序 | Build ID | SHA256 |
|---|---|---|
| prog_pcr02 | `901e40d8521bdbcee350816d1ab420fae75d8bfe` | `6607bc53f94dd152b419f6eaa9983056cd84323c10cf26ee3845ac6bc26643ee` |
| prog_product_test | `a2c11e014dd00e5c37b0134d4a62fd9b5e577c4e` | `d98fa176ccec3322f2f3227f3bc71b8314f1bc862d7235563f5cdaacdec1838a` |
| prog_tool | `7e4b7d312c1604f84a7123407456b91d255182bc` | `4dfc6b4410f4c0c794ebca8b5420efb0278307de25014c8d5c0e202b2b74b4df` |

设备 ADB 拒绝连接，未部署、未启动完整业务或厂商实例。仍需真人双词、长时自然环境、独立 QIVW 参考、实板资源和产品授权验收。
