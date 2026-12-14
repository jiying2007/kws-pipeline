# 多组近音约束下的 K1 末峰恢复

非商业研究，保留现有业务。沿用[上一轮 R、P 和 T](R1-RESTORED.md)。N 只更换 P 的一行分类权重和偏置，沿用阈值 1。未改变默认配置。

在 P 到 T 的直线上取 33 个等间隔点，包括端点，每次按 FP32 舍入并用 early155 的 suffix-live 回放。6dd0a360c019 在第 1/32 处开始误触发，8cb9d4f61e9b 到 31/32 才恢复，网格上没有兼顾这两条的点。

N 从 P 出发，保留 fresh92 四条和 projection 三条近音在 R 末峰处的分数。对 T 新增的三条 transfer 近音及 117 前补 145 点，取 T 实际触发末峰位置的原始隐藏向量，保持 P 在该帧的分数。再依次恢复 projection 和 transfer 共六条正例在 R 末峰处的分数。只在最后舍入。前补 9745 点与 145 点同相位，仅作复测。两组拟合方案在 18 个定向窗口结果一致，采用保留 projection 近音约束的版本。

## 复现

沿用 T 的目录及构建方法。P_ROW、T_ROW 为两轮的私有行文件。使用新路径 N_ROW 构建独立目录，PCR02_R1_PROTECTED_WO 指向 N_ROW。N 为主机回放程序。CHECK 为空闲路径。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_constrained.py --root build --study "$STUDY" --fresh "$FRESH" --projection "$PROJECTION" --transfer "$TRANSFER" --projected "$P_ROW" --restored "$T_ROW" --output "$N_ROW"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_constrained.py --root build --study "$STUDY" --fresh "$FRESH" --projection "$PROJECTION" --transfer "$TRANSFER" --projected "$P_ROW" --restored "$T_ROW" --verify-replay "$N"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_room_pack.py --root build --subset constraints --feed-only --output "$CHECK"
```

- 行 SHA256 `49c28648eab125d50134cd2fd89b56dc552456735a6b347b5013405a163a3c23`，事件标识 `5ce13dd12d6f2e62cc06bf50bf0cb4cafb7806b4877385a519c5b486f224e126`。
- 新组计划 SHA256 `aa750af9e6506891486259a6ba7df865b34d0d842bd40f15556fd6871ffa17a2`，12 个不同房间种子，仍复用原七条合成源音频。fresh、projection 和 transfer 现在均含拟合样本。
- 分别用 early_wo.cases 枚举正例和近音，用 weak_repeat.replay 逐窗核验模型、前端和事件，限定无事件或单个 K1。与上轮相同，统计触发窗口，未要求回调时间相同。

## 配对结果

新组 720 个正例中 R、P、N 均命中相同的 658 个。288 个近音中 R 触发 35 次，P 和 N 触发相同的 34 次。按 PCM 摘要重渲染核对全部 1008 个窗口，唯一差异 23a65d6e24bc 来自 Dylan 117 纯房间场景。不能据此认定 N 优于 P。

transfer 的 1440 个正例，P 命中 1205，N 命中 1206。找回 6c1b98c37a48、bfffcce3a7a1、df51e170e2a0，同时失去 d3113c1dd72e 和 e988b4a037ac。576 个近音中双方触发相同的 52 次。两条漏检均由 ARM 模拟复现，包括另行补测的 d3113c1dd72e。保持 R 和 P，暂不提升 N。

113、117 各追加 8000 点尾静音，前补 0 至 479 和 9600 至 10079 点，N 在 1920 个窗口均无事件。ARM QEMU max 业务驱动的 98 个不补尾近音窗口同样无触发，另测 transfer 原有 11 个差异窗口，回调块和词号与主机一致。

## 构建与限制

主机核对 399 个研究程序与编译后回放的事件、输出及边界。CTest 13 项通过。Python PCR02 测试通过 400 项、跳过 4 项。主机和 ARM 回放 SHA256 分别为 `4a12f3c53fb0287f29db8a17e93b08cca9c16dc1777ede6002c1808184670488` 和 `e06c2d6ac61c516b353c27b778f42238a27ac8f9490fe17c560336e01582fda2`。两端 research-model.json 摘要一致。

对比 T 与 N 安装头文件无差异。复用 source158nt 对象重链并通过链接审计，未全量重编业务。

| 程序 | Build ID | SHA256 |
|---|---|---|
| prog_pcr02 | `adbcc65cea8752fd3f59165d0e79e314eeaf4b8d` | `72bad1631709a4ce81a2ecb2ac865d9e2a17945eb7de35a8f977a0abba13ffbe` |
| prog_product_test | `fa767c0cd31b2872b8d4f5cea59a7e271aac6d1d` | `78285e1523274ed8e0d9594d22bc9c3e7664a8b41fe5180027a5bea477e62568` |
| prog_tool | `ec4097aa034c88c0e78a28a450a3cab4b8f6b18f` | `8372c55f98d5d966caad2940ad9c654cb3d8cf92fe1be67710a24462e1b8d936` |

指定设备 ADB 拒绝连接。未部署或启动在用业务、厂商会话。N 尚缺长时流、实板资源、真人双词与独立厂商对照。不能沿用 T 的性能数据或商用。
