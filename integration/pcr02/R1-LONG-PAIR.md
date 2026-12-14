# 第二个“小”的弱峰与长间隔试验

非商业研究，沿用[跨合成来源的双词对照](R1-CROSS-SOURCE.md)。G 为基线，L 为同权重、只打开 PCR02_R1_K2_LONG_PAIR 的候选。两组共增加八次 K2 命中，全部来自两条合成录音。保留默认关闭。

## 动机与实现

上轮两个房间条件下的 527 个 K2 漏检，完整贪心峰序列为 XXW 的有 87 个，XWW 的有 36 个。X 表示“小”，W 表示“窝”。若计入更长序列内的局部三峰，则分别有 110 和 58 个漏检窗口。17 个干扰窗口也含 XWW，不能直接接受三个峰。离线工具枚举相邻三峰，记录中间空白帧对缺失类别的分差、其他非空白类的最大分差和帧间隔。该数据用于选规则，不能作盲测。

[原补救路径](R1-BLANK.md)要求候选第二个 X 距末尾 W 为 3 至 5 帧。L 只在 XWW 且仍沿用原空白证据筛选和两端 W 竞争限制时，额外检查以下条件。每帧 30 ms。

- 首对间隔 7 至 10 帧，末对 6 至 9 帧，相差不超过 2 帧。中间空白证据仍须在第一处 W 之后 6 至 16 帧。
- 在最后一个符合原筛选的空白帧上，X 落后空白不超过 2.5 分，且领先所有其他非空白类至少 2 分。保存的位置和强度标志一起更新。
- 末 W 领先空白超过 2 分。两处 W 均须领先词外类别超过 4 分。仍经过已有历史消费、复位、歧义和冷却检查，空白帧不能触发事件。

## 配对结果

每组 25 条开发音频、6 个模拟房间、两种声场、6 个偏移。追加组复用 guard 的前六个种子，在这 25 条来源上的组合与首组分离。沿用同一来源，不能视为新说话人。

| 条件 | K1 两版 /504 | K2 G /864 | K2 L /864 | 干扰两版 /432 |
|---|---:|---:|---:|---:|
| 首组 | 297 | 337 | 344 | 0 |
| 追加组 | 351 | 383 | 384 | 0 |

首组新增命中按重渲染 PCM 摘要核对。来源 6 四次，38 三次。六次完整序列为 XWW，一次为 XWWW。追加组增加一次，来自来源 6、第一颗种子的房间加电机声、0 ms 附加偏移。全部变化均为漏检转单次正确 K2，无其他事件或边界差异。ARM QEMU max 业务适配器逐一核对 L 的八个变化窗口，词号、槽位、送入长度和回调块与主机一致。

原部分重复试验 900 窗口，两版均触发 192 次。另取跨来源的 12 条 K2，按中间三分之一最低能量点截取前半段，再追加其最后 240、360 或 480 ms，间隔 0 或 90 ms，前补 600 ms 并附加 0 至 440 点、步长 40 点。前半段短于或等于所需尾段时跳过，共排除 120 个组合。其余 744 窗口两版均触发 270 次。两组回调和边界逐条一致。切分不保证缺失完整音节，不能把已有触发直接计为误唤醒。

主机 15 人 7006 段真人负样本拼接约 2.81 小时零触发，混合流约 2.84 小时命中 66/70，两词各 33，无额外事件。两流与 G 严格一致。L 分别消耗 93.07 和 93.84 秒 CPU，完整块 CPU 超时为零，RSS 分别为 3452 和 3544 KiB，各采样 93 次。设备 ADB 拒绝连接，未实板验证，未启动业务或厂商实例。仍需真人双词及部分短语、独立 QIVW 对照、板端资源、产品授权和验收。

## 复现

沿用 G 主机与 ARM 的独立 Release 目录配置。L 仅加 `-DPCR02_R1_K2_LONG_PAIR=ON`，依赖已有 K2_BLANK。TRACE 是 G 的 PEAK_TRACE 主机版本。ROOMS 为上轮 1800 个输入，ALT 为新私有路径。两版事件模型相同，须额外核对二进制与 research-model.json。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_gap_study.py --bundle "$ROOMS" --trace "$TRACE"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_cross_source.py --root build --alternate --output "$ALT"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_long_pair.py --baseline "$G" --candidate "$L" --bundle "$ROOMS"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_long_pair.py --baseline "$G" --candidate "$L" --bundle "$ALT"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_long_pair.py --baseline "$G" --candidate "$L" --repeat-root build
rtk proxy python3 -B tools/codex_assets/pcr02_r1_long_pair.py --baseline "$G" --candidate "$L" --cross-cuts build
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$G" --candidate "$L" --feed-only --reviews
```

- 追加组计划 SHA256 `210c51b3dd2d9c41504c746f71102ea2fc861bc444290c7c2481d3907dc762a9`。
- L 主机 SHA256 `ea252de0a7e8febd8be6779bb35652bf1dbcc9cb38508ccceb254ed53fa5ed6d`，ARM SHA256 `25b225923ddade0545d60d3ac1e2b76f4cce0d8b305990387337fe7fcc24f7ec`。
- 主机关闭选项重建，程序摘要与 G 相同，元数据增加关闭标志。开关两种主机配置各 13 项 CTest 通过，ARM 模拟 repair 测试通过，Python PCR02 回归通过 417 项，跳过 4 项。
