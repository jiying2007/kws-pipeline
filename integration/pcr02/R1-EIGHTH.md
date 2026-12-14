# K1 末音残差缩小至八分之一的隔离回归

后续[约束投影](R1-PROJECTED.md)复核了电机声正例、三条近音和新增的 12 个房间条件。

非商业研究。使用[近音起点回归](R1-ONSET-PAIR.md)的 R、C 和 [C 的权重](R1-PROTECTED-ARM.md)。继续保留 R 作对照。新候选 E 消除了两条特选近音的起点误触发，但仍有正例退化，暂不设为默认。未启动完整业务，ADB 设备列表为空，无设备负载、厂商对照或产品资格结论。

## 复现

仅修改 K1 使用的“窝”分类行及偏置。用 early155 的 --suffix-live 将残差系数按 0 到 1、步长 1/16 在 113、117、43、72、61 的敏感起点初筛。1/8 为该次粗筛中第一个拦下 113 的 357 至 360 点且在 117 的选定窗口不触发的系数。样本参与过选择。对原始精确行参数 r 和 C 参数 c，以双精度算 r + (c - r) / 8，舍入到小端单精度。只改变编译输入，不增加运行期算子。ROW 是不存在的私有文件，C_ROW 是已复现的 C 行。研究权重不入库。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_eighth.py --root build --protected "$C_ROW" --output "$ROW"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_eighth.py --root build --protected "$C_ROW" --study "$STUDY" --verify-replay "$E"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_onset_pair.py --root build --baseline "$R" --candidate "$E" --fine --eighth
rtk proxy python3 -B tools/codex_assets/pcr02_r1_margin.py --root build --baseline "$R" --candidate "$E" --ffmpeg /usr/bin/ffmpeg --eighth
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$R" --candidate "$E" --feed-only --reviews
```

第一步之后按 C 的 Release 参数重新配置独立目录，将 PCR02_R1_PROTECTED_WO 指向 ROW。主机开启 TRACE，ARM 关闭 TRACE，均关闭 PEAK_TRACE。仅接受两个固定的行摘要，事件模型按实际行标识区分。主机 399 组与运行时研究行的事件、首末峰和回调位置一致。CTest 13/13，Python PCR02 回归 396 项中 392 通过、4 跳过。重复写文件拒绝。

| 对象 | SHA256 |
|---|---|
| E 行 | `2e7cb2186837ee5b797c8696dd7b54c6c1508748179b49a2fa237ce167e42b97` |
| 事件模型 | `d6df2da7251e4312d93c0c40e9351994adc23fbedadaa2acc7001b74ac1fbfd7` |
| 主机回放 | `ae917e9b726c7de43e3664832357e476ab07cb0e06047b682d8c6c207c3be847` |
| ARM 回放 | `4b518af181088efe07f10fea5462c3ad429db99382ac1a945797e8bb56d276f8` |
| ARM 业务驱动 | `b2b6e29bd16ba87ab2206b3474a964815e491b29cad726e5aba8436742b59996` |

安装到独立 SDK 前缀，公共头与 sdk158nt 相同。使用 [source158nt](R1-PROTECTED-BUILD.md) 已编译的业务对象、同一离线库集和 r1_arm_adapter.mk 重链测试驱动。按 make -n gen_exe 得到的参数，用工具链绝对路径及独立输出目录，指定本轮两个 SDK 归档和链接图。三个重链程序通过 pcr02_link_audit.py 的 --suffix-model 和 --protected-wo 检查。未从头重编业务或重新剥离安装。

| 未剥离程序 | Build ID | SHA256 |
|---|---|---|
| prog_pcr02 | `f2cdd2c7ab1de63a95fe15e94f3996029cc14a71` | `e34c99476dd6884702fea29010309ab7c8778f1fb73236bb96881cb5e2b03011` |
| prog_product_test | `8be8ff593abdde5b17187c0cb4e00b7ddfef4782` | `1b99151c7945c88129cdefe5c02316f091c0b4224f35e7cee174801cf8b2e456` |
| prog_tool | `81dd339b43b93d209fab1d496b3016430eb1648b` | `a514a00174f7b5dd80b22c14ba19b4259e65bd22df5cf3866a5c3c48983c44c0` |

## 结果

- 9 条合成录音、两种前置静音、480 个偏移共 8640 组。113 与 117 的 1920 组均未触发，R 在 113 有 6 次，C 在 117 有 62 次。相对 R，61 新增 64 次命中，43 丢失 13 次，均未通过机器复核。72 无损失。24、44、73、127 仍无命中，慢速 K2 未解决。ARM QEMU max 运行隔离驱动，不补尾验证 117 的 86 条窗口和 113 两组 356 至 361 点，均无事件。
- 1596 组变速对照，负例 9 次触发不变。K1 恢复 7 次，未丢失，另有 24 次回调提前一块。5 次恢复来自通过机器复核的训练源 80，另两次来自未通过的 1、61。31 条变化均在 ARM 模拟驱动逐条核对回调块、词号、槽位和送入长度。这里的 40 ms 是输入音频时间。
- 按 pcr02_r1_early_wo.cases 加载 depth151 和 fresh92 正负组，使用 --live-delivery 核对完整窗口。depth 的正例均为 316/360，负例触发均为 15/144。fresh 正例 611 → 610 / 720，负例触发 30 → 27 / 288。ARM 模拟驱动复核四条从触发变为无事件的输入。
- 按 scene_groups 重渲染并按摘要核对。正例 93c6d34698a6 是 Vivian/68/room_motor。只调整原有前导静音，移动 −240 到 +239 个采样点，419 个位置共同命中，56 个共同漏检，0 至 +4 五个位置仅 R 命中。其余三个负例均为 Vivian/113/room。额外用 --suffix-live 将 n/128 的 n 从 0 扫到 32，原正例只在 n 为 0、1 时命中，负例 47f46667176a、7b99da213707、9da58060380e 分别在 n 为 0 至 2、0 至 6、0 至 10 时误触。这个网格没有四项同时正确的系数。
- 7006 条 15 人 HI-MIA-CW 近音拼接约 2.807 小时，R、E 均零触发。混合流各词均 33/35，无额外事件，均漏 12、25、43、68。严格对照返回 1，负例身份不同，混合流事件与峰摘要也不同。66 个回调中零基序号 28 的 K1 由 70123520 提前到 70122880 点，其余回调位置不变。不能等同于自然长录和真实双词验收。
- ARM 回放的 text、data、bss 与 C 无跟踪版相同，分别为 2085834、432、8024 字节。并发测试条件下，E 主机负例、混合流分别用 118.82、120.84 CPU 秒，RSS 分别稳定为 3572 和 3580 KiB，未观察到完整块 CPU 超过 40 ms。不能据此推断实板性能。
