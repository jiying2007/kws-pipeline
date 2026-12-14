# K1 末音间隔与 K2 首对联合复测

仅限非商业研究。以 [K2_WU](R1-K2-WU.md) 为 B，C 在 B 上开启已有的 [HUA_GAP](R1-HUA-GAP.md)。保留默认配置。两项组合值得继续验证，改善仍集中在一个负例音源，未解决远场 K2 漏检。

## 原因与已知反例

near-words 5 第二次电机渲染的采样偏移 10、60、142、180、360 上，四个首选峰间隔均为 6、7、11 帧。末峰最强外部类别为 2330，词表对应“话”。这是竞争类别，不能作为转写。对应的午、吴、屋分类分数明显低于窝。因此复用原有末音相对间隔与分差判断，未扩大到任意弱末音。

| 同一输入 | B | C |
|---|---:|---:|
| 你好小吴代表片段 K1 触发 | 181/480 | 0/480 |
| K2 拼接序号 2 触发 | 0/480 | 0/480 |
| 扩展组 ASR 接受的负例，逐条重置 | 1/96 | 0/96 |
| 同组负例，每 32 条连续 | 2/96 | 0/96 |
| 连续拼接与裁剪触发 | 0/1200 | 0/1200 |

[扩展 62 条原音](R1-SECONDARY.md)与参考片段、拼接对照在两种输入方式下只有上述三次 K1 事件消失，均来自同一片段。其余事件及边界保持一致。

## 同房间对照

沿用[同房间实验](R1-MATCHED-ROOMS.md)的五条 K1 和两条近音，重复原 14 个种子的结果。再用 matched-room-subms-v1 加单字节序号 1 到 15 的 SHA256 前四字节大端值，生成 15 个互异且与前轮不重叠的种子。每个房间渲染纯房间响应、电机叠加两种输入。每种输入在前补 600 至 625 ms、步长 5 ms 后，另做一组追加本房间序号个采样点的对照，两版每次用同一输入。不是每个房间都扫描了全部相位，各房间只增加一个小于 1 ms 的偏移量。

| 分组 | K1 正例 B → C | 近音触发 B → C |
|---|---:|---:|
| 既有 2 个种子 | 92 → 92 /120 | 13 → 7 /48 |
| 既有另外 12 个种子 | 611 → 611 /720 | 35 → 30 /288 |
| 新 15 个种子，整毫秒 | 776 → 776 /900 | 48 → 35 /360 |
| 同一批，追加采样偏移 | 780 → 780 /900 | 44 → 30 /360 |

新增 2520 对回放中，27 次减少均来自索引 117 的四个房间，索引 113 的 19 次未改善。剩余合计 65/720。工具核对了保留事件的首末峰，未出现额外或替代事件。新场景 PCM 摘要为 `25883b5bae3b39aa252912e94b959654828e89cf94734b5fe2abd62808d2d8bd`。两组重复渲染不能增加独立音源数量。--sub-ms 的 records 只列出发生拦截的组，groups 包含完整分母。

## 长流和 ARM

三条长流的输入、事件、边界摘要及漏检位置均与上轮一致。9337 条近音共 3.838 小时零触发，干净混合流 K1 75/75、K2 72/75，远场混合流 60/75、38/75，无额外事件。三流共用同一负例背景。

C 主机 SHA256 为 `fbc6a52f99bb1939ef529bd17c0b1473899521eddedb2bf011ad17055db168df`，ARM 为 `970ec278986f853928bc5b16a210b01cf8aa5fecefca2545cd5b84872de3b452`。ARM text 相对 B 增加 256 B，data 与 bss 不变。QEMU max 与主机 130 条拼接流的 63 次事件及投递位置一致。另对上述 near-words 5 前补 600 ms 再加 10、39、75、80、142、177、195、344、372 个采样点，尾补 250 ms。主机和 ARM 模拟均为 B 九次 K1、C 零次。未连接设备或运行 QIVW。

## 复现

按 B 构建说明创建独立目录。P 在 B 上启用 PCR02_R1_PEAK_TRACE。C 只在 B 上增加 -DPCR02_R1_HUA_GAP=ON。B、C、P 均指向相应的 pcr02_replay。A 为同 C 配置的 ARM 回放，Q、R 沿用[模拟环境](R1-ARM-EMU.md)。

```sh
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_matched_rooms --root build --replay "$P" --candidate "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_matched_rooms --root build --replay "$P" --candidate "$C" --sub-ms
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$B" --study "$C" --decoder
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$C" --study "$B" --phase
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_longpair --root build --replay "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_arm_replay --root build --host "$C" --arm "$A" --qemu-arm "$Q" --rootfs "$R" --cpu max
```
