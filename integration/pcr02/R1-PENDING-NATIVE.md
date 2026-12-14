# 待定唤醒的 ARM 业务回调与独立重链

PCR02 非商业研究。使用[原业务快照](R1-ZERO4-BUILD.md) source88、其 stage-r1-clean 和 [A、B 两版 SDK](R1-PENDING.md)。保持设备业务运行，未连接设备、启动整机程序或调用 QIVW。跨仓结论仍需复核。

## 复测

在空目录用 [ARM 驱动](R1-ARM-EMU.md) 的 r1_arm_adapter.mk 分别链接 A、B。A、B 表示主机 TRACE 回放，AA、AB 表示对应 ARM adapter。Q、ROOTFS、STAGE 沿用上述文档，STAGE 指向 source88 的 stage-r1-clean。逐次运行驱动，避免共享通道冲突。AB 另使用关闭 PCR02_R1_TRACE 的 B 重新构建。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_pending_native.py --root build --baseline "$A" --candidate "$B" --before "$AA" --after "$AB" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_overlap.py --root build --replay "$B"
```

取原始混合流，保留前一段并补齐 1920 点相位。以主机 --delivery 的提交进度计算预期回调块，块号从 0 开始。模型依赖终点用于定位初次候选，不能推断最终回调时刻。每次核对回调词号、槽位、块号、提示音回调计数以及转发数据和长度。

|窗口|A 最后词号及块号|B 最后词号及块号|差值 ms|
|---|---|---|---:|
|115|K1 / 99|K2 / 109|400|
|189|K1 / 103|K2 / 112|360|
|231|K1 / 88|K1 / 95|280|
|602|K1 / 107|K1 / 109|80|
|609|K1 / 101|K2 / 111|400|
|889|K1 / 107|K2 / 116|360|
|1029|K1 / 103|K2 / 112|360|

115、189、609、889、1029 从 K1 改为 K2，差值比较不同词的提交进度。231 的错词仍存在。602 是正确 K1，延后 80 ms。

### 场景和中断

对 115、231、602 在 A 最后一次回调的块末切分。每版 B 都完成以下检查。

- 有限输入的主机 finish 会释放待定 K1。业务驱动在同一位置关闭时丢弃待定事件。早于切分点的回调保持不变。
- 切换到播放场景后继续同一音频，保留完整输入的词号和回调块。未验证实际播放回声。
- 暂停恢复、禁用再启用、停止再启动均不带入旧待定事件。切分后继续原尾部，再补至少 1 秒静音并重复完整窗口。重复起点相对于恢复后流起点按 3840 字节对齐，三个模式的回调均与重置后主机一致。
- 初次仅补 1 秒静音时，231 的重复窗口在主机也漏检。改为同时对齐 480 点模型帧和 640 点输入块后才恢复。本检查隔离状态生命周期，不能证明不同相位下均可命中。

A 和 B 独立驱动自检通过。关闭 TRACE 的 B 通过 12 项 ARM 模拟测试。B 关闭 TRACE 后重复 7 组正常窗口、3 组关闭、3 组场景切换、9 组中断恢复，两次对照的窗口结果相同。使用原业务静态库和模拟 HDI，未运行完整 app。B 的主机负例回放在交替 161688053 样本和重叠 92358643 样本中均无事件。两条流来自相同 7006 条录音，不折算为独立自然环境时长。

## 制品和链接核验

source88 的 libai.a SHA256 为 `0987bebca4606ac20132cbb838352aa88f9f275c3d3a3fb3bd3ffd3f6c703ef6`。三个驱动 SHA256 如下。

- A 为 `abbe5ffc856989da8ea91183572bae9a1c6497e92b6331fa3c7c944f63131208`
- B 为 `4399358aed7a8129d7542127b81a2c88eb34fa93a12943567da59e0fd02f94b6`
- 关闭 TRACE 的 B 为 `5ff22d52d53c979aeff1c8cda45f7ee0dbf7b3749b0e1b8576f795540cc77bef`

关闭 TRACE 的 B SDK 安装至独立前缀。公共头与 source88 原 SDK 一致。libkws_pipeline.a 为 `023735d8edf6cf61761cfb365433d35b3b6675f750d6576b7e0fd53ca6188f52`，libpcr02_wake.a 为 `8ad5b8e12ab7daf8d8e9e20619a29ed486c5906209a5c69f56cdce1dda0e32d7`。

按[独立重链](R1-NATIVE-LINK.md)的 gen_exe 参数去掉 map 覆盖文件，将 APP_OUT 指向新目录。从 make -n 展开的命令只执行最后的链接步骤，使用 SigmaStar GCC 11.1 绝对路径并追加每份程序的 -Wl,-Map。未重新编译业务调用对象。pcr02_link_audit.py --suffix-model 核对三个程序的派生包、原始 K1 两行和前端唯一性、必需符号、Build ID 和已知厂商标记，未发现所查 QIVW 标记。

|程序|Build ID|SHA256|
|---|---|---|
|prog_pcr02|b570a7bb28ffc9d36a10b44c66570d6b50ba10f5|41fd0c458ac12039a65d520ed83550436d6c93b422563f0586ca439fc022d594|
|prog_product_test|31378fb8c2206fd1a58edfaa0b33c6409a204c87|e67f25fcf012694c9040b1f857d465d055802d2ee0b03adb1ece34ef6fb17dd7|
|prog_tool|937299d10fdd72199dfdc6004462918ae1138a88|71bc7caddcf8a87c07acd367eca717ab3e82ee902244738fe0b9a7a45d62281a|

使用 pcr02_map_audit.py 的 check_import、text_ranges、verify_symbols、member_text、check_code 分别校验主程序、产测、工具和关闭 TRACE 的 B 驱动。主程序和驱动从 libai.a 引用 pcr02_open，另两个程序从 libapp.a 引用。各验证 9 个 SDK 成员，比较 24372 字节，排除重定位覆盖的 828 字节。未执行要求新编译依赖和同版本原程序的完整 map CLI。

默认 member_text 仍拒绝额外重定位。--pending-sdk 仅在 pcr02_sdk.c.o 中要求此次工具链所见的一处 R_ARM_BASE_PREL 指向 _GLOBAL_OFFSET_TABLE_，两处 R_ARM_GOT_BREL 指向 pcr02_partial。校验引用符号和偏移范围，未验证最终 GOT 运行时地址。未安装到产品目录或发布。

## 分块相位复测

在上面的 pending_native 命令后追加 `--phases`。A、B 主机开启 TRACE，ARM A 开启 TRACE、ARM B 关闭 TRACE。每个窗口前补 0 到 110 ms 静音，步长 10 ms，共 1920 点一个周期。每次独立启动，对整段逐事件核对 ARM 回调。再按主机 TRACE 首末峰扣除前补长度，使用 pcr02_r1_delay.hits 判当前目标。上一段的命中不计入当前段。命中要求词号正确、首峰晚于目标起点且不超过终点、末峰不超过终点加 4800 点。

|窗口|目标|A 命中 / 12|B 命中 / 12|B 剩余问题|
|---|---|---:|---:|---|
|115、889 各自|K2|0|8|各 4 次 K1|
|189、609、1029 各自|K2|0|12|本组无|
|231|K2|0|0|8 次 K1、4 次无事件|
|602|K1|8|8|4 次无事件|

84 个选定条件中 A 命中 8 个，B 命中 60 个。两版共 168 次 ARM 模拟回放与各自主机回调一致。602 同时命中的 8 次中，B 延后 40 和 80 ms 各 4 次。B 的目标段峰位和词号每隔 30 ms 重复，640 点提交块会改变回调时间。仅有 7 个特选窗口，不能当成独立样本计算产品召回率，也未覆盖 10 ms 之间的偏移。

### 失败定位

另用 B 加 `-DPCR02_R1_PEAK_TRACE=ON`，主机回放 SHA256 为 `617ec85957b186ac9e439d77ceb6d95db7e5aec7e5247dceeb9bfcb45d7e1267`。对 cases 产生的 PCM 前补 0、160、320 点，取 delivery 返回的 stderr，用 pcr02_r1_delay 的 frames 和 greedy 折叠，保留 720 + 480 × 帧号超过平移后目标起点的峰。

- 231 在 0 和 10 ms 下均输出“你好小窝”的四个峰。20 ms 下依次为 1027、1839、1600、1462、2093。均仅有一组“小窝”，现有判据单靠延长等待无法恢复 K2。
- 602 在 10 ms 下为 1027、1027、1401、1462、2571、2093，末两音节之间插入了其他峰，两版都漏检。
- 115 在 10 ms 下首次“窝”在帧 131，下一对在 141、146，分别超过 9 和 14 帧期限一帧。
- 889 在 10 ms 下“好”和“小”在帧 132、138，间隔 6 帧，未达到待定前缀的 7 帧下限。

本次保留原阈值。前两项需要考察非首选音节路径，后两项若放宽限制需重跑正常 K1 延迟、连续双词及负样本。
