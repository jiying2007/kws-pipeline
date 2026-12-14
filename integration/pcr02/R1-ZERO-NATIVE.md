# Z 候选的 ARM 业务构建与回调验证

仅限非商业独立研究。在 [D](R1-FIRST-WU.md) 上只增加 [ZERO_MEL](R1-ZERO-MEL.md)。保留原有严格 K1 待定策略、K2_FIRST_WU 和原始 K1 后缀，未启用 SPARSE_SILENCE。未运行完整业务主程序，未连接设备、切换业务、制作镜像或发布。PCR02 源仓的 Provider 查询返回 WORKSPACE_UNBOUND，跨仓结论 NEEDS_REVIEW。

## 构建输入

依照[严格版构建](R1-STRICT-BUILD.md)的隔离流程，从 source108 按白名单复制到空目录 source129。沿用副本内已同步的公共头、受限资源夹具、提示音和既有第三方输入。构建前未检出 .o、.d、jet、libmsc 或 qivw.h。四组公共头校验无差异。bridge、iot、navigation、task 四个预编译库与[首次构建](R1-SOURCE-BUILD.md)摘要相同。

当前 PCR02 工作区与副本的 Makefile、build/build.mk、ai 和 app 的 lib.mk、三个程序的 mk 和两个唤醒调用方源码共九个文件逐字节一致。对 499 份 user.arm.d 中归一化后位于副本内的 1865 份去重文件按相对路径比较，仅 include/api/api_wifi.h 不同。副本的连接参数增加 bMigrateSavedSecurity、bScanAttempted 和 u64ScanGeneration 等字段，不能将副本构建等同于原仓的整机构建。两个直接调用方的依赖中，副本内 33 份文件均一致，包括 native_wakeup.inc。范围不含系统头、第三方二进制、SDK 目录和其他未列出的资源。

ARM CMake 安装前缀使用独立的 sdk129，先按 [ZERO4 业务构建](R1-ZERO4-BUILD.md)重链回放。原回放、安装后回放和独立重链的 SHA-256 均为 `832fcbe83340ab5cde6ef4f88ed642cda9da010616c14e7da1afa4e6d7a7ffcb`。使用源码副本执行 make all、模块级 pcr02_check_wakeup_link 和三程序独立重链。副本无 Git 元数据，版本查询失败，未核实内置版本号。构建保留宏重定义、未使用变量等告警。

## 链接与安装

初次使用通用工具链绝对路径，三个重链文件各多 32 字节，map 审核拒绝。与原构建对比，内容不同的节为 .note.gnu.build-id、.symtab、.strtab，字符串集合差异涉及 crti.o 和 crtn.o 的路径。两处 gcc、g++ 摘要分别相同。保留首次结果，按模块 make -n gen_exe 的参数使用项目 .toolchains/ssc305/bin 下的编译器名称重链，三个程序均与 make all 产物逐字节相同。

沿用严格版 map 核对参数，包括 --compact-mel、--verify-consumers、--pending-sdk、--replay-link、--replay-sha256 和 --adapter。每个业务程序、回放和隔离驱动均检查 9 个 SDK 成员，比较 26664 字节，排除重定位 828 字节。主程序经 libai.a 的 wakeup_test 调用，产测和工具经 libapp.a 的 app_diag_ai_provider 调用。没有验证运行时 GOT。安装的 libpcr02_wake.a 和 libkws_pipeline.a 摘要依次为 `3e4f6ba9cbaf489a1ff23b2916ee1cc2044bbe1f0db65a571e48c32f404a1700`、`eb670077121d121578bc2a927954d221e8cbcda391f99d9121ced5fcfbba5bc6`。

按[离线安装流程](R1-STAGE.md)在第二份安装副本清除两个库的旧搜索路径。三程序的模型、前端、K1 行及剥离后文件检查通过，未发现所查厂商标记。离线核对 128 个应用库和 8 个系统库，外部搜索路径为空，库集合 SHA-256 为 `130759d936d77c1c9fbb21c2d045209f0b4a157ec70c13388248024651ae1dbd`。

| 程序 | Build ID | 安装 SHA-256 |
|---|---|---|
| prog_pcr02 | `54221b3621dfccaa45318d198e533ecfc198c5a4` | `c94b6e618ab451afebf36cb29465c604eabbe463c848fe642daba5b750953d4e` |
| prog_product_test | `6ecd6c238b45dab65e542562704e7a951aa56230` | `027c97f0e3ef8aae302868f0ab18049ef76821f8242685435a1fa82a56813a33` |
| prog_tool | `02104f99d8de710e246882a64b94300afc5254e7` | `5b7df4ff99165c73a61fdb92ab8fd31ddfc1d61e20872c7b9e2b1b58863d6f77` |

## 同输入业务回调

沿用 [ARM 业务驱动](R1-ARM-EMU.md)的隔离编译方式，链接本次业务对象和 SDK。驱动 SHA-256 为 `d4494f4db6e6afe0c428a187121c20d7af16b7b054dc069e7ecaa2b73c1df424`。D 和 Z 指向对应的主机 TRACE 回放，DRIVER 指向 ARM adapter，LIB 指向本次 stage-r1-clean/lib。比较主机事件记录及实际交付块，用 QEMU 校验业务回调词号、槽位、提示计数、交付块和转发字节。块号从 0 起算。

```sh
rtk python3 -B tools/codex_assets/pcr02_r1_silence.py --root build --baseline "$D" --candidate "$Z" --adapter "$DRIVER" --qemu-arm "$Q" --rootfs "$R" --arm-lib "$LIB"
```

共 24 组 4163969 采样点，业务驱动实际交付 82 次，逐组与主机一致。各组复用合成开发音频，回调计数不代表有效命中数。

- 索引 9 的三个起始偏移均于块 40 交付 K1，索引 35 于块 37 交付 K2。十秒全零无事件。
- 索引 61 在后接全零以及脉冲偏移 174、397、488、556 时无事件。偏移 175、396、489、555 或接负例 11、12、15、17、18、22 的前 280 ms 时于块 22 交付 K1。负例 2、63 的开头不触发。业务链路仍保留单点扰动风险。
- 原序拼接为 K1 17、K2 17，每条后补一秒为 K1 16、K2 18。主机按首峰依赖点所在原音归属，前者多索引 43、少索引 56。13 个原序事件的末峰依赖超过所在文件末端，不能据此确定发音边界。
- 主机另取目标及前后各一条，间隔分别取 0、960、1000 ms。片头补零使目标起点模 480 与原始无间隔长流中的位置相同，再遍历 0 至 29 ms 的偏移。按首峰依赖落入目标的事件统计，43 分别为 18、5、5 次，56 分别为 26、27、27 次。43 的历史机器复核未通过，56 通过。后续重点核对 56 在无间隔及相邻音频变化下的漏检。此处没有人工发音标注。

## 中断与恢复

复用[严格版中断检查](R1-STRICT-BUILD.md)，运行 pcr02_pending_native.py --strict，旧版为 tail100 与对应 adapter1041，候选用主机 Z 与本次 ARM 驱动。七个原始窗口和 115 的额外 10 ms 偏移均通过。115、189、609、889、1029 的最后事件由即时 K1 变为 K2。对照即时版，231 的 K1 晚 280 ms，602 的 K1 同块交付，115 的扩展样本晚 440 ms 交付 K2。这是不同解码策略的交付块差，不能归因于全零优化，也不能替代真人词尾时延。

对 115、115 扩展、231 和 602 另核对关闭、播放场景切换、暂停与恢复、开关及重启。业务关闭时未提交的待定 K1 不会补发。Python PCR02 回归通过 289 项。未使用独立 QIVW 实例或真人设备音频。
