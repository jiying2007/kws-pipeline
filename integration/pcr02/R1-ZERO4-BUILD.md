# ZERO4 与栈复用组合版的离线业务验证

仅限非商业研究。按[组合版 J](R1-ZERO4.md)使用派生模型、原始 K1 后缀、短时数字重复过滤、ZERO4、激活复用和原地 FFT。关闭 PROFILE、ZERO4_CHECK 和 MLA。此前测试的 ARM 回放 SHA256 为 `60ef4ef30b7feda28a24c1d880834bf2a116da65535cd4e160ad619ba3be3852`。

## 来源和构建

在 [source70](R1-NOON-BUILD.md) 同级新建 source88，复用同级 prebuild_libs。按 [source53](R1-BUILD53.md) 的 rsync 白名单从 source70 复制，另排除 *.o.gz、*.d.gz、__pycache__，取四个未压缩预编译库。四库 SHA256 与[首次源码构建](R1-SOURCE-BUILD.md)一致。四组公共头检查通过，构建前没有 .o、.d、jet、libmsc 或 qivw.h。

与 PCR02 工作区逐文件比对 Makefile、build/build.mk、ai 和 app 的 lib.mk、三个应用的同名 mk、wakeup_test.cpp 及 app_diag_ai_provider.c，九份摘要相同。未比对整棵树。沿用快照的公共头及资源夹具，副本没有 Git 元数据，版本查询失败。原工程路由 WORKSPACE_UNBOUND，跨仓结论 NEEDS_REVIEW。

先把 J 的 CMake 构建目录 ARM 安装至独立空目录 SDK。用原回放主对象和安装后的归档重链，输出到 WORK 下尚不存在的文件。变量约定沿用 source70，TESTED 为本页首段的完整回放摘要。

```sh
rtk proxy cmake --install "$ARM" --prefix "$SDK"
rtk proxy "${CROSS}gcc" -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard -O3 -DNDEBUG -fstack-usage "$ARM/CMakeFiles/pcr02_replay.dir/replay.c.o" -Wl,-Map,"$WORK/replay88.map" -o "$WORK/replay88" "$SDK/lib/libpcr02_wake.a" "$SDK/lib/libkws_pipeline.a" -lm
```

在 source88 执行 source70 的 all、pcr02_check_wakeup_link、三次独立 gen_exe。每次 make 均传入 GIT_CEILING_DIRECTORIES 和 TMPDIR 指向 WORK。运行下面的命令核查回放和三个程序。对[离线安装](R1-STAGE.md)和未剥离程序的检查均追加 `--suffix-model "$VARIED"`。VARIED 为构建时使用的派生包。

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_map_audit.py" --source "$PWD" --sdk "$SDK" --prefix "$CROSS" --compact-mel --verify-consumers --replay-link "$WORK/replay88" --replay-sha256 "$TESTED"
```

独立重链的回放须与 SDK 安装文件物理独立、内容相同，且满足指定的已测摘要。工具使用回放自己的 map，按同一组归档成员、符号、可执行段分别验证每个程序。只有业务程序要求业务消费者。原有不传回放参数的调用仍只检查三个业务程序。

## 链接和安装核对

使用 [ARM 驱动](R1-ARM-EMU.md) 的 r1_arm_adapter.mk，在独立空目录中以 SOURCE 指向 source88、STAGE 指向该副本 stage-r1-clean 构建普通 adapter。未打开采集隔离或发送实验。此时再给 map 命令追加 `--adapter "$DRIVER/adapter"`，要求驱动 map 中 pcr02_open 来自主程序同一 libai.a 的 wakeup_test.user.arm.o。驱动与完整主程序的入口不同，不做整文件相等判断。

- 主机测试使用 [PARTIAL](R1-PARTIAL.md) 的 C 和前版 B。SDK 的 libkws_pipeline.a 为 `1c7217b915a5b8611c8f77f01de1c2ac02b4a3e801acad6cca8cc027fcef4d51`，libpcr02_wake.a 为 `ea9e4a7c950884e75dce7a414aafac7ad66004c44f88f142c308e14df5f191a1`。
- 499 份依赖中核对了两个 SDK 调用对象。主程序经 libai.a 的 wakeup_test.user.arm.o，产测和工具经 libapp.a 的 app_diag_ai_provider.user.arm.o。对象与归档成员一致，引用 open、feed、reset、close。三个应用和回放各自独立重链后与原文件相同。上述四份程序及模拟业务驱动每份均核对了 9 个 SDK 成员、22776 字节代码，各排除 808 个重定位字节。传入旧基线回放摘要或按原整包查验派生模型均被拒绝。
- 三个应用均确认只读段含派生模型、前端和原始两行含偏置，未发现工具检查的 QIVW 标记。三份安装副本与重新 strip 结果相同。只在第二份副本移除 libnl-genl 和 libsqlite3 的已有搜索路径。离线解析覆盖 128 个应用库、8 个系统库，外部搜索路径列表为空。该步骤没有执行动态加载器。
- 与 source70 的 stage-r1-clean 对照，265 个库文件及文件链接名一致。libaispeech.so 和 libwifi.so 的差异位于 Build ID 及 .rodata。将 source70 路径字样在内存中替换为 source88 后各剩 20 个字节差异，动态未定义符号集合未变。

## 模拟业务驱动

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_native_host.py" --root "$KWS/build" --replay "$C" --native "$DRIVER/adapter" --qemu-arm "$Q" --rootfs "$R" --arm-lib "$STAGE/lib" --repeat-prior "$B"
```

再去掉 --repeat-prior 及其参数执行逐条与连续回放。重复链固定 PCM 摘要，同一输入中含 16 组，每组 108 块。主机 B 每组在第 54 和 89 块交付 K2，主机 C 仅在第 89 块交付。模拟驱动与 C 的 16 次回调块、词号、槽位、转发字节及消息数均一致。该结果仅覆盖既定数字复制场景。

驱动 SHA256 为 `7a1145e3efc67d2674bfda2967e7cc746275a00e0ab5e1ee703b191e023aff41`。应用库与系统库集合 SHA256 为 `95d0730ee2968b9e7ebdcaffb119e66e7102e8cb1ad04db5e71cefc71ecc7929`。

| 程序 | Build ID | 依赖库 | 强引用符号 |
| --- | --- | ---: | ---: |
| prog_pcr02 | 375179f42b21b404913af10c981981d62b571c19 | 135 | 2591 |
| prog_product_test | 32e2373ae15e54145e822a3eacc838fad5825752 | 37 | 1761 |
| prog_tool | a018ed6a9bea193348cc964dae4836a920395650 | 37 | 1654 |

## 连续输入和截止位置

QEMU max 下回放程序和模拟业务驱动对 130 段连续音频（6825384 字节）均交付 K1 31 次、K2 32 次，与主机 C 一致。驱动 --paced 以 40 ms 节奏输入前 20 段共 1118720 字节，两个词各 5 次。逐条重置不补尾命中 46/70，漏检 24 条，60 条负例无触发。禁用和暂停分别检查 10 次。保持不补尾结果作为原始数据。

按[后续输入实验](R1-TAIL.md)对主机 C 运行 pcr02_r1_tail.py，三类后续输入下均无额外事件，负例无触发。静音、接负例语音、80 ms 静音后接负例语音分别命中 63、64、63 条。分别取 280 ms 和一秒后续输入，两种长度的词号和首末峰一致。

另取原始漏检的 24 条，在模拟驱动中验证全部 72 次。按 development_clips 的全局零基索引 i，对长度至少一秒的 42 条负例按原顺序取 i % 42。每次追加 8960 字节全零、负例前 8960 字节，或 2560 字节全零及负例前 6400 字节。用 pcr02_native_host.run_native 的 control 参数传入主机 C 对同一输入的回放结果，逐条比较回调块和词号。

- 17 条在三组中均恢复，仅接负例语音时另恢复 1 条。这条不能排除跨边界触发。
- 三组都漏检的全局索引为 24、44、73、119、127、128。未修改标签或在线输入，不由此推断实际唤醒词结束时间或推荐线上补零。

Python PCR02 回归 182 项通过。以上测试未启动完整业务程序，没有连接设备、读取在用会话或运行独立 QIVW。离线副本仅用于研究，未验证真实麦克风、板端资源、长时误唤醒或发布资格。
