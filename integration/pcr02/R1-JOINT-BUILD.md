# joint61 的隔离业务构建与回调回归

非商业研究。使用 [joint61](R1-K2-PAIR-LIMIT.md) 和 [source53](R1-BUILD53.md) 的隔离源码快照。PCR02 原仓绑定未确认，跨仓结论 NEEDS_REVIEW。未修改原业务树、启动三个业务程序、接入设备或发布。验证覆盖静态链接和测试驱动中实际业务归档的唤醒回调，不覆盖实机音频前端、完整进程及网络业务。

## 复现隔离构建

按 source53 文档的 rsync 白名单从 source53 建立 source62，保留同级 prebuild_libs、原先四个预编译库及已同步的公共头。未带入原有对象、QIVW SDK 或真实产品配置。沿用 DOT16 ARM Release 构建配置，额外开启 SPLIT_PAIR、K2_PAIR_LIMIT 和 WU_PAIR，关闭 WEAK_TRANSITION 和 TRACE。主机同选项并开启 TRACE。将 ARM 构建产物用 cmake --install 安装到独立 sdk62。遵循原有 make all、三个 gen_exe、三个 module_install 及 [离线安装](R1-STAGE.md) 步骤，使用新目录。原仓公共头漂移仍未解决。快照没有 Git 信息，构建期间出现版本查询错误，不能据此确认应用内版本号。

四组公共头检查无差异。pcr02_map_audit.py --compact-mel 检查 499 个依赖文件，消费者为 wakeup_test 和 app_diag_ai_provider。每个程序重链后与原 ELF 一致，验证 9 个归档成员，比较 17808 字节，跳过 756 个重定位字节。pcr02_link_audit.py 核实模型和前端只读段，未发现所查 QIVW 标记。pcr02_stage_audit.py 核实剥离输出和 128 个应用库、8 个系统库，未发现外部搜索路径。prog_tool 相比 source53 新增动态未定义符号 fmin@GLIBC_2.4，离线符号检查通过。主程序和产测程序未新增动态未定义符号。

| 程序 | text 增量（字节） | data 增量（字节） | 依赖库数 | Build ID |
|---|---:|---:|---:|---|
| prog_pcr02 | 752 | 0 | 135 | bd0a215ede093ab45b6bbd73fd6357052ec62b22 |
| prog_product_test | 760 | 0 | 37 | 8b5970d6d0fabf9b12b3b05dbbf882af5581f9e7 |
| prog_tool | 811 | 4 | 37 | de78da71f887c787aa0e20cd489dbe8c91c86f6b |

三个程序 bss 均不变。以下为 SHA-256，程序依次列出未剥离和剥离结果。

- prog_pcr02 `7429e64560ce29e0b1bd3af10d9f047bdb660be7d256c0147c8538fc0adeae32` → `26b333636a514bc4d234001e1a6d0fc47aaaf393dc3451a282fc57cf6157d8c6`
- prog_product_test `22d290b5cd91b2e9835aaee29ccaa36e3d2c6b3c283b98146cf091104afe30e4` → `572fae3ce1dc792f16797ef51759d23a034bbb5a655781afab39c94109401592`
- prog_tool `585a94e3c43e22e95692bb43ac5523cfa8e28cf374959fa94318ab5c6ca122ee` → `c8ab12cd8edf2eead42300df04cf0a7677dd92917b801e8d1e3a3f368bb6a866`
- libkws_pipeline.a `b684327890d88ddaedbacf4c96b6e1b23be26019dd3e59d5c2a333db9142f438`
- libpcr02_wake.a `6856b958043b30e8455a49aea67c4baf362d2f029729214c878d51820d8edf4d`
- frontend.f32le `49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49`
- model.r1hq8 `63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4`
- 离线库集合 `81ca6724721bbd11e499037ffd878fafb657d76073ccb8caec184ddb32baf2c5`

## 业务回调

按 [ARM 模拟](R1-ARM-EMU.md) 的 r1_arm_adapter.mk 将 source62 的 libai、libcommon、libproto 与 sdk62 在空目录链接成 adapter，未开启替代源文件的实验选项。adapter.map 含 libai.a 中的 wakeup_test.user.arm.o 和 sdk62 的 r1_policy.c.o。测试驱动 SHA-256 为 e4aab75f404193f93d2721d6bd66526cd2f675d2c7cc2622f469fa314c5d1cdc。使用 source62 的 stage-r1-clean/lib、同一 ROOTFS 和 QEMU max。

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_joint_callbacks.py" --root "$KWS/build" --baseline "$D/split59/pcr02_replay" --replay "$D/joint61/pcr02_replay" --native "$PWD/adapter" --ffmpeg /usr/bin/ffmpeg --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib"
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_native_host.py" --root "$KWS/build" --replay "$D/joint61/pcr02_replay" --native "$PWD/adapter" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib"
```

第一条可加 --dry-run，只核输入与程序摘要，不运行识别。42 个窗口的 PCM 摘要按序拼接再算 SHA-256 为 662e62b8880a7fafb23a5459e0dbb628e71404709b856b2ec3f05a600c170643。回归按固定版本行为校验，残留误触发也显式记录。其他解码版本如果进一步减少误触发，需要重新复核这些预期。

- ARM 模拟驱动自检通过。42 个窗口对齐 32 个回调，逐项检查词号、槽位、引擎、回调块序号、转发字节数和提示音回调计数。13 个 K2 恢复样本与一个 90% 语速 K1 正例保留。近音 K1 拦下 3 个，仍触发 2 个。K2 的 23 个局部目标拦下 11 个，保留 12 个，另有 4 个重叠窗口中的较早事件。32 次包括残留事件及重复观测。
- 130 条不补零逐段重置，命中 46/70，负例 60/60 无事件，禁用与暂停各验证 10 次。连续输入 6825384 字节，两个词各 31 次，输出和回调块与主机对齐。连续流的事件数不能直接算为命中率。
- 按[末端输入实验](R1-TAIL.md)将回放程序切换为主机 joint61。追加静音、负例语音、80 ms 静音再接负例语音，分别命中 63、64、63 条。17 条在三组均恢复。280 ms 与一秒追加量的事件及首末峰依赖逐条相同，未见额外事件。受文件截断与后续声音影响，不能据此要求线上固定补零、延迟或跨会话复用音频。
- 按 [SPLIT_PAIR](R1-SPLIT-PAIR.md) 的 r1_soak.py 用 split59 和 joint61 对比。主机 15 人 7006 条 HI-MIA-CW 连续约 2.81 小时无事件，穿插 70 条正例命中 63 条，K1 为 33、K2 为 30，无额外事件。两流输出和边界摘要与基线一致。纯负和混合流 CPU 时间分别为 90.23、91.16 秒，RSS 抽样分别为 3632、3552 KiB。主机存在并发编译负载，这些不是设备指标。
- PCR02 Python 单元测试 118 项通过。工具从仓库外执行 --help 和 --dry-run。临时副本中部分较大对象、静态库、未剥离程序及重链结果在完成链接核验后以 gzip 压缩，完整性检查通过。复用这些临时文件做重链或审计前需在空间足够时解压。SDK、离线安装目录及 adapter 保持原状。

真实录音、独立 QIVW 对照、目标板性能与授权仍待核实。
