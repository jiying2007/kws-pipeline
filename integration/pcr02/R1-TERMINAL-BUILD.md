# 候选 V 的 ARM 业务重建与回放

2026-12-14，仅非商业研究。三个业务程序已在隔离副本内重建并验证到离线安装目录。业务仓 Provider 路由未绑定，跨仓结论待复核。设备 ADB 拒绝连接，未执行设备推理、切换业务或发布。

## 输入与复现

采用[候选 V](R1-TERMINAL-SELECT.md) 的 ARM SDK，关闭 PCR02_R1_TRACE。PCR02 工作区基于 90cfa77a4b8f34c0999b7f06529b3c5fd666585d，含本地修改。隔离副本排除旧对象、依赖文件、厂商唤醒 SDK 和 jet 资源。保留 task、iot、bridge、navigation 四个预编译归档，逐字节与工作区一致。仅在副本内同步 api_wifi.h，四组公共头检查通过。499 份依赖清单对应的 1865 个副本内文件与工作区对比，仅上述公共头不同。资源目录使用离线占位文件，未验证实际资源加载。

沿用[保护行构建](R1-PROTECTED-BUILD.md)和[离线安装](R1-STAGE.md)。在隔离副本执行下列构建，再按原步骤生成三个 gen_exe 链接图及 stage-r1-clean。将 U 指向生成 V 时使用的完整 U 包，ROW 为保护行，TEMPO 为语速包。审计命令可先附加 --dry-run 检查输入。

```sh
rtk proxy make -j4 NC=1 DEBUG=0 ALKAID_PATH="$SOURCE_CODE" PCR02_KWS_SDK="$SDK" all
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_link_audit.py" --weights "$BLOCK4/weights" --prefix "$CROSS" --bin "$PWD/out/arm/app" --suffix-model "$TEMPO" --protected-wo "$ROW" --terminal-pack "$U"
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_stage_audit.py" --weights "$BLOCK4/weights" --prefix "$CROSS" --bin "$PWD/out/arm/app" --suffix-model "$TEMPO" --protected-wo "$ROW" --terminal-pack "$U" --system-lib "$ROOTFS/lib" --stage "$PWD/stage-r1-clean"
```

## 程序身份

副本无独立 Git 元数据，构建脚本可能读取父仓版本。三个未剥离程序均未检出父仓完整 SHA 字符串。以本次 ELF 身份为准。

| 程序 | Build ID | 构建 SHA256 | 离线安装 SHA256 |
|---|---|---|---|
| prog_pcr02 | 29f585d03b158247a43d62a36131b820a5e0d946 | 90c55fad942b14adc115c97b386cd33d45ee05b7ae157c1fa5e0449f9551451a | b34cbd8b4757a603a96d6ae74e934483219b4b25b2962baeb8884b450be14901 |
| prog_product_test | f58456a201258541f3972a75f5835d0333ef6a7d | b082aff78dad9273569130d980397b347bf7f2f09dc1ce157a5ad796d14a7baf | 16a6b3aefd847d378b289a497f9c6585acb5e1cd0f425680304468d071ec93ba |
| prog_tool | feafba8e4a59b5fead2c9b8a342e570c727d4f47 | 81fda27031bce4aa0dc98626389e188d2e132b7170382f58fd6a26895f7a0fad | 4f587b7b628ec369b447f59bc586eaf024ca577e05fbe4bc04b69ab1edd7806a |

- pcr02_check_wakeup_link 通过。每个程序及重链回放均核对 9 个 SDK 成员。主程序使用 libai 的 wakeup_test，另两个程序使用 libapp 的 app_diag_ai_provider。
- 新增 --terminal-pack 验证 U 来源、提取的 564 字节行与事件标识，在只读段检查唯一性和对齐。末音行 SHA256 为 2b58109a8582c2fcfe81557e246c99b7d3dbd2930750f8e642b82ffb73e24dfc。省略 U 后按原配置检查 V 失败，符合预期。Python 回归 434 通过、4 跳过。
- 安装审计涉及 128 个应用库和 8 个系统库，外部搜索路径为空。主程序检查 2591 个所需符号，产测与工具分别为 1761 和 1654 个。

## 执行证据

重链 ARM 回放 SHA256 为 6d2adc6521ef56ecd981dfbcac3c0b2fac1da8112d8a27d79133396995b1554d，与 SDK 相同。QEMU max 回放 130 条开发样本，K1 触发 31 次，K2 触发 33 次。事件序列 SHA256 为 eaa833cf41e2f3e469b54821d6b78aee3d69c181bb1216c7dd90f2c7cdb78c17。事件数不能直接用于估算召回率。

使用本轮业务库和安装库重建[业务适配器](R1-ARM-EMU.md)。12 个重点房间窗口、来源 128 的 25 个交付变化窗口和一个混合流局部窗口，ARM 模拟与主机 V 的词号和回调块均一致。混合流第 10 个目标在主机 T 与 V 分别于 21489920 和 21489280 样点回调，V 提前 40 ms。这里只复测该局部窗口，保留全流严格比较的差异。未运行完整业务进程。

仍缺目标板 CPU、内存及长稳数据、真人双词正例、独立 QIVW 同输入对照及产品验收。保留候选开关默认关闭。
