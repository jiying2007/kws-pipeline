# 候选 C 的隔离业务构建与截尾复测

只用于非商业研究。PCR02 源仓的 Provider 查询返回 WORKSPACE_UNBOUND，跨仓结果 NEEDS_REVIEW。未修改原业务树、运行完整业务或上板。设备仅检查 ADB 列表。

## 输入和复现

从 [source129](R1-ZERO-NATIVE.md) 按 [source53](R1-BUILD53.md) 白名单分别复制到两个空目录。两个副本均沿用公共头修正、四个预编译库和隔离资源夹具。构建系统在副本内查询 Git 失败，不能证明内置版本号。沿用 [候选 C](R1-PROTECTED-ARM.md) 的 ARM Release 配置，第一份使用跟踪版 SDK。该版重链与 make all 逐字节相同，离线安装检查通过，但 pcr02_r1.c.o 中 fprintf 引入 stderr 的 GOT 重定位，严格 map 审计拒绝。第二份在新的 ARM 构建目录将 PCR02_R1_TRACE 设为 OFF，其他 PCR02 缓存选项相同。下文以第二份为准。

按 [ZERO4 构建](R1-ZERO4-BUILD.md) 将 SDK 安装到新前缀，重链回放，并执行 make all、三个 gen_exe 和 [离线安装](R1-STAGE.md)。使用 [隔离驱动](R1-ARM-EMU.md) adapter 目标，使用本轮业务库和本轮的 stage-r1-clean。map 检查带 --compact-mel --verify-consumers --pending-sdk --replay-link --replay-sha256 --adapter。未剥离程序和安装目录均要求同时提供两个额外权重输入。TEMPO 为候选 C 的语速包，ROW 为 564 字节的保护行。使用绝对路径。

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_link_audit.py" --weights "$BLOCK4/weights" --prefix "$CROSS" --bin "$PWD/out/arm/app" --suffix-model "$TEMPO" --protected-wo "$ROW"
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_stage_audit.py" --weights "$BLOCK4/weights" --prefix "$CROSS" --bin "$PWD/out/arm/app" --suffix-model "$TEMPO" --protected-wo "$ROW" --system-lib "$ROOTFS/lib" --stage "$PWD/stage-r1-clean"
```

只读段分别检查唯一的前端、语速包、两行及偏置、以零结尾的事件摘要。组合行按原始“小”、保护“窝”、原始“小”偏置、保护“窝”偏置排列。摘要字符串的字节哈希与模型标识不同。错误 WO 文件、旧 source129 业务程序均被拒绝。未提供保护行时，旧 --suffix-model 仍只接受原有 FOLDED 包。

## 结果

- 两次构建都检查了 499 个 user.arm.d。按副本绝对路径前缀提取、解析并去重，副本内 1863 个依赖与原工作区逐文件比较，仅 include/api/api_wifi.h 不同。两个直接调用方对应的 32 个副本内依赖相同。未检查整个原仓。
- 无跟踪版三程序均未检出 R1_BOUNDS，跟踪版各有一处。两次安装副本中的 libaispeech.so、libwifi.so 内容不同，均含各自构建路径，.text 也有差异，不能据此把整体大小差值归因于关闭跟踪。相同配置内三程序重链与首次结果逐字节一致。未检查运行时 GOT。
- 三个无跟踪程序的剥离结果与安装副本一致。未检出所查厂商标记。128 个应用库、8 个系统库，外部搜索路径为空。仅限离线依赖验证。
- QEMU max 逐个执行 ARM 构建目录 ctest --show-only=json-v1 给出的 12 条测试命令，均返回 0。pcr02_arm_replay.py --cpu max 对比 130 条开发样本拼接的 6825384 字节音频，主机与重链 ARM 的事件正文、模型、前端和回调位置均相同。事件摘要为 `b046c07e146fbbab47d621f0b42c62a5255de84818c783898118f83653c8247b`。65 个事件包括 32 个 K1、33 个 K2，不能直接计为命中数。

## 音频截尾

用 pcr02_r1_stream.development_clips 的零起点顺序，每条输入独立启动主机回放 --live-delivery，向原 PCM 尾部追加指定毫秒数乘 32 字节的零，按 observed_delivery 的 block 模式读取。只有恰好一个正确词号计命中。下表各列的 60 条负例均无触发。

| 补零 ms | 0 | 40 | 80 | 120 | 160 | 200 | 240 | 320 | 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1 / 35 | 26 | 27 | 28 | 30 | 31 | 31 | 32 | 32 | 32 |
| K2 / 35 | 21 | 23 | 25 | 27 | 29 | 31 | 33 | 33 | 33 |

原始 23 条漏检追加 240 ms 再送到无跟踪 ARM 隔离业务驱动，逐条核对输入字节、回调数量、词号、槽位与回调块。18 条恢复，24、44、61、73、127 仍漏检，与主机相同。该试验只说明部分样本对尾部上下文敏感。未改动在线音频，也没有把补零后的结果当成真实连续流召回率。

pcr02_native_host.py 使用原始音频对两版 ARM 驱动分别检查。逐段重置均为 47/70，负例 60 条无触发，禁用与暂停各 10 次，暂停无事件。连续流的 65 个回调均与主机对应。使用主机跟踪版确定暂停点，ARM 测试未启动完整应用。Python PCR02 回归 392 项，388 通过、4 跳过。

## 无跟踪制品

三个业务程序、重链回放和适配驱动各核实 9 个 SDK 成员，比较 27344 字节，排除重定位 828 字节。主程序经 libai.a 的 wakeup_test 引用，产测和工具经 libapp.a 的 app_diag_ai_provider 引用。

| 程序 | Build ID | 安装 SHA256 |
|---|---|---|
| prog_pcr02 | `4efd0835197729f964502635a995a99e171d9da3` | `e10b7bcf12c915e34f5bde46a5cc07e385e7af9c2a07390cfa4cd188c08964e8` |
| prog_product_test | `3a86e496176357eaa07331e67906f12942502f24` | `fb8ebdf2f3c6514d185937a259ebf5671157f082367b993f07010c29b7082380` |
| prog_tool | `a5c74ac9199f5e027a81c8d9847af85641ad33cc` | `469042cc3b2590283f4fc43d033fceb9b8cc8e9f120ebdc995652908c5c85c19` |

| 对象 | SHA256 |
|---|---|
| libkws_pipeline.a | `308a67a47cbfc6e304f52065ec1a9b099e859fddbaa0a55811a43d5c8598a36f` |
| libpcr02_wake.a | `143e0c6854bda202a7c573d3ab86a79d22ad63c427dc67024b81faf58e9dd849` |
| replay | `93494f94ba86d406fd530b05b34fc6a8e1cd19103232428f075828cb02fd00ba` |
| adapter | `9b399883fed26827435125da076f64dad14f3ced61672ef8d59c2d9ce5e79209` |
| libraries | `c75ec0d37e1b87d2bdbdd061e8727bd95c18e039df29729a594936c2282238bb` |

保留研究配置。缺少稳定设备独立实测、独立 QIVW 同源对照、真人双词与自然长时验证、商用许可和产品验收。
