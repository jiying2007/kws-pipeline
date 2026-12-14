# noon69 隔离业务构建和 SDK 引用核对

非商业独立研究。PCR02 的项目上下文仍为 WORKSPACE_UNBOUND，跨仓结论 NEEDS_REVIEW。源码来自 [source62](R1-JOINT-BUILD.md) 快照，保留已同步的公共头、受限资源夹具和提示音。未更新原业务仓、运行完整应用、替换设备业务或安装到发布目录。验证限于这份源码副本和这套预编译输入。

## 构建输入

按 [noon69](R1-WU-MAX.md) 使用 WU_NOON，关闭 WU_MAX、PEAK_TRACE 和 WO_FEATURES。复用已验证的 ARM SDK，独立安装副本经 diff -qr 核对无差异。SDK 回放 SHA-256 为 2b74fca450d2545bd3e74e1ef0976b929a45f39b7c7e138f832efce72dd8df00。

按 [source53](R1-BUILD53.md) 白名单在新建私有工作目录 WORK 准备 source70 和同级 prebuild_libs。压缩快照额外排除 *.o.gz、*.d.gz 和 __pycache__，仅对四个预编译输入复制 .a.gz 并在新目录 gzip -dk。libbridge、libiot、libnavigation、libtask 与 [初始构建](R1-SOURCE-BUILD.md) 记录的哈希相同。检查无 .o、.d、jet、libmsc 和 qivw.h 遗留。四组公共头检查无差异。原仓公共头未同步。

在 source70 中执行下列命令。SOURCE 为含 project 的平台 SourceCode，SDK 是 ARM 安装前缀。工作目录位于其他 Git 仓库内，设置 Git 搜索上界以避免误用父仓提交号。源码快照无 Git 元数据，构建中的版本查询仍报非 Git 仓库，无法确认内置版本字段。构建返回 0，保留包括 Wi-Fi 日志模块非 void 返回路径及格式匹配在内的编译警告。

```sh
rtk proxy make -j4 NC=1 DEBUG=0 GIT_CEILING_DIRECTORIES="$WORK" TMPDIR="$WORK" ALKAID_PATH="$SOURCE" PCR02_KWS_SDK="$SDK" all
```

沿用初始构建的 pcr02_check_wakeup_link、[独立重链](R1-NATIVE-LINK.md) 的三个 gen_exe 和[离线安装](R1-STAGE.md) 的逐模块 module_install。每次 make 传入相同的 Git 上界和临时目录参数。仅在第二份 stage-r1-clean 安装副本移除既有的两项搜索路径。使用以下扩展核查命令代替原 map 命令，KWS 是本仓路径。

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_map_audit.py" --source "$PWD" --sdk "$SDK" --prefix "$CROSS" --compact-mel --verify-consumers
```

## 链接与依赖

核对 499 个编译依赖。三个重链 ELF 均与初始链接结果逐字节一致。每个程序验证 SDK 九个成员，比较 19132 字节，跳过 756 个重定位字节。新增检查验证依赖文件的目标、对象与业务归档中唯一同名成员逐字节一致、open/feed/reset/close 的引用，以及 GNU ld 因 pcr02_open 引入 SDK 归档的请求方。该项检查不能证明运行时使用的音频路径。

- 主程序经 libai.a 的 wakeup_test.user.arm.o，SHA-256 为 c2405f32ae4f004d1f8abaa30956cfb2fc9a9cdafa91dd050f6fce55809ba417。
- 产测与工具程序经 libapp.a 的 app_diag_ai_provider.user.arm.o，SHA-256 为 82c0b29cc1f2c02661b16e3e849fffbd5eb010aacd1ccc519abee2fbe563ab26。
- libpcr02_wake.a 为 597983b9b99899de90bf46c1c861024e099a36ae22252316c6ce826238b88cf8，libkws_pipeline.a 为 ab5fdd1e95d72b1645e2a54648df9c499982ed76bd1ee79a4c75d96496ca477c。

pcr02_link_audit.py 与 pcr02_stage_audit.py 核对只读段内唯一的模型和前端、剥离后程序、128 个应用库和 8 个系统库。未出现所查 QIVW 标记，外部搜索路径列表为空。库集合 SHA-256 为 95753850a4aa9952fc8057d8f07fc4fc1aa568611c69ea794a88d5ec167d482b。与 source62 的安装目录对照，265 个库文件名及文件链接名一致，内容摘要发生变化的是 libaispeech.so 和 libwifi.so，二者动态未定义符号名集合没有变化。

| 程序 | 依赖数 | 强引用符号 | Build ID |
|---|---:|---:|---|
| prog_pcr02 | 135 | 2591 | 7bb4883c31fd83f6e825d1e3b3ca7fd95b3e609d |
| prog_product_test | 37 | 1761 | d69c47ba43bf1b4f12b048b98767e0151cadd977 |
| prog_tool | 37 | 1654 | f4e34d9d3d1aeb97e62951f55cd6eee7fb565760 |

以下 SHA-256 依次为未剥离和已剥离程序。

- prog_pcr02 `c2f281248615c08497d1cd4a5574cdfd6915aa9fe3fef80281d0a3d2a6c108c6` → `3f581e4ec472da591afb8bdaeb5db554469ef44fcf4df04fde7b874ede27b47a`
- prog_product_test `64189fe4c90f9f9474596f19ea93ec57988b7fd9995731df7ce65c0facdbdb45` → `3f2c57450d30d02be59bc7e535865d9fd3c85e99742e2d35a5716508a3392976`
- prog_tool `03d5fc65a47ee20b15384e8ade4e060a6c3c638a7d6f22b1e42a0225e80ef4f5` → `5282acd122ac79a174551a20830ab0b6b0ca59312dc4eff861f6c888212f15fd`

## 固定业务对象的体积对照

旧 SDK 使用 source62 对应的 joint61，公共头内容与当前 SDK 相同。在 source70 运行普通 gen_exe，不带 map 覆盖文件，令 APP_OUT 指向新目录 joint61-control，PCR02_KWS_SDK 指向旧版。重链前后的 499 个业务对象和 15 个静态库汇总哈希相同。三份程序的动态未定义符号集合分别不变。相比同一批业务对象链接的 joint61，每份程序 GNU size 的 text 均增加 1328 字节，data、bss 不变。该比较包含 joint61 之后的全部 SDK 差异，不能归因于单个选项。

| 程序 | joint61 text | noon69 text | data | bss |
|---|---:|---:|---:|---:|
| prog_pcr02 | 12375515 | 12376843 | 431296 | 1071024 |
| prog_product_test | 7914577 | 7915905 | 305600 | 1108548 |
| prog_tool | 3390558 | 3391886 | 42000 | 386428 |

## ARM 模拟回放

沿用 [ARM 用户态模拟](R1-ARM-EMU.md) 的命令，回放采用 cortex-a15，业务测试驱动采用 max。驱动从本次 source70 的 AI、common、proto 归档、noon69 SDK 及 stage-r1-clean 重新链接，SHA-256 为 4c19a80e22ff618892648cc477c9fda5b207160101710e7c479e99bd97e4c178。测试范围不含完整业务程序。未调用在用会话或独立 QIVW。

- ARM 回放与主机逐项对齐，--split-baseline 指向 dot43 时保留 13 个 K2 恢复样本。130 条连续输入 6825384 字节，K1、K2 各 31 次，回调块与主机一致。事件数量不能直接解释为准确率。
- 业务驱动自检通过。130 条独立无尾补录音中正例命中 46/70，漏检 24，负例无事件 60/60。禁用和暂停各核对 10 次。连续回放也得到 62 个事件。20 条按 40 ms 节拍输入，两个词各 5 次。复测上轮 61 个近音及争议样本变体和两个拼接窗口，词号及回调块与主机一致，词号序列与上一轮驱动一致。
- 双订阅的直接和异步组均向 KWS 转发 202240 字节，依次触发 K2、K1。同步阻塞组回收 25 帧，仅转发 170240 字节，只触发 K1。溢出和会话切换组分别有 4、31 帧未进捕获队列，KWS 仍收到全部音频。两次切换中，未加采集时间过滤时两帧延迟数据通过，加过滤后零帧通过。两组的事件块均为 40 和 134。这些测试包含故意施加的阻塞，未在生产业务中切换队列策略。
- PCR02 Python 回归 138/138。未验证麦克风、实机 CPU 和 RSS、真人近场远场语音、独立 QIVW 同源对照或商业使用资格。
