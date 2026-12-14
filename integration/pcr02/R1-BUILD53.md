# PCR02 R1 优化版业务构建与语速验证

仅供非商业研究。PCR02 的 Provider 路由仍按 WORKSPACE_UNBOUND 处理，跨仓结论 NEEDS_REVIEW。只在隔离目录构建和安装，未改 PCR02 原工作树，未执行顶层安装、上板、业务切换或发布。

## 构建与核查

以 [源码构建](R1-SOURCE-BUILD.md) 和 [独立链接](R1-NATIVE-LINK.md) 准备的 source41 快照为输入。在快照根执行以下复制，沿用同一 WORK 下的 prebuild_libs。副本已有同步后的 api_wifi.h、定向资源夹具及提示音。未解决原仓公共头差异。保留 task、iot、bridge、navigation 四个预编译库。没有 Git 元数据，构建时 git 查询报错，无法证明内置版本字段有效。

```sh
rtk proxy rsync -aR --safe-links --exclude=.git --exclude='*.o' --exclude='*.d' --exclude='*.log' --exclude='*.tgz' --exclude='*.tar.gz' --exclude='*.zip' --exclude='*.wav' --exclude='*.pcm' --exclude='aiawaken/' --exclude='libmsc*' --exclude='qivw.h' --exclude='msp_*.h' --exclude='*.jet' Makefile build include libs/3rdparty pcr02 app_product_test app_tool modules/{ai,aispeech,api,app,common,hdi,proto,proto_c,sensor,wifi} libs/arm/libs/glibc/11.1.0/static/lib{task,iot,bridge,navigation}.a bin resource "$WORK/source53"/
```

在新副本核对四组公共头，确认没有遗留对象及 QIVW 库、头和 jet 资源。SDK 指向按 [DOT16](R1-DOT16.md) 安装的 ARM sdk43。未集成后续独立订阅、队列和容量实验。

```sh
rtk bash build/sync_public_headers.sh --check
rtk proxy make -j4 NC=1 DEBUG=0 ALKAID_PATH="$SOURCE" PCR02_KWS_SDK="$SDK" all
```

按独立链接流程对三个模块另行生成 map，运行 pcr02_map_audit.py 时带 --compact-mel。检查 499 份依赖，wakeup_test 和 app_diag_ai_provider 使用该 SDK。每份程序重链前后逐字节相同，验证 9 个归档成员，checked_bytes 为 17052，relocation_bytes 为 748。pcr02_link_audit.py 检查通过，未检出目标 QIVW 标记，前端与模型只读数据一致。

- libkws_pipeline.a SHA-256 `9af1307657a32636617c75595d957c8f921f5f2b9cb9ba6108fc4192548ad3ac`
- libpcr02_wake.a SHA-256 `c2f78d4af1753a372819f657a490f40d31e3e152f2dc7283449d0f05cdfca4af`
- frontend.f32le SHA-256 `49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49`
- model.r1hq8 SHA-256 `63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4`

按 [离线安装](R1-STAGE.md) 逐模块运行 module_install，在第二份安装副本中去除两份库原有的 RPATH。联合本机 rootfs/lib 审核 128 个应用库和 8 个系统库，外部搜索路径为空，库集合摘要 `22c19f143d262bb8f354e7778299f1efe78c958c5bde080524978fd4e532a3ab`。与 source41 对比，GNU size 的 data、bss 均不变，text 增量单位为字节。静态段大小不能证明运行时内存或 CPU 占用。

| 程序 | text 增量 | 依赖库 | 所需符号 | Build ID |
|---|---:|---:|---:|---|
| prog_pcr02 | +528 | 135 | 2591 | `2f86e03eaf8519b3b8d91fa4688530918b089523` |
| prog_product_test | +520 | 37 | 1761 | `9882fd22fc8839f18fad5f33683a42789866c8db` |
| prog_tool | +520 | 37 | 1653 | `aed518ff2b2fd4424e6643056b0e7d6a73877ff6` |

以下 SHA-256 按未剥离、剥离后的顺序列出。

- prog_pcr02 `6594f99d86cf50f92c2844f2a6c0d98af77b7566fd784e914cf8b55879e74f53` → `d049146b80b2d6ad11cd27287790151956269181fe449547623d0730ca408549`
- prog_product_test `84c4903af1ea1f10a3fed8b91c0cdbefd11116e018d2c6e0704e75b962f6fbaa` → `bfffe24052ac4d1f57a5cec3cd0a5c8bdb23a46cd41df44541f5d60a59432b44`
- prog_tool `7876fd782ba9caec33a6e147d0ddff3a7def34aefca0174f0ed45d28a566b66e` → `a0c883e2514ebc53704237246b18f3609c5a44bba898e41a337619a327ea719f`

## 语速与分帧

按 [DOT16](R1-DOT16.md) 构建带 TRACE 的主机 dot43。仓库根执行以下命令，可追加 --dry-run 核对输入和程序身份。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tempo.py --root build --replay "$D/dot43/pcr02_replay" --ffmpeg /usr/bin/ffmpeg
```

本次 replay 和 FFmpeg 4.2.7 的 SHA-256 依次为 a0f729de3b92f1d8632d052cd8f009bd1046729efbd4d1c69e8cff89cb9f598a 和 eedcb5eb3f8eb8486ba2d1e6d2796e0037f6002414ba5ffddf36a5228d52ca3d。每组 130 条开发录音，每条独立启动三次，分别前补 0、10、20 ms，尾补 280 ms。K1 你好小窝和 K2 小窝小窝各 35 条，负例 60 条。共 2730 次，重复观测有相关性。末列为各条变速后补零前 PCM 的 SHA-256 二进制摘要按序拼接后再算 SHA-256，取前 12 位。

| atempo | K1 /105 | K2 /105 | 三次全中 /70 | 负例触发 /180 | 输入摘要 |
|---|---:|---:|---:|---:|---|
| 原始 | 97 | 90 | 59 | 1 | 5a117e769430 |
| 100% | 97 | 89 | 58 | 1 | f3d28a788389 |
| 80% | 73 | 78 | 45 | 1 | 0d444d3d6342 |
| 90% | 80 | 81 | 47 | 0 | e0a0cfd0a20d |
| 110% | 86 | 87 | 53 | 2 | 60a65ca8df3c |
| 125% | 80 | 78 | 49 | 0 | 0d01451025cf |
| 150% | 65 | 65 | 35 | 0 | ef4894640889 |

所有组正例串词或多次触发均为零。原始负例误触发在全局序号 117，经过 100% 滤镜后转到 113，均为“你好小吴”触发 K1。100% 还少命中一次 K2。滤镜本身会影响结果，不能把处理后差异全归因于语速。

按正例从零计数，12、25、43、63 在主矩阵中始终漏检，68 只在 125% 命中一次。用启用 PEAK_TRACE 的 peak43 复查正例 43（全局 73）。原始无前补时只见“小窝小”。110%、125%、150% 时出现完整四峰，中间间隔分别为 32、28、24 帧，总跨度 60、51、43 帧，中间间隔均超过 [K2](R1-K2.md) 的 22 帧限制。更正见[慢速重复词复核](R1-K2-SLOW.md)，当前固定 SDK 精确路径总跨度上限为 150 帧，部分修复路径才检查 40 帧。单条追加探索中，160% 三次命中两次，170% 至 200% 每隔 10 个百分点各命中三次。保留原阈值，后续需要真人慢速、停顿与跨句负例共同验证。结果不代表自然环境每小时误唤醒、真人召回或 QIVW 对照。
