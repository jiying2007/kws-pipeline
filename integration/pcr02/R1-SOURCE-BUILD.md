# R1 独立业务构建核查

仅供非商业研究。PCR02 源仓的 Provider 路由返回 WORKSPACE_UNBOUND，跨仓结果为 NEEDS_REVIEW。以下记录本次本机验证，不能作为 PCR02 正式构建或发布凭据。没有修改 PCR02 工作树，没有运行其顶层 install、发布、NFS 同步或设备命令。

## 复测条件

外层源码当前 HEAD 为 90cfa77a4b8f34c0999b7f06529b3c5fd666585d，AI 子仓 ca12ae2a2a01aa49f044919091528a4631d04980，API 子仓 473f6c85dce39539603ba1c6ef5fa476bc698433。均以当时工作区文件为准，包含本地改动，提交号不能单独复原。使用独立空目录 WORK，APP 为原 PCR02 根目录，SOURCE 为含 project 的 SourceCode 目录，SDK 为 R1-F32.md 的 ARM 安装前缀，两个实验开关 LEVEL 和 PAIR_GAP 均关闭。新编译的两份 KWS 归档与本次链接输入归档的整体摘要不同，ar 解出的九个同名对象均逐字节相同。

在 APP 根目录执行以下复制。WORK 已存在且不在源码目录内。

```sh
rtk proxy rsync -aR --safe-links --exclude=.git --exclude='*.o' --exclude='*.d' --exclude='*.log' --exclude='*.tgz' --exclude='*.tar.gz' --exclude='*.zip' --exclude='*.wav' --exclude='*.pcm'  Makefile build include libs/3rdparty pcr02 app_product_test app_tool modules/{ai,aispeech,api,app,common,hdi,proto,proto_c,sensor,wifi} libs/arm/libs/glibc/11.1.0/static/lib{task,iot,bridge,navigation}.a "$WORK/source19/"
rtk proxy rsync -aR --safe-links .././prebuild_libs/openssl/include .././prebuild_libs/png/include "$WORK/"
```

在 WORK/source19 执行下列命令。副本无 Git 元数据，原构建系统的 git rev-parse 输出报错，内置版本字段可能为空或 unknown。首次构建在 api_wifi.c 失败，依赖文件指向 include/api/api_wifi.h，缺少 bMigrateSavedSecurity、bScanAttempted 和 u64ScanGeneration。模块自身头存在这三个字段。仅在副本执行以下头同步，原工作区未覆盖。原始公共头 SHA-256 为 c68f51c327a2f1e9a2e9e14510bb856ccc775dde4fd7382fa1987cdd13f74a9c，模块头为 837e6ce128a25b2ff77fc4e87ececf811195a8aa945713f0317395f1ba398f16。

```sh
rtk bash build/sync_public_headers.sh --header api_wifi.h api
rtk bash build/sync_public_headers.sh --check
rtk proxy make -j4 NC=1 DEBUG=0 ALKAID_PATH="$SOURCE" PCR02_KWS_SDK="$SDK" all
```

内部模块的四个预编译输入来自 libs/arm/libs/glibc/11.1.0/static。这四个模块无对应源码目录。还依赖现有第三方库、平台配置和芯片 SDK。

| 文件 | SHA-256 |
|---|---|
| libbridge.a | 83651ddc698f14fa5c7a0eca968bc8f50411cbc8207d7bfbdb828b7616de94a8 |
| libtask.a | c77d85c729c302728e4fad8c0f09c39932489a0b0a14654c3d597061f58e2389 |
| libnavigation.a | be6e75423a372c2cce664cb3384808e210871c36d4d7edd0871c9411433628de |
| libiot.a | a091fca129d662579f75ed334be11132656da5d8e6c82f59c5bed6449fdac756 |

## 实际结果

make all 返回 0。临时副本中模块产生 465 个独立对象文件，三个程序目录产生 34 个。11 个内部静态库非空，含 AI、APP、API、HDI、common、sensor、display、proto、proto_c、wifi、aispeech。sensor 与 display 的对象存在共享，不把库成员数相加当成编译文件数。AI 与 APP 的编译依赖确认使用本次 SDK 的 pcr02_wake.h，两个对象均引用 pcr02_feed。

在临时副本根目录调用项目链接检查，无需执行顶层安装目标。

```sh
rtk proxy make -f build/build.mk MODULE_NAME=pcr02 MODULE_PATH=pcr02 APP_MODULE=1 BUILD_TOP="$PWD" ALKAID_PROJ="$SOURCE/project" ALKAID_PROJ_CONFIG="$SOURCE/project/configs/current.configs" OUT_PATH="$PWD/out" OUT_LIB_PATH="$PWD/libs" IMAGE_PATH="$PWD/stage19" PCR02_KWS_SDK="$SDK" NC=1 DEBUG=0 pcr02_check_wakeup_link
```

在 KWS 仓库根目录运行以下离线核查。BLOCK4 为 R1 SDK 源码目录，CROSS 为 ARM 工具链的绝对前缀，包含末尾连字符。

```sh
rtk python3 -B tools/codex_assets/pcr02_link_audit.py --bin "$WORK/source19/out/arm/app" --weights "$BLOCK4/weights" --prefix "$CROSS"
rtk python3 -B -m unittest discover -s tests -p 'test_pcr02*.py'
```

项目 pcr02_check_wakeup_link 返回 0。独立工具核对未剥离 ARM ELF、动态依赖、原生代码符号、已知厂商字符串及模型和前端完整字节，二者均须唯一且 16 字节对齐地位于只读可加载段中。三份程序均通过。Python 29 项通过。

| 程序 | Build ID | SHA-256 |
|---|---|---|
| prog_pcr02 | 78d224ecb3469b45b60f8b6f5c2e68cef0009574 | 304d8dc930e5cb5b11834747f8db195642294a754f71ac187b36696f6a05eb93 |
| prog_product_test | d4b6ed5efc2b535c3c47e0c2469c05971d8c9e69 | 3f7e671c5d215a88b7412702805c960d51096e6f95bcef7d47b672e04245e651 |
| prog_tool | 99e95a7e52b71fa0add5a867dd8ff00018f15bb7 | d88d52bcc2a6f859c6c9868b794af7d52d8528418e73fc5ab576b55cfaccd3a4 |

资源目标 pcr02_native_resources 仅在临时副本用真实提示音、模拟 ivw 文件、模拟配置和无关占位文件测试。三条提示音逐字节一致，模拟厂商唤醒资源未进入输出。另一个预先放置模拟 libmsc.so 的测试输出目录按预期被拒绝。未复制真实完整配置，未执行整机安装。

本次证明源码可在上述头同步和预编译依赖条件下构建出独立业务候选。静态检查不覆盖间接动态加载、运行时设备链路或整机资源。未运行三个程序，未更新镜像或 OTA，后编译的应用不会自动进入既有制品。正式产品使用仍缺授权和验收。
