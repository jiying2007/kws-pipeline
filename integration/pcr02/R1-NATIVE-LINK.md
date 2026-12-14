# PCR02 无 QIVW SDK 的独立业务构建

仅限 R1 非商业研究。PCR02 原工作区的 Provider 路由仍为 WORKSPACE_UNBOUND，跨仓结果 NEEDS_REVIEW。以下记录隔离构建，不代表原工作区直接构建、整机运行或产品发布验收。未部署或启动应用。

## 输入条件

- 用 [R1-COMPACT](R1-COMPACT.md) 的 ARM NEON Release 参数重新构建并安装到独立 SDK 目录。开启 VIEW、I16、DISJOINT、K1_GAP、K2_GAP、FAST_REPEAT、REPEAT_REPAIR、COMPETITOR、WU_GUARD、BODY_F32、NEON、ONLINE_HEAD、FAST_BOUND 和 COMPACT。REPEAT_SIX、WU_PAIR、TRACE、AUDIT 和 PEAK_TRACE 关闭。
- 按 [业务构建步骤](R1-SOURCE-BUILD.md) 使用新建临时目录，副本名改为 source35。外层 HEAD 为 90cfa77a4b8f34c0999b7f06529b3c5fd666585d，实际复制工作区文件，含既有改动。第一次 rsync 额外加入下列排除及输入。复制完成后确认副本中没有 aiawaken 目录、QIVW 头、MSP 头、libmsc 或 jet。仅带提示音及一个非敏感占位文件 resource/independent-fixture.txt，供安装规则复制非 msc 资源。未带入真实产品配置。

```sh
--exclude='aiawaken/' --exclude='libmsc*' --exclude='qivw.h' --exclude='msp_*.h' --exclude='*.jet'
bin/prog_{cli,cmd_server,daemon,ota} resource/msc/res/audio
```

- 仅副本使用 sync_public_headers.sh 同步 api_wifi.h，四组头检查通过。原公共头和模块头仍分别为 c68f51c3… 和 837e6ce1…，原工作区的头漂移尚未修复。副本没有 Git 元数据，Makefile 取版本时报告非 Git 仓库，版本字段可能为空或 unknown。
- 原构建入口 make -j4 NC=1 DEBUG=0 加指定 ALKAID_PATH 和 PCR02_KWS_SDK，目标 all 返回 0。11 个内部静态库在副本构建。task、iot、bridge、navigation 仍依赖已有 ARM 预编译库，另外使用 SigmaStar SDK 与第三方库。四份内部预编译库复制前后 SHA-256 一致。

## 验证实际接入的代码

在 source35 根目录执行，KWS 为本仓，SDK 为本次安装前缀，SOURCE 指向 SourceCode，CROSS 是工具链绝对前缀。沿用 [剥离与依赖检查](R1-STAGE.md) 的隔离安装方式和新建目录条件。禁止使用顶层 install。链接图含私有路径，不提交或归档。

```sh
for module in pcr02 app_product_test app_tool
do
  rtk proxy make -f build/build.mk -f "$KWS/integration/pcr02/r1_link_map.mk" MODULE_NAME="$module" MODULE_PATH="$module" APP_MODULE=1 BUILD_TOP="$PWD" ALKAID_PROJ="$SOURCE/project" ALKAID_PROJ_CONFIG="$SOURCE/project/configs/current.configs" OUT_PATH="$PWD/out" OUT_LIB_PATH="$PWD/libs" IMAGE_PATH="$PWD/stage-r1" PCR02_KWS_SDK="$SDK" NC=1 DEBUG=0 gen_exe
done
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_map_audit.py" --source "$PWD" --sdk "$SDK" --prefix "$CROSS"
```

- 检查 499 个 user.arm.d 依赖文件。AI 唤醒与 APP 诊断对象均指向本次 SDK 的 pcr02_wake.h，未发现已知厂商头依赖。
- libpcr02_wake.a 为 eb2dfc7769f09777164167965065eba3fa7514224af95451ec8ef29fe12de024，libkws_pipeline.a 为 18a22850328d2667c222b9e670e37261f3ad96931b88057d1df4340c01d11e98。
- 带 GNU ld 链接图重新链接，三个程序分别与原始构建的 ELF 逐字节一致。按归档绝对路径和对象名检查 9 个 .text 区间，每个区间验证一个关键函数地址和大小。每份程序直接比较 16268 字节，跳过 756 个重定位字节。仅允许 ARM REL32、THM_CALL、THM_JUMP24，其他类型拒绝。该检查不验证被跳过字节指向的最终目标。另经项目 pcr02_check_wakeup_link 和 pcr02_link_audit.py 核对符号、厂商标记及只读段内模型和前端唯一性。

| 程序 | Build ID | 未剥离 SHA-256 | 剥离后 SHA-256 |
|---|---|---|---|
| prog_pcr02 | 632c8b2bf0f484210412be256f4bfdba2d073167 | 410ecfa249df53b9d2271722fa0209f201f417bfe62f4c9c97a064256c25ebcd | db008b85817577ef1439c3ed557d639cca0184812d6cf415f008aafda9dede33 |
| prog_product_test | c46ab7365fd60465fca8eb4146cffa3691567366 | 55981c3c848776ac197d12169919d741613545ace8cbe672e2c07d73c8db9a7f | 1fea054c2f0083931165b8740f9e745ebeef136322c83438c882b0427f310e06 |
| prog_tool | 3ebd23b84caa9ec36ea05a98f6b63848d8ea998a | 48af30a39405149577062010fc2c3831b46246bb3823d52d17e144a67667eb4b | 61f69ff74ceb5be7620cd669a203cd34139ae480afbd810e11d89eeb23ede840 |

隔离安装仍使用 r1_stage.mk 补齐依赖。在安装副本清除两份已知库的旧搜索路径。离线校验 128 个应用库和 8 个系统库，清单摘要 5ca1e39442b9f5b32009a0f65eb2b9fade7a0a779cd3ff0118f4ed5f720ffe72，无非空 RPATH 或 RUNPATH。三个主程序与独立 strip 结果逐字节一致。Python 定向回归 67 项通过。

以上证据只覆盖指定 SDK 和本次工作区副本。没有验证实际加载、运行时动态打开的资源、共享音频链路或实机效果。构建后的应用没有进入已有 image 或 OTA。
