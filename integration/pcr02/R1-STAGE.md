# PCR02 R1 剥离与离线依赖验证

仅供非商业独立研究。依赖 R1-SOURCE-BUILD.md 的临时源码副本、三份未剥离程序、SDK 与构建参数。PCR02 路由 WORKSPACE_UNBOUND，跨仓结论 NEEDS_REVIEW。没有修改原应用源码、第三方原库、既有镜像或设备。仅运行各模块 module_install，不执行顶层安装。

## 问题与实验范围

原始模块安装返回 0，日志中却有 libs/3rdparty/aispeech/lib/libaispeech.so 复制失败。多条 cp 以分号串联，早期失败没有体现在最终退出码里。三个程序未直接请求 libaispeech.so，仍按安装清单保留该库。原始目录与本机既有 rootfs/lib 联合检查还缺以下六项。

- prog_pcr02 直接需要 libagora-rtc-sdk.so、libfftw3.so.3、libportaudio.so.2、libsndfile.so.1 和 libsvm.so.3。
- 依赖链还需要 libanl.so.1。

当前旧 customer/lib 目录既有这些库，也有 libmsc.so。实验不将其加入搜索路径。r1_stage.mk 在一次性副本中使用同次编译生成的动态 AISpeech、ARM 第三方库及交叉编译器对应的 libanl。上述六项的 Build ID 分别与本地旧 customer 对应文件一致。安装前检查清单来源存在，拒绝复用已有目录。旧构建机绝对 RPATH 仍存在于 libnl-genl-3.so.200.26.0 和 libsqlite3.so.3.50.4，单独复制后仅对符合 SHA-256 的两份安装副本移除 RPATH。原库未变。复核以字节摘要为准，不能只凭 Build ID 识别处理后的库。

## 复测

KWS 指向本仓根目录，SOURCE、SDK、APP、WORK、BLOCK4、CROSS 同 R1-SOURCE-BUILD.md。先在 APP 根目录复制辅助程序及提示音。资源目录仅使用上轮定向测试夹具及提示音，未引入真实完整配置。

```sh
rtk proxy rsync -aR --safe-links bin/prog_{cli,cmd_server,daemon,ota} resource/msc/res/audio "$WORK/source19/"
```

在一次性 WORK/source19 副本执行以下命令。ANL 为运行 `rtk proxy "${CROSS}gcc" -print-file-name=libanl.so.1` 得到的绝对路径。先安装 pcr02，再安装另外两个模块。两个输出目录均从不存在的状态开始。

```sh
rtk proxy make -f build/build.mk -f "$KWS/integration/pcr02/r1_stage.mk" MODULE_NAME=pcr02 MODULE_PATH=pcr02 APP_MODULE=1 BUILD_TOP="$PWD" ALKAID_PROJ="$SOURCE/project" ALKAID_PROJ_CONFIG="$SOURCE/project/configs/current.configs" OUT_PATH="$PWD/out" OUT_LIB_PATH="$PWD/libs" IMAGE_PATH="$PWD/stage-r1" PCR02_KWS_SDK="$SDK" NC=1 DEBUG=0 R1_ANL="$ANL" module_install
for module in app_product_test app_tool
do
  rtk proxy make -f build/build.mk MODULE_NAME="$module" MODULE_PATH="$module" APP_MODULE=1 BUILD_TOP="$PWD" ALKAID_PROJ="$SOURCE/project" ALKAID_PROJ_CONFIG="$SOURCE/project/configs/current.configs" OUT_PATH="$PWD/out" OUT_LIB_PATH="$PWD/libs" IMAGE_PATH="$PWD/stage-r1" PCR02_KWS_SDK="$SDK" NC=1 DEBUG=0 module_install
done
rtk proxy cp -a stage-r1 stage-r1-clean
rtk cmake -DSTAGE="$PWD/stage-r1-clean" -P "$KWS/integration/pcr02/r1_stage_paths.cmake"
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_stage_audit.py" --weights "$BLOCK4/weights" --prefix "$CROSS" --bin "$PWD/out/arm/app" --system-lib "$SOURCE/project/image/output/rootfs/lib" --stage "$PWD/stage-r1-clean"
```

## 验证结果

三份安装程序与从原始输入独立运行 strip -s 生成的文件逐字节相同。模型和前端各一份，在只读加载段内对齐。按应用 lib、指定 rootfs/lib 顺序递归核对 DT_NEEDED，检查 ARM 解释器、已知唤醒标记及版本化全局未定义符号在各自依赖集合中是否存在对应导出。清理后无非空 RPATH/RUNPATH。合计 128 个应用库和 8 个系统库，库清单摘要 5ab1c5cce8b865a89a5a781e12192f8a16eff6f2999fbbad629f6248577a8c5b。

| 程序 | 依赖文件 | 去重强引用符号 | 剥离后 SHA-256 |
|---|---:|---:|---|
| prog_pcr02 | 135 | 2591 | 947b33b954e88f6b0f54375fb773e600b4bf15b5815b25f0eb2995b727567d23 |
| prog_product_test | 37 | 1761 | cfb1b3f810b069922e67735a9d0d9bb8202415953e81f1b1a45732921ec6cb4c |
| prog_tool | 37 | 1653 | 3da6071a5a5e472e6089371935f9ca2b62fc6265cbc2b1cffed925673f455c49 |

原安装目录因缺少 libagora-rtc-sdk.so 被拒绝，未清理目录因非空搜索路径被拒绝，重复安装因目录已存在被拒绝。Python 32 项测试通过。离线检查没有执行目标代码，不模拟动态加载器的实际查找顺序、符号绑定、运行时 dlopen 或设备文件布局。辅助程序仅参与文件标记扫描。安装副本保留测试输入，不能作为产品包。
