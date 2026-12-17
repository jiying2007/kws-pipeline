# PCR02 单进程 IPU 研究版

2026-12-14 在授权测试机上替换 /customer/bin/prog_pcr02。此版本没有 KWS 子进程。原有 [旁路回放包](DELIVERY.md) 的独立进程约束继续适用于其 SDK。单进程路径单独编译 shared_kws.c，不调用旁路 SDK 的 open 或 run。

## 运行方式

视觉模块初始化设备并成功创建通道后，已有唤醒线程 kws-native 创建另一个 IPU 通道。每帧使用业务接收时间做过期判定。输入 16 kHz 单声道 S16LE，每 40 ms 640 个样点。两个特征帧组成一次推理，不跳过安静帧。检测结果在业务原有 generation 检查后进入原回调，关键词 1 和 2 分别对应 slot 1 和 0。本文历史制品的置信度为 -1，新版回调已传递模型分数，见[置信度与在线调节](FSMN-CASCADE.md)。语音转发和 VAD 保持原路径。

启动时通道未就绪则使用 R1，约 125 个块后重试。喂入失败、尺寸不符、前后检查超过 160 ms 则丢弃 IPU 结果，关闭本模块通道并回退 R1，约 750 块后再试。该时间检查不能中断挂起的驱动调用。切换清空推理历史，跨切换边界的词可能漏检。R1 仍驻留内存。KWS 不创建或销毁全局设备，不调用 MI_SYS_Init 或 MI_SYS_Exit。链接包装器在视觉业务调用 DestroyDevice 前先释放 KWS 通道。后续若使用不同的设备销毁接口或动态链接，需要重新核对包装器覆盖。

## 构建输入与顺序

在已有 R1 静态业务库的独立构建副本内操作，参考 [原生链接步骤](../pcr02/R1-NATIVE-LINK.md)。匹配本轮 native_wakeup.inc SHA-256 为 a6082cf59352bf0195c23e062676a954e780f16c63985b1961593429ef06c7d5。使用同版 R1 SDK、IFORD project 和 GCC 11.1.0 hard-float 工具链。原业务源码仓未覆盖。

1. 在独立副本检查并应用 pcr02-shared.patch，复制 shared_kws.h 到 modules/ai/wakeup_test/chenyf。按项目 build/build.mk 的 ai 目标仅重编 wakeup_test.user.arm.o。
2. 在 KWS 仓生成参数头，编译下列两个对象。OUT 为本次单独的构建目录，INC 为 project/release/include，CROSS 为工具链前缀。

```sh
rtk proxy python3 -B tools/gen_parameter_limits.py configs/parameter-contract.json "$OUT"
rtk proxy "${CROSS}gcc" -std=c11 -O2 -Wall -Wextra -Werror -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard -isystem "$INC" -isystem "$INC/ipu/iford" -Isrc -Iinclude -I"$OUT" -ffunction-sections -fdata-sections -c integration/iford/shared_kws.c -o "$OUT/shared_kws.o"
rtk proxy "${CROSS}gcc" -std=c11 -O2 -Wall -Wextra -Werror -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard -Isrc -Iinclude -I"$OUT" -ffunction-sections -fdata-sections -c src/frontend.c -o "$OUT/frontend.o"
```

3. 在副本内用交叉 ar r 更新 libs/arm/libs/glibc/11.1.0/static/libai.a 中的 wakeup_test.user.arm.o，加入 shared_kws.o、frontend.o。按原生链接步骤在 r1_link_map.mk 后追加 -f 指向本目录 shared.mk，仅构建 pcr02 的 gen_exe。核对 map 中两个 __wrap 符号和 shared_kws_feed，strip 到新文件。
4. ARM 测试 tests/iford_shared_arm.c 使用模拟张量，按上述头文件和编译参数与 src/frontend.c 静态链接，追加 -lm -lpthread 后用 qemu-arm-static -cpu max 执行。验证启动顺序、过期拒绝、两个词号、关闭与设备销毁顺序。真实设备验证另计。

## 安装身份与回滚

- /customer/bin/prog_pcr02 SHA-256 为 9818fb9f8747b413b460ac73bbbe89d1ada89b8db34c2f289b0e227f77bb1ecf，Build ID 为 90e73a18330141479cfa3b7d7df68457feaee3c0。
- /customer/kws-ipu-1214/compact.img SHA-256 为 108f624c0d7ae9ab94eca2296aaeef1c17814f6f381f5b2775fce4de0d600d95。
- /customer/kws-ipu-1214/rollback-r1 为原程序硬链接，SHA-256 为 b09e0dbe6da2d4185e0fa32019026446b266da89d5f39769b1423313aa9ec008。保留原 /customer/kws-r1-1214/lib 依赖。回滚时验证以上身份，在维护窗口内将备份建立新硬链接，原子替换主程序，恢复只读挂载，重启业务并核验运行中 exe。旧进程收到 TERM 后可能不自动重拉，需核对守护进程再通过原 /customer/prog_application.sh 拉起，避免重复实例。未更新镜像或 OTA。

## 实机记录

同一业务 PID 2704 持有通道 0、1。线程 2878 的启动 tick 220216 不变，uptime 2214.61 至 2274.75 秒，utime+stime 从 42 增至 229，双核总 tick 增加 12028，占整机 1.55%。只统计唤醒线程，不含其他业务线程和硬件功耗。前 2250 块全量送入，gaps/errors/stale 均为零，over40 为 1，最大 43.649 ms。两个词各有一次触发和 callback returned。没有试喊总数、独立 QIVW 对照或长时误唤醒数据，不能由此判定产品验收。
