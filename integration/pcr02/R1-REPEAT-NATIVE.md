# 慢速 K2 的单窗频谱 C 原型

仅限非商业研究。沿用[同音色尾段和长流对照](R1-REPEAT-TAIL.md)的 V 主机 PEAK_TRACE。原型单独构建，不链接业务、不发唤醒事件。

## 实现边界

[研究程序](r1_repeat_study.c)维护 9600 点 PCM16 环形缓冲区。窗口落在输入块内部时先送到精确采样位置，再继续处理余下部分。首窗计算 32 × 32 个去均值频带值并保存平方和。第二窗逐行计算内积和平方和，只保留首窗特征。每窗按 160 点块能量裁剪，计算 32 次 512 点 FFT，累加使用双精度。每条记录重新计数，要求首窗写满后才读取。

[对照工具](../../tools/codex_assets/pcr02_r1_repeat_native.py)先用完整录音的 V 分类轨迹确定两个采样终点。每条二进制记录含两个小端 uint32 终点及截至第二终点的单声道 PCM16LE。C 程序只接收所需样点。分差和峰位仍由主机提供。没有验证实时收到峰位时历史是否足够，尚未处理并发前缀、取消或冷却。未改变实际命中数。

## 复现

从仓库根目录开始，OUT 为已有独立空目录，SRC 指向 integration/pcr02/r1_repeat_study.c，CC_ARM 为 SigmaStar GCC 11.1.0，主机 GCC 9.4.0。TRACE 沿用上轮程序，QEMU 指向 qemu-arm-static，ROOTFS 为 ARM 用户态运行库根目录。建议在独立输出目录中运行带 -fstack-usage 的编译命令并使用绝对路径。

```sh
rtk proxy gcc -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -fstack-usage "$SRC" -lm -o "$OUT/host"
rtk proxy gcc -DREPEAT_DOUBLE -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -fstack-usage "$SRC" -lm -o "$OUT/wide"
rtk proxy gcc -g -fsanitize=undefined,address -no-pie -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -fstack-usage "$SRC" -lm -o "$OUT/san"
rtk proxy "$CC_ARM" -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -fstack-usage "$SRC" -lm -o "$OUT/arm"
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_r1_repeat_native.py" --root "$KWS/build" --trace "$TRACE" --host "$OUT/host" --extra "$OUT/wide" --extra "$OUT/san" --arm "$OUT/arm" --qemu "$QEMU" --sysroot "$ROOTFS"
```

KWS 为仓库绝对路径。最后一条可加 --dry-run 核验程序和输入覆盖。

## 615 组对照

390 次同音色原音、替换和截断测试，加上 225 次合成前缀接真人近音。复用开发录音，不能作为 615 条独立真人正例。全部版本对照 640 和 317 点分块，主机单精度另测逐点输入。各版本内部得分均不随分块改变。

| 版本 | 状态字节 | 表字节 | 与 NumPy 最大绝对误差 | 联合判定变化 |
|---|---:|---:|---:|---:|
| 主机单精度 | 27408 | 3648 | 1.265 × 10⁻⁶ 以下 | 0 |
| 主机双精度 | 35600 | 7296 | 4 × 10⁻¹⁵ 以下 | 0 |
| 主机 ASan 和 UBSan | 27408 | 3648 | 1.265 × 10⁻⁶ 以下 | 0 |
| ARM QEMU max 单精度 | 27408 | 3648 | 1.265 × 10⁻⁶ 以下 | 0 |

两次执行的单精度输出一致。程序拒绝分块差异、主机与 ARM 分数摘要差异、联合判定变化及原型标准错误输出。PCR02 Python 回归 448 项，444 通过、4 跳过。覆盖环形回绕、整型极值、连续记录复位、破损输入、静音和判据漂移。

- 输入记录 SHA256 为 64685c2d034ea8b6d2d46758854e9c7ecad3e29623f391dc4c6ea90b443ca6ef。
- 主机单精度、检查版和 ARM 的分数按小端双精度拼接，SHA256 为 8421b4f1ad71b9bd8a81c798309ea14f7133a617042afa4ee3c5aa75de86c3fd。
- ARM 程序 SHA256 为 8ee7e21453d6bc75a3f432a7692381869eb49b4cd02cda447e73c221617fd290。

## 资源范围

单精度状态含 19200 字节环形缓冲、4096 字节特征、4096 字节 FFT 工作区与 16 字节计数和平方和。另有 3648 字节共享表。ARM ELF 的 text、data、bss 分别为 3738、336、31064 字节。编译器给出 main 静态栈 1592 字节，含独立读入块，未计入运行库调用栈。不能将 bss 当作实测 RSS。

主机 640 点分块两次测得单精度每条记录 CPU 中位数均为 720 微秒，P99 分别为 746 和 790 微秒。按块使用 clock 计时并求和，含部分计时开销和两窗处理，排除标准输入读取、峰位生成与推理。设备拒绝连接，未测量实板性能。
