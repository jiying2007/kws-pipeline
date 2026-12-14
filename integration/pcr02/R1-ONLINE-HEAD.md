# R1 分类头逐行筛选实验

仅限非商业独立研究。以 R1-F32.md 为基线，保留模型、词表、前端、主体、解码器与完整分数观察路径。新增 PCR02_R1_ONLINE_HEAD 默认关闭，仅与 PCR02_R1_I16 一起使用。沿用 r1_i16.cmake 的输入 SHA-256 校验，在隔离构建目录生成私有分类头与其匹配的内部类型。禁止混合两种私有结构布局的目标文件。公开 SDK 使用不透明句柄。

## 原理

原筛选保存每行分数上界，取所有下界的最大值后再次遍历。候选按原始 ID 顺序遍历 2596 个非关键词行。沿用相同整数点积、误差界与向上舍入。若上界不高于当前精算最高分，则该行不能胜出，并列时较小 ID 优先。其他行使用原始 par4 双精度次序精算，更新最高分。上界非有限或下界可能溢出时仍走全量扫描。无需保留 2601 个 double 上界，也无需第二轮查表。代价是可能精算更多行，构造严格递增的分数时可能精算全部 2596 行。

## 复测

按 R1-F32.md 准备同一份 block4 SDK。D 为独立目录。主机 GCC 9.4，CMake Release。以下各构建使用独立目录，base29 关闭 ONLINE_HEAD 与 AUDIT，online29 仅开启 ONLINE_HEAD，audit29 两者均开启。

```sh
rtk cmake -S integration/pcr02 -B "$D/online29" -DCMAKE_BUILD_TYPE=Release -DPCR02_R1_SDK="$D/block4" -DPCR02_R1_VIEW=ON -DPCR02_R1_I16=ON -DPCR02_R1_DISJOINT=ON -DPCR02_R1_K1_GAP=ON -DPCR02_R1_K2_GAP=ON -DPCR02_R1_FAST_REPEAT=ON -DPCR02_R1_REPEAT_REPAIR=ON -DPCR02_R1_COMPETITOR=ON -DPCR02_R1_WU_GUARD=ON -DPCR02_R1_BODY_F32=ON -DPCR02_R1_TRACE=ON -DPCR02_R1_ONLINE_HEAD=ON
rtk cmake --build "$D/online29" -j3
rtk ctest --test-dir "$D/online29" --output-on-failure
rtk python3 -B tools/codex_assets/pcr02_r1_online.py --root build --base "$D/base29/pcr02_replay" --online "$D/online29/pcr02_replay" --audit "$D/audit29/pcr02_replay"
```

ARM 构建改用 GCC 11.1 arm-linux-gnueabihf-gcc，CMAKE_SYSTEM_NAME=Linux、CMAKE_SYSTEM_PROCESSOR=arm、CMAKE_C_FLAGS 为 -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard，另开 PCR02_R1_NEON，关闭 TRACE、AUDIT。仅交叉编译。

## 结果

每轮使用基线、候选、候选、基线的顺序两遍，每次重新启动进程。下表为四次 CLOCK_PROCESS_CPUTIME_ID 回放区间的中位数，未计审计版。首轮部分时段与编译并行，复测期间没有另行启动构建。未固定频率或系统负载。

| 主机回放 | 基线 CPU 秒 | 候选 CPU 秒 | 降幅 |
|---|---:|---:|---:|
| 第一轮 | 7.479 | 6.522 | 12.79% |
| 第二轮 | 7.335 | 6.488 | 11.55% |

两轮使用同一输入。尚未实测 ARM CPU、RSS、尾延迟或应用共存，不将主机降幅换算成设备指标。

- ARM r1d_state_bytes 返回值由 0x43310 降至 0x3e1c8，即 275216 到 254408 字节，单实例节省 20808 字节。主机为 275296 到 254488 字节。该值不含模型映射、其他业务内存和进程运行库，不能直接推算 RSS。
- 构建的主机基线 SHA-256 为 9ef36f8b10c69f79f6563ac8eb9322c55497b80a543564dec312f339ca2c28f3，与既有 F32 一致。候选为 9fcb9d1099efb55300a9d3b9f285824fc7fb2000d0c6c09557b950d6cf3ef646，ARM 候选为 6cc9eb1a3468c971b7918ab141e2ed6c377b804490ed53109c3af4ca33946721。
- 分类头独立测试与全行精算比较 131 组，包括同分、逐行上升、128 组确定性输入和极小值，另测非有限输入。基线 CTest 6/6，候选、审计和 ASan/UBSan 审计各 7/7，Python PCR02 单测 50/50。
- 主机按既有 130 条开发样本次序连续回放，3412692 个样本，约 213.29 秒。检查 7109 帧，候选对非关键词每帧平均精算 7.36 行，最多 21 行，无数值回退。审计构建逐帧与稠密分类头比对五个精确行、最强其他类 ID 与分数以及总胜者。所有回放的 62 个事件、首末峰与模型身份一致，事件 SHA-256 为 8f9eee364d571d71b3dbf3334658938d48fcdc074c55cb31525cf333fd3c8174。此为事件一致性检查，未判定声学正确率。
