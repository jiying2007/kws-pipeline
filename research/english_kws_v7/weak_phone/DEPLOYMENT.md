# Weak phone C11 集成与部署

这个目录提供独立的 C11 静态库、参数包读取器、流式声学计算、phone-run 事件解码和文件回放工具。接口身份为 `KWSPH001` / `weak-phone-greedy-run-peak-v1`，不兼容旧四输出模型包。工程构建成功与关键词声学资格、实际板端验收分别记录；本目录不包含模型权重或音频数据。

## 1. 独立构建、安装与链接

从仓库根目录构建：

```sh
cmake -S research/english_kws_v7/weak_phone -B build-weak-phone \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-weak-phone --parallel 2
cmake --install build-weak-phone --prefix /absolute/sdk-prefix
```

构建目标是 `EnglishKwsWeakPhone` 静态库和 `v7_weak_phone_replay` 可执行文件。通常产物名为 `libenglish_kws_weak_phone.a` 和 `v7_weak_phone_replay`。仅嵌入库时设置 `-DKWS_WEAK_PHONE_BUILD_REPLAY=OFF`。配置和构建不自动读取参数包、不运行音频或模型实验。

需要 CMake ≥3.16、C11 编译器及 C 数学库。GNU/Clang 目标固定使用 `-Wall -Wextra -Werror -pedantic -ffp-contract=off -fno-fast-math`；C11 禁用编译器语言扩展。不要再用其他目标选项启用 fast-math、重新结合浮点累加或收缩乘加。更换编译器、优化选项或目标 ABI 后，构建身份与数值验证重新登记。

安装包含头文件、静态库、可选回放工具、部署文档，以及 `EnglishKwsWeakPhoneConfig.cmake` 和导出目标。外部 CMake 工程：

```cmake
find_package(EnglishKwsWeakPhone 1 CONFIG REQUIRED)
target_link_libraries(your_application PRIVATE EnglishKwsWeakPhone::runtime)
```

配置外部工程时将安装前缀加入 `CMAKE_PREFIX_PATH`。也可直接 `add_subdirectory()` 本目录后链接同一目标。Unix 上数学库 `m` 随导出目标传递；其他运行环境须提供相容的 `sin`、`cos`、`log1pf` 和基础 C 库。

没有 CMake 时可用同等普通编译命令检查 C11 源码：

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic \
  -ffp-contract=off -fno-fast-math \
  -c research/english_kws_v7/weak_phone/v7_weak_phone.c -o weak_phone.o
ar rcs libenglish_kws_weak_phone.a weak_phone.o
cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic \
  -ffp-contract=off -fno-fast-math \
  research/english_kws_v7/weak_phone/v7_weak_phone_replay.c \
  libenglish_kws_weak_phone.a -lm -o v7_weak_phone_replay
```

## 2. 参数包与可信绑定

文件大小固定为 **225640 字节**，由160字节头和56370个little-endian float32组成。头布局为 `<8s15I32s32s28x`：

| 字段 | 固定含义 |
|---|---|
| magic / version / header bytes | `KWSPH001` / 1 / 160 |
| candidate ID | 1（VOSEN）或2（MERO），必须与调用者选择的监听候选相同 |
| classes / blank | 26 / 0 |
| parameter floats / payload floats | 46010 / 56370 |
| sample rate / FFT / Hann window / hop | 16000 / 512 / 400 / 160 |
| Mel / hidden / blocks / left memory | 40 / 96 / 4 / 4 |
| 两个32字节摘要 | 精确词表文件SHA-256、训练协议文件SHA-256 |
| 28字节保留位 | 全零 |

Payload顺序见 `format.py` 的 `STATE_LAYOUT`：输入层；四个linear+depthwise memory层；26输出层；Mel257×40；TRAIN归一化mean40、scale40。读取器逐字段核对、拒绝旧magic、非有限数值、不合法Mel与非正scale，并核对预期candidate和两个摘要。由于decoder使用固定phone IDs，词表摘要还必须等于头文件中编译固定的 `EN_WP_VOCAB_SHA256`。

**调用者还须从可信部署清单验证整个参数包的SHA-256。** 头中的两个摘要绑定词表和协议，不是对payload的自动完整性验证；不要从待验证包中读取两个摘要后直接当作“预期值”传回。需要绑定的实际身份包括模型文件、候选、词表、训练协议、运行库/可执行文件、编译参数和解码合同。Loader本身不执行外部签名或完整文件SHA计算。

调用顺序：

```c
static en_wp_model model;   /* 静态区或调用者分配的持久存储 */
static en_wp_stream stream;

/* pack_sha256已经由部署入口与可信清单比较。
 * expected_vocab/protocol是清单中的32字节摘要，而非临时接受包内值。 */
int status = en_wp_model_load(&model, pack_bytes, pack_length, candidate_id,
                              expected_vocab, expected_protocol);
if (status != EN_WP_OK) {
    /* 启动失败：不调用stream_init，不继续使用这次加载结果。 */
    return status;
}
status = en_wp_stream_init(&stream, &model);
if (status != EN_WP_OK) return status;
```

参数已复制进入 `en_wp_model`，加载成功后可释放原pack字节缓冲。Stream持有model指针，model必须在stream整个生命周期内有效且不修改；不能在活跃stream下原位换权重。每个并发音频流使用独立stream。两个独立候选分别绑定各自模型包和stream，不仅更换同一包的candidate参数。

## 3. PCM与回调

`en_wp_feed()` 接收 **16kHz、单声道、signed int16 PCM样本数组**，每次1至16000个连续样本。API中的int16为主机数值；文件CLI读取little-endian PCM16。输入不包含WAV头。采样率不符须真正重采样，不能只改元数据。函数不做AGC、DC移除、预加重、尾部补零或隐式断流填充。

```c
int status = en_wp_feed(&stream, pcm, sample_count, first_sample,
                         on_frame, application_context);
```

`first_sample`必须等于stream期待的下一个样本索引，不能通过重发或跳号隐藏丢样。任意合法分块都按同一512输入/160 hop产生帧。回调签名在 `v7_weak_phone.h`，每帧提供26个原始logits、frame index、信息可用sample clock和事件结果。指针只在回调期间有效；需要异步处理时复制所需值，不重入同一stream。每次feed都检查返回码；数值错误不能作为无事件的成功处理。

### 信息时钟

初始化后使用当前采集epoch内的相对样本索引，从0开始。首帧在累计512个样本后可用，此后每160样本一帧：

`available_after_sample = segment_origin + 512 + 160 * frame_index`

这是exclusive的累计可用样本位置，例如索引0至511输入完成时返回512；在16kHz下是32ms的首帧信息可用点，后续hop为10ms。它不是声学词尾，也不直接是最终检测延迟。应用应保存采集epoch到真实硬件单调时钟的映射，不能将主机回调到达时间代替采样时钟。

### 断流与reset

真实缺样调用 `en_wp_stream_discontinuity(stream, new_segment_origin)`。新起点必须严格大于此前stream的下一个样本索引；接口还要求本epoch已有完整帧。它清空pending PCM、四层memory、phone历史、重复缓存、cooldown与诊断计数，新的segment内frame index从0开始。随后feed的first_sample从new_segment_origin开始，首个新帧的可用钟是该值+512。

如果丢样发生在首次完整帧之前，或者开始新的采集epoch，使用 `en_wp_stream_reset()` 并从0开始新的epoch，同时在应用层记录中断和时钟映射。不要为满足旧clock补静音。跨segment累计事件由应用自己维护；这个接口的reset/discontinuity会清自己的事件计数。

## 4. 固定事件语义

26类全量argmax参与严格CTC collapse，平手取最小ID。Blank不emit但重置相邻重复缓存。低margin非blank仍进入phone序列，不能删除它来跨过插入音。每个连续nonblank run记录峰值 `double(top1)-double(top2)`；top2也包含blank竞争。

完整候选suffix的每个run峰值必须 **≥1.0**，inclusive跨度 `trigger_frame-first_phone_frame+1` 必须 **≤160帧**。末phone首次margin不足，可以在同一run后续帧达到门槛。满足条件后该末run的一次匹配机会即被消费，包括被16000样本cooldown抑制的情况；不能等cooldown结束再从同一长run补发。历史过期保留argmax重复缓存，断流全清。该门槛是此研究候选的固定事件定义，不是已验证的实际FAR工作点。

原始CTC argmax重建与通过run-peak门的事件分别报告，不能将confidence筛选结果当原始音素解码。具体规则及边界见 `C11-CONTRACT.md` 和native构造测试。

## 5. 实测结构RAM布局

以下为2026-12-09以GCC 14.2.0、x86_64 Linux、8字节pointer、4字节float、8字节double编译的 `sizeof`/`offsetof` 探针结果。探针没有加载模型、音频或运行前向。ARM ABI必须以目标编译器重新量取，不直接套用主机sizeof。

| 对象 | 实测字节 | 内容/边界 |
|---|---:|---|
| `en_wp_model` | **225552** | 72元数据 + 184040参数 + 41120 Mel + 160 mean + 160 scale |
| `en_wp_stream` | **16848** | 下表列出的固定前端、memory与decoder状态 |
| `en_wp_decoder` | **360** | 已包含在stream内，不重复相加 |
| `en_wp_run` | **40** | decoder中的每个run；最多7个 |
| `en_wp_frame_result` | **120** | 单帧事件结果；回调临时对象 |
| 一个model+一个stream | **242400** | 约236.72KiB固定对象存储 |
| 两个model+两个stream | **484800** | 约473.44KiB固定对象存储 |
| 完整pack临时输入缓冲 | **225640** | 加载期间若整份放RAM，须另计；复制成功后可释放 |

Model的params/Mel/mean/scale偏移分别为72、184112、225232、225392；其alignment为4。Stream的alignment为8，主机布局：

| Stream成员 | 偏移 | 字节 |
|---|---:|---:|
| magic、model指针、sample/frame计数、buffered及padding | 0 | 40 |
| pending PCM | 40 | 1024 |
| 4×5×96 memory | 1064 | 7680 |
| FFT real / imaginary | 8744 / 10792 | 2048 / 2048 |
| twiddle cos / sin | 12840 / 13864 | 1024 / 1024 |
| Hann400 | 14888 | 1600 |
| decoder | 16488 | 360 |

这些数值**不包括调用栈、libm/标准库、文件工具缓冲、音频驱动/AFE、操作系统或其他业务**，不能当作进程峰值RSS或SSC305资源测量。核心库无动态分配与文件I/O，调用者可用static、持久arena或其他明确寿命的存储。避免将225552字节model对象放在小线程栈上。可用 `en_wp_model_bytes()`、`en_wp_stream_bytes()` 或目标sizeof探针记录本地ABI，再结合实际线程栈/峰值RSS测量。

## 6. 文件回放工具

```text
v7_weak_phone_replay PACK PCM16 CANDIDATE_ID VOCAB_SHA PROTOCOL_SHA LOGITS_F32 REPORT_JSON
```

摘要参数为64字符小写十六进制，candidate为1或2。该CLI接受832至256000样本的完整PCM16文件，按原长处理，输出路径必须不存在。它写26列little-endian float32 logits以及JSON中的frames、pcm_samples、argmax_sequence、events和cooldown_suppressed_count。失败不自动重试、不删除既有产物。核心库可处理更长的连续流；CLI的长度上限是当前整段研究回放合同。

运行真实权重和数据需满足其已登记协议；仅编译CLI不构成模型执行。新编译的binary不能未经重新绑定就替换已经冻结的研究runner。

## 7. ARM与实际设备状态

仓库现有 `.github/workflows/ci.yml` 的 `armv7-cross` 提供ARM GNU交叉编译器、sysroot与QEMU。这个构建环境可以复用来编译本目录，不需要模型或音频输入。例如：

```sh
cmake -S research/english_kws_v7/weak_phone -B build-weak-phone-arm \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=armv7 \
  -DCMAKE_C_COMPILER=arm-linux-gnueabihf-gcc \
  -DCMAKE_C_FLAGS="-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard"
cmake --build build-weak-phone-arm --parallel 2
cmake --install build-weak-phone-arm --prefix /absolute/arm-sdk-prefix
```

这些ARM flags对应现有通用CI环境，不代表已经匹配某一产品BSP。产品集成须核对实际compiler/sysroot、libc/libm、指令集、浮点ABI、设备AFE输出格式和采样时钟。QEMU或交叉编译成功也不提供实板CPU、RSS、帧截止时间、掉样、长期运行和声学性能。

本地交付检查环境有GCC/ar，未发现CMake或ARM交叉编译器，没有下载工具链。已完成普通主机编译和sizeof探针；CMake configure/build/install及ARM结果以实际CI返回为准。此前的纯decoder/pack构造测试与固定非随机参数、程序非语音PCM算术对照提供实现证据；真实训练权重的数值对齐、开发读出与独立资格由各自执行记录负责。实际SSC305加载、最终AFE、硬件时钟、资源及长稳验证仍需真实设备证据，不能由本SDK说明代替。
