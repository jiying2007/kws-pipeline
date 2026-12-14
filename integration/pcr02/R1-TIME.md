# PCR02 延迟提交与采集时间边界

非商业研究，跨仓 NEEDS_REVIEW。沿用 R1-BOUNDARY.md 主机业务副本和同一对合成唤醒词。没有接入设备或修改在用业务。

## 时钟来源

- modules/hdi/src/hdi_hw/hdi_sys.c 初始化时以 CLOCK_MONOTONIC 微秒调用 MI_SYS_SyncPts。ssplat_ai.c 取 stAiChnFrame.u64Pts，hdi_ai.c 保留包 PTS 至 PCM 回调，api_audio.c 将 u64PtsUs 整除 1000。
- modules/sensor/audio/audio_frame_hub.cpp 把该毫秒值写入 AudioFrameMeta.timestamp_ms。pts_us 用 absl::Now 取发布时的 Unix 微秒，不适合与单调时钟比较。未在设备上确认驱动 PTS 指向首样本还是末样本，也未测初始化后漂移、休眠变化和前处理时延。
- 主机 protoc 3.6.1 无法解析同文件其他消息中的 proto3 optional。CMake 仅从 modules/proto/sensor_info.proto 提取 AudioFrameMeta 原始定义，用同一包名和 LITE_RUNTIME 编译，替代早期空占位头。源 proto SHA256 为 f108f02f80a69518ba2c310b7babe32224a69773b85e16a7e22014fe6e15bf2b。

## 复测

按 R1-NATIVE-HOST.md 设置 NATIVE，分别使用 Release 和 ASan/UBSan。

```sh
rtk cmake --build "$NATIVE" --target pcr02_native_host -j2
rtk ctest --test-dir "$NATIVE" -R pcr02_native_contract --output-on-failure
rtk python3 -B tools/codex_assets/pcr02_native_host.py --root build --native "$NATIVE/pcr02_native_host" --replay "$NATIVE/pcr02_replay" --boundary
rtk python3 -B tools/codex_assets/pcr02_native_host.py --root build --native "$NATIVE/pcr02_native_host" --replay "$NATIVE/pcr02_replay" --timed
```

使用实际序列化消息和模拟时间。第 i 帧的一基采集起点设为 1000+(i-1)×40 ms，模拟可见时间为 1000+i×40 ms。恢复时刻分别为 1565、5645 ms，第 15、117 帧的采集时间分别为 1560、5640 ms。两帧均在恢复后提交。候选只向上传队列交付序号超过恢复基线且满足 cut_ms < timestamp_ms <= now_ms 的帧。两次因整帧过滤各舍弃恢复后的 35 ms，未测对云端识别的影响。

| 主机候选 | 恢复前已提交帧混入 | 跨界帧混入 | 上传交付帧 | KWS 收帧 |
|---|---:|---:|---:|---:|
| 仅序号 | 0 | 2 | 152 | 158 |
| 序号与采集时间 | 0 | 0 | 150 | 158 |

两种构建均逐字节核对新会话切片，原始采集回调均混入 4 帧恢复前已提交音频。KWS 命中顺序为小窝小窝、你好小窝，零基块 40 和 134，与直接解码相同。自测覆盖空消息、采样率错误、零值、早于或等于恢复时间、未来值、最大整数、暂停及无效恢复。Release CTest 9/9，ASan/UBSan 定向 3/3，Python PCR02 34/34。

ARM GCC 11.1 以 C++17、-O2 -Wall -Wextra -Werror 编译调用 CaptureTime::offer 的独立探针，使用隔离副本的 modules/common/transport、modules/proto、libs/3rdparty/protobuf/include、libs/3rdparty/libabsl/include。完整 sensor_info.pb.h SHA256 为 7c4487c2d57c48d7e0ffffc31fee170b6452fd7c5b602466ce398c12a197fc8e。仅生成 EABI5 目标文件，未链接业务。若设备时钟域或 PTS 含义不符，此实验不能保证隔离效果。
