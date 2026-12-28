# F20 中文双唤醒阶段候选

**V477** 是已在 F20 隔离 GROS 回放验证的对照，启用 200 ms 静音重启和 1212 紧凑 CTC 与 R1 投影的双路确认。**V479** 保留双路确认，静音重启使用 360 ms 暖启动，已有主机和 AArch64 语音复核证据，等待 F20 实机配对。

| 同 PCM 开发回放 | V477 关闭双路 | V477 开启双路 | 锁定 QIVW 1600 |
|---|---:|---:|---:|
| 零间隔 · 你好小窝 | 5/9 | 6/9 | 5/9 |
| 零间隔 · 小窝小窝 | 10/16 | 11/16 | 7/16 |
| 300 ms · 你好小窝 | 9/9 | 9/9 | 9/9 |
| 300 ms · 小窝小窝 | 16/16 | 14/16 | 16/16 |

计数采用严格正确单次。V477 在目标零间隔流首个 K2 提前 160 ms，后五个回调保持一致。300 ms 组的两个失分来自已有辅助事件跨过下一句边界，复测两档均可复现。V479 把这处辅助证据的就绪点从 112,320 提前到 110,400，仍需实机检查多处理 8 个包后的交付余量。66 组 ARM 仿真结果只用于声学候选复核。

V480 对 131 个自然重启窗口和六条合成近音做了辅助提议筛查。自然窗口均无候选。新旧相位在相同两条合成近音上产生候选。局部末音加强规则在开发迁移组损失 2 条 K1，已舍弃。V481 的整词对齐探索处于暂停时的未验证状态。

逐阶段摘要、已知反例、板端回调样点、资源测量和原始审计 SHA-256 见 [evidence.json](evidence.json)。尚无足量独立封存自然误唤醒数据，也尚无 V479 真实采音链路证据。

## 权重与运行包

- [1212 CTC 定点模型、原始 checkpoint 和训练身份](../../models/registry/zh-cn/xiaowo-ctc-1212-78c5ae42/)随本分支留存。C 端只把其 K2 提议用于双路确认。
- [原生 R1 的权重使用范围](../../models/registry/zh-cn/xiaowo-fsmn-r1-20261107/rights/NOTICE.md)继续适用。[manifest.json](manifest.json)锁定 F20 ADLA、前端、Zipformer、观测器和两个隔离发布程序的字节身份。
- 应用对象和设备模型通过授权本地运行包提供。测试时使用 F20 已装运行库与隔离 GROS 通道，保持生产 Sensor 独立运行。

~~~sh
python3 -B -m tools.codex_assets.f20_stage_delivery --verify
python3 -B -m tools.codex_assets.f20_stage_delivery --bundle /path/to/f20-stage-delivery-479
python3 -B -m tools.codex_assets.f20_stage_delivery --variant v479 --materialize /tmp/f20-stage-sdk-v479
~~~

## 重建候选 SDK

选项文件固定此前的声学与复核分支。FSMN_SDK_SOURCE 指向已有的借用权重 SDK materialize 输出。R1_ADLA_MODEL_SHA256 取运行包记录的 resource/wakeup/xiaowo_kws.adla SHA-256。

~~~sh
cmake -G Ninja \
  -S /tmp/f20-stage-sdk-v479/integration/amlogic -B /tmp/f20-stage-sdk-v479/build \
  -C /tmp/f20-stage-sdk-v479/integration/amlogic/stage_r1/preset.cmake \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER="$F20_CC" -DCMAKE_CXX_COMPILER="$F20_CXX" \
  -DCMAKE_BUILD_TYPE=Release -DFSMN_SDK_SOURCE="$FSMN_SDK_SOURCE" \
  -DNNSDK_INCLUDE_DIR="$NNSDK_INCLUDE_DIR" -DNNSDK_LIBRARY="$NNSDK_LIBRARY" \
  -DR1_ADLA_MODEL_SHA256="$R1_ADLA_MODEL_SHA256" \
  -DR1_SHERPA_INCLUDE_DIR="$R1_SHERPA_INCLUDE_DIR" \
  -DR1_SHERPA_LIBRARY="$R1_SHERPA_LIBRARY" -DR1_SHERPA_ORT_LIBRARY="$R1_SHERPA_ORT_LIBRARY" \
  -DR1_STAGE_ORT_INCLUDE="$R1_STAGE_ORT_INCLUDE" \
  -DR1_ADLA_RESEARCH_K2_LEXICAL_FRESH_MAX_AGE_SAMPLES=4000
cmake --build /tmp/f20-stage-sdk-v479/build --target r1_f20_stage_head r1_sherpa_gate_test
~~~

宿主链接 r1_f20_stage_head 后，由同一业务所有者串行调用 r1_v466_review_hint。publish 回调须同步设置候选的 PCM 依赖样点，在调用 r1_adla_publish_secondary 后恢复原时钟。KWS_V477_CTC 指向校验后的 1212 ONNX。设置 KWS_V477_SHADOW 时只观察双路确认。使用对应版本的 r1_sherpa_gate_test 回归静音重启和队列排空。
