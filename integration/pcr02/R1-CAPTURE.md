# PCR02 双订阅主机压力实验

非商业研究，PCR02 跨仓结论 NEEDS_REVIEW。沿用 R1-NATIVE-HOST.md 的隔离源码与配置。新增编译 modules/ai/ai_audio_capture.cpp，SHA-256 为 7ce03934a15c12337f70c8f6659b4b8ad98e1cc308a016e074ddfacf7ac69cd1。主机专用 host_stubs/sensor_info.pb.h 为空，该文件只被包含，未调用相关消息接口。

## 链路

隔离业务源码 ai_websocket_api.cpp 注册唤醒与提示音结束回调，通过 AiAudioCapture 单独注册 onAudioCaptured。检查该构建的应用符号与注册代码，未找到对 set_audio_forward_callback 的业务调用。本测试用它观察 KWS 工作线程已经处理的 PCM。实际上传还有 canSendAudio 等状态条件，本实验在采集回调注入慢消费者，未连接 WebSocket 或模拟完整状态机。

ShmSubscriber 共享 PCM 池的 eventfd，MediaPollerThread::pickWorkerForFd_ 将同一 fd 的多个处理函数交给同一线程。AiAudioCapture 在该线程同步调用回调，延迟可阻碍两个订阅者继续取帧。addFd 异步注册，测试按目标节拍持续发布，避免以首帧回调作为继续发帧的条件。

## 复现

```sh
rtk cmake --build "$NATIVE" --target pcr02_native_host pcr02_replay -j2
rtk python3 -B tools/codex_assets/pcr02_native_host.py --root build --native "$NATIVE/pcr02_native_host" --replay "$NATIVE/pcr02_replay" --capture
```

取 Qwen 开发集前两条合成语音，按 40 ms 每帧，前置静音 1 帧，词间静音 45 帧，末尾静音 12 帧、唯一探针与排空帧各 1 帧。共 158 帧，202240 字节。直接解码目标为“小窝小窝”后接“你好小窝”。阻塞组从首次消费等到计划第 1120 ms 放行，溢出组为 1440 ms，未测调度偏差。异步组最多缓存 32 帧，满时拒收新帧。40960 字节仅指队列 PCM 上限，另有在途帧、容器、线程和测试记录开销。

## 结果与边界

首轮 Release 同步阻塞时帧池强制回收 25 次，上传收到 133 帧，KWS 收到 134 帧，仅第二词命中。初次观测中最后的排空帧在工作线程停止前未单独等待，因此复测增加了末帧确认。正常与异步组两路内容逐字节一致，异步峰值 27 帧。延长阻塞后队列满，上传拒收 3 帧，KWS 仍完整。

增加末帧确认后，Release 和 ASan/UBSan 各复测一次，结果一致。同步阻塞组两路均收到 133 帧，强制回收 25 次，只有“你好小窝”命中。其他三组 KWS 均收到 158 帧，事件顺序与所在块均与直接解码一致，上传侧依次收到 158、158、155 帧。各组发布申请失败均为零。两次实验不能确定首轮差一帧的具体原因。

该队列只用于隔离实验。若用于业务还需验证退出会话时丢弃积压、切换后不串音、过载处理、负载和内存预算。未测现场阻塞概率、真人召回、长时自然噪声误触发或 QIVW 对照，未更改在用业务。
