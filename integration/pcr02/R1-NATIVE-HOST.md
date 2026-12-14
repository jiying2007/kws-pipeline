# PCR02 原生唤醒业务适配层主机验证

仅限非商业研究。PCR02 跨仓结论 NEEDS_REVIEW。使用 R1-SOURCE-BUILD.md 同一份隔离业务源码。原生适配文件 native_wakeup.inc 在临时副本和本机原工作区的 SHA-256 均为 846a22319ed3885ead7b6d61db823661ca7b4229e4a9b447f1a512cc37e69b0b。

## 范围

主机目标直接编译业务 wakeup_test.cpp 的 PCR02_NATIVE_KWS 分支、ShmPublisher、ShmSubscriber、FramePool、MediaPollerThread、ZmqPoller、通道名和线程命名实现，链接 R1。使用主机 Protobuf 3.6.1、libzmq.so.5 和应用副本中的 ZeroMQ 头。硬件 VAD 注册、日志和上层消费者由测试替身承担。使用空 Protobuf 元数据，未启动实际采集、云端状态机、提示音设备和厂商引擎。回调顺序检查不能证明实际提示音播放完成。

## 复测

沿用 R1-F32.md 主机 Release 配置，保留 TRACE，LEVEL 与 PAIR_GAP 关闭。另在 CMake 配置时传入 `-DPCR02_TRANSPORT_ROOT="$WORK/source19" -DPCR02_NATIVE_HOST=ON`，独立构建目录为 NATIVE。该开关默认关闭，不参与 ARM 业务编译。以下回放从 KWS 根目录运行。

```sh
rtk cmake --build "$NATIVE" -j3
rtk ctest --test-dir "$NATIVE" --output-on-failure
rtk python3 -B tools/codex_assets/pcr02_native_host.py --root build --native "$NATIVE/pcr02_native_host" --replay "$NATIVE/pcr02_replay"
rtk python3 -B tools/codex_assets/pcr02_native_host.py --root build --native "$NATIVE/pcr02_native_host" --replay "$NATIVE/pcr02_replay" --paced
```

若旧版 CTest 不支持 --test-dir，在构建目录执行 `rtk ctest --output-on-failure`。独立 Debug 构建的 C 和 C++ 均附加 -fsanitize=address,undefined -fno-sanitize-recover=all，链接附加 -no-pie，然后执行 pcr02_native_host --self-test。

## 结果

- 主机业务测试程序 SHA-256 为 fe92930edaffc146c2c39a445e06cfbd44a9eb733b5e172b2c1625043bcb0408，直接回放程序为 9ef36f8b10c69f79f6563ac8eb9322c55497b80a543564dec312f339ca2c28f3。CTest 8/8，Python 34/34，ASan 与 UBSan 自测通过。
- 默认模式每次发布后等待当前帧转发。130 条原始开发音频不补静音，逐条重置。70 条正例命中 46 条，漏检 24 条，60 条负例没有触发。两条路径的关键词、槽位和对应输入块均一致，转发 PCM 逐字节相同。R1 置信度字段为 -1，未当作概率。
- 前 20 条的 10 个正例禁用唤醒后不触发，音频完整转发。各在首末峰之间暂停，暂停中额外投递一帧，再恢复并投递剩余音频。暂停帧不被转发，10 次输出与切分后分别独立重置的对照一致，均无跨暂停事件。
- 130 条顺序拼接无补零，6825384 字节，约 213.29 秒。两条路径均返回 62 个事件，每词 31 次，顺序及对应的 640 样本块一致。事件数不是命中数。
- --paced 只对 Qwen20 连续流按 40 ms 目标节拍发布，不逐帧等待订阅或工作线程。1118720 字节，874 帧，转发内容完全一致，无强制回收，双词各 5 个事件，输入块与直接回放一致。未测每一帧的实际墙钟偏差。
- 自测验证注册失败后的再次启动、重复启停、VAD 数据长度与预热、场景设置、无效奇数字节帧、工作线程内拒绝重入启停和停机退订。禁用识别时用阻塞的转发回调占住第 1 帧，连续送入后续 17 帧并逐帧确认订阅者释放，16 帧队列满后只转发第 1 和第 18 帧。重启后再次收到一帧。该试验验证已有溢出策略会丢弃积压，不能证明实际设备无丢帧。

主机测试不覆盖设备负载、硬件 VAD、真实麦克风、网络交互、业务状态机过滤、真实双词识别率或 QIVW 效果对照。未连接设备或修改业务源码。
