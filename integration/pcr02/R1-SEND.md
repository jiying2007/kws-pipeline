# WebSocket 发送锁对双词唤醒的影响

非商业隔离研究，PCR02 跨仓结论 NEEDS_REVIEW。上一轮 [采集恢复](R1-CAPTURE-CUT.md) 采用人为阻塞的接收回调。本次检查 source53 的业务函数，发现已有异步发送队列，无需先增加第二条队列。

## 实验边界

r1_send_probe.cmake 校验四个源文件的 SHA-256，提取 onAudioCaptured、canSendAudio、管理器及客户端 sendBinary、sendText 和 flushPendingSends 到独立命名空间。实测使用原生双订阅与 KWS，测试替身提供单例状态、队列成员、服务线程、日志和网络写入。没有建立网络连接。m_wsi 和 m_context 在回放中固定。实际业务的状态转换、连接生命周期、写就绪调度和网络延迟未被验证。

ai_websocket_client.cpp 的 sendBinary 在 402 行取得发送锁，复制并入队。flushPendingSends 在 456 行取得同一把锁，467 行调用 lws_write，499 行成功后出队。写入受阻时，下一次采集回调可能停在发送锁，影响共享轮询线程。实验候选在复制好写入缓冲和协议后解锁，写完再加锁。单个消费者负责出队，其他线程只在队尾追加，写入过程中保留队首。若未来存在清队列、并发消费者或客户端销毁，需另行处理所有权。

## 复测

沿用 [采集恢复](R1-CAPTURE-CUT.md) 开启版，主机另加 -DPCR02_SEND_PROBE=ON，ARM make 另加 SEND_PROBE=1。生成的 send_functions.inc 两端 SHA-256 均为 056304219661d3a25da0a0f2adc2be96d6fe80bd842de771d9596448a0c55e20。HOST 指向 DOT16 主机直接回放。两个开关默认关闭。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$NATIVE/pcr02_native_host" --send-probe
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$ARM_ADAPTER" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib" --send-probe
```

每组 202240 字节，按 40 ms 发布，首个写入等待发布者到达指定块再恢复。以下为最后一轮，主机和 ARM 模拟一致。积压是释放阻塞前的队列长度，包含正在写入的那一项。持锁组无法读取长度。写出字节由本地替身统计。

| 组别 | 释放块（从零计） | 积压 | 强制回收 | 写出字节 | 唤醒 |
|---|---:|---:|---:|---:|---|
| locked 原函数 | 28 | 未测 | 24 | 171520 | K1 |
| unlocked 写前解锁 | 28 | 28 | 0 | 202240 | K2、K1 |
| long 写前解锁 | 36 | 36 | 0 | 202240 | K2、K1 |
| limited 写前解锁，限制音频入队 | 36 | 32 | 0 | 197120 | K2、K1 |

前三组使用原采集回调和管理器。limited 用单独测试回调调用派生的 sendLimited，队列已有 32 项时拒绝新音频。仅约束音频入队，文本仍可追加。最终拒绝 4 帧即 160 ms，前一轮 ARM 拒绝 5 帧，释放阻塞和下一帧入队存在调度差异。非持锁组均核验唤醒输入完整、回调位置与直接回放相同、写出内容与预期逐字节一致。不能据此选择产品容量或允许丢失会话音频。

每组先检查 WAITING 不入队、文本和音频混排顺序、数据复制及写失败。原函数和解锁候选在写失败后都保留队首及后续项，断开时拒绝新增音频。仅把测试连接标志恢复后，仍会写出之前的文本、旧音频和文本。需继续核实真实断开、重连和会话切换如何处置积压及在途写入。未向在用程序应用改动。主机 CTest 16/16，PCR02 Python 108/108。
