# PCR02 双订阅会话切换与过载

限非商业独立研究，跨仓 NEEDS_REVIEW。沿用 R1-CAPTURE.md 的业务源码和双词输入。隔离副本中 ai_websocket_client.cpp 的 sendBinary 入队和 flushPendingSends 的 lws_write 共用 m_sendQueueMutex。实测只在采集回调下游模拟等待，未运行网络或修改原业务。

## 候选设计

capture_ring.hpp 固定存放 32 个 1280 字节 PCM 帧，满时拒收新帧。单一消费者在锁外等待，交付时在锁内复核会话代号。end 使旧代号失效并清空排队计数，已取出的帧若晚到也会被拒绝。只逻辑丢弃，未擦除旧存储。commit 的回调仅允许有界本地交付，禁止网络写入、阻塞或重入。实际使用还须把代号传到发送队列和最终发送端，处理已经进入下一层队列的帧。不能在此锁内直接调用现有 sendBinary。

## 复测

按 R1-NATIVE-HOST.md 配置 Release 和 ASan/UBSan，分别运行下列步骤。测试使用独立的主机进程。

```sh
rtk cmake --build "$NATIVE" --target pcr02_native_host -j2
rtk cmake --build "$NATIVE" --target pcr02_capture_ring_test -j2
rtk ctest --test-dir "$NATIVE" -R 'pcr02_capture_ring|pcr02_native_contract' --output-on-failure
rtk python3 -B tools/codex_assets/pcr02_native_host.py --root build --native "$NATIVE/pcr02_native_host" --replay "$NATIVE/pcr02_replay" --capture
```

- session 在 40 ms 目标节拍下连续送入 158 帧。首会话消费等待跨越切换，以起点后 3040 ms 为计划放行时间。前 64 帧中 31 帧因队满未入队，32 帧在停止时清空，1 帧在途交付被拒。暂停采集 4 帧，新会话交付 90 帧。两种构建结果一致。交付内容逐字节等于原始输入从零基第 68 帧起的后缀。KWS 收齐 158 帧，帧池强制回收 0 次，两个事件与直接解码顺序及所在块一致。
- 在两个边界分别等待当前帧释放，停止采集后解绑回调，再安装捕获新代号的回调。实验未覆盖底层未排空就重启采集的情况。切换点为两次唤醒间的静音段，尚未测实际网络重连、声音跨界或完整状态机。
- 同轮同步阻塞对照 KWS 收到 133 或 134 帧，均漏首词。异步短时溢出上传拒收 3 或 4 帧，KWS 两次均完整。回收和拒收计数受线程调度影响。
- 独立队列测试执行 1000 组旧新会话，累计 2000 次开启，验证环形回绕、源缓冲复用、旧代号提交与入队、无效长度和关闭时退出。累计入队 132000 帧，交付 100000 帧，清空 31000 帧，拒绝在途旧帧 1000 帧。另有 96000 次队满拒收。此项以顺序操作为主，不能折算成真实连续录音时长。
- Release CTest 9/9，ASan/UBSan 定向 2/2，Python PCR02 34/34。Release 单次独立队列测试进程用户 CPU 0.10 秒，最大 RSS 3236 KiB，含测试和运行库开销。主机对象 41144 字节，ARM GCC 11.1.0 以 -std=c++17 -O2 -pthread -Wall -Wextra -Werror 交叉编译测试成功。以 -fdump-lang-class 核对 ARM 对象 41088 字节，另有在途对象 1288 字节。未计线程栈和下游缓存，未测设备 CPU 或 RSS，未启动设备进程。
