# PCR02 重连前后音频归属

非商业离线研究，跨仓 NEEDS_REVIEW。沿用 [发送锁对照](R1-SEND.md) 的 source53、sdk43、共享内存双订阅和直接回放。只生成测试程序，未连接设备或云端。

## 断开与恢复

r1_reconnect.cmake 追加提取经过源文件摘要核对的 wsCallback、fireEvent、scheduleReconnect、wsEventHandler 和 onWebSocketState。控制组执行原函数。候选在管理器转发音频和写就绪分支选择实验实现。生成的 reconnect_functions.inc 在主机和 ARM 的 SHA-256 都是 7c433a75aae8bf0819bffaebedf05739d5e336d06eea8002e66cdebdb95f0815。

- 正常关闭和连接错误都会断开并调度重连。正常关闭经 DISCONNECTED 通知状态机，ACTIVE 暂停计时器。ERROR 分支只记录错误，未触发该状态回调。连接建立后管理器先排入 connected 文本，再回调状态机，ACTIVE 启动计时器。
- 保留原逻辑时，写失败不弹出队首，重连后积压音频先于 connected 写出。候选在失败和断开时停止接收音频并更新会话编号，连接回调处理完后再开放。入队时拒绝旧编号，出队前跳过已过期的音频。单消费者在写入时释放队列锁，其他线程只追加，已通过最终检查的写入允许完成。
- 测试替身提供连接对象、网络写入、计时器、调度和状态存储。通过事件驱动顺序模拟重连，没有运行实际网络服务循环、DNS、TLS、重试退避或服务器。编号由测试驱动传入，未接入真实采集生产者。未处理旧控制文本，混排试验中旧文本仍在 connected 之前发出。过期音频直到写就绪才释放，未限制队列总内存。此候选不能直接发布。

## 复测

按 [R1-SEND](R1-SEND.md) 启用主机 PCR02_SEND_PROBE 和 ARM SEND_PROBE。主机新增 CTest pcr02_reconnect。仓库根运行下列命令，HOST 为 DOT16 主机直接回放。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$NATIVE/pcr02_native_host" --reconnect
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$ARM_ADAPTER" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib" --reconnect
```

独立回调测试可在空目录中执行。SOURCE 为 source53，KWS 为本仓根目录。ARM 使用同一源文件和生成文件，改用交叉编译器及 -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard，按 [ARM 模拟](R1-ARM-EMU.md) 的加载器设置运行。

```sh
rtk proxy cmake -Dai="$SOURCE/modules/ai" -P "$KWS/integration/pcr02/r1_reconnect.cmake"
rtk proxy g++ -std=c++17 -O1 -g -pthread -I. -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie "$KWS/integration/pcr02/reconnect_test.cpp" -o san
rtk proxy ./san
```

## 结果

主机 ASan/UBSan 和 ARM 模拟分别检查 8 组重连（两版、关闭或错误、是否写失败）、两组写入中状态切换、256 次相同内容连续切换和禁用自动重连。切换时，候选允许已进入写入的一个旧项完成，拒绝尚未写出的旧项及迟到项，新项正常完成。

双词流通过真实采集类和唤醒模块逐帧回放，共 158 帧，每帧 1280 字节。前 28 帧积压后模拟写失败和关闭，接着 4 帧断线，重连后人为给最初 4 帧分配旧编号以模拟迟到任务，最后 122 帧为新音频。逐帧核对模拟写入内容、顺序及共享输入。没有引入墙钟阻塞，不能据此评价实时性能。

| 版本 | 重连写出旧帧 | 断线未发送 | 写出新帧 | 写出音频合计 | 唤醒位置 |
|---|---:|---:|---:|---:|---|
| 原函数 | 32 | 4 | 122 | 154 | K2 第 40 块、K1 第 134 块 |
| 实验候选 | 0 | 4 | 122 | 122 | K2 第 40 块、K1 第 134 块 |

首次主机试验在等待共享帧释放处超时一次，未定位到具体帧。订阅注册为异步，逐帧等待不具备后续发布再次唤醒的条件。为消除这个测试时序变量，向同一 fd 的轮询线程追加空处理器，再按唯一 token 同步移除，等待之前的注册请求完成。保留原始两个订阅者及原等待上限。修改后主机 10 轮、ARM 模拟 3 轮的双组输出一致，未再超时。无法据此断定首次超时根因。两端另各回归上一轮 --send-probe 四组。CTest 17/17，PCR02 Python 109/109。最终 ARM 与主机驱动 SHA-256 依次为 b4199f5b53919e9eff044856215b70a0b88d8fcd3a616ce0ad1b98cd9d009a23 和 b7a4edf8ba88f396b6018371a63acda293ff374644adfaed34206dd9153fcd21。
