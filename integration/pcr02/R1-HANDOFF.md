# 连续双词流从采集到发送的重连对照

非商业隔离研究，PCR02 跨仓 NEEDS_REVIEW。[上一轮](R1-RECONNECT.md) 的测试入口按帧号选择旧编号。本轮在每次注册 AiAudioCapture 回调时读取一次发送端编号并按值绑定，延迟任务复制 1280 字节 PCM 和该编号，重连后不再重新查询归属。发送端入队拒绝过期任务，出队跳过失效音频。[采集端](R1-CAPTURE-CUT.md) 停止与恢复保留共享订阅者。唤醒引擎持续接收完整输入。

## 可复测条件

沿用 source53、sdk43、原生测试程序和 --reconnect 的编译方式，主机同时开启 PCR02_SEND_PROBE 和 PCR02_CAPTURE_CUT，ARM make adapter 带 SEND_PROBE=1 CAPTURE_CUT=1。HOST 为 DOT16 直接回放程序。每次运行比较四个独立进程，每个进程在所有轮次间保持同一个唤醒实例。支持 1 到 64 轮。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$NATIVE/pcr02_native_host" --handoff 64
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$ARM_ADAPTER" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib" --handoff 8
```

主机与 ARM 测试程序 SHA-256 依次为 f1de1c5d25ca5a07bec6489c5a0c260e1698d281acb62e4fa6534dd8a7ebe301 和 a614fded78a640cb95a13caf0fcd89d050d8ce0b8511b4c7c2c7131dc96718de。

## 调度

每轮 158 帧，单帧 40 ms。轮流注入正常关闭和连接错误。各组都使用已提交序号检查，时间检查只指额外检查元数据，编号检查同时启用发送端的失效处理。

| 零基帧号 | 测试动作 |
|---|---|
| 0–23 | 进入发送队列，暂不写出 |
| 24–27 | 采集回调复制为四个延迟任务 |
| 28–31 | 停止采集回调，模拟写入失败及断线。唤醒继续 |
| 32–35 | 重连并重新绑定回调，提交四个延迟任务。新发布的四帧依次注入比切点早 1 ms、同毫秒、比接收时间晚 1 ms、无元数据 |
| 36–157 | 每帧正常写出，末尾含标记帧与静音 |

外部驱动指定切换时机，模拟单调时钟和网络写入。按帧等待共享读者和唤醒工作线程完成。每轮核对提交顺序、连接编号、连接通知、回调帧数、拒收计数、失效计数和写出字节。下表由通过这些断言的预期分组汇总。未测真实网速、板端时钟和实际业务切换。

## 实测

| 环境 | 组别 | 写出积压旧帧 | 写出迟到旧帧 | 写出时间异常帧 | 写出正常新帧 | 唤醒数 |
|---|---|---:|---:|---:|---:|---:|
| 主机 | handoff | 1536 | 256 | 256 | 7808 | 128 |
| 主机 | stamp-only | 1536 | 256 | 0 | 7808 | 128 |
| 主机 | epoch-only | 0 | 0 | 256 | 7808 | 128 |
| 主机 | integrated | 0 | 0 | 0 | 7808 | 128 |
| ARM 模拟 | handoff | 192 | 32 | 32 | 976 | 16 |
| ARM 模拟 | stamp-only | 192 | 32 | 0 | 976 | 16 |
| ARM 模拟 | epoch-only | 0 | 0 | 32 | 976 | 16 |
| ARM 模拟 | integrated | 0 | 0 | 0 | 976 | 16 |

handoff 仅保留基础序号检查，stamp-only 追加时间检查，epoch-only 追加发送会话检查，integrated 同时追加两者。每轮断线期间停送 4 帧，唤醒输入完整，无强制回收。所有组相对每轮起点都在第 40、134 块命中 K2、K1，与直接回放相同。主机每组 404.48 秒，ARM 每组 50.56 秒，均为同一对开发录音的重复音频时长。不能作为独立样本或自然长时误唤醒证据。

另在主机 C++ Release 编译参数使用 `-O1 -g0 -DNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie` 重新构建 pcr02_native_host，--handoff 4 四组通过。两端回归 --reconnect，旧实验仍符合预期。主机 CTest 17/17，PCR02 Python 110/110，--handoff 65 被拒绝。

此次由测试驱动显式停止和重启采集，未改变实际 WebSocket 回调注册和设备中的生命周期。发送队列容量、旧控制消息、已经进入写入的音频、断线期间长期内存占用仍需单独验证。
