# 恢复采集时隔离旧会话 PCM

仅供非商业研究。使用 [source53 和 sdk43](R1-BUILD53.md)，PCR02 跨仓结论 NEEDS_REVIEW。未修改业务仓、业务程序或设备。

## 接入位置

ai_websocket_api.cpp 在 2021、2024 行注册检测和完成回调，在 2047 行给独立 AiAudioCapture 设置 onAudioCaptured。后者在 1808 行开始，检查 canSendAudio 后调用 sendBinary。该路径没有使用唤醒引擎的音频转发回调。此前 [WakeQueue 容量](R1-CAPACITY.md) 不能用于推断此处所需的缓存。

r1_capture_cut.cmake 核验 ai_audio_capture.cpp 的 SHA-256 为 7ce03934a15c12337f70c8f6659b4b8ad98e1cc308a016e074ddfacf7ac69cd1，生成独立测试翻译单元 cut_capture.cpp。保留长驻订阅者，在 start 时通过成对的临时注册和注销记录已提交序号，然后启用采集。获取原有回调锁后重查采集状态与序号。仅在 --timed 试验中使用发布者提供的模拟单调时钟，要求采集时间严格晚于恢复且不晚于接收。其余模式的测试时钟为零，仅检查序号。假定单例、同一帧池、串行生命周期操作。已进入回调的发送仍可能完成，未建立网络发送撤销或排空保证。

## 对照

按 [原生驱动](R1-NATIVE-HOST.md) 和 [ARM 模拟](R1-ARM-EMU.md) 分别在独立目录构建两版。主机使用 DOT16 Release 加 NATIVE_HOST、POST_PROBE 和 INPUT_TOKEN，追加 -DPCR02_CAPTURE_CUT=OFF 或 ON。ARM 用 source53 的 stage-r1-clean，make adapter 追加 CAPTURE_CUT=0 或 1，使用原生唤醒归档。ARM 对照 map 选取 libai.a 的 ai_audio_capture.user.arm.o，实验 map 中由私有翻译单元提供 AiAudioCapture::start。两端生成的 cut_capture.cpp SHA-256 均为 2ae1858210c83e2b9be6d9c7f0ffdb9870c28fedf3c110168a73a0b7450e58b2。

从仓库根目录运行，HOST 为 dot43/pcr02_replay。两版分别执行。

```sh
for mode in --boundary --timed
do
  rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$NATIVE/pcr02_native_host" "$mode"
  rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$HOST" --native "$ARM_ADAPTER" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib" "$mode"
done
```

沿用 [时间边界](R1-TIME.md) 双词流，每次恢复前积压两帧，另有一帧在恢复前 5 ms 采集、恢复后提交。两次切换后分别核对实际回调 PCM 与预期切片，匹配后报告帧数。raw_precommit 和 raw_delayed 表示采集回调收到的两类旧帧。delivered 和 delayed_passed 指并行参考订阅者，不能用于判定实际回调。

| 每端每次运行 | 已提交旧帧 | 延迟旧帧 | 参考订阅者交付帧 |
|---|---:|---:|---:|
| 关闭，boundary | 4 | 2 | 152 |
| 关闭，timed | 4 | 2 | 150 |
| 开启，boundary | 0 | 2 | 152 |
| 开启，timed | 0 | 0 | 150 |

主机和 ARM 模拟各四组均命中 K2、K1，零基块号 40、134，唤醒输入完整，无强制回收。主机 CTest 16/16，PCR02 Python 107/107。

## 独立的阻塞风险

两端开启后再运行 --capture 的五个场景。直接消费和异步队列都保留 202240 字节和两个唤醒。人为阻塞同步回调时两端都发生 25 次强制回收，只保留 170240 字节并漏掉 K2。异步场景峰值主机 27、ARM 模拟 28。过载场景分别丢弃 3、4 帧，仍保留两个唤醒。会话切换场景均清除 32 帧、拒绝一个已出队旧项。异步队列由测试接收端提供，尚未接入 WebSocket。没有测量真实发送时延、板端采集时钟偏差或实际跨会话发送。
