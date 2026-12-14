# R1 触发块前后切换验证

仅供独立非商业研究。使用隔离业务副本 source41 的 native_wakeup.inc，SHA-256 为 846a22319ed3885ead7b6d61db823661ca7b4229e4a9b447f1a512cc37e69b0b。沿用 [DOT16](R1-DOT16.md) 的主机 TRACE 直接回放及 ARM SDK。跨仓结论 NEEDS_REVIEW。没有调用在用业务或厂商引擎。

## 复测

按[主机适配器](R1-NATIVE-HOST.md)在 DOT16 配置上增加 PCR02_NATIVE_HOST 和 PCR02_TRANSPORT_ROOT，得到 NATIVE。按 [ARM 用户态验证](R1-ARM-EMU.md) 用 source41、stage-r1-clean 和 sdk43 重新链接本版驱动 ARM_ADAPTER。两组命令使用同一主机回放 REPLAY，以块序号核对词号、槽位、回调以及通知次数。主机回放摘要以 a0f729de3b92 开头。

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_r1_switch.py" --root "$KWS/build" --replay "$REPLAY" --native "$NATIVE/pcr02_native_host"
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_r1_switch.py" --root "$KWS/build" --replay "$REPLAY" --native "$ARM_ADAPTER" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib"
```

[独立片段](R1-FLANKS.md)中未命中且补 280 ms 静音后恢复的 15 条为首词。追加一秒静音、Qwen20 中第一条另一唤醒词及 280 ms 静音。先验证连续流恰好命中两词，再按首事件 end_sample 计算零基触发块 (end_sample - 1) // 640。另核对追加第二词前后首事件块一致。每次在该块之前或之后切换一次，保持有效输入逐字节一致。暂停中额外发布一帧，恢复后重发该帧，转发总量只允许计入一次。

## 结果

主机和 QEMU max 各跑 135 个独立进程，包含 15 组连续对照和 120 组切换。两端结果相同。每个单元为首词命中数。

| 切换方式 | 块前 | 块后 | 对照 |
| --- | ---: | ---: | --- |
| 暂停再恢复 | 0/15 | 15/15 | 切点左右各新建推理会话 |
| 关闭再开启唤醒 | 0/15 | 15/15 | 同上 |
| 停止再启动测试模块 | 0/15 | 15/15 | 同上 |
| 设置播放场景 | 15/15 | 15/15 | 整段不重置 |

- 连续对照全部命中，K1 五条，K2 十条。每端全部 135 次后续异词均命中。事件及交付块与对应对照完全匹配，没有观察到额外回调。当前场景阈值相同，夜间策略可能覆盖设置的播放场景。
- 13 条的块前切点在原文件结束后 20 至 200 ms，另 2 条为结束前 20 ms。前 13 条即使完整转发原文件，切断后续识别上下文仍会丢失首词。文件结束位置不代表真实词尾。
- 业务原生分支在暂停、开关变化时使旧代次失效，下一帧重置引擎。停止后重新创建引擎。场景切换不要求暂停。仅改变场景时应保留连续音频，真正切换会话仍应隔离。不可用跨会话补音或固定延迟规避此问题。
- 逐帧等待转发完成后才调用控制接口。未覆盖回调进行中的并发切换、硬件采集和设备调度。主机 CTest 14/14，PCR02 Python 回归 96/96。主机适配器 SHA-256 为 37a3092d91b70a4b2b28c1c6be148aa57e7ceaeee5aebff3baac2782a0dc5c07，ARM 适配器为 791e716297ff6b20c663ff84c721f44e0fc6704a27bfd41b905391a09dc3cf03。
