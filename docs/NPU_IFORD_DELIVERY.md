# PCR02 IFORD 1212 旁路交付验收 · 2026-12-14

交付范围为独立 ARM 进程的 PCM 消费 SDK 和隔离合成回放。保留 R1，未修改业务、系统和运行库，未接麦克风。研发验收通过，生产资格未评定。既有近音反例和并发时延见 [R9](NPU_IFORD_R9.md)。

## 制品

- 本地交付包 `build/npu-delivery-final/iford-1212.tar.gz`，SHA-256 `421e61c1975bf83c2bfcd0a0cc27ffc11252a1a02bfdcd2901b943de1a6bc0ec`。
- [接入说明](../integration/iford/DELIVERY.md) 与 [C API](../integration/iford/iford_kws.h)。旁路未启动时无 MI 资源，open 后占用一个通道，PCM 默认关闭。
- ARM EABI5 hard-float，GCC 11.1.0，程序 Build ID `6c13c14a6a03adec8b3a2277049693f926f8d5d1`。静态库 SHA-256 `91476d661ef4c66a58c6ef896d741e91bd31a913e86452d07e39fb436e1bf006`。
- 工具 [npu_delivery.py](../tools/codex_assets/npu_delivery.py) 冻结 1212 模型和两组 PCM5 身份。最终包解压后 26 项清单通过，从非仓库目录用包内源码重建并 cmp 完全相同。真机回放后只更新了主机校验工具和 SHA256SUMS，重新核验两份回传轨迹，包内其余项与上板版本逐字节一致。
- 主机 41 项 test_npu*.py 通过。另用 ASan/UBSan 编译执行 tests/iford_sdk_stub.c，覆盖业务守护、初始化失败回收、单实例、默认禁用、非法帧、半段复位、回调、推理失败与重复开闭。桩仅验证生命周期。

## 设备与执行

指定 .85 IFORD SSC029A-S01B。设备临时目录内仅放程序、模型、两组合成输入和两份输出。传输完成后逐项核对 SHA-256。业务进程 2671 启动时间 112976 ticks，前后相同。完整回放进程 660，nice 10，运行中通道 0 归业务、通道 1 归回放，两轮退出后均只剩通道 0。采样时 CmdqResetCnt、DevPassResetCnt 均为 0。两轮退出码 0，拉回轨迹并核对两端哈希。确认回放退出，逐文件清理后 rmdir 成功且路径已不存在。

| 文件 | SHA-256 |
|---|---|
| iford-replay | b8ac1fe62a4084e488afdb4d6035403a08be001370c0edf74868030c91c5bc49 |
| compact.img | 108f624c0d7ae9ab94eca2296aaeef1c17814f6f381f5b2775fce4de0d600d95 |
| prog_pcr02 | be2fb39fe1b6fdf180577ed3be1e26a7e8faf5ab60b455c7fda7ac2fec5b1962 |
| libmi_ipu.so | 5bc32b6406e1e74cca11b808f95d76548b94041f7464b05c1c37c0b2b08f4207 |
| libmi_sys.so | ba4a1a129a75371f40803bac6e9ace4c5762d7d59a08a4cf98d428b9496e6026 |
| libmi_common.so | 23e95bf41b2cbf48840aa00a7393cae365e5e156ed0ff14fb7ca27d131d76896 |
| libcam_os_wrapper.so | 4c85bfb9786cd3042db023ddb8e916273276ab691395746e0a09ca6af0ee5785 |
| libcam_fs_wrapper.so | 69c841debc690067c8fc2eb97cd5901ed48da2de7bc8ec3a5b0fd82b4d04d903 |
| smoke.trace | 1b7475bb8833710316cdbf82293a709b8b593fe7004f4de3fa8455caf319d150 |
| pair.trace | d109db5cafe61e0337382ef78bf54684165d159ef0027e3b29ad99c9c096838b |

三项 MI 库与链接 SDK 文件哈希一致，两个 cam wrapper 不同。仅验证了本次目标机组合。没有分发 SDK 库。

## 结果复核

短测 8 包、4 块、无回调，最大 2.996 ms。完整合成回放 57.04 s，26 段 2852 包、1426 个推理块。公开回调 12 次，原声和加噪各 6/6，14 个负段无事件。独立 npu_observer.timeline 与 build/npu-r9/pair.json 逐段词号和样点一致。每次打开后先验证禁用状态返回 0。

完整回放队列峰值 1，推送最大 1.882 ms，进程 CPU 折合单核 4.792%，峰值 RSS 1432 KiB。推理包从应到时刻到消费完成 P99 22.614 ms（最近秩），最大 33.507 ms，超过 40 ms 为 0。独立时间线线性插值 P99 22.526 ms。本轮未另启 R1 对照进程，无法据此消除 R9 并发超时风险。真实噪声、长稳、功耗和业务集成仍待验证。

仓库根目录复核回传文件可运行下列命令。

```sh
rtk python3 -B build/npu-delivery-final/iford-1212/tools/codex_assets/npu_delivery.py trace smoke build/npu-delivery/smoke.trace
rtk python3 -B build/npu-delivery-final/iford-1212/tools/codex_assets/npu_delivery.py trace pair build/npu-delivery/pair.trace
```
