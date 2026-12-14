# R1 事件模式的分数缓冲区

仅限非商业研究。PCR02_R1_COMPACT 默认关闭，要求 PCR02_R1_I16。通过 r1_compact.cmake 在校验过摘要的 block4 源码副本上生成独立实现。

## 分数和内存契约

- 仅 SDK 未安装 frame_fn 时分配七个 double。依次保存 0、1027、1401、1462、2093 分数、最强非关键词分数和该类原始编号。空白和四个固定类按编号升序比较，最强竞争类同分时取较小原始编号。修复逻辑和近音抑制使用相同编号与原始分差。
- SDK 帧回调、底层 r1d_create 和 r1d_create_view、重置后的 r1d_feature 都保留完整 2601 维输出。网络按实际长度检查重叠和有限性，短缓冲区拒绝网络全量跟踪。筛选初始化失败时释放对象，避免完整输出写入短缓冲区。公开 state_bytes 仍报告完整模式上限。
- Linux 测试链接 --wrap=calloc。处理 720 个采样点，复制权重和借用权重两种构造的 SDK 与流对象 calloc 请求总量均由 254744 降到 233992 字节。只计 calloc，不含 malloc 的权重、栈和分配器开销。
- ARM NEON 交叉构建 pcr02_replay SHA-256 为 3228cd86102ac48352024d78d81fdecaeb9084265bbbd219495f5533892c089b。objdump -d 查看 pcr02_r1d_create 及 pcr02_r1d_create_view，调用 calloc 的流对象长度分别可选 0x3e1c8 和 0x390b8，即 254408 和 233656 字节。两平台均减少 20752 字节。实际设备 RSS 和 CPU 待测。

## 复现与回归

沿用 [FAST_BOUND](R1-FAST-BOUND.md) 参数，在独立目录 control31 关闭 COMPACT，在 pack31 增加 -DPCR02_R1_COMPACT=ON，在 pack-audit31 额外打开 AUDIT。构建后分别执行 CTest 和回放自检。

```sh
rtk "$D/pack31/r1_observer_test" "$D/block4/weights/model.r1hq8" "$D/block4/weights/frontend.f32le"
rtk python3 -B tools/codex_assets/pcr02_r1_online.py --root build --base "$D/control31/pcr02_replay" --online "$D/pack31/pcr02_replay" --audit "$D/pack-audit31/pcr02_replay"
```

对照、紧凑、全量审计、ASan/UBSan 审计均 8/8。仅 I16、COMPACT 和 PEAK_TRACE 的最小组合 3/3。观察测试对比两种所有权下 SDK 帧回调、底层流回调和重置后的特征推理，逐字节核对全部分数。修复测试对两种分数布局分别验证同组策略，并覆盖原始编号 1、2600 和空白同分。

开发集 130 段连续回放 3412692 个采样点。初版和整理构造代码后的最终版各完成一轮 ABBAABBA，均有 62 个事件，模型、词包、事件和峰值边界一致。事件 SHA-256 为 8f9eee364d571d71b3dbf3334658938d48fcdc074c55cb31525cf333fd3c8174。每轮另审计 7109 帧，固定分数、最强竞争类及总赢家与全量分类一致，无数值回退。

| 版本 | 基线 CPU 毫秒 | 紧凑 CPU 毫秒 | 中位数变化 |
|---|---|---|---|
| 初版 | 5686.75, 5691.46, 5727.46, 6285.97 | 5598.54, 5582.23, 5907.84, 6231.27 | 0.77% |
| 最终 | 5704.26, 5805.46, 5707.84, 6258.14 | 5750.11, 5841.29, 5591.67, 5622.38 | -1.22% |

CPU 变化方向不一致，仅确认内存申请量下降。开发集回归不证明真人召回、自然长时误唤醒或 QIVW 对照达标。
