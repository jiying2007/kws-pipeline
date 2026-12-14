# 拒绝 K2 后的跨段触发与 ARM 业务回调

非商业研究。沿用[节奏与竞争分数](R1-RHYTHM.md)的 guard63，另在新目录加 -DPCR02_R1_K2_CONSUME=ON 生成 consume64。选项默认关闭，依赖 K2_AMBIGUOUS。仅在该规则判定 K2 歧义时清空精确检测器和修复器的已用峰数，保留帧时钟、重复峰合并状态与原冷却截止时间。未重置模型上下文。峰位置是输入依赖终点，不是实际发音时间。

## 业务验证范围

将两个 ARM 构建分别 cmake --install 到新 SDK 目录，核对 guard63 与 [source62](R1-JOINT-BUILD.md) 的 sdk62 公共头一致。解压 source62 的 libai.a、libcommon.a、libproto.a 到单独临时目录 ARCHIVES。按 [ARM 模拟](R1-ARM-EMU.md) 的 r1_arm_adapter.mk 方式在不同空目录构建两个测试驱动，参数增加 archives="$ARCHIVES"。共用 source62 的 stage-r1-clean/lib 和既有 rootfs。未改变 PCR02 原仓、三个业务程序、设备或运行会话。跨仓结论 NEEDS_REVIEW。

- 用 pcr02_map_audit.py 的 text_ranges、verify_symbols 和 check_code 对照各 SDK 的九个成员与驱动。joint61、guard63、consume64 分别比较 17808、18332、18324 字节，各跳过 756 个重定位字节。后两者 GNU size 的 text 相差 8 字节，data 与 bss 相同。
- guard63 驱动 SHA-256 为 a52337843b807b3b0d0d9146b2f61c086befd72a81951e5977524937d2875745，consume64 为 3233899b202445ecea3bc75034b6651593bd3d8e2e98c251decaeeb3e8f51cf0。consume64 主机回放为 e19bafb599dc40d61ebaeaac282f1d6ad86173b21f7d38bf3ba629d1ff2d3a72，ARM 回放为 3b4b5571544a24bc13558d635ea057a031277ee920795053b0deea27cac5777f。
- 对 53 个窗口分别核对主机事件和 ARM 业务回调块。joint61 有 43 次回调，guard63 和 consume64 各 34 次。差值包括 6 个被拦截目标和重叠窗口内 3 个较早回调。11 个非均匀变速正例和 13 个原有 K2 恢复样本均保留。不能将回调总数当作正确唤醒数。
- 两个新驱动各自逐段命中 46/70、负例 60/60 无触发，禁用和暂停各验证 10 次。连续 130 段各触发 62 次，两个词各半。前 20 条按 40 ms 节拍回放，各触发 10 次。

## 复测命令

D 下为三个主机回放目录。A62、A63、A64 依次指向 joint61、guard63、consume64 的 ARM 测试驱动文件。第一条将 replay 和 native 分别换为 consume64 与 A64 也可检查同一组预期。仅主机全量矩阵使用第二条。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_joint_callbacks.py --root build --guard63 --ffmpeg /usr/bin/ffmpeg --baseline "$D/joint61/pcr02_replay" --replay "$D/guard63/pcr02_replay" --baseline-native "$A62" --native "$A63" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_suffix.py --root build --baseline "$D/guard63/pcr02_replay" --candidate "$D/consume64/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_suffix.py --root build --baseline "$D/guard63/pcr02_replay" --candidate "$D/consume64/pcr02_replay" --short --baseline-native "$A63" --native "$A64" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib"
```

## 拼接矩阵

从默认负例组合流截取 6 个歧义拒绝窗口，保留目标终点前 67440 个采样和后续 0、160 或 320 个采样，再接 130 条开发片段之一与 280 ms 静音。每例单独启动，拼接处不复位。首峰依赖不晚于拼接点且末峰在其后计为跨段。只有首峰依赖落入后续原始片段、词号一致且只有一个事件才计为片段内命中。这里的片段边界是人工构造的，不能证明模型完全没有使用前段信息。

| 后续片段 | guard63 | consume64 |
|---|---|---|
| 负例 1080 次 | 1073 次无事件，7 次跨段 | 1080 次无事件 |
| K1 正例 630 次 | 546 次片段内，84 次未触发 | 相同 |
| K2 正例 630 次 | 320 次片段内，233 次跨段，77 次未触发 | 544 次片段内，86 次未触发 |

K2 有 224 次由跨段改为片段内，9 次由跨段改为未触发。后者换成等长静音前缀再跑 consume64，索引 128 的 4 次仍未触发，索引 35、50、62 合计 5 次可命中。这 16 次由跨段变为无事件的输入均经 ARM 双驱动复测。保留这 5 次前段语音干扰风险，不把跨段减少全部算作收益。7 次消除的负例跨段来自索引 45、51、129，静音前缀组均无事件。全量报告的 dropped 字段提供复测索引。

--short 用索引 32 做 18 次 ARM 双驱动核查，全部由跨段变为片段内。新回调比原先跨段回调晚 4480 至 5120 个采样，即 280 至 320 ms，不能视作真实词尾延迟。12 条打乱流从 706/840、20 个额外事件变为 707/840、19 个额外事件。唯一差异是顺序 8 的第 69 号片段（从零计），起点为 1792142，首峰依赖由 1790640 移至 1801200，回调位置由 1805440 移至 1810560，局部窗口在 ARM 复现。三种负例欧拉流和三条重复流的事件摘要不变，3900 次相位试验无词号序列变化。

开启、关闭及开启后 ASan/UBSan 各 11/11，关闭后主机回放与 guard63 的 SHA-256 相同。未开 K2_AMBIGUOUS 时强行开启新选项被拒绝。ARM 模拟修复测试通过。PCR02 Python 124/124。保留研究开关关闭，待真实连续录音、独立 QIVW 及板端验证。
