# 首个“窝”的弱峰与截断回放

本轮仅用于非商业研究。沿用[长间隔候选 L](R1-LONG-PAIR.md) 的权重。在 L 上开启 PCR02_R1_K2_EARLY_WO 得到 LE，再开启 PCR02_R1_K2_EARLY_SPACED 得到 LS。两个选项均保持默认关闭。LS 的四次增益全来自第 62 号合成录音，尚无跨录音收益证据。

## 规则与反例

贪心峰为“小、小、窝”时，沿用首个“小”后第 4 帧的弱“窝”证据。LS 要求两次“小”间隔 9 至 20 帧，即弱“窝”到第二个“小”至少 5 帧，每帧 30 ms。最后一对相距 5 至 6 帧，末“窝”领先空白超过 4 分。LE 原条件为两次“小”至少相隔 8 帧，末尾领先超过 6 分。两项同时变化，本轮只评估组合效果。

首组 LE 比 L 多命中 3 次，但在[截断试验](R1-CUT-ALIGNMENT.md)的 60/120 ms 条件下，擦除 10 ms 后遍历 480 个采样偏移，触发由 139 增至 152。LS 与 L 在该条件下均有 139 次触发，45/150 ms 条件均为 0/480。另测 224 条拼接语音，每条测 6 个相位，历史样本 35 加密到 30 个相位。两版均触发 74/1680 次。以上 LS 与 L 逐条回调和边界相同。拼接语音缺少人工标签，同源偏移不能视作独立误唤醒。

## 配对结果

两组均复用同一批合成录音，房间种子不同。首组参与选规则。

| 房间 | 你好小窝 L 与 LS 各自命中 | 小窝小窝 L | 小窝小窝 LS | 两版各自干扰触发 |
|---|---:|---:|---:|---:|
| 首组 | 297/504 | 344/864 | 348/864 | 0/432 |
| 追加组 | 351/504 | 384/864 | 384/864 | 0/432 |

重渲染确认变化来自种子索引 2 和 5。ARM QEMU max 下的业务适配器与主机核对四个变化窗口，均只返回词号 2，主机回调终点 24960 采样，对应块一致。未运行设备业务。

[离线对照工具](QIVW-PAIR.md)按原始 64 段无补静音协议单独执行 LS。你好小窝 12/19，小窝小窝 8/19，干扰 0/26。厂商配对为空。

主机连续负流为 15 人 7006 段真人录音，约 2.81 小时零触发。混合流约 2.84 小时命中 66/70，两词各 33，无额外事件。两流判决均与 L 一致。LS 进程 CPU 分别为 96.52 和 98.86 秒，完整块 CPU 超时均为零。RSS 分别为 3536 和 3568 KiB，采样 96 和 98 次。缺少实板负载、真人目标词及独立 QIVW 对照，不能据此批准替换。

## 复现

按前述 L 文档构建并设置 L、LE、LS 为对应主机程序路径。BUNDLE 分别指向首组和追加组。将 LS 换成 LE 可复测旧规则。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_long_pair.py --baseline "$L" --candidate "$LS" --bundle "$BUNDLE"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_long_pair.py --baseline "$L" --candidate "$LS" --shorten-root build
rtk proxy python3 -B tools/codex_assets/pcr02_r1_long_pair.py --baseline "$L" --candidate "$LS" --first-cuts build
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$L" --candidate "$LS" --feed-only --reviews
rtk proxy python3 -B tools/codex_assets/pcr02_qivw_pair.py --root build --candidate-only --replay "$LS"
```

LS 主机 SHA256 `d324c742781428723982b80f27ef4c3b6258ad64b0d185765d6e97e992e7ee01`，ARM SHA256 `498e505738ad2386f74043a248312a2a267431913689539d9e97883b3dc28c34`。关闭新选项后 L 和 LE 分别复现各自程序摘要。三版主机各通过 13 项 CTest。ARM 模拟 repair 测试通过。Python 回归 419 项通过，4 项跳过。
