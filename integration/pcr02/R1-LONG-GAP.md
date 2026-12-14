# 慢速三峰间隔实验

仅限非商业主机研究。沿用[听审复核](R1-LISTEN.md)的 43 号合成“小窝小窝”。独立 r1_slow_retry 增加 --trace-peaks，在标准错误中输出主路 MAIN 和加速路 FAST 的零基帧号和类别，3 为小，4 为窝。节拍测量禁止使用追踪。新增 --long-gap 只在独立回放中将“小→窝”的最大间隔从 16 帧扩大至 18 帧，“窝→小”从 36 扩至 40 帧，相当于原上限按 90% 速度同比延长。最短间隔、补判解码器和默认路径不变。仅一条开发录音受益，未用于业务、队列或默认 SDK。

## 原因与验证

原声零前补时主路峰 55、70、104，间隔为 15 和 34 帧。FFmpeg atempo=0.90 后为 59、76、114，间隔为 17 和 38 帧，超出原触发范围。扩展后触发补判，加速路四峰为 19、24、45、50。80% 速度零前补时主路只见两个“小”，间隔放宽不足以恢复。

在每段前补 0 至 29 ms 静音并尾补 1 秒，逐次重置。原声均为 30/30，90% 速度从 0/30 增至 16/30，80% 均为 0/30。90% 的另外 14 次分两组。

- 1、2、19 至 22 ms 六次只有两个“小”，没有触发补判。
- 12 至 18、25 ms 八次均已触发，加速路四峰为 20、23、46、50，两个词组之间为 23 帧，超过 [K2](R1-K2.md) 的 22 帧限制。未单独关闭该限制，不能断言这是唯一拒绝原因。

ARM QEMU max 抽测 90% 的 0、2、12、24 ms，峰与候选均和主机一致。两架构 --self-test 覆盖新旧触发上界和 9 至 18 帧间隔的调度。主机两版会话测试、CTest 17 项通过，Python 507 项跳过 4 项，其余通过。

## 对照与复现

H 为[按需补判](R1-SLOW-RETRY.md)主机构建目录，SDK 为增强版安装目录，KWS 为仓库根目录。新程序使用 --balanced --warm。独立逐条分析对两版均启用追踪并核对主路峰与回调。--focus 使用 43 号的全部 30 种偏移，不传时使用全部 130 条的 0、10、20 ms 偏移。两者均测试原声、90% 和 80%。--dry-run 只准备输入和核对摘要。

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_r1_long_gap.py" --root "$KWS/build" --retry "$H/r1_slow_retry" --focus
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_r1_long_gap.py" --root "$KWS/build" --retry "$H/r1_slow_retry"
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_r1_slow_retry.py" --root "$KWS/build" --sdk "$SDK/bin/pcr02_replay" --retry "$H/r1_slow_retry" --balanced --long-gap --stream mixed
```

1170 组配对仅全序号 73 即正例 43 的 90% 速度、0 和 10 ms 两次新增命中。这一档 K2 从 87/105 到 89/105。540 个负例变体均未唤醒。将末行 mixed 改为 negative，7006 条真人近音拼接无事件。混合流仍为 67/70，无额外事件，漏掉 12、25、68。两流复用同一批近音开发录音，无法外推真人慢速召回和自然环境误触。

主机 SHA256 为 ed41cb587f52812cb3d01dfe5cffa0d7b11675fa444446e8917ecb489b638b52，ARM 为 f5892b51ffe61714e933a9a64320ee926741675309599b71de152bf4f342afe4。
