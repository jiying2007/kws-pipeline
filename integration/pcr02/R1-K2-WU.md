# K2 首对弱“小”与近音“窝”联合判断

非商业研究候选，默认关闭。基于 [strict107 的采样相位反例](R1-SECONDARY.md)开发。同一组反例已参与设计，覆盖有限。保留 strict107 作对照，不修改设备或业务配置。

## 解码条件

11 次拼接触发均出现第一个“小”只略高于空白、第一个“窝”最强外部竞争类别为 1479 的情况。在 K2 既有歧义判断中，若首峰确为 1462 且领先空白不超过 1.0，接下来的 2093 领先最强外部类别不超过 1.0 且其 ID 为 1164、1229、1479 之一，则拒绝此次提议。复用既有近音集合，当前实测反例只支持其中的 1479。分数是模型输出差值。保持原有拒绝时的峰消费和冷却恢复，覆盖直接命中和进入同一歧义检查的修复路径。延迟 K1 改判路径不变。

## 验证

| 同一输入 | strict107 | K2_WU |
|---|---:|---:|
| 拼接序号 2 逐采样点触发 | 7/480 | 0/480 |
| 你好小吴代表片段 K1 触发 | 181/480 | 181/480 |
| 拼接及裁剪按条重置触发 | 0/1200 | 0/1200 |
| 拼接及裁剪按 32 条分批连续触发 | 11/1200 | 0/1200 |
| K2 5 条干净源各偏移 193–199 个样本 | 35/35 | 35/35 |
| 同样偏移的远场电机 K2 | 14/35 | 14/35 |

扩展 62 条合成开发原音的 744 次渲染与偏移、参考片段均无事件或边界变化。ASR 接受组连续回放 K1 66/84、K2 32/144，负例仍触发 2/96。候选未解决 K1 近音或 K2 远场漏检。主机重置、连续两组使用相同输入序列，PCM 摘要与上轮相同。11 次变化全部为 K2 触发消失，其中普通拼接 6 次、裁剪 5 次。

主机 HI-MIA-CW 开发流使用 9337 段近音。纯负例 3.838 小时零触发，插入远场合成唤醒词的混合流 K1 60/75、K2 38/75，无额外事件。与上轮 strict107 的 PCM、事件、边界摘要和漏检位置一致。候选干净混合流 K1 75/75、K2 72/75，无额外事件。三条流复用同一背景。纯负例主机进程 CPU 124.92 秒，RSS 采样范围 3544–3544 KiB。此数据不代表目标板。

启用和关闭分别通过 13 项 CTest，关闭时主机回放 SHA256 与 strict107 相同。启用后主机 SHA256 为 `fcf761bbfb4e91e744e20bd99f83d574a4a54924f580ab9912757d07133879f7`，ARM 为 `3fdaaa61a9f0c410d38491c7ee22f2e77d158d9d7d4a66ddcd3349567e00a849`。相同 ARM 配置下 text 增加 288 B，data、bss 不变，未测单流动态内存。QEMU max 下 130 条拼接开发流，候选与主机 63 个事件和投递点一致。将 11 个反例按上下文报告的 phase 补前置零，主机与 ARM 模拟均复现基线 11 次 K2 和候选零次。ARM 回放未启用 TRACE，模拟只对比事件及投递位置。

## 复现

按上轮文档构建基线及候选，两者均去掉 PCR02_R1_SECONDARY_STUDY，候选另加 -DPCR02_R1_K2_WU=ON。B 和 C 指向两个 pcr02_replay，A 为相应 ARM 候选。Q 和 R 按 [ARM 模拟](R1-ARM-EMU.md)准备。

```sh
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$B" --study "$C" --decoder
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$B" --study "$C" --context
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$B" --study "$C" --phase
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_secondary --root build --baseline "$C" --study "$B" --phase
rtk proxy python3 -B -m tools.codex_assets.pcr02_r1_longpair --root build --replay "$C"
rtk proxy python3 -B -m tools.codex_assets.pcr02_arm_replay --root build --host "$C" --arm "$A" --qemu-arm "$Q" --rootfs "$R" --cpu max
```
