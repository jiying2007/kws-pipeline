# 第 41 轮双级分类头与独立 FSMN 搜索

研究版。沿用 Gate40 的 word35.img、fsmn.img、r1_frontend.bin 和单业务进程。主干和 NPU 编译图均未变。新增可训练分类头在 CPU 上计算，未采集现场录音。临时目录 build/iford-heads41。复现实验使用相同的既有数据和 SDK。

## 动机与方法

第 40 轮现场日志中，约 20:11:24 至 20:12:29 对照机两词各 5 条应用回调，1 秒内同词匹配仅 2 条重复词。多处输入有明显能量但没有一级候选。两机回调不能代替独立试次。日志轮转后只读当前文件会遗漏旧记录。

- 一级将相邻帧、短时均值、路径竞争和最近 40 帧的音节轨迹编码为 32 个特征，16 单元隐藏层分词输出。0.35 仅申请复核，不更改直通阈值。
- 二级从 FSMN 2601 类输出计算双词 CTC 路径末端的峰值和总量，保留最近 20 帧。无硬匹配时，4 维特征经过 16 单元隐藏层重新评分。阈值取 0.60 与对应复核阈值的较大值。置信分未做现场概率校准。
- 独立搜索每 15 块安排一次机会，提前 6 块检查最近 12 块的平均绝对幅值是否有一块达到 512。原候选优先，分段计算被抢占时重置窗口。独立搜索要求硬匹配，重复词附加序列分至少 0.90。新增路径与原路径之间按同词 30 块去重，两个原路径回调间不新增限制。音量不足或持续有候选时会跳过独立搜索。
- 覆盖风险包括新路径误报、近距离连续同词受去重影响、持续噪声下推理成本。未完成自然长时、打断、口音及产品授权验证。

## 复现

在仓库根目录使用研究 Python 环境和原 block4。每组语音合成在单独进程运行。以下 B 指原包、D 指新的隔离目录、M 指 build/iford-cascade35/continuous/word31.qdq.onnx，S 分别取 mixed、speech、transfer、playback、repeat。

```sh
rtk python3 -m tools.codex_assets.iford_heads41 --model "$M" --package "$B" --output "$D/heads.json" --header "$D/heads41_weights.h"
rtk python3 -m tools.codex_assets.iford_eval41 --model "$M" --package "$B" --heads "$D/heads.json" --gate build/iford-wide38/base.json --engine s02 --suite "$S" --output "$D/final$S.json"
rtk gcc -O2 -fPIC -shared -I"$D" tests/iford_heads41.c -lm -o "$D/replay.so"
rtk python3 -m tools.codex_assets.iford_parity41 --model "$M" --heads "$D/heads.json" --lib "$D/replay.so" --suite "$S" --report "$D/final$S.json"
```

训练使用 318 个源、33360 帧、954 个复核窗，固定随机种子两次生成 JSON 一致，SHA256 c9eb7cdd364b3409cf3efd92fb312cf531ffcd2b57241f7ca0cd1bba895d9ff9。ARM 和主机测试在第 40 轮参数上增加 -DIFORD_GATE41 和生成头文件目录。保留 Gate40 等原有宏。独立构建程序 SHA256 b5e4c852c89d4d60a0ab970dbbd9b28b106a4885f5cd0b689df3d493bef0efc4。

## 对照结果

一级为主机 QDQ，二级为 S02 模拟。最终回放复用同一批 PCM 的窗口评分，缺失窗口重新计算。五套基线事件与第 40 轮逐项相同，五套最终调度均用主机 C 核对请求时刻、候选词号和次数。开发集参与选择阈值。

| 启用项 | 你好小窝 /64 | 小窝小窝 /64 | 弱读 /57 | 混合误触 | 混合 FSMN 调用 |
|---|---:|---:|---:|---:|---:|
| 原第 40 轮 |39|54|38|12|132|
| 仅一级 |39|55|38|12|155|
| 仅二级 |40|55|39|12|132|
| 两级新头 |41|56|39|12|155|
| 仅独立搜索 |43|54|38|12|572|
| 三项联合 |45|56|39|12|567|

联合跨声线 22/24，干净 22/24，人声干扰 9/24，语音、跨声线和背景误触 12、4、1，均与原版相同。留出 15 组 7006 条近音负样本使用 --engine onnx --suite human，三个 --shard 0/1/2，PCM 摘要均与原版一致。约 2.81 小时零误触，复核从 63 次增至 10004 次。此处未跑全量 S02，不能外推自然误触率。

## 上板计划

仅在核实原 Gate40 程序、模型、阈值、空间、守护和挂载状态的研究机 B更新 /customer/bin/prog_pcr02，原子替换，无板端备份。使用原启动脚本，核实程序摘要、挂载只读、三个 IPU 通道、分支计数、连续流与线程资源。对照 对照机 A 只读。
