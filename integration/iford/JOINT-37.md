# PCR02 双词联合候选研究记录

本轮沿用非商业研究范围。在现有业务进程内复用 126×64 缓存、两帧输入、九路输出、R1 复核和视觉侧 IPU 所有权。未新增进程或模型通道。未刷机。

## 可复现输入

在 build/iford-joint37 下分目录执行。训练只使用第 35 轮训练池，混入人声从连续训练窗口抽取，信噪比按整窗能量计算。保留第 35 轮训练及评估划分。

1. 沿用 CASCADE-35.md 的 iford_factorial.py，公共选项为 `--arm D --backbone mixed --targets build/iford-teacher32/targets --teacher masked --seed 1212 --transfer continuous --pool build/iford-cascade35/pool --repeat-loss --colored --qat 60 --overlap 0.55`。mix 组 160 步，both 组 320 步且增加 `--both-words`。两项同时变化，不能将差异单独归因于损失项。
2. 对同一初始网络派生的 stream1212 和 both 权重逐张量线性插值，both 比例依次为 25%、50%、75%。选取 avg25 继续测试。推理时仅有一个一级网络。训练和插值均为开发实验，未独立验证随机种子稳定性。
3. iford_word_ipu.py 用 `--mixed` 导出，再用 iford_word_sim.py 做 QDQ、S02 float、校准、编译和 offline 验证。编译工具沿用历史中间名 avg25/word35.img，交付时按哈希核对后复制为 word37.img，不能混用两个版本。
4. iford_joint37.py 对 mixed、repeat、speech、transfer、playback 分进程执行，传入 R1 的 block4 目录作为 --package，配置 `--engine s02 --model build/iford-joint37/avg25/word31.qdq.onnx --floor 0.2 0.17 --scan`，每个 suite 指定独立新输出。比较结果读取每个模型下的 `0.17/bands/60-70`，顶层 events 仍为 50/70 参考值。
5. 按 PCR02-SHARED.md 执行隔离构建，给 shared_kws.c 同时指定 `-DIFORD_RESEARCH_CASCADE -DIFORD_WORD35 -DIFORD_JOINT37`。新版本模型路径 /customer/kws-ipu-1214/word37.img，阈值文件名 pcr02-word37-thresholds，与旧版隔离。程序默认直通 60/70、复核 60/50。原有整词候选门槛保持 50%。联合分数 0.17 只触发复核，不代表概率校准后的置信度。弱候选有独立计时器，原有整词候选可替换未决弱候选并重新准备复核特征。

## 回放结论

同一开发流采用一级 QDQ 和二级 S02。命中要求词号正确且只触发一次。误触按负片段中的事件数计算。

| 项目 | 第 35 轮 | avg25 联合候选 |
|---|---:|---:|
| 混合你好小窝 | 32/64 | 32/64 |
| 混合小窝小窝 | 51/64 | 52/64 |
| 弱读小窝小窝 | 35/57 | 41/57 |
| 跨声线 | 22/24 | 22/24 |
| 合成干净连续流 | 22/24 | 21/24 |
| 10 dB 叠加对话 | 9/24 | 10/24 |
| 混合、语音、跨声线负片段误触 | 12、12、4 | 10、11、3 |
| 混合复核请求 | 47 | 139 |

干净连续流出现一次多触发。独立一级 S02 镜像仅完成 630 块小流验证，六个整词触发与浮点模型一致。ARM/QEMU 使用模拟张量。上述结果不能推算真实设备 CPU、自然误触率、播放打断能力或与 QIVW 的差距。

另测 15 个留出说话人分组的 7006 条真人负样本，约 2.81 小时。默认候选版 98 次复核、0 误触，第 35 轮为 10 次复核、0 误触。两者均为语料回放，不能推断家庭自然环境误触率。C 端和 Python 端共核对 281129 个 40 ms 输入块的候选事件位置、词号和峰值，误差容限 1e-5。输入来自主机 QDQ。

细扫 57/70 直通阈值时混合命中 34/64 和 52/64，混合负片段误触 10，普通语音及近音组出现 1 次对话和 11 次近音误触，干净连续流仍只有 21/24。该点未设为默认，也未套用 60/70 的留出结论。保留第 35 轮板端版本。

## 研究制品

- prog_pcr02 的 SHA256 为 1e5dc6e883bb08e0693bc579e337ae45f9ed4187b5c2b637586d206464151db3。
- word37.img 的 SHA256 为 7f424a044f735f0cadef02dc028cda84cd20452998c33d17e3ee98f6c3adbf91。
- 一级 QDQ 的 SHA256 为 4049266870deb2ff04dcc90ec605a809ad9df1f9fcc92feaa34fbc8ee76e6fcd。
