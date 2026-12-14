# 双词远场低频衰减实验

非商业主机研究。保留 [noon69](R1-WU-MAX.md) 基线，PCR02_R1_NOISE_FLOOR 默认关闭。七种模拟场景单次回放有改善，换输入偏移后出现退化。没有修改设备或原业务仓。

## 片尾复核

按[原协议](R1-TAIL.md)重跑 130 条开发素材。noon69 与最终轻量版 soft72 各独立回放 910 次，统计结果一致。原始正例匹配 46/70，追加一秒静音、负例开头、80 ms 静音后接负例分别为 63、64、63 次，三组均无额外事件。每组只给 280 ms 后续输入也能复现对应一秒组的词号及首末峰依赖。24 条漏检中有 17 条在三个条件下均匹配。不能把后续输入当作人工词尾标注，也不能排除拼接成词。保持原始评分，在线不补零。

## 前端实验

在固定 R1 模型的 10 ms 步长 log-mel 之后、送入后续处理之前，按频带跟踪背景估计值。输入高于估计值时按差值的 0.025 更新，反之按 0.25 更新。所选频带的最大对数能量低于零时清除预热计数。每次冷启动直接用第一帧初始化，前 10 帧不衰减。流复位时清空估计。无额外前瞻。

设旧估计为 B，当前对数能量与 B 之差为 D。首轮全频 80 带在 B > 4 时减去 clamp(3-D, 0, 3)。退化后对模拟电机音频按 400 样本无重叠 Hann 窗计算频谱幅值中位数，六个最大频点分布在 160 至 400 Hz。低频版只处理前 16 带，固定系数表的最大权重频点为 31.25 至 468.75 Hz。低频强版衰减取上述 clamp 与 max(B-18, 0) 的较小者。最终保留的 soft72 将该衰减除以 3。前两版只作过程记录，仓库开关仅构建 soft72。

| 主机版本 | 七场景无补尾 /70 | 电机 K1 /150 | 电机 K2 /150 | 电机近音触发 /300 |
|---|---:|---:|---:|---:|
| noon69 | 59 | 118 | 38 | 0 |
| 全频 | 55 | 44 | 45 | 0 |
| 低频强 | 61 | 112 | 41 | 0 |
| soft72 | 60 | 116 | 38 | 0 |

七场景无补尾均未触发近音负例。电机偏移实验重用同一批 20 条合成源音频，按[场景协议](R1-SCENES.md)前补 600 至 629 ms，后补 250 ms。派生标签未独立听审。不得按独立真人样本估算召回率或自然误唤醒率。

soft72 与 noon69 逐索引逐偏移比较时，等长原声控制无变化。下列偏移均相对 600 ms。K1 索引 7 在 2 ms 新增命中，索引 1 在 1 ms、索引 9 在 3 和 4 ms 丢失命中。K2 索引 8 在 27 ms 新增、7 ms 丢失。K2 总数相同但个别输入结果改变。索引 0、5、6、10 仍在全部偏移漏检。没有证据支持启用此算法。

## 复现

在 noon69 主机参数上单独追加 -DPCR02_R1_NOISE_FLOOR=ON，在新目录构建 soft72。下列 D 为两个构建目录的父目录。回放程序 SHA-256 分别为 34d4ead874a8cd496014c5c75b9fd59778f8ed8a0fc1ef65e13fc64cbe3a6014 和 50fbea7b3cc6e811c193cc379ea30c70e245ee0b5b0b441c8369953da0b286f2。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tail.py --root build --replay "$D/noon69/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_tail.py --root build --replay "$D/soft72/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --replay "$D/noon69/pcr02_replay" --replay "$D/soft72/pcr02_replay"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_scenes.py --root build --phase far_motor --baseline "$D/noon69/pcr02_replay" --replay "$D/soft72/pcr02_replay"
```

关闭开关重建与 noon69 回放哈希相同。关闭和开启 CTest 分别为 11/11、12/12，单独的衰减单测经 ASan 和 UBSan 检查，PCR02 Python 139/139。实验未验证 ARM 性能、现场噪声或独立 QIVW 对照。
